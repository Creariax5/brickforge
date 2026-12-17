"""Rendu GPU ultra-rapide (<0,1 s pour 4 vues) via ModernGL + maillages .glb BrickNet.

Conçu pour Apple M4 Max (standalone OpenGL sur GPU Apple Silicon) et Linux :
  - Charge les vrais maillages LEGO haute fidélité (`$BRICKNET_DATA/glb/<stem>.glb`)
    avec tenons, biseaux et géométrie exacte, mis en cache LRU en VRAM/RAM.
  - Éclairage studio 3 points (key + fill + rim) + spéculaire plastique ABS + fond studio clair.
  - Sert simultanément pour :
      1. Le proxy de récompense RL rapide (`#21`, `#31`)
      2. La galerie visuelle témoin (`#24`)
      3. Le pré-calcul des rendus 2D d'entraînement VLM (`#27`, 67k modèles en ~1 h).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image
import trimesh

import bricknet
from bricknet import collision as bn_col, data as bn_data

LDRAW_COLORS: dict[int, tuple[float, float, float]] = {
    0: (0.11, 0.12, 0.13),    # Black
    1: (0.00, 0.33, 0.75),    # Blue
    2: (0.14, 0.47, 0.25),    # Green
    3: (0.00, 0.56, 0.61),    # Dark Turquoise
    4: (0.79, 0.10, 0.04),    # Red
    5: (0.78, 0.44, 0.63),    # Dark Pink
    6: (0.35, 0.22, 0.15),    # Brown
    7: (0.61, 0.63, 0.62),    # Light Gray
    8: (0.43, 0.43, 0.39),    # Dark Gray
    9: (0.71, 0.82, 0.88),    # Light Blue
    10: (0.29, 0.62, 0.29),   # Bright Green
    11: (0.24, 0.65, 0.69),   # Light Turquoise
    14: (0.95, 0.80, 0.22),   # Yellow
    15: (0.96, 0.96, 0.96),   # White
    19: (0.89, 0.80, 0.62),   # Tan
    22: (0.51, 0.00, 0.48),   # Purple
    25: (0.99, 0.54, 0.09),   # Orange
    26: (0.57, 0.22, 0.47),   # Magenta
    27: (0.73, 0.85, 0.00),   # Lime
    28: (0.58, 0.49, 0.35),   # Dark Tan
    29: (0.89, 0.63, 0.81),   # Bright Pink
    70: (0.35, 0.16, 0.11),   # Reddish Brown
    71: (0.63, 0.65, 0.64),   # Light Bluish Gray
    72: (0.42, 0.43, 0.44),   # Dark Bluish Gray
    73: (0.36, 0.58, 0.80),   # Medium Blue
    74: (0.45, 0.86, 0.63),   # Medium Green
    78: (0.96, 0.80, 0.66),   # Light Flesh
    84: (0.80, 0.49, 0.34),   # Medium Dark Flesh
    85: (0.25, 0.16, 0.44),   # Dark Purple
    191: (0.97, 0.73, 0.11),  # Bright Light Orange
    212: (0.53, 0.76, 0.92),  # Bright Light Blue
    226: (1.00, 0.93, 0.59),  # Bright Light Yellow
    272: (0.05, 0.20, 0.42),  # Dark Blue
    288: (0.09, 0.27, 0.20),  # Dark Green
    297: (0.67, 0.53, 0.22),  # Pearl Gold
    308: (0.21, 0.13, 0.10),  # Dark Brown
    320: (0.45, 0.08, 0.08),  # Dark Red
    321: (0.03, 0.54, 0.69),  # Dark Azure
    322: (0.21, 0.68, 0.84),  # Medium Azure
    323: (0.68, 0.76, 0.84),  # Light Aqua
    326: (0.87, 0.92, 0.61),  # Spring Yellowish Green
    330: (0.61, 0.60, 0.36),  # Olive Green
    373: (0.52, 0.37, 0.52),  # Sand Purple
    378: (0.63, 0.74, 0.67),  # Sand Green
    379: (0.38, 0.45, 0.55),  # Sand Blue
    484: (0.66, 0.24, 0.07),  # Dark Orange
}


def _load_ldconfig_colors() -> None:
    root = Path(__file__).resolve().parents[2]
    for ldcfg in (root / "data/ldraw/LDConfig.ldr", Path.home() / "brickforge_train/LDConfig.ldr"):
        if not ldcfg.exists():
            continue
        for line in ldcfg.read_text(errors="ignore").splitlines():
            toks = line.split()
            if len(toks) >= 7 and toks[0] == "0" and toks[1] == "!COLOUR":
                try:
                    ci = toks.index("CODE")
                    vi = toks.index("VALUE")
                    code = int(toks[ci + 1])
                    hexv = toks[vi + 1].lstrip("#")
                    if len(hexv) == 6:
                        LDRAW_COLORS[code] = (
                            int(hexv[0:2], 16) / 255.0,
                            int(hexv[2:4], 16) / 255.0,
                            int(hexv[4:6], 16) / 255.0,
                        )
                except Exception:
                    pass
        break


_load_ldconfig_colors()

_VERT_SHADER = """
#version 330
in vec3 in_pos;
in vec3 in_norm;

uniform mat4 u_model;
uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_norm;

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_norm = normalize(mat3(u_model) * in_norm);
    gl_Position = u_vp * wp;
}
"""

_FRAG_SHADER = """
#version 330
in vec3 v_world_pos;
in vec3 v_norm;

uniform vec3 u_color;
uniform vec3 u_cam_pos;

out vec4 f_color;

void main() {
    vec3 N = normalize(v_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(u_cam_pos - v_world_pos);

    // Studio 3-point lighting (key + fill + rim) + subtle top-down hemisphere
    vec3 L1 = normalize(vec3(0.55, -0.45, 0.85));
    vec3 L2 = normalize(vec3(-0.70, 0.55, 0.45));
    vec3 L3 = normalize(vec3(0.0, 0.80, 0.60));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float diff3 = max(dot(N, L3), 0.0);

    vec3 H1 = normalize(L1 + V);
    float spec = pow(max(dot(N, H1), 0.0), 42.0) * 0.28;

    float hemi = 0.26 + 0.14 * clamp(N.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 lit = u_color * (hemi + 0.58 * diff1 + 0.22 * diff2 + 0.10 * diff3) + vec3(spec);

    // Subtle gamma correction for crisp ABS plastic look
    lit = pow(clamp(lit, 0.0, 1.0), vec3(1.0 / 1.15));
    f_color = vec4(lit, 1.0);
}
"""


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-12)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-12)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


# LDraw (Y-down) -> OpenGL Z-up: x' = x, y' = z, z' = -y (det = +1)
_R_LD2ZUP = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


class FastBrickRenderer:
    """Rendu GPU ModernGL réutilisable avec cache LRU de VAO par pièce .glb."""

    def __init__(self, size: int = 384, glb_dir: Path | None = None, cache_limit: int = 1500):
        self.size = size
        self.glb_dir = Path(glb_dir) if glb_dir else (bn_col.data_dir() / "glb")
        self.catalog = bn_data.load_catalog()
        self.cache_limit = cache_limit

        try:
            self.ctx = moderngl.create_standalone_context()
        except Exception:
            self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)

        # Render with 4x MSAA if supported, then resolve into a single-sample FBO
        self._msaa_fbo = None
        try:
            c_rb = self.ctx.renderbuffer((size, size), 4, samples=4)
            d_rb = self.ctx.depth_renderbuffer((size, size), samples=4)
            self._msaa_fbo = self.ctx.framebuffer([c_rb], d_rb)
        except Exception:
            self._msaa_fbo = None

        self._fbo = self.ctx.simple_framebuffer((size, size), components=4)
        self._mesh_cache: OrderedDict[int, tuple[moderngl.VertexArray, moderngl.Buffer, np.ndarray, np.ndarray] | None] = OrderedDict()

    def close(self) -> None:
        for entry in self._mesh_cache.values():
            if entry is not None:
                entry[0].release()
                entry[1].release()
        self._mesh_cache.clear()
        if self._msaa_fbo is not None:
            self._msaa_fbo.release()
        self._fbo.release()
        self.prog.release()
        self.ctx.release()

    def __enter__(self) -> "FastBrickRenderer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _get_part_gpu(self, part_id: int):
        if part_id in self._mesh_cache:
            self._mesh_cache.move_to_end(part_id)
            return self._mesh_cache[part_id]

        stem = self.catalog.id_to_stem[part_id]
        glb_path = self.glb_dir / f"{stem}.glb"
        entry = None
        if glb_path.exists():
            loaded = trimesh.load(str(glb_path), force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = loaded.to_mesh()
            if isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
                verts = np.asarray(loaded.vertices, dtype=np.float32)
                faces = np.asarray(loaded.faces, dtype=np.int32)
                # Flat/crisp face normals for LEGO plastic edges
                tri_v = verts[faces]  # (F, 3, 3)
                e1 = tri_v[:, 1] - tri_v[:, 0]
                e2 = tri_v[:, 2] - tri_v[:, 0]
                fn = np.cross(e1, e2)
                norms = np.linalg.norm(fn, axis=1, keepdims=True)
                fn = fn / np.maximum(norms, 1e-12)
                tri_n = np.repeat(fn[:, None, :], 3, axis=1)
                interleaved = np.concatenate([tri_v, tri_n], axis=-1).astype(np.float32).reshape(-1, 6)
                vbo = self.ctx.buffer(interleaved.tobytes())
                vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "in_pos", "in_norm")])
                lo = verts.min(axis=0).astype(np.float64)
                hi = verts.max(axis=0).astype(np.float64)
                entry = (vao, vbo, lo, hi)

        self._mesh_cache[part_id] = entry
        if len(self._mesh_cache) > self.cache_limit:
            _, old = self._mesh_cache.popitem(last=False)
            if old is not None:
                old[0].release()
                old[1].release()
        return entry

    def render_graph(
        self,
        part_ids: list[int] | tuple[int, ...],
        colors: list[int] | tuple[int, ...],
        mats: list[np.ndarray],
        *,
        azimuths: tuple[float, ...] = (35.0, 125.0, 215.0, 305.0),
        elevation: float = 26.0,
        bg_rgb: tuple[float, float, float] = (0.95, 0.96, 0.97),
    ) -> list[Image.Image]:
        draw_items = []
        all_lo = []
        all_hi = []
        for pid, col, mat in zip(part_ids, colors, mats):
            entry = self._get_part_gpu(int(pid))
            if entry is None:
                continue
            vao, _, llo, lhi = entry
            m_zup = _R_LD2ZUP @ np.asarray(mat, dtype=np.float64)
            wlo, whi = bn_col._world_aabb(llo, lhi, m_zup)
            all_lo.append(wlo)
            all_hi.append(whi)
            rgb = LDRAW_COLORS.get(int(col), (0.55, 0.56, 0.58))
            draw_items.append((vao, m_zup.astype(np.float32), rgb))

        if not draw_items:
            bg_u8 = tuple(int(c * 255) for c in bg_rgb)
            return [Image.new("RGB", (self.size, self.size), bg_u8) for _ in azimuths]

        lo = np.min(np.asarray(all_lo), axis=0)
        hi = np.max(np.asarray(all_hi), axis=0)
        center = (0.5 * (lo + hi)).astype(np.float32)
        radius = float(np.linalg.norm(hi - lo)) * 0.5
        dist = max(radius * 2.55, 40.0)

        proj = _perspective(36.0, 1.0, max(dist * 0.05, 1.0), dist * 8.0)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        el = math.radians(elevation)

        target_fbo = self._msaa_fbo if self._msaa_fbo is not None else self._fbo
        views: list[Image.Image] = []

        for az_deg in azimuths:
            az = math.radians(az_deg)
            eye = np.array([
                center[0] + dist * math.cos(el) * math.cos(az),
                center[1] + dist * math.cos(el) * math.sin(az),
                center[2] + dist * math.sin(el),
            ], dtype=np.float32)
            view = _look_at(eye, center, up)
            vp = proj @ view

            target_fbo.use()
            self.ctx.clear(bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0)
            self.prog["u_vp"].write(vp.T.tobytes())
            self.prog["u_cam_pos"].value = tuple(float(x) for x in eye)

            for vao, m_f32, rgb in draw_items:
                self.prog["u_model"].write(m_f32.T.tobytes())
                self.prog["u_color"].value = rgb
                vao.render(moderngl.TRIANGLES)

            if self._msaa_fbo is not None:
                self.ctx.copy_framebuffer(self._fbo, self._msaa_fbo)

            raw = self._fbo.read(components=3, alignment=1)
            img = Image.frombytes("RGB", (self.size, self.size), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            views.append(img)
        return views


def mosaic_2x2(views: list[Image.Image]) -> Image.Image:
    w, h = views[0].size
    canvas = Image.new("RGB", (w * 2, h * 2), (242, 245, 247))
    for i, im in enumerate(views[:4]):
        canvas.paste(im, ((i % 2) * w, (i // 2) * h))
    return canvas


def render_path_text(path_text: str, renderer: FastBrickRenderer, **kwargs) -> list[Image.Image]:
    res = bricknet.parse_sample(path_text)
    g = bricknet.tree_to_graph(res.tree)
    mats = bricknet.decode_graph(g)
    return renderer.render_graph(g.part_ids, g.colors, mats, **kwargs)
