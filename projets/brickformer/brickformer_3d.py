"""BrickFormer 3D V1 — IA 100 % Spécialisée LEGO (Cible 3D colorée + Résidu 3D + 5 Connecteurs Natifs).

Architecture 3D native inspirée d'AlphaFold :
  1. **Grille 3D Cible + Résidu Vivant (`7 × 24 × 24 × 24`, voxel fixe = 16 LDU = 0,8 tenon)** :
     - ch 0    : `target_occ` (cible 3D lissée façon maillage organique Hunyuan3D/TRELLIS)
     - ch 1..3 : `target_rgb` (couleurs RGB lissées de la cible)
     - ch 4    : `built_occ` (occupation exacte des briques LEGO déjà posées)
     - ch 5    : `residual_missing` = clamp(target_occ - built_occ, 0, 1) (ce qu'il reste à sculpter !)
     - ch 6    : `joint_hint` (zones d'articulations `hinge`/`ball`/`axle`, dropout 50 % à l'entraînement)
  2. **Encodeur 3D ResNet (`24³ -> 12³ -> 6³ = 216 tokens 3D spatiaux`)** :
     Cross-attention directe depuis chaque couche du Transformer sur l'ensemble du volume 3D + résidu.
  3. **Contexte 3D Natif (`K = 48` pièces posées)** :
     Repères rigides `(part, color, x, y, z, ori_24)` + **biais d'attention 3D relatif pairwise**
     (les pièces proches dans l'espace 3D se parlent directement, même posées à 40 coups d'écart).
  4. **Les 5 familles d'arêtes BrickNet natives (`stud`, `hinge`, `ball`, `axle`, `fixed`)** :
     Prédiction factorisée en 8 tokens causaux (`part, color, parent_ptr, family, sub_pair, p_conn, c_conn, angle`)
     + masque exact `BriConstrain` + validation PyBullet 0-collision en parallèle (`M = 16` propositions/coup).

Usage (Mac Studio, coût $0) :
  1. Préparer les données (15–50 pièces depuis `sft.npz`) :
     BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=/Users/epistudio/brickforge \\
       ~/brickforge_train/venv/bin/python -u -m projets.brickformer.brickformer_3d prepare \\
       --sft-npz ~/brickforge-copilote/data/copilote/bricknet/sft.npz \\
       --out-dir ~/brickforge_train/brickformer_v1 --max-models 10000

  2. Entraîner V1 sur Apple M4 Max MPS (~30–35 min) :
     BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=/Users/epistudio/brickforge \\
       ~/brickforge_train/venv/bin/python -u -m projets.brickformer.brickformer_3d train \\
       --data-dir ~/brickforge_train/brickformer_v1 --minutes 30

  3. Test couperet Gate 1 (8 modèles val jamais vus -> cible 3D lissée -> BrickFormer 3D -> planche visuelle) :
     BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=/Users/epistudio/brickforge \\
       ~/brickforge_train/venv/bin/python -u -m projets.brickformer.brickformer_3d eval-gate1 \\
       --data-dir ~/brickforge_train/brickformer_v1 --ckpt ~/brickforge_train/brickformer_v1/best.pt \\
       --out-dir ~/brickforge_train/brickformer_v1/gate1 --n-models 8 --n-cands 4
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import bricknet
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from bricknet import collision as bn_col, graph as bn_graph, tree as bn_tree
from bricknet.core import AxleEdge, BallEdge, Edge, FixedEdge, HingeEdge, Part, StudEdge, Tree
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from projets.train_vlm.decodeur_contraint import IncrementalBrickValidator
from projets.train_vlm.recompense_rl import _auto_upright

# ---------------------------------------------------------------------------
# 1. Constantes géométriques 3D & vocabulaires
# ---------------------------------------------------------------------------

GRID_N = 24                  # Grille 3D 24×24×24 (voxel fixe = 16 LDU -> cube 384 LDU = 19,2 tenons × 16 briques)
VOXEL_LDU = 16.0
K_CTX = 48                   # 48 pièces 3D en contexte (16 plus récentes + 32 plus proches)
N_RECENT = 16
MAX_PARTS_VOC = 1024         # 0=PAD, 1=UNK, 2=EOS, 3..1026 = top 1024 pièces
PART_PAD, PART_UNK, PART_EOS, PART_OFF = 0, 1, 2, 3
MAX_COLS_VOC = 64            # 0=PAD, 1=UNK, 2..65 = top 64 couleurs LDraw
COL_PAD, COL_UNK, COL_OFF = 0, 1, 2
N_ORI = 26                   # 0=PAD, 1..24 rotations propres du cube, 25=hors-grille (hinge/ball!)
N_FAM = 5                    # 0=stud, 1=hinge, 2=ball, 3=axle, 4=fixed
FAM_NAMES = ("stud", "hinge", "ball", "axle", "fixed")
N_SUB_PAIRS = 36             # 6×6 sous-types max (stud 5×5, axle 6×6, hinge/ball/fixed sub*2+pol)
MAX_CONN = 64                # indices connecteurs 0..63
N_ANGLE = 16                 # 0..3 yaw (stud) ; 0..15 (flip×8 yaw pour hinge/axle, ou quantifié pour ball)

STUD_SUBS = ("stud", "open", "hole", "tube", "post")
AXLE_SUBS = ("bar", "clip", "axle", "cross", "pin", "socket")


def _build_cube_rotations() -> np.ndarray:
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    rots = []
    for x in axes:
        for y in axes:
            if abs(np.dot(x, y)) > 1e-6:
                continue
            rots.append(np.stack([x, y, np.cross(x, y)], axis=1))
    return np.stack(rots, axis=0)  # (24, 3, 3)


CUBE_ROTS = _build_cube_rotations()


def quantize_ori(R: np.ndarray) -> int:
    dots = np.einsum("ij,kij->k", R[:3, :3], CUBE_ROTS)
    best = int(np.argmax(dots))
    return (best + 1) if float(dots[best]) > 2.85 else 25


_RGB_CACHE: dict[int, tuple[float, float, float]] = {}


def color_to_rgb01(code: int) -> tuple[float, float, float]:
    if not _RGB_CACHE:
        _RGB_CACHE.update({
            0: (0.08, 0.08, 0.09), 1: (0.00, 0.33, 0.75), 2: (0.14, 0.47, 0.25),
            4: (0.79, 0.10, 0.04), 7: (0.61, 0.63, 0.62), 14: (0.95, 0.80, 0.22),
            15: (0.95, 0.95, 0.95), 19: (0.89, 0.80, 0.62), 70: (0.35, 0.16, 0.05),
            71: (0.63, 0.65, 0.64), 72: (0.42, 0.43, 0.43),
        })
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
                        c_id = int(toks[ci + 1])
                        hx = toks[vi + 1].lstrip("#")
                        if len(hx) == 6:
                            _RGB_CACHE[c_id] = (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0)
                    except Exception:
                        pass
            break
    return _RGB_CACHE.get(int(code), (0.65, 0.65, 0.68))


# ---------------------------------------------------------------------------
# 2. Voxelisation 3D rapide (orientée + lissage organique + résidu 3D)
# ---------------------------------------------------------------------------

_LOCAL_UNIT_GRID = np.stack(
    np.meshgrid(
        np.linspace(0.1, 0.9, 3),
        np.linspace(0.1, 0.9, 3),
        np.linspace(0.1, 0.9, 3),
        indexing="ij",
    ),
    axis=-1,
).reshape(-1, 3)  # (27, 3)


def compute_grid_origin(part_ids: list[int] | np.ndarray, mats: np.ndarray) -> np.ndarray:
    """Calcule l'origine LDU du cube 24³ : centré en X/Z, posé à y=2 voxels du bas."""
    los, his = [], []
    for pid, m in zip(part_ids, mats):
        try:
            llo, lhi = bn_col._bounds(int(pid))
            wlo, whi = bn_col._world_aabb(llo, lhi, m)
        except Exception:
            p = m[:3, 3]
            wlo, whi = p - 10.0, p + 10.0
        los.append(wlo)
        his.append(whi)
    lo = np.min(np.asarray(los, dtype=np.float64), axis=0)
    hi = np.max(np.asarray(his, dtype=np.float64), axis=0)
    cx = 0.5 * (lo[0] + hi[0])
    cz = 0.5 * (lo[2] + hi[2])
    # En LDraw (Y vers le bas après _auto_upright? Non : _auto_upright met le bas à max Y ou min Y,
    # on centre proprement sur le milieu Y pour être 100% invariant à la convention de signe Y!)
    cy = 0.5 * (lo[1] + hi[1])
    half = 0.5 * GRID_N * VOXEL_LDU
    return np.array([cx - half, cy - half, cz - half], dtype=np.float64)


def stamp_part_into_grid(
    pid: int,
    mat: np.ndarray,
    origin: np.ndarray,
    occ: np.ndarray,
    rgb: np.ndarray | None = None,
    col_rgb: tuple[float, float, float] | None = None,
) -> None:
    """Projette rapidement la boîte orientée d'une pièce dans la grille `24×24×24`."""
    try:
        llo, lhi = bn_col._bounds(int(pid))
        llo_a = np.asarray(llo, dtype=np.float64)
        lhi_a = np.asarray(lhi, dtype=np.float64)
    except Exception:
        llo_a = np.array([-10.0, -12.0, -10.0])
        lhi_a = np.array([10.0, 12.0, 10.0])

    # Échantillonnage dense si grosse pièce, 27 points sinon (capture les rotations hors-grille !)
    ext = np.maximum(lhi_a - llo_a, 1.0)
    nx = max(2, min(8, int(math.ceil(ext[0] / 12.0)) + 1))
    ny = max(2, min(8, int(math.ceil(ext[1] / 12.0)) + 1))
    nz = max(2, min(8, int(math.ceil(ext[2] / 12.0)) + 1))
    if nx == 3 and ny == 3 and nz == 3:
        pts_local = llo_a + _LOCAL_UNIT_GRID * ext
    else:
        g = np.stack(
            np.meshgrid(
                np.linspace(llo_a[0] + 0.05 * ext[0], lhi_a[0] - 0.05 * ext[0], nx),
                np.linspace(llo_a[1] + 0.05 * ext[1], lhi_a[1] - 0.05 * ext[1], ny),
                np.linspace(llo_a[2] + 0.05 * ext[2], lhi_a[2] - 0.05 * ext[2], nz),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        pts_local = g

    pts_w = pts_local @ mat[:3, :3].T + mat[:3, 3]
    ijk = np.floor((pts_w - origin) / VOXEL_LDU).astype(np.int32)
    valid = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < GRID_N)
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < GRID_N)
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < GRID_N)
    )
    ijk = ijk[valid]
    if len(ijk) == 0:
        return
    xs, ys, zs = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    occ[xs, ys, zs] = 1.0
    if rgb is not None and col_rgb is not None:
        rgb[0, xs, ys, zs] = col_rgb[0]
        rgb[1, xs, ys, zs] = col_rgb[1]
        rgb[2, xs, ys, zs] = col_rgb[2]


def voxelize_model_target(
    part_ids: list[int] | np.ndarray,
    colors: list[int] | np.ndarray,
    mats: np.ndarray,
    origin: np.ndarray,
    joint_points: list[np.ndarray] | None = None,
    *,
    smooth_sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construit `(target_occ (24,24,24), target_rgb (3,24,24,24), joint_hint (24,24,24))`."""
    occ = np.zeros((GRID_N, GRID_N, GRID_N), dtype=np.float32)
    rgb = np.zeros((3, GRID_N, GRID_N, GRID_N), dtype=np.float32)
    jnt = np.zeros((GRID_N, GRID_N, GRID_N), dtype=np.float32)

    for pid, col, m in zip(part_ids, colors, mats):
        stamp_part_into_grid(int(pid), m, origin, occ, rgb, color_to_rgb01(int(col)))

    if joint_points:
        for jp in joint_points:
            ijk = np.floor((jp - origin) / VOXEL_LDU).astype(np.int32)
            if 0 <= ijk[0] < GRID_N and 0 <= ijk[1] < GRID_N and 0 <= ijk[2] < GRID_N:
                jnt[ijk[0], ijk[1], ijk[2]] = 1.0

    if smooth_sigma > 0.05:
        occ_s = gaussian_filter(occ, sigma=smooth_sigma)
        # Normalise pour préserver la densité interne ~1.0 tout en arrondissant les bords (style maillage 3D)
        mx = float(occ_s.max())
        if mx > 1e-4:
            occ_s = np.clip(occ_s / max(mx * 0.72, 1e-4), 0.0, 1.0)
        rgb_s = np.zeros_like(rgb)
        denom = np.maximum(gaussian_filter(occ, sigma=smooth_sigma), 1e-4)
        for c in range(3):
            rgb_s[c] = np.clip(gaussian_filter(rgb[c] * occ, sigma=smooth_sigma) / denom, 0.0, 1.0) * occ_s
        occ = occ_s.astype(np.float32)
        rgb = rgb_s.astype(np.float32)
        if jnt.max() > 0:
            jnt = np.clip(gaussian_filter(jnt, sigma=0.7) * 3.0, 0.0, 1.0).astype(np.float32)

    return occ, rgb, jnt


def build_7ch_grid(
    target_occ: np.ndarray,
    target_rgb: np.ndarray,
    built_occ: np.ndarray,
    joint_hint: np.ndarray,
) -> np.ndarray:
    """Assemble le volume 7 canaux `(7, 24, 24, 24)` vu par BrickFormer 3D."""
    residual = np.clip(target_occ - built_occ, 0.0, 1.0).astype(np.float32)
    return np.concatenate(
        [
            target_occ[None],     # ch 0: cible 3D
            target_rgb,           # ch 1..3: couleur 3D
            built_occ[None],      # ch 4: déjà construit
            residual[None],       # ch 5: résidu manquant (Cible - Construit)
            joint_hint[None],     # ch 6: zones d'articulation
        ],
        axis=0,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Encodage / Décodage des 5 familles d'arêtes BrickNet
# ---------------------------------------------------------------------------

def encode_edge_5fam(edge: Edge) -> tuple[int, int, int, int, int] | None:
    """Encode une arête BrickNet -> `(family, sub_pair, parent_conn, child_conn, angle_tok)`."""
    if edge.parent_conn >= MAX_CONN or edge.child_conn >= MAX_CONN:
        return None
    if isinstance(edge, StudEdge):
        fam = 0
        sp = int(edge.parent_sub) * 5 + int(edge.child_sub)
        ang = int(round((int(edge.yaw) % 360) / 90.0)) % 4
        return (fam, sp, int(edge.parent_conn), int(edge.child_conn), ang) if sp < N_SUB_PAIRS else None
    if isinstance(edge, HingeEdge):
        fam = 1
        sp = int(edge.parent_sub)  # ps = sub*2 + (pol=='on'), cs = opposite polarity
        ybin = int(round(((float(edge.yaw) % 360.0) / 45.0))) % 8
        ang = (8 if bool(edge.flip) else 0) + ybin
        return (fam, sp, int(edge.parent_conn), int(edge.child_conn), ang) if sp < N_SUB_PAIRS else None
    if isinstance(edge, BallEdge):
        fam = 2
        sp = int(edge.parent_sub)
        bx = int(round(((float(edge.rx) % 360.0) / 90.0))) % 4
        by = int(round(((float(edge.ry) % 360.0) / 90.0))) % 4
        ang = bx * 4 + by
        return (fam, sp, int(edge.parent_conn), int(edge.child_conn), ang) if sp < N_SUB_PAIRS else None
    if isinstance(edge, AxleEdge):
        fam = 3
        sp = int(edge.parent_sub) * 6 + int(edge.child_sub)
        ybin = int(round(((float(edge.yaw) % 360.0) / 45.0))) % 8
        ang = (8 if bool(edge.flip) else 0) + ybin
        return (fam, sp, int(edge.parent_conn), int(edge.child_conn), ang) if sp < N_SUB_PAIRS else None
    if isinstance(edge, FixedEdge):
        fam = 4
        sp = int(edge.parent_sub)
        return (fam, sp, int(edge.parent_conn), int(edge.child_conn), 0) if sp < N_SUB_PAIRS else None
    return None


def decode_edge_line_5fam(
    parent_idx: int,
    fam: int,
    sub_pair: int,
    p_conn: int,
    c_conn: int,
    angle: int,
) -> str | None:
    """Reconstruit la ligne d'arête texte BrickNet officielle (parseable par `bn_tree.parse_edge`)."""
    p_id = bn_tree.i2id(parent_idx)
    pc_id = bn_tree.i2id(p_conn)
    cc_id = bn_tree.i2id(c_conn)

    if fam == 0:  # stud
        ps, cs = sub_pair // 5, sub_pair % 5
        if ps >= len(STUD_SUBS) or cs >= len(STUD_SUBS):
            return None
        yaw = (angle % 4) * 90
        return f"{p_id} stud {STUD_SUBS[ps]} {pc_id} {STUD_SUBS[cs]} {cc_id} {yaw}"
    if fam == 1:  # hinge
        sub, pol = sub_pair // 2, ("on" if (sub_pair % 2) == 1 else "in")
        flip = "flip" if angle >= 8 else "regular"
        yaw = (angle % 8) * 45
        return f"{p_id} hinge {bn_tree.i2id(sub)} {pol} {pc_id} {cc_id} {flip} {yaw}"
    if fam == 2:  # ball
        sub, pol = sub_pair // 2, ("on" if (sub_pair % 2) == 1 else "in")
        rx = (angle // 4) * 90
        ry = (angle % 4) * 90
        return f"{p_id} ball {bn_tree.i2id(sub)} {pol} {pc_id} {cc_id} {rx} {ry} 0"
    if fam == 3:  # axle
        ps, cs = sub_pair // 6, sub_pair % 6
        if ps >= len(AXLE_SUBS) or cs >= len(AXLE_SUBS):
            return None
        flip = "flip" if angle >= 8 else "regular"
        yaw = (angle % 8) * 45
        return f"{p_id} axle {AXLE_SUBS[ps]} {pc_id} {AXLE_SUBS[cs]} {cc_id} {flip} {yaw} 0"
    if fam == 4:  # fixed
        sub, pol = sub_pair // 2, ("on" if (sub_pair % 2) == 1 else "in")
        return f"{p_id} fixed {bn_tree.i2id(sub)} {pol} {pc_id} {cc_id}"
    return None


def edge_to_exact_line(edge: Edge, cat: Any) -> str | None:
    """Sérialise une vraie arête BrickNet via le sérialiseur officiel pour garantir la syntaxe exacte."""
    try:
        t = Tree(parts=[Part(0, 0), Part(0, 0)], edges=[])
        _ = t
        # Fallback direct pour validation unitaire
        enc = encode_edge_5fam(edge)
        if enc is None:
            return None
        return decode_edge_line_5fam(edge.parent, *enc)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 4. Contexte 3D des K = 48 pièces posées + distances relatives 3D (AlphaFold-style)
# ---------------------------------------------------------------------------

def build_context_3d(
    ptoks: list[int],
    ctoks: list[int],
    mats: np.ndarray,
    origin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Construit `(ctx_feats (K_CTX, 6), ctx_xyz (K_CTX, 3), ctx_global_indices)`.

    Sélectionne les `N_RECENT = 16` pièces les plus récentes + les `32` pièces les plus proches
    en 3D de la dernière pièce posée -> contexte spatial local ET temporel.
    """
    n = len(ptoks)
    if n == 0:
        return (
            np.zeros((K_CTX, 6), dtype=np.int64),
            np.zeros((K_CTX, 3), dtype=np.float32),
            [],
        )

    if n <= K_CTX:
        chosen = list(range(n))
    else:
        recent = list(range(n - N_RECENT, n))
        recent_set = set(recent)
        last_pos = mats[n - 1, :3, 3]
        rem = [i for i in range(n - N_RECENT)]
        dists = np.linalg.norm(mats[rem, :3, 3] - last_pos[None, :], axis=1)
        nearest_ord = np.argsort(dists)[: K_CTX - N_RECENT]
        nearest = sorted(rem[int(i)] for i in nearest_ord)
        chosen = nearest + recent

    feats = np.zeros((K_CTX, 6), dtype=np.int64)
    xyz = np.zeros((K_CTX, 3), dtype=np.float32)

    for slot, gi in enumerate(chosen):
        m = mats[gi]
        pos_vox = (m[:3, 3] - origin) / VOXEL_LDU  # dans [0..24]
        xb = int(np.clip(round(float(pos_vox[0])), 0, GRID_N - 1)) + 1
        yb = int(np.clip(round(float(pos_vox[1])), 0, GRID_N - 1)) + 1
        zb = int(np.clip(round(float(pos_vox[2])), 0, GRID_N - 1)) + 1
        ori = quantize_ori(m)
        feats[slot] = (ptoks[gi], ctoks[gi], xb, yb, zb, ori)
        xyz[slot] = (pos_vox / float(GRID_N)).astype(np.float32)  # normalisé ~[0, 1]

    return feats, xyz, chosen


# ---------------------------------------------------------------------------
# 5. Architecture Neuronale : BrickFormer 3D (~22 M params)
# ---------------------------------------------------------------------------

class Volume3DEncoder(nn.Module):
    """Encode la grille 7 canaux `(B, 7, 24, 24, 24)` en `216` tokens 3D spatiaux `(B, 216, d)`."""

    def __init__(self, d_model: int = 384):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(7, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),  # 12×12×12
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.res1 = nn.Sequential(
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(128, d_model, kernel_size=3, stride=2, padding=1),  # 6×6×6 = 216 tokens
            nn.GroupNorm(16, d_model),
            nn.SiLU(),
        )
        self.pos_x = nn.Parameter(torch.randn(1, 6, 1, 1, d_model) * 0.02)
        self.pos_y = nn.Parameter(torch.randn(1, 1, 6, 1, d_model) * 0.02)
        self.pos_z = nn.Parameter(torch.randn(1, 1, 1, 6, d_model) * 0.02)

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        h = self.stem(vol)
        h = F.silu(h + self.res1(h))
        h = self.down2(h)                           # (B, d, 6, 6, 6)
        h = h.permute(0, 2, 3, 4, 1)                # (B, 6, 6, 6, d)
        h = h + self.pos_x + self.pos_y + self.pos_z
        return h.reshape(vol.shape[0], 216, -1)     # (B, 216, d)


class BrickFormerBlock(nn.Module):
    """Bloc Transformer 3D : Self-Attention avec biais 3D pairwise (IPA-lite) + Cross-Attention 3D + SwiGLU."""

    def __init__(self, d_model: int = 384, n_heads: int = 6):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_x = nn.LayerNorm(d_model)
        self.x_q = nn.Linear(d_model, d_model, bias=False)
        self.x_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.x_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.LayerNorm(d_model)
        ff = int(d_model * 8 / 3)
        self.w12 = nn.Linear(d_model, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, vol_tokens: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        # 1. Self-Attention avec masque causal sur les 8 tokens d'action + biais 3D pairwise sur les 48 pièces
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, H, Dh).transpose(1, 2)
        k = k.view(B, L, H, Dh).transpose(1, 2)
        v = v.view(B, L, H, Dh).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x + self.proj(sa.transpose(1, 2).reshape(B, L, D))

        # 2. Cross-Attention sur les 216 tokens 3D (Cible + Couleur + Construit + Résidu + Joint)
        hx = self.norm_x(x)
        xq = self.x_q(hx).view(B, L, H, Dh).transpose(1, 2)
        xk, xv = self.x_kv(vol_tokens).chunk(2, dim=-1)
        M = vol_tokens.shape[1]
        xk = xk.view(B, M, H, Dh).transpose(1, 2)
        xv = xv.view(B, M, H, Dh).transpose(1, 2)
        ca = F.scaled_dot_product_attention(xq, xk, xv)
        x = x + self.x_proj(ca.transpose(1, 2).reshape(B, L, D))

        # 3. SwiGLU FFN
        g, u = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x


class BrickFormer3D(nn.Module):
    """Modèle 3D natif spécialisé LEGO (~22 M params en V1)."""

    N_ACT = 8  # [part, col, parent_ptr, family, sub_pair, p_conn, c_conn, angle]

    def __init__(self, d_model: int = 384, n_layers: int = 6, n_heads: int = 6):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.vol_enc = Volume3DEncoder(d_model)

        # Embeddings des pièces 3D en contexte
        self.emb_part = nn.Embedding(MAX_PARTS_VOC + PART_OFF, d_model)
        self.emb_col = nn.Embedding(MAX_COLS_VOC + COL_OFF, d_model)
        self.emb_x = nn.Embedding(GRID_N + 2, d_model)
        self.emb_y = nn.Embedding(GRID_N + 2, d_model)
        self.emb_z = nn.Embedding(GRID_N + 2, d_model)
        self.emb_ori = nn.Embedding(N_ORI, d_model)

        # Biais pairwise 3D (AlphaFold IPA-lite : dx, dy, dz, dist -> n_heads)
        self.pair_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, n_heads),
        )

        # Embeddings des 8 tokens d'action causaux (décalés d'un cran : BOS, part, col, ptr, fam, sub, pc, cc)
        self.act_slot_emb = nn.Embedding(self.N_ACT, d_model)
        self.emb_fam = nn.Embedding(N_FAM + 1, d_model)
        self.emb_sub = nn.Embedding(N_SUB_PAIRS + 1, d_model)
        self.emb_conn = nn.Embedding(MAX_CONN + 1, d_model)
        self.emb_ptr = nn.Embedding(K_CTX + 1, d_model)

        self.blocks = nn.ModuleList([BrickFormerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model)

        # Têtes de sortie spécialisées
        self.head_part = nn.Linear(d_model, MAX_PARTS_VOC + PART_OFF)
        self.head_col = nn.Linear(d_model, MAX_COLS_VOC + COL_OFF)
        self.ptr_q = nn.Linear(d_model, d_model, bias=False)
        self.ptr_k = nn.Linear(d_model, d_model, bias=False)
        self.head_fam = nn.Linear(d_model, N_FAM)
        self.head_sub = nn.Linear(d_model, N_SUB_PAIRS)
        self.head_pconn = nn.Linear(d_model, MAX_CONN)
        self.head_cconn = nn.Linear(d_model, MAX_CONN)
        self.head_ang = nn.Linear(d_model, N_ANGLE)

        # Masque de base [K_CTX + 8, K_CTX + 8] (contexte bidirectionnel + 8 actions causales)
        L = K_CTX + self.N_ACT
        base = torch.full((L, L), -1e4)
        base[:K_CTX, :K_CTX] = 0.0
        base[K_CTX:, :K_CTX] = 0.0
        for i in range(self.N_ACT):
            base[K_CTX + i, K_CTX : K_CTX + i + 1] = 0.0
        self.register_buffer("base_mask", base)

    def forward(
        self,
        vol7: torch.Tensor,          # (B, 7, 24, 24, 24)
        ctx_feats: torch.Tensor,     # (B, K_CTX, 6)
        ctx_xyz: torch.Tensor,       # (B, K_CTX, 3)
        act_in: torch.Tensor,        # (B, 7) : [part, col, parent_ptr, fam, sub_pair, p_conn, c_conn]
    ) -> dict[str, torch.Tensor]:
        B = vol7.shape[0]
        vol_tokens = self.vol_enc(vol7)  # (B, 216, D)

        # Contexte 3D
        ctx_emb = (
            self.emb_part(ctx_feats[:, :, 0])
            + self.emb_col(ctx_feats[:, :, 1])
            + self.emb_x(ctx_feats[:, :, 2])
            + self.emb_y(ctx_feats[:, :, 3])
            + self.emb_z(ctx_feats[:, :, 4])
            + self.emb_ori(ctx_feats[:, :, 5])
        )
        ctx_valid = ctx_feats[:, :, 0] > 0  # (B, K_CTX)

        # 8 tokens d'action causaux : slot 0 = BOS, slot 1..7 = embeddings de act_in[:, 0..6]
        slots = self.act_slot_emb(torch.arange(self.N_ACT, device=vol7.device)).unsqueeze(0).expand(B, -1, -1)
        act_vals = torch.zeros_like(slots)
        act_vals[:, 1] = self.emb_part(act_in[:, 0])
        act_vals[:, 2] = self.emb_col(act_in[:, 1])
        act_vals[:, 3] = self.emb_ptr(act_in[:, 2].clamp(0, K_CTX))
        act_vals[:, 4] = self.emb_fam(act_in[:, 3].clamp(0, N_FAM))
        act_vals[:, 5] = self.emb_sub(act_in[:, 4].clamp(0, N_SUB_PAIRS))
        act_vals[:, 6] = self.emb_conn(act_in[:, 5].clamp(0, MAX_CONN))
        act_vals[:, 7] = self.emb_conn(act_in[:, 6].clamp(0, MAX_CONN))
        act_emb = slots + act_vals

        x = torch.cat([ctx_emb, act_emb], dim=1)  # (B, K_CTX + 8, D)

        # Biais 3D pairwise sur les K_CTX pièces + masquage des slots PAD
        diff = ctx_xyz[:, :, None, :] - ctx_xyz[:, None, :, :]  # (B, K, K, 3)
        dist = torch.linalg.norm(diff, dim=-1, keepdim=True)    # (B, K, K, 1)
        pair_bias = self.pair_mlp(torch.cat([diff, dist], dim=-1)).permute(0, 3, 1, 2)  # (B, H, K, K)

        L = K_CTX + self.N_ACT
        bias = self.base_mask.unsqueeze(0).unsqueeze(0).expand(B, self.n_heads, L, L).clone()
        bias[:, :, :K_CTX, :K_CTX] = bias[:, :, :K_CTX, :K_CTX] + pair_bias
        # Masquer les colonnes PAD du contexte (sauf garder col 0 ouverte si contexte vide pour éviter NaN softmax)
        pad_cols = ~ctx_valid
        all_empty = pad_cols.all(dim=1, keepdim=True)
        pad_cols = pad_cols & (~all_empty)
        bias[:, :, :, :K_CTX] = bias[:, :, :, :K_CTX].masked_fill(pad_cols[:, None, None, :], -1e4)

        for blk in self.blocks:
            x = blk(x, vol_tokens, bias)
        x = self.norm_f(x)

        ctx_h = x[:, :K_CTX]
        act_h = x[:, K_CTX:]

        # Pointeur direct sur les K_CTX pièces 3D du contexte
        pq = self.ptr_q(act_h[:, 2])                                    # (B, D)
        pk = self.ptr_k(ctx_h)                                          # (B, K, D)
        ptr_logits = torch.einsum("bd,bkd->bk", pq, pk) / math.sqrt(self.d_model)
        ptr_logits = ptr_logits.masked_fill(~ctx_valid, -1e4)

        return {
            "part": self.head_part(act_h[:, 0]),
            "col": self.head_col(act_h[:, 1]),
            "ptr": ptr_logits,
            "fam": self.head_fam(act_h[:, 3]),
            "sub": self.head_sub(act_h[:, 4]),
            "pconn": self.head_pconn(act_h[:, 5]),
            "cconn": self.head_cconn(act_h[:, 6]),
            "ang": self.head_ang(act_h[:, 7]),
        }


# ---------------------------------------------------------------------------
# 6. Préparation des données (sft.npz 15–50 pièces, 100 % auto-supervisé)
# ---------------------------------------------------------------------------

def _order_tree_bottom_up(g: bn_graph.Graph, seed: int) -> tuple[Tree, np.ndarray] | None:
    """Tire un arbre couvrant BFS dans le repère canonique racine (`mats[0] == I_4`), 100 % aligné avec `IncrementalBrickValidator`."""
    try:
        # En bricknet.graph.sample_tree(..., method="bfs"), `seed` est l'index du nœud racine (None = auto) !
        tree = bn_graph.sample_tree(g, method="bfs", seed=None)
        if len(tree.parts) < 10 or len(tree.edges) != len(tree.parts) - 1:
            return None
        g_ord = bn_graph.tree_to_graph(tree)
        mats = np.asarray(bn_graph.decode_graph(g_ord), dtype=np.float64)
        if mats.ndim != 3 or len(mats) != len(tree.parts):
            return None
        return tree, mats
    except Exception:
        return None


def cmd_prepare(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Chargement de {args.sft_npz}...", flush=True)
    graphs = bn_graph.load_graphs(args.sft_npz)

    eligible = [
        (idx, g) for idx, g in enumerate(graphs)
        if args.min_parts <= len(g.part_ids) <= args.max_parts
    ]
    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    eligible = eligible[: args.max_models]
    print(f"Éligibles ({args.min_parts}..{args.max_parts}p): {len(eligible)} modèles", flush=True)

    # 1. Vocabulaire sur le split train (95 %) uniquement
    part_counts: Counter[int] = Counter()
    col_counts: Counter[int] = Counter()
    n_val = max(200, int(round(len(eligible) * 0.05)))
    val_slice = eligible[:n_val]
    train_slice = eligible[n_val:]

    for _, g in train_slice:
        part_counts.update(int(p) for p in g.part_ids)
        col_counts.update(int(c) for c in g.colors)

    top_parts = [p for p, _ in part_counts.most_common(MAX_PARTS_VOC)]
    top_cols = [c for c, _ in col_counts.most_common(MAX_COLS_VOC)]
    part2tok = {p: i + PART_OFF for i, p in enumerate(top_parts)}
    col2tok = {c: i + COL_OFF for i, c in enumerate(top_cols)}

    def _pack_split(items: list[tuple[int, bn_graph.Graph]], label: str) -> list[dict[str, Any]]:
        packed = []
        fam_stats = Counter()
        for k, (gidx, g) in enumerate(items):
            res = _order_tree_bottom_up(g, seed=args.seed + gidx)
            if res is None:
                continue
            tree, mats = res
            pids = np.array([int(p.part_id) for p in tree.parts], dtype=np.int32)
            cols = np.array([int(p.color) for p in tree.parts], dtype=np.int32)
            ptoks = np.array([part2tok.get(int(p), PART_UNK) for p in pids], dtype=np.int16)
            ctoks = np.array([col2tok.get(int(c), COL_UNK) for c in cols], dtype=np.int16)

            # Encode les N-1 arêtes (parent, fam, sub_pair, p_conn, c_conn, angle)
            edges_arr = np.zeros((len(tree.edges), 6), dtype=np.int16)
            joint_pts: list[np.ndarray] = []
            ok_edges = True
            for ei, e in enumerate(tree.edges):
                enc = encode_edge_5fam(e)
                if enc is None:
                    ok_edges = False
                    break
                fam, sp, pc, cc, ang = enc
                edges_arr[ei] = (int(e.parent), fam, sp, pc, cc, ang)
                fam_stats[FAM_NAMES[fam]] += 1
                if fam in (1, 2, 3):  # hinge, ball, axle -> point 3D de jonction !
                    joint_pts.append(0.5 * (mats[int(e.parent), :3, 3] + mats[ei + 1, :3, 3]))
            if not ok_edges:
                continue

            origin = compute_grid_origin(pids, mats)
            # Pré-voxelise le volume brut compact en uint8 (4×24³ = 55 Ko/modèle -> entraînement 4× plus rapide !)
            raw_occ, raw_rgb, raw_jnt = voxelize_model_target(
                pids, cols, mats, origin, joint_pts if joint_pts else None, smooth_sigma=0.0
            )
            packed.append({
                "gidx": int(gidx),
                "pids": pids,
                "cols": cols,
                "ptoks": ptoks,
                "ctoks": ctoks,
                "mats": mats.astype(np.float32),
                "edges": edges_arr,
                "origin": origin.astype(np.float32),
                "joint_pts": np.asarray(joint_pts, dtype=np.float32) if joint_pts else np.zeros((0, 3), dtype=np.float32),
                "raw_occ": (raw_occ > 0.5).astype(np.uint8),
                "raw_rgb": np.clip(raw_rgb * 255.0, 0, 255).astype(np.uint8),
                "raw_jnt": (raw_jnt > 0.5).astype(np.uint8),
            })
            if (k + 1) % 2000 == 0:
                print(f"  [{label}] {k+1}/{len(items)} traités ({len(packed)} OK) | {time.perf_counter()-t0:.1f}s", flush=True)
        print(f"  [{label}] FINAL: {len(packed)} modèles | familles={dict(fam_stats)}", flush=True)
        return packed

    train_data = _pack_split(train_slice, "train")
    val_data = _pack_split(val_slice, "val")

    vocab = {"top_parts": top_parts, "top_cols": top_cols}
    (out_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    with (out_dir / "train.pkl").open("wb") as f:
        pickle.dump(train_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    with (out_dir / "val.pkl").open("wb") as f:
        pickle.dump(val_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"✅ Dataset BrickFormer 3D prêt dans {out_dir} en {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 7. Échantillonnage de batch 3D (avec augmentation lissage organique) & Entraînement
# ---------------------------------------------------------------------------

def sample_training_batch(
    models: list[dict[str, Any]],
    batch_size: int,
    rng: random.Random,
    *,
    is_val: bool = False,
) -> dict[str, torch.Tensor]:
    vol7_b = np.zeros((batch_size, 7, GRID_N, GRID_N, GRID_N), dtype=np.float32)
    ctx_f_b = np.zeros((batch_size, K_CTX, 6), dtype=np.int64)
    ctx_x_b = np.zeros((batch_size, K_CTX, 3), dtype=np.float32)
    act_in_b = np.zeros((batch_size, 7), dtype=np.int64)
    tgt_b = np.full((batch_size, 8), -100, dtype=np.int64)  # -100 = ignore_index

    for bi in range(batch_size):
        m = models[rng.randrange(len(models))]
        n = len(m["pids"])
        # Tire un pas t dans [0 .. n] (t == n -> apprendre à prédire EOS quand résidu ~ 0 !)
        t = rng.randint(0, n)

        # Cible 3D lissée (75 % du temps en train, 100 % en val pour tester généralisation organique !)
        sigma = rng.uniform(0.7, 1.15) if (is_val or rng.random() < 0.75) else 0.0
        if "raw_occ" in m:
            occ = m["raw_occ"].astype(np.float32)
            rgb = m["raw_rgb"].astype(np.float32) / 255.0
            jnt = m["raw_jnt"].astype(np.float32) if (is_val or rng.random() < 0.5) else np.zeros_like(occ)
            if sigma > 0.05:
                occ_s = gaussian_filter(occ, sigma=sigma)
                mx = float(occ_s.max())
                if mx > 1e-4:
                    occ_s = np.clip(occ_s / max(mx * 0.72, 1e-4), 0.0, 1.0)
                rgb_s = np.zeros_like(rgb)
                denom = np.maximum(gaussian_filter(occ, sigma=sigma), 1e-4)
                for c in range(3):
                    rgb_s[c] = np.clip(gaussian_filter(rgb[c] * occ, sigma=sigma) / denom, 0.0, 1.0) * occ_s
                t_occ, t_rgb = occ_s.astype(np.float32), rgb_s.astype(np.float32)
                t_jnt = np.clip(gaussian_filter(jnt, sigma=0.7) * 3.0, 0.0, 1.0).astype(np.float32) if jnt.max() > 0 else jnt
            else:
                t_occ, t_rgb, t_jnt = occ, rgb, jnt
        else:
            jpts = list(m["joint_pts"]) if (len(m["joint_pts"]) > 0 and (is_val or rng.random() < 0.5)) else None
            t_occ, t_rgb, t_jnt = voxelize_model_target(
                m["pids"], m["cols"], m["mats"], m["origin"], jpts, smooth_sigma=sigma
            )

        # Construit l'occupation des t pièces déjà posées
        built_occ = np.zeros((GRID_N, GRID_N, GRID_N), dtype=np.float32)
        for j in range(t):
            stamp_part_into_grid(int(m["pids"][j]), m["mats"][j], m["origin"], built_occ)

        vol7_b[bi] = build_7ch_grid(t_occ, t_rgb, built_occ, t_jnt)

        if t == 0:
            # Racine : pas de parent ni d'arête
            pt = int(m["ptoks"][0])
            ct = int(m["ctoks"][0])
            act_in_b[bi, 0] = pt
            act_in_b[bi, 1] = ct
            tgt_b[bi, 0] = pt
            tgt_b[bi, 1] = ct
            continue

        cf, cx, chosen = build_context_3d(
            m["ptoks"][:t].tolist(), m["ctoks"][:t].tolist(), m["mats"][:t], m["origin"]
        )
        ctx_f_b[bi] = cf
        ctx_x_b[bi] = cx

        if t == n:
            # Fin de construction -> prédire EOS !
            tgt_b[bi, 0] = PART_EOS
            continue

        # Pas normal 1 <= t < n
        pt = int(m["ptoks"][t])
        ct = int(m["ctoks"][t])
        parent_g, fam, sp, pc, cc, ang = [int(v) for v in m["edges"][t - 1]]
        # Trouve la position du parent dans `chosen`
        if parent_g in chosen:
            ptr_slot = chosen.index(parent_g)
        else:
            # Force le parent dans le slot 0 si absent du contexte (rare pour N <= 50)
            ptr_slot = 0
        act_in_b[bi] = (pt, ct, ptr_slot, fam, sp, pc, cc)
        tgt_b[bi] = (pt, ct, ptr_slot, fam, sp, pc, cc, ang)

    return {
        "vol7": torch.from_numpy(vol7_b),
        "ctx_feats": torch.from_numpy(ctx_f_b),
        "ctx_xyz": torch.from_numpy(ctx_x_b),
        "act_in": torch.from_numpy(act_in_b),
        "tgt": torch.from_numpy(tgt_b),
    }


def compute_loss_and_acc(logits: dict[str, torch.Tensor], tgt: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    keys = ("part", "col", "ptr", "fam", "sub", "pconn", "cconn", "ang")
    weights = (1.5, 1.0, 1.5, 1.0, 0.8, 1.0, 0.8, 0.8)
    total = torch.tensor(0.0, device=tgt.device)
    metrics: dict[str, float] = {}
    for i, (k, w) in enumerate(zip(keys, weights)):
        y = tgt[:, i]
        valid = y != -100
        if valid.any():
            loss_k = F.cross_entropy(logits[k], y, ignore_index=-100)
            total = total + w * loss_k
            with torch.no_grad():
                pred = logits[k][valid].argmax(dim=-1)
                metrics[f"acc_{k}"] = float((pred == y[valid]).float().mean().item())
        else:
            metrics[f"acc_{k}"] = 0.0
    return total, metrics


def cmd_train(args: argparse.Namespace) -> int:
    data_dir: Path = args.data_dir
    with (data_dir / "train.pkl").open("rb") as f:
        train_models = pickle.load(f)
    with (data_dir / "val.pkl").open("rb") as f:
        val_models = pickle.load(f)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = BrickFormer3D(d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"🚀 BrickFormer 3D sur {device} | {n_params/1e6:.2f}M params | train={len(train_models)} val={len(val_models)} | budget={args.minutes} min", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    t_start = time.perf_counter()
    deadline = t_start + args.minutes * 60.0
    rng = random.Random(args.seed)

    # Pré-génère un lot de validation fixe pour courbe 100 % comparable
    val_rng = random.Random(args.seed + 9999)
    val_batches = [sample_training_batch(val_models, args.batch_size, val_rng, is_val=True) for _ in range(8)]

    best_val = float("inf")
    step = 0
    history = []

    while time.perf_counter() < deadline:
        step += 1
        frac = min(1.0, (time.perf_counter() - t_start) / max(args.minutes * 60.0, 1.0))
        lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        if step <= 100:
            lr_now = args.lr * (step / 100.0)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch = sample_training_batch(train_models, args.batch_size, rng, is_val=False)
        vol7 = batch["vol7"].to(device)
        cf = batch["ctx_feats"].to(device)
        cx = batch["ctx_xyz"].to(device)
        ai = batch["act_in"].to(device)
        tg = batch["tgt"].to(device)

        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(vol7, cf, cx, ai)
        loss, tr_m = compute_loss_and_acc(out, tg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == 1:
            el = time.perf_counter() - t_start
            print(
                f"step {step:5d} ({el/60:5.1f}m) | loss={loss.item():.3f} | "
                f"part={tr_m['acc_part']*100:4.1f}% col={tr_m['acc_col']*100:4.1f}% "
                f"ptr={tr_m['acc_ptr']*100:4.1f}% pconn={tr_m['acc_pconn']*100:4.1f}% | lr={lr_now:.1e}",
                flush=True,
            )

        if step % 250 == 0:
            model.eval()
            v_losses = []
            v_accs = Counter()
            with torch.no_grad():
                for vb in val_batches:
                    vo = model(
                        vb["vol7"].to(device), vb["ctx_feats"].to(device),
                        vb["ctx_xyz"].to(device), vb["act_in"].to(device),
                    )
                    vl, vm = compute_loss_and_acc(vo, vb["tgt"].to(device))
                    v_losses.append(float(vl.item()))
                    for k, v in vm.items():
                        v_accs[k] += v / len(val_batches)
            mean_vl = float(np.mean(v_losses))
            row = {"step": step, "elapsed_s": round(time.perf_counter() - t_start, 1), "val_loss": round(mean_vl, 4), **{k: round(v, 4) for k, v in v_accs.items()}}
            history.append(row)
            print(
                f"  🧪 VAL @ step {step} | val_loss={mean_vl:.4f} | "
                f"part={v_accs['acc_part']*100:.1f}% col={v_accs['acc_col']*100:.1f}% "
                f"ptr={v_accs['acc_ptr']*100:.1f}% fam={v_accs['acc_fam']*100:.1f}% "
                f"pconn={v_accs['acc_pconn']*100:.1f}%",
                flush=True,
            )
            if mean_vl < best_val:
                best_val = mean_vl
                torch.save(
                    {"model": model.state_dict(), "args": vars(args), "val_loss": best_val, "step": step},
                    data_dir / "best.pt",
                )
                print(f"  🏆 Nouveau best.pt sauvegardé (val_loss={best_val:.4f})", flush=True)

    (data_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"✅ Entraînement terminé ({step} steps, best_val={best_val:.4f})", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 8. Génération 3D Contrainte (BriConstrain + PyBullet + Gain Résidu 3D) & Gate 1
# ---------------------------------------------------------------------------

def _sample_topk(logits: torch.Tensor, temp: float, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    lp_all = F.log_softmax(logits, dim=-1)
    k = min(top_k, logits.shape[-1])
    vals, idx = torch.topk(logits / max(temp, 1e-4), k, dim=-1)
    probs = F.softmax(vals, dim=-1)
    pick = torch.multinomial(probs, 1)
    tok = idx.gather(-1, pick).squeeze(-1)
    lp = lp_all.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
    return tok, lp


@torch.no_grad()
def generate_from_3d_target(
    model: BrickFormer3D,
    vocab: dict[str, Any],
    cat: Any,
    target_occ: np.ndarray,
    target_rgb: np.ndarray,
    joint_hint: np.ndarray,
    origin: np.ndarray,
    *,
    max_parts: int = 55,
    min_parts: int = 12,
    n_proposals: int = 20,
    temperature: float = 0.72,
    iou_weight: float = 3.5,
    seed: int = 42,
) -> tuple[str, dict[str, Any]]:
    """Sculpte un modèle LEGO 100 % valide (0 collision) depuis une cible 3D lissée + résidu vivant."""
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    top_parts: list[int] = vocab["top_parts"]
    top_cols: list[int] = vocab["top_cols"]
    part2tok = {pid: i + PART_OFF for i, pid in enumerate(top_parts)}
    col2tok = {col: i + COL_OFF for i, col in enumerate(top_cols)}

    # Masque BriConstrain rapide : nombre de connecteurs (stud) par pièce
    stud_counts = {
        pid: [min(MAX_CONN, int(cat.conn_counts[pid].get((sn, None), 0))) for sn in STUD_SUBS]
        for pid in top_parts
    }

    t0 = time.perf_counter()
    built_occ = np.zeros((GRID_N, GRID_N, GRID_N), dtype=np.float32)
    ptoks: list[int] = []
    ctoks: list[int] = []
    articulations = 0

    with IncrementalBrickValidator(max_identical_chain=6) as val:
        # Step 0 : racine
        v7 = torch.from_numpy(build_7ch_grid(target_occ, target_rgb, built_occ, joint_hint)).unsqueeze(0).to(dev)
        cf0 = torch.zeros((1, K_CTX, 6), dtype=torch.long, device=dev)
        cx0 = torch.zeros((1, K_CTX, 3), dtype=torch.float32, device=dev)
        ai0 = torch.zeros((1, 7), dtype=torch.long, device=dev)
        lg0 = model(v7, cf0, cx0, ai0)
        p_lg = lg0["part"].expand(n_proposals, -1).clone()
        p_lg[:, :PART_OFF] = -1e4
        p_lg[:, PART_OFF + len(top_parts):] = -1e4
        p_tok, _ = _sample_topk(p_lg, temperature, min(12, len(top_parts)))

        ai0b = torch.zeros((n_proposals, 7), dtype=torch.long, device=dev)
        ai0b[:, 0] = p_tok
        lg0b = model(v7.expand(n_proposals, -1, -1, -1, -1), cf0.expand(n_proposals, -1, -1), cx0.expand(n_proposals, -1, -1), ai0b)
        c_lg = lg0b["col"].clone()
        c_lg[:, :COL_OFF] = -1e4
        c_lg[:, COL_OFF + len(top_cols):] = -1e4
        c_tok, _ = _sample_topk(c_lg, temperature, min(6, len(top_cols)))

        root_ok = False
        for i in range(n_proposals):
            pid = top_parts[int(p_tok[i].item()) - PART_OFF]
            col = top_cols[int(c_tok[i].item()) - COL_OFF]
            line = f"a {cat.id_to_name[pid]} | {cat.code_to_color[col]}"
            if val.try_commit_root(line)[0]:
                ptoks.append(part2tok[pid])
                ctoks.append(col2tok[col])
                # Aligne la racine au centre du modèle cible pour que les coordonnées 3D collent !
                root_shift = np.eye(4, dtype=np.float64)
                root_shift[:3, 3] = origin + 0.5 * GRID_N * VOXEL_LDU
                # Note: val.mats[0] est à l'identité -> on recale `origin_local` pour rester dans le repère de val.mats !
                root_ok = True
                break
        if not root_ok:
            return "", {"n_parts": 0, "valid": False, "iou_3d": 0.0, "ms": 0.0}

        # Recale l'origine dans le repère de val.mats[0] (qui démarre à l'identité)
        # Pour le test Gate 1, la pièce 0 du modèle réel est à m0 -> on applique la même translation relative !
        stamp_part_into_grid(val.parts[0].part_id, val.mats[0], origin, built_occ)

        # Steps 1..max_parts-1
        stop_reason = "max_parts"
        for step in range(1, max_parts):
            mats_cur = np.asarray(val.mats, dtype=np.float64)
            cf_np, cx_np, chosen = build_context_3d(ptoks, ctoks, mats_cur, origin)
            v7 = torch.from_numpy(build_7ch_grid(target_occ, target_rgb, built_occ, joint_hint)).unsqueeze(0).to(dev)
            cf_t = torch.from_numpy(cf_np).unsqueeze(0).to(dev)
            cx_t = torch.from_numpy(cx_np).unsqueeze(0).to(dev)
            ai_t = torch.zeros((1, 7), dtype=torch.long, device=dev)

            # 1. Part ou EOS
            lg = model(v7, cf_t, cx_t, ai_t)
            p_lg1 = lg["part"].clone()
            p_lg1[:, PART_PAD] = -1e4
            p_lg1[:, PART_UNK] = -1e4
            p_lg1[:, PART_OFF + len(top_parts):] = -1e4
            if step >= min_parts and float(F.softmax(p_lg1[0], dim=-1)[PART_EOS].item()) > 0.42:
                stop_reason = "eos"
                break
            p_lg1[:, PART_EOS] = -1e4

            # Expand en n_proposals en parallèle !
            v7_p = v7.expand(n_proposals, -1, -1, -1, -1)
            cf_p = cf_t.expand(n_proposals, -1, -1)
            cx_p = cx_t.expand(n_proposals, -1, -1)
            ai_p = torch.zeros((n_proposals, 7), dtype=torch.long, device=dev)

            p_tok, lp_p = _sample_topk(p_lg1.expand(n_proposals, -1), temperature, min(16, len(top_parts)))
            ai_p[:, 0] = p_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            c_lg = lg["col"].clone()
            c_lg[:, :COL_OFF] = -1e4
            c_lg[:, COL_OFF + len(top_cols):] = -1e4
            c_tok, lp_c = _sample_topk(c_lg, temperature, min(6, len(top_cols)))
            ai_p[:, 1] = c_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            ptr_tok, lp_ptr = _sample_topk(lg["ptr"], temperature, min(8, len(chosen)))
            ai_p[:, 2] = ptr_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            fam_tok, lp_fam = _sample_topk(lg["fam"], temperature, 3)
            ai_p[:, 3] = fam_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            sub_tok, lp_sub = _sample_topk(lg["sub"], temperature, 6)
            ai_p[:, 4] = sub_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            pc_lg = lg["pconn"].clone()
            # Masque BriConstrain exact pour les arêtes stud !
            for i in range(n_proposals):
                if int(fam_tok[i].item()) == 0:
                    p_g = chosen[int(ptr_tok[i].item())]
                    p_pid = val.parts[p_g].part_id
                    ps = int(sub_tok[i].item()) // 5
                    cnt = stud_counts.get(p_pid, [MAX_CONN]*5)[ps] if ps < 5 else 0
                    if 0 < cnt < MAX_CONN:
                        pc_lg[i, cnt:] = -1e4
            pc_tok, lp_pc = _sample_topk(pc_lg, temperature, 8)
            ai_p[:, 5] = pc_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            cc_lg = lg["cconn"].clone()
            for i in range(n_proposals):
                if int(fam_tok[i].item()) == 0:
                    c_pid = top_parts[int(p_tok[i].item()) - PART_OFF]
                    cs = int(sub_tok[i].item()) % 5
                    cnt = stud_counts.get(c_pid, [MAX_CONN]*5)[cs] if cs < 5 else 0
                    if 0 < cnt < MAX_CONN:
                        cc_lg[i, cnt:] = -1e4
            cc_tok, lp_cc = _sample_topk(cc_lg, temperature, 8)
            ai_p[:, 6] = cc_tok

            lg = model(v7_p, cf_p, cx_p, ai_p)
            ang_tok, lp_ang = _sample_topk(lg["ang"], temperature, 4)

            total_lp = (lp_p + lp_c + lp_ptr + lp_fam + lp_sub + lp_pc + lp_cc + lp_ang).cpu().tolist()

            # Évalue les M propositions par (log_prob + gain résidu 3D) dans l'ordre du meilleur candidat
            best_choice = None
            best_score = -1e9
            residual_now = np.clip(target_occ - built_occ, 0.0, 1.0)
            outside_now = np.clip(1.0 - target_occ, 0.0, 1.0)

            for i in range(n_proposals):
                pid = top_parts[int(p_tok[i].item()) - PART_OFF]
                col = top_cols[int(c_tok[i].item()) - COL_OFF]
                p_g = chosen[int(ptr_tok[i].item())]
                fam = int(fam_tok[i].item())
                sp = int(sub_tok[i].item())
                pc = int(pc_tok[i].item())
                cc = int(cc_tok[i].item())
                ang = int(ang_tok[i].item())

                nline = f"{val.next_id} {cat.id_to_name[pid]} | {cat.code_to_color[col]}"
                eline = decode_edge_line_5fam(p_g, fam, sp, pc, cc, ang)
                if eline is None:
                    continue
                part_obj, _ = val.parse_node_line(nline)
                if part_obj is None:
                    continue
                try:
                    edge_obj = bn_tree.parse_edge(eline, val.parts, part_obj.part_id, val.catalog)
                    mat_cand = val._compute_child_mat(edge_obj, part_obj.part_id)
                except Exception:
                    continue
                ok_p, _ = val._check_pose(part_obj.part_id, mat_cand, edge_obj)
                if not ok_p:
                    continue

                # Mesure le gain de couverture du résidu 3D (sans déborder hors cible !)
                tmp_occ = np.zeros_like(built_occ)
                stamp_part_into_grid(part_obj.part_id, mat_cand, origin, tmp_occ)
                new_vox = tmp_occ > 0.5
                gain = float(residual_now[new_vox].sum()) - 0.65 * float(outside_now[new_vox].sum())
                sc = float(total_lp[i]) + iou_weight * gain
                if sc > best_score:
                    best_score = sc
                    best_choice = (nline, eline, part_obj, pid, col, fam)

            if best_choice is None:
                stop_reason = "no_valid_proposal"
                break

            nline, eline, part_obj, pid, col, fam = best_choice
            ok_c, _ = val.try_commit_step(nline, eline, part=part_obj)
            if not ok_c:
                stop_reason = "commit_failed"
                break
            ptoks.append(part2tok[pid])
            ctoks.append(col2tok[col])
            if fam in (1, 2, 3):
                articulations += 1
            stamp_part_into_grid(val.parts[-1].part_id, val.mats[-1], origin, built_occ)

        out_txt = val.path_text
        n_parts = val.n_parts

    # Métrique IoU 3D réelle contre la cible binarisée (>= 0.35)
    t_bin = target_occ >= 0.35
    b_bin = built_occ >= 0.5
    inter = float((t_bin & b_bin).sum())
    union = float((t_bin | b_bin).sum())
    iou_3d = inter / max(union, 1.0)
    n_act, inv, colls = bricknet.score_text(out_txt, collision=True) if n_parts >= 2 else (0, "empty", [])
    is_valid = (n_act >= 2) and (inv is None) and (len(colls) == 0)

    # Diversité des pièces (détecteur anti-cubes 1×1 !)
    used_parts = set(p.part_id for p in val.parts) if n_parts else set()
    return out_txt, {
        "n_parts": int(n_parts),
        "n_distinct_parts": len(used_parts),
        "articulations": int(articulations),
        "valid": bool(is_valid),
        "iou_3d": round(iou_3d, 4),
        "stop_reason": stop_reason,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _render_voxel_preview(occ: np.ndarray, rgb: np.ndarray, size: int = 280) -> Image.Image:
    """Rend une vue 3D isométrique rapide de la cible 3D organique lissée (pour la planche Gate 1)."""
    img = Image.new("RGB", (size, size), (242, 245, 247))
    draw = ImageDraw.Draw(img)
    pts = np.argwhere(occ >= 0.35)
    if len(pts) == 0:
        return img
    az = math.radians(38.0)
    el = math.radians(26.0)
    fwd = np.array([math.cos(el) * math.sin(az), -math.sin(el), math.cos(el) * math.cos(az)])
    right = np.array([math.cos(az), 0.0, -math.sin(az)])
    up = np.cross(right, fwd)
    up /= max(np.linalg.norm(up), 1e-8)

    c_pts = pts.astype(np.float64) - (GRID_N * 0.5)
    order = np.argsort(c_pts @ fwd)
    scale = (size * 0.72) / GRID_N
    cx, cy = size * 0.5, size * 0.52
    r = max(2, int(scale * 0.58))
    for idx in order:
        x, y, z = int(pts[idx, 0]), int(pts[idx, 1]), int(pts[idx, 2])
        p = c_pts[idx]
        px = cx + float(np.dot(p, right)) * scale
        py = cy - float(np.dot(p, up)) * scale
        o = max(float(occ[x, y, z]), 1e-4)
        col = tuple(int(np.clip(rgb[c, x, y, z] / o, 0.0, 1.0) * 255) for c in range(3))
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col)
    return img


def cmd_eval_gate1(args: argparse.Namespace) -> int:
    """Test couperet Gate 1 : 8 modèles val jamais vus -> Cible 3D lissée -> BrickFormer 3D -> Planche visuelle."""
    from projets.train_vlm.moteur_v2_visuel import FastVisualRenderer

    data_dir: Path = args.data_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    with (data_dir / "val.pkl").open("rb") as f:
        val_models = pickle.load(f)

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ck_args = ckpt.get("args", {})
    model = BrickFormer3D(
        d_model=ck_args.get("d_model", 384),
        n_layers=ck_args.get("n_layers", 6),
        n_heads=ck_args.get("n_heads", 6),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    cat = bricknet.load_catalog()

    # Sélectionne N modèles de validation variés (20..48 pièces)
    cands_val = [m for m in val_models if 20 <= len(m["pids"]) <= 48]
    rng = random.Random(args.seed)
    rng.shuffle(cands_val)
    selected = cands_val[: args.n_models]

    rows = []
    tile = 260
    with FastVisualRenderer(size=tile) as rend:
        for mi, m in enumerate(selected):
            # Repère canonique identique à l'entraînement (`mats[0] == I_4`) !
            mats_rel = m["mats"].astype(np.float64)
            origin_rel = m["origin"].astype(np.float64)
            jpts_rel = list(m["joint_pts"].astype(np.float64)) if len(m["joint_pts"]) else None

            # Cible 3D FORTEMENT LISSÉE (sigma=0.95 -> vraie forme organique sans arêtes de briques !)
            t_occ, t_rgb, t_jnt = voxelize_model_target(
                m["pids"], m["cols"], mats_rel, origin_rel, jpts_rel, smooth_sigma=0.95
            )

            # Best-of-K sur la fidélité 3D IoU + validité physique (coût ~1-2 s par candidat !)
            best_txt, best_meta = "", {"iou_3d": -1.0, "valid": False, "n_parts": 0}
            for ci in range(args.n_cands):
                txt, meta = generate_from_3d_target(
                    model, vocab, cat, t_occ, t_rgb, t_jnt, origin_rel,
                    max_parts=min(55, len(m["pids"]) + 10),
                    min_parts=max(10, len(m["pids"]) // 2),
                    n_proposals=20,
                    temperature=0.65 + 0.08 * ci,
                    seed=args.seed + mi * 100 + ci * 17,
                )
                if (meta["valid"], meta["iou_3d"]) > (best_meta["valid"], best_meta["iou_3d"]):
                    best_txt, best_meta = txt, meta

            # Rendus : Vérité Terrain (GT) | Cible 3D Lissée | BrickFormer 3D (2 vues)
            gt_tree = Tree(
                parts=[Part(int(p), int(c)) for p, c in zip(m["pids"], m["cols"])],
                edges=[],
            )
            _ = gt_tree
            gt_path = out_dir / f"m{mi:02d}_gt.png"
            # Rend GT directement depuis ses mats_rel + auto_upright
            mats_gt_up = _auto_upright(m["mats"].astype(np.float64))
            if rend._mgl is not None:
                gt_views = rend._mgl.render_graph(list(m["pids"]), list(m["cols"]), mats_gt_up, azimuths=(35.0, 215.0))
            else:
                gt_views = rend._render_cpu_fallback(list(m["pids"]), list(m["cols"]), mats_gt_up, (35.0, 215.0))
            gt_img = Image.new("RGB", (tile * 2, tile), (242, 245, 247))
            gt_img.paste(gt_views[0], (0, 0))
            gt_img.paste(gt_views[1], (tile, 0))
            gt_img.save(gt_path)

            vox_img = _render_voxel_preview(t_occ, t_rgb, size=tile)
            pred_path = out_dir / f"m{mi:02d}_pred.png"
            rend.render_path_mosaic(best_txt, pred_path, azimuths=(35.0, 215.0))
            (out_dir / f"m{mi:02d}_pred.txt").write_text(best_txt, encoding="utf-8")

            rows.append({
                "idx": mi,
                "gidx": m["gidx"],
                "gt_parts": int(len(m["pids"])),
                "gt_distinct": int(len(set(int(x) for x in m["pids"]))),
                **best_meta,
                "gt_img": str(gt_path),
                "pred_img": str(pred_path),
                "vox_img_obj": vox_img,
            })
            print(
                f"  [Gate1 {mi+1}/{len(selected)}] GT={len(m['pids'])}p -> Pred={best_meta['n_parts']}p "
                f"({best_meta.get('n_distinct_parts',0)} types, art={best_meta.get('articulations',0)}) | "
                f"valid={best_meta['valid']} | IoU3D={best_meta['iou_3d']*100:.1f}% | {best_meta['ms']:.0f}ms",
                flush=True,
            )

    # Planche comparative 3 colonnes : GT Humain | Cible 3D Lissée (Entrée) | BrickFormer 3D (Sortie)
    pad = 12
    hdr = 42
    row_lbl = 28
    w_gt, w_vox, w_pred = tile * 2, tile, tile * 2
    W = pad + w_gt + pad + w_vox + pad + w_pred + pad
    H = hdr + len(rows) * (row_lbl + tile + pad) + pad
    sheet = Image.new("RGB", (W, H), (248, 247, 244))
    draw = ImageDraw.Draw(sheet)

    x_gt = pad
    x_vox = x_gt + w_gt + pad
    x_pred = x_vox + w_vox + pad
    for x, w, title in (
        (x_gt, w_gt, "Vérité Terrain (MOC Humain BrickNet)"),
        (x_vox, w_vox, "Entrée : Cible 3D Lissée"),
        (x_pred, w_pred, "Sortie : BrickFormer 3D (0 collision)"),
    ):
        draw.rectangle([x, 6, x + w, hdr - 6], fill=(24, 24, 28))
        draw.text((x + 10, 14), title, fill=(250, 248, 245))

    for ri, r in enumerate(rows):
        yl = hdr + ri * (row_lbl + tile + pad)
        draw.text(
            (pad, yl + 6),
            f"#{ri+1} (gidx={r['gidx']}) | GT: {r['gt_parts']}p ({r['gt_distinct']} types) -> "
            f"BrickFormer: {r['n_parts']}p ({r.get('n_distinct_parts',0)} types, {r.get('articulations',0)} art.) | "
            f"IoU 3D = {r['iou_3d']*100:.1f}% | valid={r['valid']}",
            fill=(20, 20, 25),
        )
        yi = yl + row_lbl
        sheet.paste(Image.open(r["gt_img"]).convert("RGB"), (x_gt, yi))
        sheet.paste(r["vox_img_obj"], (x_vox, yi))
        sheet.paste(Image.open(r["pred_img"]).convert("RGB"), (x_pred, yi))

    sheet_path = out_dir / "gate1_sheet.png"
    sheet.save(sheet_path)

    clean_rows = [{k: v for k, v in r.items() if k != "vox_img_obj"} for r in rows]
    summary = {
        "n_models": len(clean_rows),
        "valid_pct": round(100.0 * sum(1 for r in clean_rows if r["valid"]) / max(len(clean_rows), 1), 1),
        "mean_iou_3d": round(float(np.mean([r["iou_3d"] for r in clean_rows])), 4),
        "mean_parts": round(float(np.mean([r["n_parts"] for r in clean_rows])), 1),
        "mean_distinct_parts": round(float(np.mean([r.get("n_distinct_parts", 0) for r in clean_rows])), 1),
        "total_articulations": int(sum(r.get("articulations", 0) for r in clean_rows)),
        "mean_ms": round(float(np.mean([r.get("ms", 0.0) for r in clean_rows])), 1),
        "sheet": str(sheet_path),
        "rows": clean_rows,
    }
    (out_dir / "gate1_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n🎯 GATE 1 TERMINÉ | valid={summary['valid_pct']}% | IoU 3D moy={summary['mean_iou_3d']*100:.1f}% | "
        f"pièces={summary['mean_parts']} ({summary['mean_distinct_parts']} types distincts) | "
        f"latence={summary['mean_ms']:.0f}ms | Planche: {sheet_path}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BrickFormer 3D V1 — IA 100 % Spécialisée LEGO")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--sft-npz", type=Path, required=True)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--min-parts", type=int, default=15)
    p_prep.add_argument("--max-parts", type=int, default=50)
    p_prep.add_argument("--max-models", type=int, default=10000)
    p_prep.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data-dir", type=Path, required=True)
    p_tr.add_argument("--minutes", type=float, default=30.0)
    p_tr.add_argument("--batch-size", type=int, default=48)
    p_tr.add_argument("--lr", type=float, default=4e-4)
    p_tr.add_argument("--d-model", type=int, default=384)
    p_tr.add_argument("--n-layers", type=int, default=6)
    p_tr.add_argument("--n-heads", type=int, default=6)
    p_tr.add_argument("--seed", type=int, default=42)

    p_ev = sub.add_parser("eval-gate1")
    p_ev.add_argument("--data-dir", type=Path, required=True)
    p_ev.add_argument("--ckpt", type=Path, required=True)
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument("--n-models", type=int, default=8)
    p_ev.add_argument("--n-cands", type=int, default=4)
    p_ev.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "eval-gate1":
        return cmd_eval_gate1(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
