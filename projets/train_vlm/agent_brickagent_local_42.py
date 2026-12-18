"""Candidat D (#42) : Agent local ouvert pilotant BrickAgent Python (grille + symétrie + check + rendu 3 ms).

Teste l'hypothèse clé des Notes 31 & 33 à coût $0 sur Mac Studio :
  - Un modèle local ouvert (ex. `Qwen3.5-9B-MLX-4bit` base, SANS LoRA BrickNet) écrit du code Python
    `brickagent` avec boucles, fonctions, sous-assemblages, symétrie `mirror("x")` et un helper
    de grille exact `grid_place(...)` (tenons/plates sans erreur de parité 10 LDU).
  - Après chaque tour, le script est exécuté dans un sous-processus isolé, vérifié par `brickagent.check()`
    (collisions PyBullet + gravité) et rendu en 4 vues ModernGL (~3 ms).
  - Le VLM VOIT son propre rendu 4 vues + les erreurs exactes de `check()` et raffine sur `max_turns` tours.
  - Le meilleur modèle valide (0 collision, max pièces) est conservé automatiquement (rollback si régression).

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data \\
      PYTHONPATH=/Users/epistudio/brickforge:/Users/epistudio/brickforge/moteur/brickagent/src \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.agent_brickagent_local_42 \\
      --model mlx-community/Qwen3.5-9B-MLX-4bit \\
      --out-dir ~/brickforge_train/ablation_41/cand_d_qwen9b \\
      --max-turns 4
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from PIL import Image

from projets.train_vlm.bench_ablation_41 import DEFAULT_BENCH, load_ablation_tasks

# ---------------------------------------------------------------------------
# 1. Helper Python injecté dans le sandbox d'exécution BrickAgent
# ---------------------------------------------------------------------------

GRID_HELPER_CODE = r'''
import math
import numpy as np
import brickagent as ba
from brickagent import (
    Assembly, ID, UP, STUD, PLATE, BRICK,
    at, move, spin, check, clashes, measure, parts, find, describe, name, compatible,
)

_PART_ALIASES = {
    "brick 1x1 round": "3062b",
    "brick 2x2 round": "3941",
    "plate 1x1 round": "4073",
    "plate 2x2 round": "4032",
    "tile 1x1 round": "98138",
    "tile 2x2 round": "14769",
    "tile 1x1": "3070b",
    "tile 1x2": "3069b",
    "tile 1x3": "63864",
    "tile 1x4": "2431",
    "tile 2x2": "3068b",
    "tile 2x4": "87079",
    "plate 1x1": "3024",
    "plate 1x2": "3023",
    "plate 1x3": "3623",
    "plate 1x4": "3710",
    "plate 1x6": "3666",
    "plate 2x2": "3022",
    "plate 2x3": "3021",
    "plate 2x4": "3020",
    "plate 2x6": "3795",
    "plate 4x4": "3031",
    "plate 4x6": "3032",
    "plate 6x6": "3958",
    "brick 1x1": "3005",
    "brick 1x2": "3004",
    "brick 1x3": "3622",
    "brick 1x4": "3010",
    "brick 2x2": "3003",
    "brick 2x3": "3002",
    "brick 2x4": "3001",
    "slope brick 45 2x1": "3040b",
    "slope brick 45 2x2": "3039",
    "slope brick 33 3x1": "4286",
    "slope brick 33 3x2": "3298",
    "slope brick curved 2x1": "11477",
    "slope brick curved 2x2": "15068",
    "slope brick curved 4x1": "93273",
    "slope brick 31 1x2x0.667": "85984",
    "cheese slope": "54200",
    "slope 1x1": "54200",
    "horn": "53451",
    "bar 4l": "30374",
    "wheel": "4624",
    "tyre": "3641",
}

_COLOR_ALIASES = {
    "bright blue": "blue",
    "bright-blue": "blue",
    "royal blue": "blue",
    "navy": "dark blue",
    "navy blue": "dark blue",
    "ivory": "white",
    "cream": "tan",
    "beige": "tan",
    "gold": "pearl gold",
    "shiny gold": "pearl gold",
    "metallic gold": "pearl gold",
    "silver": "flat silver",
    "grey": "light bluish gray",
    "gray": "light bluish gray",
    "light gray": "light bluish gray",
    "light grey": "light bluish gray",
    "dark gray": "dark bluish gray",
    "dark grey": "dark bluish gray",
    "bright green": "green",
    "olive": "olive green",
    "lime green": "lime",
    "dark brown": "reddish brown",
    "brown": "reddish brown",
    "trans-yellow": "trans yellow",
    "trans-clear": "trans clear",
    "trans-blue": "trans light blue",
    "clear": "trans clear",
}

def _resolve_part(part_ref) -> str:
    if not isinstance(part_ref, str):
        part_ref = str(part_ref)
    low = part_ref.strip().lower()
    if low in _PART_ALIASES:
        return _PART_ALIASES[low]
    try:
        ba.resolve(part_ref)
        return part_ref
    except Exception:
        hits = find(part_ref)
        if hits:
            return hits[0]
        return "3005"  # fallback brick 1x1

def _resolve_color(color_ref) -> str:
    if isinstance(color_ref, int):
        return color_ref
    low = str(color_ref or "light bluish gray").strip().lower()
    if low in _COLOR_ALIASES:
        return _COLOR_ALIASES[low]
    try:
        ba.color(low)
        return low
    except Exception:
        for k, v in _COLOR_ALIASES.items():
            if k in low:
                return v
        return "light bluish gray"

_BOUNDS_CACHE = {}

def _part_bounds(part_ref: str, rot_deg: int = 0):
    resolved = _resolve_part(part_ref)
    key = (resolved, int(rot_deg) % 360)
    if key not in _BOUNDS_CACHE:
        tmp = Assembly("_tmp")
        tmp.add(resolved, pose=spin(UP, int(rot_deg) % 360))
        lo, hi = measure(tmp)
        _BOUNDS_CACHE[key] = (lo, hi)
    return _BOUNDS_CACHE[key]

def grid_place(asm: Assembly, part_ref: str, gx: float, gy: float, gz: float, color: str = "light bluish gray", yaw: int = 0):
    """Place a part cleanly snapped on the integer LEGO stud/plate grid using its bottom-min corner."""
    resolved = _resolve_part(part_ref)
    col = _resolve_color(color)
    lo, hi = _part_bounds(resolved, yaw)
    dx = (float(gx) * 20.0 - 10.0) - lo[0]
    dz = (float(gz) * 20.0 - 10.0) - lo[2]
    dy = (-float(gy) * 8.0) - hi[1]
    pose = move(dx, dy, dz) @ spin(UP, int(yaw) % 360)
    return asm.add(resolved, pose=pose, color=col)

def grid_box(asm: Assembly, x0: int, y0: int, z0: int, w: int, h_plates: int, d: int, color: str = "light bluish gray", part: str = "brick"):
    """Fill a solid rectangular volume (w studs X, h_plates plates Y, d studs Z) with interlocking bricks/plates (0 clashes)."""
    col = _resolve_color(color)
    placed = []
    y = int(y0)
    rem_h = int(h_plates)
    w, d = max(1, int(w)), max(1, int(d))
    while rem_h > 0:
        if rem_h >= 3 and part == "brick":
            kind, step_h = "brick", 3
        else:
            kind, step_h = "plate", 1
        zz = int(z0)
        while zz < int(z0) + d:
            zd = 2 if (int(z0) + d - zz) >= 2 else 1
            xx = int(x0)
            while xx < int(x0) + w:
                rem_x = int(x0) + w - xx
                for xw in (4, 3, 2, 1):
                    if rem_x >= xw:
                        break
                if zd == 2 and xw == 1:
                    placed.append(grid_place(asm, f"{kind} 1x2", xx, y, zz, color=col, yaw=90))
                else:
                    placed.append(grid_place(asm, f"{kind} {zd}x{xw}", xx, y, zz, color=col, yaw=0))
                xx += xw
            zz += zd
        y += step_h
        rem_h -= step_h
    return placed

def mirror_part_x(asm: Assembly, part_ref: str, gx: float, gy: float, gz: float, color: str = "light bluish gray", yaw: int = 0, center_x: float = 0.0):
    """Place a part AND its exact X-mirror across x = center_x (in stud units)."""
    resolved = _resolve_part(part_ref)
    col = _resolve_color(color)
    lo, hi = _part_bounds(resolved, yaw)
    w_studs = round((hi[0] - lo[0]) / 20.0)
    p1 = grid_place(asm, resolved, gx, gy, gz, color=col, yaw=yaw)
    mx = 2 * float(center_x) - float(gx) - w_studs
    if abs(mx - float(gx)) < 0.01:
        return [p1]
    myaw = (180 - int(yaw)) % 360 if (int(yaw) % 180 == 90) else int(yaw)
    p2 = grid_place(asm, resolved, mx, gy, gz, color=col, yaw=myaw)
    return [p1, p2]

# Expose helpers directly on brickagent module so `from brickagent import grid_place, ...` always works!
ba.grid_place = grid_place
ba.grid_box = grid_box
ba.mirror_part_x = mirror_part_x
'''

SYSTEM_PROMPT = """You are an expert LEGO Master Builder writing CONCISE, SYMMETRIC Python scripts with `brickagent`.

Pre-imported functions (NO imports needed):
- `Assembly("name")`
- `grid_box(m, x0, y0, z0, w, h_plates, d, color="blue", part="brick")`
    Fills a solid 3D block `[x0..x0+w)` in X, `[y0..y0+h_plates)` in Y (plates: 1 brick = 3 plates, ground = 0), `[z0..z0+d)` in Z.
- `grid_place(m, part_name, gx, gy, gz, color="white", yaw=0)`
    Places ONE part with bottom-min corner at integer `(gx, gy, gz)` and `yaw` in `{0, 90, 180, 270}`.
    Reliable parts: `"brick 1x1"`, `"brick 1x2"`, `"brick 2x2"`, `"brick 2x4"`, `"brick 1x1 round"`, `"brick 2x2 round"`, `"plate 1x1"`, `"plate 1x2"`, `"plate 2x2"`, `"plate 2x4"`, `"plate 4x4"`, `"plate 1x1 round"`, `"tile 1x1"`, `"tile 1x2"`, `"tile 2x2"`, `"tile 1x1 round"`, `"slope brick 45 2x1"`, `"slope brick 45 2x2"`, `"slope brick curved 2x1"`, `"slope brick curved 2x2"`, `"cheese slope"`, `"horn"`.
- `mirror_part_x(m, part_name, gx, gy, gz, color="white", yaw=0, center_x=0)`
    Places a part AND its exact left-right mirror across `x = center_x`!

WORKING EXAMPLE (BrickHeadz-style character, 45 parts, 0 clashes, concise):
```python
def build() -> Assembly:
    m = Assembly("mini_bot")
    # 1. Black display base (6x6, y=0..1)
    grid_box(m, -3, 0, -3, 6, 1, 6, color="black", part="plate")
    # 2. Symmetric feet & legs (y=1..4)
    mirror_part_x(m, "brick 1x2", -2, 1, -1, color="dark bluish gray", yaw=90, center_x=0)
    # 3. Torso (width=4, height=6 plates, depth=3, y=4..10)
    grid_box(m, -2, 4, -2, 4, 6, 3, color="blue", part="brick")
    # Chest accent plate on front (z=-2)
    grid_place(m, "plate 1x2", -1, 7, -3, color="yellow")
    # 4. Arms on left & right (x=-3 and x=+2, y=6..9)
    mirror_part_x(m, "brick 1x1", -3, 6, -1, color="blue", center_x=0)
    mirror_part_x(m, "plate 1x1 round", -3, 5, -1, color="yellow", center_x=0)
    # 5. Head (width=4, height=6 plates, depth=4, y=10..16)
    grid_box(m, -2, 10, -2, 4, 6, 4, color="white", part="brick")
    # Eyes & helmet top
    mirror_part_x(m, "plate 1x1 round", -2, 13, -3, color="black", center_x=0)
    grid_box(m, -2, 16, -2, 4, 1, 4, color="blue", part="plate")
    mirror_part_x(m, "slope brick curved 2x1", -2, 17, -1, color="blue", yaw=0, center_x=0)
    return m
```

STRICT RULES:
1. Keep `build()` **CONCISE (25–75 lines)** using `grid_box`, `mirror_part_x`, `grid_place`, and `for` loops. NEVER repeat copy-pasted comments or identical lines!
2. Use Python variables for heights & widths so parts ALWAYS touch with **ZERO floating gaps** and **ZERO overlaps**:
   e.g. `BASE_TOP = 1; LEG_TOP = BASE_TOP + 3; TORSO_TOP = LEG_TOP + 6; HEAD_Y = TORSO_TOP` and `BODY_X0 = -2; ARM_X = BODY_X0 - 1` (so the arm at `x=-3` touches the torso starting at `x=-2`!).
3. Every part MUST touch a neighbor connected to the ground (`gy=0`). Do NOT leave air gaps between body, head, backpack, or limbs!
4. Output ONLY ONE ```python ... ``` code block defining `build() -> Assembly`.
"""


def _extract_python_code(text: str) -> str:
    # Retire un éventuel bloc <think>...</think>
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    # Fallback si pas de fences
    idx = text.find("def build")
    if idx != -1:
        return text[idx:].strip()
    return text.strip()


def execute_and_render_script(
    code: str,
    out_dir: Path,
    turn_idx: int,
    *,
    tile: int = 384,
    timeout_s: float = 25.0,
) -> dict:
    """Exécute `build()` dans un sous-processus isolé, vérifie `clashes()` + `check()`, exporte `.ldr` et rend 4 vues ModernGL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runner_py = out_dir / f"turn_{turn_idx}_run.py"
    ldr_path = out_dir / f"turn_{turn_idx}.ldr"
    mos_path = out_dir / f"turn_{turn_idx}_mosaic.png"
    view2_path = out_dir / f"turn_{turn_idx}_2view.jpg"
    res_json = out_dir / f"turn_{turn_idx}_result.json"

    harness = GRID_HELPER_CODE + "\n\n# --- USER BUILD CODE ---\n" + code + "\n\n" + textwrap.dedent(f"""
        import json, traceback
        from pathlib import Path
        from PIL import Image
        import bricknet
        from projets.train_vlm.rendu_rapide import FastBrickRenderer
        from projets.train_vlm.relais_gemma import _build_horizontal_mosaic

        out = {{"ok": False, "check_ok": False, "n_parts": 0, "n_clashes": -1, "clash_details": [], "check_error": "", "error": "", "bounds": None}}
        try:
            model = build()
            ps = parts(model)
            out["n_parts"] = len(ps)
            if len(ps) == 0:
                raise ValueError("build() returned an empty Assembly (0 parts)")

            # Bounding box
            lo, hi = measure(model)
            out["bounds"] = {{
                "studs_x": round((hi[0] - lo[0]) / 20.0, 1),
                "plates_y": round((hi[1] - lo[1]) / 8.0, 1),
                "studs_z": round((hi[2] - lo[2]) / 20.0, 1),
                "min_ldu": [round(x, 1) for x in lo],
                "max_ldu": [round(x, 1) for x in hi],
            }}

            # Clashes exacts PyBullet (en unités grille exactes gx=x/20, gy=-y/8, gz=z/20)
            cl = clashes(model)
            out["n_clashes"] = len(cl)
            for i, j in cl[:10]:
                pi, pj = ps[i], ps[j]
                gi = (round(pi.pos[0] / 20.0, 1), round(-pi.pos[1] / 8.0, 1), round(pi.pos[2] / 20.0, 1))
                gj = (round(pj.pos[0] / 20.0, 1), round(-pj.pos[1] / 8.0, 1), round(pj.pos[2] / 20.0, 1))
                out["clash_details"].append(
                    f"clash part#{{i}}({{name(pi.stem)}} @ gx={{gi[0]}}, gy={{gi[1]}}, gz={{gi[2]}}) "
                    f"<-> part#{{j}}({{name(pj.stem)}} @ gx={{gj[0]}}, gy={{gj[1]}}, gz={{gj[2]}})"
                )

            # Composantes connectées (détecte les morceaux flottants avec leurs coordonnées exactes!)
            out["floating_details"] = []
            try:
                g_conn = ba.connections(model)
                adj = {{i: set() for i in range(len(ps))}}
                for e in g_conn.edges:
                    a_i, b_i = int(e["a"]), int(e["b"])
                    adj[a_i].add(b_i)
                    adj[b_i].add(a_i)
                seen, comps = set(), []
                for idx in range(len(ps)):
                    if idx in seen:
                        continue
                    stack, comp = [idx], []
                    while stack:
                        u = stack.pop()
                        if u in seen:
                            continue
                        seen.add(u)
                        comp.append(u)
                        stack.extend(adj[u] - seen)
                    comps.append(comp)
                comps.sort(key=len, reverse=True)
                out["n_components"] = len(comps)
                if len(comps) > 1:
                    for ci, comp in enumerate(comps[1:6], start=2):
                        xs = [round(ps[k].pos[0] / 20.0, 1) for k in comp]
                        ys = [round(-ps[k].pos[1] / 8.0, 1) for k in comp]
                        zs = [round(ps[k].pos[2] / 20.0, 1) for k in comp]
                        sample_names = ", ".join(name(ps[k].stem) for k in comp[:2])
                        out["floating_details"].append(
                            f"floating group #{{ci}} ({{len(comp)}} parts: {{sample_names}}) "
                            f"at gx={{min(xs)}}..{{max(xs)}}, gy={{min(ys)}}..{{max(ys)}}, gz={{min(zs)}}..{{max(zs)}}"
                        )
            except Exception:
                out["n_components"] = -1

            # Check complet (collisions + connexions + gravité)
            try:
                check(model)
                out["check_ok"] = True
            except Exception as ce:
                out["check_error"] = str(ce)[:600]

            # Export .ldr (sans lever d'exception même si warning)
            model.write({str(ldr_path)!r}, check=False)

            # Rendu 4 vues ModernGL (3 ms)
            cat = bricknet.load_catalog()
            pids, cols, mats = [], [], []
            for pl in ps:
                pid = cat.stem_to_id.get(pl.stem)
                if pid is None:
                    continue
                m = np.eye(4, dtype=np.float64)
                m[:3, :3] = np.array(pl.rot, dtype=np.float64).reshape(3, 3)
                m[:3, 3] = np.array(pl.pos, dtype=np.float64)
                pids.append(pid)
                cols.append(int(pl.color))
                mats.append(m)

            with FastBrickRenderer(size={tile}) as rend:
                views = rend.render_graph(pids, cols, mats, azimuths=(35.0, 125.0, 215.0, 305.0))
            _build_horizontal_mosaic(views, tile={tile}).save({str(mos_path)!r})
            # 2-view compact image (640x320) pour feedback VLM rapide
            v2 = Image.new("RGB", (640, 320), (242, 245, 247))
            v2.paste(views[0].resize((320, 320), Image.Resampling.LANCZOS), (0, 0))
            v2.paste(views[2].resize((320, 320), Image.Resampling.LANCZOS), (320, 0))
            v2.save({str(view2_path)!r}, quality=92)
            out["ok"] = True
        except Exception as exc:
            out["error"] = f"{{type(exc).__name__}}: {{exc}}\\n{{traceback.format_exc()[-600:]}}"
        Path({str(res_json)!r}).write_text(json.dumps(out, indent=2), encoding="utf-8")
    """)
    runner_py.write_text(harness, encoding="utf-8")

    env = os.environ.copy()
    brickagent_src = str(Path(__file__).resolve().parents[2] / "moteur" / "brickagent" / "src")
    repo_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = f"{repo_root}:{brickagent_src}:{env.get('PYTHONPATH', '')}"
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(runner_py)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "check_ok": False, "n_parts": 0, "n_clashes": -1, "error": f"Timeout ({timeout_s}s)"}

    if res_json.exists():
        res = json.loads(res_json.read_text(encoding="utf-8"))
        res["mosaic_path"] = str(mos_path) if mos_path.exists() else None
        res["view2_path"] = str(view2_path) if view2_path.exists() else None
        res["ldr_path"] = str(ldr_path) if ldr_path.exists() else None
        if proc.stdout.strip():
            res["stdout"] = proc.stdout.strip()[-400:]
        return res
    return {
        "ok": False, "check_ok": False, "n_parts": 0, "n_clashes": -1,
        "error": (proc.stderr or proc.stdout or "Unknown crash")[-600:],
    }


def run_agent_on_tasks(
    model_id: str,
    out_dir: Path,
    *,
    max_turns: int = 4,
    temperature: float = 0.65,
    max_tokens: int = 1600,
    enable_thinking: bool = False,
    bench_path: Path = DEFAULT_BENCH,
    task_filter: list[str] | None = None,
) -> None:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    tasks = load_ablation_tasks(bench_path)
    if task_filter:
        tasks = [t for t in tasks if t["id"] in set(task_filter)]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    model, proc = load(model_id)
    cfg = load_config(model_id)
    print(f"[AGENT-D] Modèle local {model_id} chargé en {time.perf_counter()-t0:.1f}s ({len(tasks)} tâches, max_turns={max_turns})", flush=True)

    summary = []
    for t_idx, task in enumerate(tasks):
        tid = task["id"]
        prompt_txt = task["prompt"]
        t_dir = out_dir / tid
        t_dir.mkdir(parents=True, exist_ok=True)
        t_start = time.perf_counter()

        best_turn = None
        trace = []
        last_code = ""
        last_res: dict | None = None

        for turn in range(1, max_turns + 1):
            if turn == 1:
                user_msg = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"## Design Brief\n{prompt_txt}\n\n"
                    "Think carefully about the 3D proportions, left-right symmetry, base stability, colors, and signature details "
                    "(eyes, limbs, accessories), then output a clean, complete Python ```python``` block defining `build()`."
                )
                imgs = None
                chat = apply_chat_template(proc, cfg, user_msg, num_images=0, enable_thinking=enable_thinking)
            else:
                fb_lines = [f"## Feedback from Turn {turn-1} execution"]
                if last_res and last_res.get("ok"):
                    fb_lines.append(
                        f"- Parts placed: {last_res['n_parts']} | Bounds: {last_res.get('bounds')} | "
                        f"Clashes: {last_res['n_clashes']} | Full check() passed: {last_res['check_ok']}"
                    )
                    if last_res.get("clash_details"):
                        fb_lines.append("- Colliding parts to FIX (move or shrink overlapping boxes):\n  " + "\n  ".join(last_res["clash_details"][:6]))
                    if last_res.get("floating_details"):
                        fb_lines.append(
                            f"- DISCONNECTED / FLOATING groups ({last_res.get('n_components')} total components — MUST connect into 1 solid model!):\n  "
                            + "\n  ".join(last_res["floating_details"][:5])
                        )
                    if last_res.get("check_error"):
                        fb_lines.append(f"- Physics check summary: {last_res['check_error'][:280]}")
                else:
                    fb_lines.append(f"- Python execution ERROR to FIX:\n{last_res.get('error') if last_res else 'unknown'}")

                v_note = (
                    "Look closely at the 2-view render of your current LEGO build above. "
                    if (last_res and last_res.get("view2_path"))
                    else ""
                )
                user_msg = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"## Design Brief\n{prompt_txt}\n\n"
                    f"## Your previous code (Turn {turn-1})\n```python\n{last_code[:3500]}\n```\n\n"
                    + "\n".join(fb_lines)
                    + "\n\n"
                    + v_note
                    + "Fix ALL clashes/errors/floating parts first. If it already has 0 clashes, inspect the silhouette, "
                    "proportions, symmetry, and missing details from the brief, and output an IMPROVED complete ```python``` block defining `build()`."
                )
                v2p = last_res.get("view2_path") if last_res else None
                imgs = [v2p] if v2p else None
                chat = apply_chat_template(proc, cfg, user_msg, num_images=(1 if imgs else 0), enable_thinking=enable_thinking)

            gt0 = time.perf_counter()
            res_gen = generate(
                model, proc, chat,
                image=imgs,
                max_tokens=max_tokens,
                temperature=temperature,
                repetition_penalty=1.08,
                verbose=False,
            )
            mx.clear_cache()
            raw_reply = res_gen.text if hasattr(res_gen, "text") else str(res_gen)
            code = _extract_python_code(raw_reply)
            (t_dir / f"turn_{turn}_reply.txt").write_text(raw_reply, encoding="utf-8")

            exec_res = execute_and_render_script(code, t_dir, turn)
            exec_res["gen_s"] = round(time.perf_counter() - gt0, 1)
            exec_res["turn"] = turn
            trace.append(exec_res)
            last_code = code
            last_res = exec_res

            # Classement qualité d'un tour : priorité absolue à 0 clash & check_ok, puis richesse pièces (plafonné 160)
            def _rank(r: dict | None) -> tuple:
                if not r or not r.get("ok"):
                    return (-1, -1, -1, 0)
                return (
                    1 if r.get("check_ok") else 0,
                    1 if r.get("n_clashes") == 0 else 0,
                    -max(0, r.get("n_clashes", 999)),
                    min(r.get("n_parts", 0), 160),
                )

            if _rank(exec_res) > _rank(best_turn):
                best_turn = exec_res

            print(
                f"  [{tid:20s}] T{turn}/{max_turns} | ok={exec_res['ok']} | parts={exec_res['n_parts']:3d} "
                f"| clashes={exec_res['n_clashes']:2d} | check={exec_res['check_ok']} | gen={exec_res['gen_s']:.1f}s"
                + (f" | err={exec_res['error'].strip().splitlines()[-1][:90]}" if exec_res.get("error") else ""),
                flush=True,
            )

        # Exporte le meilleur tour comme mosaic.png + model.ldr + meta.json
        if best_turn and best_turn.get("mosaic_path"):
            Image.open(best_turn["mosaic_path"]).save(t_dir / "mosaic.png")
            if best_turn.get("ldr_path"):
                (t_dir / "model.ldr").write_bytes(Path(best_turn["ldr_path"]).read_bytes())
        else:
            Image.new("RGB", (1536, 384), (242, 245, 247)).save(t_dir / "mosaic.png")

        meta_t = {
            "task_id": tid,
            "model": model_id,
            "best_turn": best_turn["turn"] if best_turn else 0,
            "n_parts": best_turn["n_parts"] if best_turn else 0,
            "n_clashes": best_turn["n_clashes"] if best_turn else -1,
            "check_ok": bool(best_turn and best_turn.get("check_ok")),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "trace": trace,
        }
        (t_dir / "meta.json").write_text(json.dumps(meta_t, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary.append({k: meta_t[k] for k in ("task_id", "best_turn", "n_parts", "n_clashes", "check_ok", "elapsed_s")})

    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== AGENT-D RUN SUMMARY ===", flush=True)
    for row in summary:
        print(f"  {row['task_id']:20s} | turn={row['best_turn']} | parts={row['n_parts']:3d} | clashes={row['n_clashes']:2d} | check={row['check_ok']} | {row['elapsed_s']:.0f}s", flush=True)
    del model, proc
    gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser(description="Candidat D (#42) — Agent local BrickAgent Python")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--max-tokens", type=int, default=1600)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--tasks", default="", help="Liste optionnelle d'IDs séparés par virgule")
    args = ap.parse_args()

    tfilter = [s.strip() for s in args.tasks.split(",") if s.strip()] or None
    run_agent_on_tasks(
        args.model,
        args.out_dir,
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
        task_filter=tfilter,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
