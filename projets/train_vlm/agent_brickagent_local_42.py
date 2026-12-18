"""Candidat D v3 (#42) : Agent local ouvert pilotant BrickAgent Python + outils_ba.py enrichi (Notes 22, 23, 31, 32).

Intègre toutes les pépites validées dans les 36 notes :
  - `moteur/brickforge/outils_ba.py` : `poser` (SNOT-safe), `boite` (joints croisés), `miroir_x` (Left/Right),
    `couvrir_haut` (finition lisse studless), `cadre_snot_22885` (noyau 4 faces SNOT), `chercher_piece`,
    avec **`anti_clash=True`** par défaut (0 collision garantie !).
  - Checklist de conception Note 23 (`docs/checklist-conception.md`) : plan 3–5 traits signature + proportions
    exactes en tenons/plates + 3 couleurs + 1 détail LEGO iconique avant le code.
  - Boucle multi-tours visuelle (rendu ModernGL 3 ms + rapport groupes flottants + `check()` PyBullet),
    en conservant automatiquement le meilleur tour (`0` clash, `1` composante connexe, `check_ok`).

Usage (Mac Studio, coût $0) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data \\
      PYTHONPATH=/Users/epistudio/brickforge:/Users/epistudio/brickforge/moteur:/Users/epistudio/brickforge/moteur/brickagent/src \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.agent_brickagent_local_42 \\
      --model mlx-community/Qwen3.5-9B-MLX-4bit \\
      --out-dir ~/brickforge_train/ablation_41/cand_d_v3_qwen9b \\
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
import textwrap
import time
from pathlib import Path

from PIL import Image

from projets.train_vlm.bench_ablation_41 import DEFAULT_BENCH, load_ablation_tasks

SANDBOX_PRELUDE = r'''
import math
import numpy as np
import brickagent as ba
from brickagent import (
    Assembly, ID, UP, STUD, PLATE, BRICK,
    at, move, spin, check, clashes, measure, parts, find, describe, name, compatible,
)
from brickforge.outils_ba import (
    poser as _poser_raw,
    poser_coin as _poser_coin_raw,
    boite as _boite_raw,
    couvrir_haut as _couvrir_raw,
    miroir_x as _miroir_raw,
    cadre_snot_22885 as _cadre_snot_raw,
    chercher_piece,
    resoudre_piece,
    resoudre_couleur,
)

# Active anti_clash=True par défaut dans le sandbox pour garantir 0 collision !
_SKIPPED_CLASHES = 0

def poser(A, piece, x, z, k, couleur="light bluish gray", rot=0, anti_clash=True):
    global _SKIPPED_CLASHES
    res = _poser_raw(A, piece, x, z, k, couleur=couleur, rot=rot, anti_clash=anti_clash)
    if res is None and anti_clash:
        _SKIPPED_CLASHES += 1
    return res

def poser_coin(A, piece, x0, z0, k, couleur="light bluish gray", rot=0, anti_clash=True):
    global _SKIPPED_CLASHES
    res = _poser_coin_raw(A, piece, x0, z0, k, couleur=couleur, rot=rot, anti_clash=anti_clash)
    if res is None and anti_clash:
        _SKIPPED_CLASHES += 1
    return res

def boite(A, x0, z0, k0, w, d, h_plates, couleur="light bluish gray", briques=True, anti_clash=True):
    return _boite_raw(A, x0, z0, k0, w, d, h_plates, couleur=couleur, briques=briques, anti_clash=anti_clash)

def couvrir_haut(A, x0, z0, k, w, d, couleur="light bluish gray", tuiles=True, anti_clash=True):
    return _couvrir_raw(A, x0, z0, k, w, d, couleur=couleur, tuiles=tuiles, anti_clash=anti_clash)

def miroir_x(A, piece_ou_occ, x=None, z=None, k=None, couleur="light bluish gray", rot=0, plan_x=0.0, anti_clash=True):
    return _miroir_raw(A, piece_ou_occ, x=x, z=z, k=k, couleur=couleur, rot=rot, plan_x=plan_x, anti_clash=anti_clash)

def cadre_snot_22885(A, cx, cz, k_base, couleur_coeur="light bluish gray", couleur_plaque="white", anti_clash=True):
    return _cadre_snot_raw(A, cx, cz, k_base, couleur_coeur=couleur_coeur, couleur_plaque=couleur_plaque, anti_clash=anti_clash)

# Alias anglais pratiques (au cas où le modèle utilise grid_box / grid_place / mirror_x)
def grid_box(A, x0, y0, z0, w, h_plates, d, color="light bluish gray", part="brick"):
    return boite(A, x0, z0, y0, w, d, h_plates, couleur=color, briques=(part == "brick"))

def grid_place(A, part_ref, gx, gy, gz, color="light bluish gray", yaw=0):
    return poser_coin(A, part_ref, gx, gz, gy, couleur=color, rot=yaw)

def mirror_part_x(A, part_ref, gx, gy, gz, color="light bluish gray", yaw=0, center_x=0.0):
    return miroir_x(A, part_ref, x=gx, z=gz, k=gy, couleur=color, rot=yaw, plan_x=center_x)

for _fn_name, _fn in [
    ("poser", poser), ("poser_coin", poser_coin), ("boite", boite),
    ("couvrir_haut", couvrir_haut), ("miroir_x", miroir_x), ("cadre_snot_22885", cadre_snot_22885),
    ("chercher_piece", chercher_piece), ("grid_box", grid_box), ("grid_place", grid_place), ("mirror_part_x", mirror_part_x),
]:
    setattr(ba, _fn_name, _fn)
'''

SYSTEM_PROMPT = """You are a Master LEGO Designer building official-set-quality models in Python with `brickagent` + `outils_ba`.

Pre-imported tools (NO imports needed, `anti_clash=True` automatically prevents collisions!):
- `Assembly("name")`
- `boite(A, x0, z0, k0, w, d, h_plates, couleur="blue", briques=True)`
    Fills a solid interlocking block `[x0..x0+w)` in X (left/right), `[z0..z0+d)` in Z (front=-z, back=+z), `[k0..k0+h_plates)` in K (height in plates: `k=0` ground, 1 brick = 3 plates).
- `couvrir_haut(A, x0, z0, k, w, d, couleur="blue", tuiles=True)`
    Covers a top surface smoothly (studless tiles!) for a polished official LEGO set finish.
- `poser(A, piece, x, z, k, couleur="white", rot=0)`
    Places a part centered at `(x, z)` studs, bottom at `k` plates. (For even-width parts like 2x4, center is at `.5` e.g. `x=-0.5`; for 1x1, center is integer e.g. `x=0`.)
- `miroir_x(A, piece, x, z, k, couleur="white", rot=0, plan_x=-0.5)`
    Places `piece` at `(x, z, k)` AND its exact left-right mirror across `x = plan_x`!
- `cadre_snot_22885(A, cx, cz, k_base, couleur_coeur="light bluish gray", couleur_plaque="white")`
    Builds a 4x4x7-plate BrickHeadz/head SNOT core with 4 outward `22885` bricks (`res["front"]`, `res["back"]`, `res["left"]`, `res["right"]`)!
    Attach smooth tiles, visors, or printed eyes to `res["front"].open[i]` with `A.attach("98138p07", to=res["front"].open[0], by=("hole", 0), color="white")`.
- Reliable parts: `"brick 1x1"`, `"brick 1x2"`, `"brick 2x2"`, `"brick 2x4"`, `"brick 1x1 round"`, `"brick 2x2 round"`, `"plate 1x1"`, `"plate 1x2"`, `"plate 2x2"`, `"plate 2x4"`, `"plate 4x4"`, `"plate 1x1 round"`, `"tile 1x1"`, `"tile 1x2"`, `"tile 2x2"`, `"tile 2x4"`, `"tile 1x1 round"`, `"98138p07"` (printed 1x1 round eye), `"14769p0r"` (printed 2x2 round eye), `"slope brick 45 2x1"`, `"slope brick 45 2x2"`, `"slope brick curved 2x1"`, `"slope brick curved 2x2"`, `"slope brick curved 4x1"`, `"cheese slope"`, `"horn"`, `"wheel"`, `"tyre"`.

WORKING EXAMPLE (Symmetric BrickHeadz Astronaut: 0 clashes, 1 single connected component, `check_ok=True`!):
```python
def build() -> Assembly:
    A = Assembly("astronaut")
    CX, CZ = -0.5, -0.5  # center of [-3..+3) / [-2..+2)
    # 1. Black display base (6x6, k=0..1)
    boite(A, -3, -3, 0, 6, 6, 1, couleur="black", briques=False)
    # 2. Legs (k=1..4) resting directly on base studs (width=1 in X -> integer x=-2, mirrored to x=+1!)
    miroir_x(A, "brick 1x2", -2, CZ, 1, couleur="white", rot=90, plan_x=CX)
    # 3. Pelvis plate (4x4, k=4..5) bridging legs + backpack solidly!
    boite(A, -2, -2, 4, 4, 4, 1, couleur="white", briques=False)
    # 4. Torso (4x3, k=5..8) + backpack (4x1, k=5..8) resting on pelvis plate
    boite(A, -2, -2, 5, 4, 3, 3, couleur="white", briques=True)
    boite(A, -2, 1, 5, 4, 1, 3, couleur="light bluish gray", briques=True)
    # 5. Shoulder plate (6x4, k=8..9) bridging torso + backpack + arms into ONE solid piece!
    boite(A, -3, -2, 8, 6, 4, 1, couleur="white", briques=False)
    # 6. Arms hanging cleanly under shoulder overhangs (x=-3 and x=+2, integer studs!)
    miroir_x(A, "brick 1x1", -3, -1, 5, couleur="white", plan_x=CX)
    # 7. Neck/chest collar (k=9..10) + SNOT 4x4 head core (k=10..17) + gold visor + smooth top
    boite(A, -2, -2, 9, 4, 4, 1, couleur="blue", briques=False)
    head = cadre_snot_22885(A, CX, CZ, k_base=10, couleur_coeur="light bluish gray", couleur_plaque="white")
    if head["front"]:
        A.attach("tile 2x4", to=head["front"].open[0], by=("hole", 0), orient=ID, color="pearl gold")
    couvrir_haut(A, -2, -2, 17, 4, 4, couleur="white", tuiles=True)
    return A
```

DESIGN CHECKLIST (Note 23 — follow BEFORE coding):
1. Identify **3–5 signature traits** of the subject (silhouette, proportions, iconic accessories) and **3 main colors**.
2. **LEGO Bridging Rule (CRITICAL)**: Side-by-side blocks do NOT stick horizontally unless bridged by a spanning plate/brick above or below (like the pelvis/shoulder plates in the example) or connected with SNOT `open` studs! Always verify **1 single connected component**.
3. Use `couvrir_haut` and curved slopes (`slope brick curved 2x1` / `2x2`) so the build looks like an official LEGO set, NOT a raw voxel block.
4. Keep `build()` **concise (30–80 lines)** with loops and `miroir_x`. Output a brief 4-line plan followed by ONE ```python ... ``` block defining `build() -> Assembly`.
"""


def _extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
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
    timeout_s: float = 30.0,
) -> dict:
    """Exécute `build()` dans un sous-processus isolé, vérifie `clashes()` + `connections()` + `check()`, exporte `.ldr` et rend 4 vues ModernGL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runner_py = out_dir / f"turn_{turn_idx}_run.py"
    ldr_path = out_dir / f"turn_{turn_idx}.ldr"
    mos_path = out_dir / f"turn_{turn_idx}_mosaic.png"
    view2_path = out_dir / f"turn_{turn_idx}_2view.jpg"
    res_json = out_dir / f"turn_{turn_idx}_result.json"

    harness = SANDBOX_PRELUDE + "\n\n# --- USER BUILD CODE ---\n" + code + "\n\n" + textwrap.dedent(f"""
        import json, traceback
        from pathlib import Path
        from PIL import Image
        import bricknet
        from projets.train_vlm.rendu_rapide import FastBrickRenderer
        from projets.train_vlm.relais_gemma import _build_horizontal_mosaic

        out = {{
            "ok": False, "check_ok": False, "n_parts": 0, "n_clashes": -1,
            "skipped_clashes": 0, "n_components": -1, "clash_details": [],
            "floating_details": [], "check_error": "", "error": "", "bounds": None,
        }}
        try:
            model = build()
            ps = parts(model)
            out["n_parts"] = len(ps)
            out["skipped_clashes"] = int(_SKIPPED_CLASHES)
            if len(ps) == 0:
                raise ValueError("build() returned an empty Assembly (0 parts)")

            lo, hi = measure(model)
            out["bounds"] = {{
                "studs_x": round((hi[0] - lo[0]) / 20.0, 1),
                "plates_y": round((hi[1] - lo[1]) / 8.0, 1),
                "studs_z": round((hi[2] - lo[2]) / 20.0, 1),
            }}

            cl = clashes(model)
            out["n_clashes"] = len(cl)
            for i, j in cl[:8]:
                pi, pj = ps[i], ps[j]
                gi = (round(pi.pos[0] / 20.0, 1), round(-pi.pos[1] / 8.0, 1), round(pi.pos[2] / 20.0, 1))
                gj = (round(pj.pos[0] / 20.0, 1), round(-pj.pos[1] / 8.0, 1), round(pj.pos[2] / 20.0, 1))
                out["clash_details"].append(
                    f"clash #{{i}}({{name(pi.stem)}} @ x={{gi[0]}}, k={{gi[1]}}, z={{gi[2]}}) <-> #{{j}}({{name(pj.stem)}} @ x={{gj[0]}}, k={{gj[1]}}, z={{gj[2]}})"
                )

            # Composantes connectées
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
                            f"floating group #{{ci}} ({{len(comp)}} parts: {{sample_names}}) at x={{min(xs)}}..{{max(xs)}}, k={{min(ys)}}..{{max(ys)}}, z={{min(zs)}}..{{max(zs)}}"
                        )
            except Exception:
                out["n_components"] = -1

            try:
                check(model)
                out["check_ok"] = True
            except Exception as ce:
                out["check_error"] = str(ce)[:450]

            model.write({str(ldr_path)!r}, check=False)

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
            v2 = Image.new("RGB", (640, 320), (242, 245, 247))
            v2.paste(views[0].resize((320, 320), Image.Resampling.LANCZOS), (0, 0))
            v2.paste(views[2].resize((320, 320), Image.Resampling.LANCZOS), (320, 0))
            v2.save({str(view2_path)!r}, quality=92)
            out["ok"] = True
        except Exception as exc:
            out["error"] = f"{{type(exc).__name__}}: {{exc}}\\n{{traceback.format_exc()[-500:]}}"
        Path({str(res_json)!r}).write_text(json.dumps(out, indent=2), encoding="utf-8")
    """)
    runner_py.write_text(harness, encoding="utf-8")

    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[2])
    moteur_dir = str(Path(__file__).resolve().parents[2] / "moteur")
    brickagent_src = str(Path(__file__).resolve().parents[2] / "moteur" / "brickagent" / "src")
    env["PYTHONPATH"] = f"{repo_root}:{moteur_dir}:{brickagent_src}:{env.get('PYTHONPATH', '')}"
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(runner_py)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "check_ok": False, "n_parts": 0, "n_clashes": -1, "n_components": -1, "error": f"Timeout ({timeout_s}s)"}

    if res_json.exists():
        res = json.loads(res_json.read_text(encoding="utf-8"))
        res["mosaic_path"] = str(mos_path) if mos_path.exists() else None
        res["view2_path"] = str(view2_path) if view2_path.exists() else None
        res["ldr_path"] = str(ldr_path) if ldr_path.exists() else None
        return res
    return {
        "ok": False, "check_ok": False, "n_parts": 0, "n_clashes": -1, "n_components": -1,
        "error": (proc.stderr or proc.stdout or "Unknown crash")[-500:],
    }


def run_agent_on_tasks(
    model_id: str,
    out_dir: Path,
    *,
    max_turns: int = 4,
    temperature: float = 0.65,
    max_tokens: int = 2000,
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
    print(f"[AGENT-D v3] Modèle {model_id} chargé en {time.perf_counter()-t0:.1f}s ({len(tasks)} tâches, turns={max_turns}, think={enable_thinking})", flush=True)

    summary = []
    for task in tasks:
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
                    "Follow the Design Checklist (4-line plan: signature traits, 3 colors, exact stud/plate dimensions, iconic details), "
                    "then output ONE concise, complete ```python``` block defining `build() -> Assembly`."
                )
                imgs = None
                chat = apply_chat_template(proc, cfg, user_msg, num_images=0, enable_thinking=enable_thinking)
            else:
                fb_lines = [f"## Feedback from Turn {turn-1} execution"]
                if last_res and last_res.get("ok"):
                    fb_lines.append(
                        f"- Parts placed: {last_res['n_parts']} | Bounds: {last_res.get('bounds')} | "
                        f"Clashes: {last_res['n_clashes']} (auto-skipped overlaps: {last_res.get('skipped_clashes', 0)}) | "
                        f"Connected components: {last_res.get('n_components')} (target = 1!) | Full check() passed: {last_res['check_ok']}"
                    )
                    if last_res.get("clash_details"):
                        fb_lines.append("- Collisions to FIX:\n  " + "\n  ".join(last_res["clash_details"][:6]))
                    if last_res.get("floating_details"):
                        fb_lines.append(
                            "- FLOATING / DISCONNECTED parts (MUST connect to main body with bricks/plates!):\n  "
                            + "\n  ".join(last_res["floating_details"][:5])
                        )
                    if last_res.get("check_error"):
                        fb_lines.append(f"- Physics check note: {last_res['check_error'][:260]}")
                else:
                    fb_lines.append(f"- Python execution ERROR to FIX:\n{last_res.get('error') if last_res else 'unknown'}")

                v_note = (
                    "Inspect the 2-view render of your build above critically: does someone recognize the subject immediately? "
                    if (last_res and last_res.get("view2_path"))
                    else ""
                )
                user_msg = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"## Design Brief\n{prompt_txt}\n\n"
                    f"## Previous code (Turn {turn-1})\n```python\n{last_code[:3200]}\n```\n\n"
                    + "\n".join(fb_lines)
                    + "\n\n"
                    + v_note
                    + "Connect ALL floating parts into 1 solid assembly, fix any missing signature features (eyes, limbs, roof, visor, wheels, slopes), "
                    "and output an IMPROVED complete ```python``` block defining `build() -> Assembly`."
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

            # Priorité : check_ok > 0 clash > moins de composantes flottantes > richesse en pièces (cap 160)
            def _rank(r: dict | None) -> tuple:
                if not r or not r.get("ok"):
                    return (-1, -1, -999, 0)
                nc = r.get("n_components", 99)
                return (
                    1 if r.get("check_ok") else 0,
                    1 if r.get("n_clashes") == 0 else 0,
                    -(nc if nc > 0 else 99),
                    min(r.get("n_parts", 0), 160),
                )

            if _rank(exec_res) > _rank(best_turn):
                best_turn = exec_res

            print(
                f"  [{tid:20s}] T{turn}/{max_turns} | ok={exec_res['ok']} | parts={exec_res['n_parts']:3d} "
                f"| clash={exec_res['n_clashes']:2d} (skip={exec_res.get('skipped_clashes',0):2d}) "
                f"| comp={exec_res.get('n_components',-1):2d} | check={exec_res['check_ok']} | {exec_res['gen_s']:.1f}s"
                + (f" | err={exec_res['error'].strip().splitlines()[-1][:80]}" if exec_res.get("error") else ""),
                flush=True,
            )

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
            "n_components": best_turn.get("n_components", -1) if best_turn else -1,
            "check_ok": bool(best_turn and best_turn.get("check_ok")),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            "trace": trace,
        }
        (t_dir / "meta.json").write_text(json.dumps(meta_t, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary.append({k: meta_t[k] for k in ("task_id", "best_turn", "n_parts", "n_clashes", "n_components", "check_ok", "elapsed_s")})

    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== AGENT-D v3 RUN SUMMARY ===", flush=True)
    for row in summary:
        print(
            f"  {row['task_id']:20s} | T{row['best_turn']} | parts={row['n_parts']:3d} "
            f"| clash={row['n_clashes']:2d} | comp={row['n_components']:2d} | check={row['check_ok']} | {row['elapsed_s']:.0f}s",
            flush=True,
        )
    del model, proc
    gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser(description="Candidat D v3 (#42) — Agent local BrickAgent + outils_ba enrichi")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--max-tokens", type=int, default=2000)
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
