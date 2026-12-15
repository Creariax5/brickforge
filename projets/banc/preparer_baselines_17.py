"""Assemble et normalise les baselines existantes de bench_v1 (Issue #17).

Produit une arborescence standard compatible BrickBench + `relais_gemma.py` :
    out/bench_v1_baselines/<system>/<task_id>/view_000{0..3}.png + mosaic.png + meta.json

Systèmes assemblés automatiquement :
  - `human_val`      : les 6 modèles humains hors train de `bench_v1` (exportés depuis `val.npz`,
                       réorientés verticalement, rendus via `bricknet-render` Cycles).
  - `astra_63`       : `mydas_lagon_ba` (Note 36, 1115 ELO) sur `bf-green-sea-turtle` +
                       `gpt-6.2-astra` (Note 32) sur `bf-maneki-neko`.
  - `astra_63_photo` : `carette_lagon_ba` (Note 36, sans Nano Banana) sur `bf-green-sea-turtle`.
  - `neon_4`         : `tortue_verte_ba` (Note 36) sur `bf-green-sea-turtle` +
                       `gemini-neon` (Note 32) sur `bf-maneki-neko`.
  - `claude_ba`      : `model-011`, `model-043`, `bf-maneki-neko` depuis `data/comparaison/`.

Usage :
    BRICKNET_DATA=data/bricknet_data .venv/bin/python -m projets.banc.preparer_baselines_17
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import bricknet
import numpy as np
from PIL import Image


def auto_upright_mats(mats: list[np.ndarray]) -> list[np.ndarray]:
    if not mats:
        return mats
    y_axes = np.array([m[:3, 1] for m in mats], dtype=np.float64)
    dom = int(np.argmax(np.abs(y_axes).sum(axis=0)))
    if dom == 1:
        if y_axes[:, 1].sum() < 0:
            R = np.diag([1.0, -1.0, -1.0, 1.0])
            return [R @ m for m in mats]
        return mats
    if dom == 0:
        sgn = 1.0 if y_axes[:, 0].sum() >= 0 else -1.0
        R = np.array([[0.0, -sgn, 0.0, 0.0], [sgn, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        return [R @ m for m in mats]
    sgn = 1.0 if y_axes[:, 2].sum() >= 0 else -1.0
    R = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, sgn, 0.0], [0.0, -sgn, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return [R @ m for m in mats]

ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = ROOT / "projets/banc/bench_v1.json"
RENDER_BIN = ROOT / "data/outils/rendu313/bin/bricknet-render"


def _make_mosaic(views: list[Path], out_path: Path, tile: int = 512) -> None:
    sheet = Image.new("RGB", (len(views) * tile, tile), (242, 245, 247))
    for i, vp in enumerate(views):
        im = Image.open(vp).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(im, (i * tile, 0))
    sheet.save(out_path)


def _import_views(src_dir: Path, dst_dir: Path, meta: dict) -> bool:
    pngs = sorted(p for p in src_dir.glob("*.png") if "mosaic" not in p.name)[:4]
    if len(pngs) < 4:
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_views = []
    for i, p in enumerate(pngs):
        dst = dst_dir / f"view_{i:04d}.png"
        shutil.copy2(p, dst)
        out_views.append(dst)
    _make_mosaic(out_views, dst_dir / "mosaic.png", tile=512)
    (dst_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return True


def _write_upright_ldr(graph, mats, out_ldr: Path) -> None:
    cat = bricknet.load_catalog()
    lines = ["0 BrickNet val reference (auto-upright)", f"0 Name: {out_ldr.name}"]
    for pid, col, mat in zip(graph.part_ids, graph.colors, mats):
        stem = cat.id_to_stem[int(pid)]
        m = mat
        nums = [
            m[0, 3], m[1, 3], m[2, 3],
            m[0, 0], m[0, 1], m[0, 2],
            m[1, 0], m[1, 1], m[1, 2],
            m[2, 0], m[2, 1], m[2, 2],
        ]
        s_nums = " ".join(f"{v:.4f}" for v in nums)
        lines.append(f"1 {int(col)} {s_nums} {stem}.dat")
    out_ldr.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "out/bench_v1_baselines")
    ap.add_argument("--render-val-cycles", action="store_true", default=True)
    ap.add_argument("--samples", type=int, default=32)
    args = ap.parse_args()

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []

    # 1. Importer les baselines Cycles déjà existantes (Astra 6.3, Neon 4, Claude BrickAgent)
    preexisting = [
        ("astra_63", "bf-green-sea-turtle", ROOT / "out/brickbench_tortues/renders/mydas_lagon_ba/green_sea_turtle",
         {"source": "creations/mydas_lagon_ba.json", "model": "GPT-6.3 Astra (Codex + NB)", "parts": 173, "note": "Note 36 #1 (ELO 1115)"}),
        ("astra_63_photo", "bf-green-sea-turtle", ROOT / "out/brickbench_tortues/renders/carette_lagon_ba/green_sea_turtle",
         {"source": "creations/carette_lagon_ba.json", "model": "GPT-6.3 Astra (Codex, photo seule)", "parts": 1044, "note": "Note 36 #6 (ELO 989)"}),
        ("neon_4", "bf-green-sea-turtle", ROOT / "out/brickbench_tortues/renders/tortue_verte_ba/green_sea_turtle",
         {"source": "creations/tortue_verte_ba.json", "model": "Gemini 4 Neon High (AGY + NB)", "parts": 250, "note": "Note 36 #5 (ELO 1005)"}),
        ("astra_63", "bf-maneki-neko", ROOT / "data/comparaison/bh-luckycat/gpt-6.2-astra/rendu_blender",
         {"source": "data/comparaison/bh-luckycat/gpt-6.2-astra", "model": "GPT-6.2 Astra (Codex)", "note": "Note 32"}),
        ("neon_4", "bf-maneki-neko", ROOT / "data/comparaison/bh-luckycat/gemini-neon/rendu_blender",
         {"source": "data/comparaison/bh-luckycat/gemini-neon", "model": "Gemini 4 Neon High", "note": "Note 32"}),
        ("claude_ba", "bf-maneki-neko", ROOT / "data/comparaison/bh-luckycat/brickagent/rendu_blender",
         {"source": "data/comparaison/bh-luckycat/brickagent", "model": "Claude BrickAgent", "parts": 85, "note": "Note 31/32"}),
        ("claude_ba", "model-011", ROOT / "data/comparaison/model-011/brickagent/rendu_blender",
         {"source": "data/comparaison/model-011/brickagent", "model": "Claude BrickAgent", "parts": 194, "note": "Note 31"}),
        ("claude_ba", "model-043", ROOT / "data/comparaison/model-043/brickagent/rendu_blender",
         {"source": "data/comparaison/model-043/brickagent", "model": "Claude BrickAgent", "parts": 127, "note": "Note 31"}),
    ]

    for sys_name, tid, src_dir, meta in preexisting:
        dst = args.out / sys_name / tid
        if src_dir.exists() and _import_views(src_dir, dst, {"system": sys_name, "task_id": tid, **meta}):
            index.append({"system": sys_name, "task_id": tid, "status": "ok", **meta})
            print(f"  [IMPORT] {sys_name:15s} | {tid:24s} <- {src_dir.relative_to(ROOT)}", flush=True)
        else:
            print(f"  [SKIP]   {sys_name:15s} | {tid:24s} (manquant : {src_dir})", flush=True)

    # 2. Exporter & rendre les 6 références humaines BrickNet val (human_val)
    val_graphs = bricknet.load_graphs(str(ROOT / "data/bricknet/val.npz"))
    env = os.environ.copy()
    env["BRICKNET_DATA"] = str(ROOT / "data/bricknet_data")

    for t in bench["tasks"]:
        if t["source"] != "bricknet_val":
            continue
        vid = int(t["bricknet_val_id"])
        tid = t["id"]
        dst = args.out / "human_val" / tid
        dst.mkdir(parents=True, exist_ok=True)
        ldr_path = dst / "model.ldr"
        g = val_graphs[vid]
        mats = auto_upright_mats(bricknet.decode_graph(g))
        _write_upright_ldr(g, mats, ldr_path)

        have_views = sorted(dst.glob("view_*.png"))
        if len(have_views) < 4 and args.render_val_cycles and RENDER_BIN.exists():
            t0 = time.perf_counter()
            tmp_r = dst / "_cycles_tmp"
            tmp_r.mkdir(exist_ok=True)
            subprocess.check_call(
                [
                    str(RENDER_BIN),
                    str(ldr_path),
                    str(tmp_r),
                    "--glb-dir", str(ROOT / "data/bricknet_data/glb"),
                    "--device", "CPU",
                    "--views", "4",
                    "--resolution", "512x512",
                    "--samples", str(args.samples),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
            )
            pngs = sorted(tmp_r.glob("*.png"))[:4]
            out_views = []
            for i, p in enumerate(pngs):
                v_dst = dst / f"view_{i:04d}.png"
                shutil.move(str(p), str(v_dst))
                out_views.append(v_dst)
            shutil.rmtree(tmp_r, ignore_errors=True)
            _make_mosaic(out_views, dst / "mosaic.png", tile=512)
            print(f"  [CYCLES] human_val       | {tid:24s} ({len(g.part_ids):3d}p) en {time.perf_counter()-t0:.1f}s", flush=True)
        elif len(have_views) >= 4:
            if not (dst / "mosaic.png").exists():
                _make_mosaic(have_views[:4], dst / "mosaic.png", tile=512)
            print(f"  [CACHED] human_val       | {tid:24s} ({len(g.part_ids):3d}p)", flush=True)

        meta = {"system": "human_val", "task_id": tid, "bricknet_val_id": vid, "parts": len(g.part_ids), "model": "Human MOC (BrickNet val)"}
        (dst / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        index.append({"status": "ok", **meta})

    # Résumé de couverture par système
    cov: dict[str, list[str]] = {}
    for row in index:
        cov.setdefault(row["system"], []).append(row["task_id"])

    summary = {
        "bench": "bench_v1",
        "total_tasks": len(bench["tasks"]),
        "systems_coverage": {k: {"count": len(v), "tasks": sorted(v)} for k, v in sorted(cov.items())},
        "entries": index,
    }
    (args.out / "baselines_index.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n✅ BASELINES ASSEMBLÉES :", json.dumps(summary["systems_coverage"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
