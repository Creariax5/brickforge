"""Runner reproductible pour générer des baselines Astra 6.3 (Codex CLI) sur bench_v1 (Issue #17).

Pour chaque tâche demandée de `bench_v1.json` :
  1. Génère le prompt officiel BrickBench (`moteur/brickagent/scripts/prompt.py --split model`).
  2. Exécute `codex exec` (Astra 6.3) dans un dossier de travail isolé avec l'environnement BrickAgent.
  3. Valide via `moteur/brickagent/scripts/verify.py` (collisions, connexions, stabilité PyBullet).
  4. Aplatit `model.mpd -> model.ldr` et rend 4 vues normalisées `bricknet-render` + `mosaic.png`
     dans `out/bench_v1_baselines/<system>/<task_id>/`.

Usage :
    .venv/bin/python -m projets.banc.lancer_baseline_codex \
      --tasks model-002 model-013 model-017 model-028 model-031 model-051 \
      --system astra_63_text --timeout-min 25
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = ROOT / "projets/banc/bench_v1.json"
BA_SCRIPTS = ROOT / "moteur/brickagent/scripts"
RENDER_BIN = ROOT / "data/outils/rendu313/bin/bricknet-render"


def _make_mosaic(views: list[Path], out_path: Path, tile: int = 512) -> None:
    sheet = Image.new("RGB", (len(views) * tile, tile), (242, 245, 247))
    for i, vp in enumerate(views):
        sheet.paste(Image.open(vp).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (i * tile, 0))
    sheet.save(out_path)


def run_one_task(task: dict, system: str, out_root: Path, work_root: Path, timeout_s: int, model_arg: str | None) -> dict:
    tid = task["id"]
    dst = out_root / system / tid
    if (dst / "mosaic.png").exists() and (dst / "verification.json").exists():
        print(f"  [SKIP] {system}/{tid} déjà généré et vérifié.", flush=True)
        return json.loads((dst / "meta.json").read_text())

    wdir = work_root / system / tid
    wdir.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["BRICKNET_DATA"] = str(ROOT / "data/bricknet_data")
    env["BRICKAGENT_LDRAW"] = str(ROOT / "data/ldraw")
    env["EGL_PLATFORM"] = "surfaceless"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    env["PATH"] = f"{ROOT / '.venv/bin'}:{ROOT / 'data/outils/node22/bin'}:{env.get('PATH', '')}"

    # 1. Render official BrickBench prompt
    prompt_txt = subprocess.check_output(
        [str(ROOT / ".venv/bin/python"), str(BA_SCRIPTS / "prompt.py"), task["prompt"], "--split", "model"],
        text=True,
        env=env,
    )
    (wdir / "prompt.txt").write_text(prompt_txt, encoding="utf-8")

    # 2. Run Codex CLI in isolated workdir
    cmd = ["codex", "exec", "--skip-git-repo-check", "-c", "web_search=disabled"]
    if model_arg:
        cmd.extend(["-m", model_arg])
    cmd.append(prompt_txt)

    print(f"  [CODEX] START {system}/{tid} (timeout={timeout_s//60} min)...", flush=True)
    t0 = time.perf_counter()
    log_path = wdir / "codex.log"
    with log_path.open("w", encoding="utf-8") as lf:
        try:
            proc = subprocess.run(cmd, cwd=str(wdir), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -1
    wall_s = round(time.perf_counter() - t0, 1)

    # 3. Official BrickBench verification
    ver_rc = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(BA_SCRIPTS / "verify.py"), str(wdir), "--split", "model"],
        env=env,
        capture_output=True,
        text=True,
    ).returncode
    ver_json = wdir / "verification.json"
    ver_data = json.loads(ver_json.read_text()) if ver_json.exists() else {"valid": False, "rc": ver_rc}
    if ver_json.exists():
        shutil.copy2(ver_json, dst / "verification.json")

    # 4. Flatten & render 4 standardized Cycles views if model.mpd exists
    mpd = wdir / "model.mpd"
    rendered = False
    if mpd.exists() and RENDER_BIN.exists():
        ldr = dst / "model.ldr"
        shutil.copy2(mpd, dst / "model.mpd")
        if (wdir / "build.py").exists():
            shutil.copy2(wdir / "build.py", dst / "build.py")
        subprocess.check_call(
            [str(ROOT / ".venv/bin/python"), str(BA_SCRIPTS / "flatten.py"), str(mpd), str(ldr)],
            env=env,
        )
        tmp_r = dst / "_cycles_tmp"
        tmp_r.mkdir(exist_ok=True)
        subprocess.check_call(
            [
                str(RENDER_BIN),
                str(ldr),
                str(tmp_r),
                "--glb-dir", str(ROOT / "data/bricknet_data/glb"),
                "--device", "CPU",
                "--views", "4",
                "--resolution", "512x512",
                "--samples", "32",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
        )
        pngs = sorted(tmp_r.glob("*.png"))[:4]
        if len(pngs) == 4:
            views = []
            for i, p in enumerate(pngs):
                v_dst = dst / f"view_{i:04d}.png"
                shutil.move(str(p), str(v_dst))
                views.append(v_dst)
            _make_mosaic(views, dst / "mosaic.png", tile=512)
            rendered = True
        shutil.rmtree(tmp_r, ignore_errors=True)

    meta = {
        "system": system,
        "task_id": tid,
        "codex_rc": rc,
        "wall_s": wall_s,
        "verified": ver_data.get("valid", ver_rc == 0),
        "rendered": rendered,
        "verification": ver_data,
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"  [DONE]  {system}/{tid} | wall={wall_s}s | valid={meta['verified']} | rendered={rendered}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True, help="IDs de tâches bench_v1 (ou 'all_model12')")
    ap.add_argument("--system", default="astra_63_text")
    ap.add_argument("--model", default=None, help="Modèle Codex optionnel (défaut = config Codex locale)")
    ap.add_argument("--out", type=Path, default=ROOT / "out/bench_v1_baselines")
    ap.add_argument("--work", type=Path, default=ROOT / "out/bench_v1_work")
    ap.add_argument("--timeout-min", type=int, default=25)
    args = ap.parse_args()

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in bench["tasks"]}
    task_ids = [t["id"] for t in bench["tasks"] if t["source"] == "brickbench_model"] if args.tasks == ["all_model12"] else args.tasks

    results = []
    for tid in task_ids:
        if tid not in by_id:
            print(f"Tâche inconnue : {tid}")
            continue
        results.append(run_one_task(by_id[tid], args.system, args.out, args.work, args.timeout_min * 60, args.model))

    print("\n=== RÉSUMÉ RUNNER BASELINE ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
