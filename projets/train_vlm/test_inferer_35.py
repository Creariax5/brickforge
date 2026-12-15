"""Tests unitaires et dry-run E2E pour le pipeline Best-of-N (#35)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from projets.train_vlm.inferer_best_of_n import (
    compute_cost_breakdown,
    export_bricknet_to_ldr,
    rank_candidates_physics,
    score_candidate_text,
    select_best_candidate,
    slice_best_of_k_metrics,
    temperature_for_index,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_sample_tower(n: int = 10) -> str:
    lines = ["a brick 1x2 | red"]
    for i in range(1, n):
        prev = chr(ord("a") + i - 1)
        cur = chr(ord("a") + i)
        lines.append(f"{cur} brick 1x2 | red")
        lines.append(f"{prev} stud stud a hole a 0")
    return "\n".join(lines) + "\n"


def _make_sample_rich_model() -> str:
    # Modèle diversifié avec 6 types, 6 couleurs, branchements et finitions (0 collision)
    return "\n".join([
        "a plate 4x4 | blue",
        "b brick 1x2 | white",
        "a stud stud a hole a 0",
        "c slope brick 45 2x2 | red",
        "a stud stud g hole a 0",
        "d tile 2x2 with groove | yellow",
        "a stud stud i hole a 0",
        "e brick 1x1 | black",
        "b stud stud a hole a 0",
        "f plate 1x2 | green",
        "b stud stud b hole a 0",
    ]) + "\n"


def test_cost_breakdown_math() -> None:
    # 10 s à 85 W, $0.22/kWh -> 0.2361 Wh -> ~$0.000052 élec
    c = compute_cost_breakdown(10.0, power_watts=85.0, kwh_price_usd=0.22, cloud_gpu_usd_h=0.55)
    assert abs(c["energy_wh"] - (85.0 * 10.0 / 3600.0)) < 1e-3
    assert c["electricity_usd"] < 0.0001
    assert c["cloud_gpu_equiv_usd"] < 0.002
    assert c["savings_vs_astra_elec_x"] > 50_000
    assert c["savings_vs_astra_cloud_x"] > 2_000
    assert c["speedup_vs_astra_x"] > 25.0


def test_ranking_and_gemma_override() -> None:
    prompt = "A blue white and red model with black and yellow details"
    c_broken = score_candidate_text(prompt, "a nonexistent_part | Red\nb bad\n", index=0, total_ms=900)
    c_tower = score_candidate_text(prompt, _make_sample_tower(10), index=1, total_ms=1400)
    c_rich = score_candidate_text(prompt, _make_sample_rich_model(), index=2, total_ms=1500)

    assert not c_broken.valid
    assert c_tower.valid
    assert c_rich.valid
    assert c_rich.craftsmanship > c_tower.craftsmanship, (c_rich.craftsmanship, c_tower.craftsmanship)
    assert c_rich.physics_score > c_tower.physics_score

    ranked = rank_candidates_physics([c_broken, c_tower, c_rich])
    assert ranked[0].index == 2
    assert ranked[-1].index == 0

    # Si Gemma préfère nettement c_tower (valide) à c_rich, select_best_candidate(use_gemma=True) suit Gemma
    c_tower.gemma_wins, c_tower.gemma_duels = 4.0, 4
    c_rich.gemma_wins, c_rich.gemma_duels = 0.0, 4
    assert select_best_candidate([c_broken, c_tower, c_rich], use_gemma=True).index == 1

    # Mais même avec des victoires Gemma factices, un modèle INVALIDE ne bat jamais un modèle valide!
    c_broken.gemma_wins, c_broken.gemma_duels = 4.0, 4
    assert select_best_candidate([c_broken, c_tower, c_rich], use_gemma=True).valid is True


def test_best_of_k_slicing() -> None:
    prompt = "A blue white red model"
    cands = [
        score_candidate_text(prompt, "bad syntax", index=0, total_ms=1000),
        score_candidate_text(prompt, _make_sample_tower(8), index=1, total_ms=1200),
        score_candidate_text(prompt, _make_sample_tower(8), index=2, total_ms=1200),
        score_candidate_text(prompt, _make_sample_rich_model(), index=3, total_ms=1500),
    ]
    sl = slice_best_of_k_metrics(cands, [1, 2, 4])
    assert sl[1]["best_valid"] is False
    assert sl[2]["best_valid"] is True
    assert sl[4]["best_physics_score"] >= sl[2]["best_physics_score"]
    assert abs(sl[4]["elapsed_s"] - 4.9) < 1e-3


def test_export_ldr_and_cli_dry_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ldr_meta = export_bricknet_to_ldr(_make_sample_rich_model(), tmp / "rich.ldr", title="Test Rich")
        assert ldr_meta["n_parts"] == 6
        ldr_lines = [l for l in (tmp / "rich.ldr").read_text().splitlines() if l.startswith("1 ")]
        assert len(ldr_lines) == 6
        assert all(l.endswith(".dat") for l in ldr_lines)

        env = os.environ.copy()
        env.setdefault("PYTHONPATH", str(ROOT))
        env.setdefault("BRICKNET_DATA", str(ROOT / "data" / "bricknet_data"))

        bench_path = ROOT / "projets" / "banc" / "bench_v1.json"
        if not bench_path.exists():
            bench_path = ROOT / "bench_v1.json"

        # 1. CLI generate --dry-run
        gen_out = tmp / "gen_out"
        subprocess.run(
            [
                sys.executable, "-m", "projets.train_vlm.inferer_best_of_n",
                "generate",
                "--prompt", "A red white and blue small test model",
                "--n-candidates", "8",
                "--out-dir", str(gen_out),
                "--dry-run",
            ],
            env=env,
            check=True,
        )
        rep = json.loads((gen_out / "best" / "report.json").read_text())
        assert rep["winner"]["valid"] is True
        assert (gen_out / "best" / "model.ldr").exists()
        assert set(rep["best_of_k_slices"].keys()) == {"1", "4", "8"}

        # 2. CLI benchmark --dry-run
        bench_out = tmp / "bench_out"
        subprocess.run(
            [
                sys.executable, "-m", "projets.train_vlm.inferer_best_of_n",
                "benchmark",
                "--bench", str(bench_path),
                "--ns", "1,8,16",
                "--out-dir", str(bench_out),
                "--dry-run",
            ],
            env=env,
            check=True,
        )
        summ = json.loads((bench_out / "benchmark_summary.json").read_text())
        assert [m["k"] for m in summ["modes"]] == [1, 8, 16]
        md = (bench_out / "fiche_couts.md").read_text()
        assert "Best-of-16" in md and "GPT-6.3 Astra" in md


def main() -> int:
    for fn in (
        test_cost_breakdown_math,
        test_ranking_and_gemma_override,
        test_best_of_k_slicing,
        test_export_ldr_and_cli_dry_run,
    ):
        fn()
        print(f"  ✅ {fn.__name__}")
    print(f"Temps schedule preview: {[temperature_for_index(i) for i in range(8)]}")
    print("✅ Tous les tests #35 ont réussi !")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
