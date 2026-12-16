"""Tests unitaires et dry-run E2E pour Gate SFT->RL (#30) et Pipeline DPO/ORPO (#33)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from projets.train_vlm.gate_sft_30 import _build_balanced_bench, evaluate_gate_criteria, format_gate_report_md
from projets.train_vlm.lancer_dpo import audit_proxy_vs_gemma_pairs, build_preference_datasets, make_dpo_runner_config

ROOT = Path(__file__).resolve().parents[2]

VALID_RICH = "\n".join([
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

VALID_TOWER = "\n".join(
    ["a brick 1x2 | red"] +
    [f"{chr(97+i)} brick 1x2 | red\n{chr(96+i)} stud stud a hole a 0" for i in range(1, 9)]
) + "\n"


def test_gate_criteria_and_report() -> None:
    ev_go = evaluate_gate_criteria(
        valid_pct=96.0, avg_parts=48.0, avg_craftsmanship=0.71,
        elo=1120.0, design_elo=1140.0, align_elo=1100.0, baseline_elo=835.0, astra_elo=1343.0,
    )
    assert ev_go["go_rl"] is True and ev_go["verdict"] == "GO_RL"
    assert ev_go["gap_vs_astra_elo"] == -223.0

    ev_more = evaluate_gate_criteria(
        valid_pct=94.0, avg_parts=35.0, avg_craftsmanship=0.65,
        elo=850.0, design_elo=860.0, align_elo=840.0, baseline_elo=835.0,
    )
    assert ev_more["go_rl"] is False and ev_more["verdict"] == "PROLONGER_SFT"

    ev_fix = evaluate_gate_criteria(
        valid_pct=72.0, avg_parts=12.0, avg_craftsmanship=0.25,
        elo=780.0, design_elo=760.0, align_elo=800.0,
    )
    assert ev_fix["go_rl"] is False and ev_fix["verdict"] == "AJUSTER_SFT"

    md = format_gate_report_md({
        "label": "J2", "run_name": "p4_stage1_9b_vlm", "step": 25000,
        "model": "Qwen3.5-9B", "timestamp": "2026-12-18T10:00:00", "n_tasks": 12,
        "evaluation": ev_go, "elo_table": [], "dpo_pairs_exported": 14,
    })
    assert "GO PHASE 5 (RL)" in md and "physical_validity" in md


def test_balanced_bench_selection() -> None:
    bench_p = ROOT / "projets" / "banc" / "bench_v1.json"
    if not bench_p.exists():
        bench_p = ROOT / "bench_v1.json"
    with tempfile.TemporaryDirectory() as td:
        picked = _build_balanced_bench(bench_p, Path(td) / "sub.json", max_tasks=12)
        assert len(picked) == 12
        assert any(t["id"].startswith("model-") for t in picked)
        assert any(t["id"].startswith("bf-") for t in picked)


def test_dpo_prepare_and_proxy_audit() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pairs_file = tmp / "dpo_pairs.jsonl"
        sample_pairs = [
            # 1. Bonne paire valide (rich bat tower)
            {
                "task_id": "t1",
                "prompt": "Build a blue white red yellow model",
                "chosen": VALID_RICH,
                "rejected": VALID_TOWER,
                "winner_system": "sys_good",
                "loser_system": "sys_bad",
                "votes": 4,
            },
            # 2. Doublon exact -> doit être dédupliqué
            {
                "task_id": "t1",
                "prompt": "Build a blue white red yellow model",
                "chosen": VALID_RICH,
                "rejected": VALID_TOWER,
                "winner_system": "sys_good",
                "loser_system": "sys_bad",
                "votes": 4,
            },
            # 3. Chosen physiquement cassé -> doit être rejeté !
            {
                "task_id": "t2",
                "prompt": "Build a red car",
                "chosen": "a fake_part | red\nb bad syntax\n",
                "rejected": VALID_TOWER,
                "winner_system": "sys_broken",
                "loser_system": "sys_bad",
                "votes": 4,
            },
            # 4. Votes insuffisants (1 < 2) -> doit être rejeté
            {
                "task_id": "t3",
                "prompt": "Build a tower",
                "chosen": VALID_TOWER,
                "rejected": VALID_RICH,
                "winner_system": "sys_bad",
                "loser_system": "sys_good",
                "votes": 1,
            },
        ]
        pairs_file.write_text("\n".join(json.dumps(x) for x in sample_pairs) + "\n", encoding="utf-8")

        out_dir = tmp / "dpo_out"
        stats = build_preference_datasets([pairs_file], out_dir, verify_physics=True)
        assert stats["n_valid_pref_pairs"] == 1
        assert stats["dropped_duplicate"] == 1
        assert stats["dropped_invalid_chosen"] == 1
        assert stats["dropped_low_votes"] == 1

        # Vérifie le format natif PreferenceVisionDataset (chosen/rejected list of role/content dicts)
        pref_row = json.loads((out_dir / "pref_dataset" / "train.jsonl").read_text().splitlines()[0])
        assert isinstance(pref_row["chosen"], list) and pref_row["chosen"][0]["role"] == "user"
        assert isinstance(pref_row["rejected"], list) and pref_row["rejected"][1]["role"] == "assistant"
        assert "images" in pref_row

        # Vérifie config runner.py ORPO
        cfg = make_dpo_runner_config(model="Qwen3.5-9B", data_dir=out_dir / "pref_dataset", algorithm="orpo")
        assert cfg["algorithm"] == "orpo" and "--beta" in cfg["extra_args"]

        # Audit proxy rapide : sur la paire valide (rich > tower), le proxy doit être 100 % d'accord !
        clean_pairs = tmp / "clean.jsonl"
        clean_pairs.write_text(json.dumps(sample_pairs[0]) + "\n", encoding="utf-8")
        audit = audit_proxy_vs_gemma_pairs([clean_pairs])
        assert audit["pairwise"]["weighted_total"]["accuracy_decisive"] == 1.0
        assert audit["proxy_aligned"] is True


def test_cli_dry_runs() -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("BRICKNET_DATA", str(ROOT / "data" / "bricknet_data"))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        subprocess.run(
            [sys.executable, "-m", "projets.train_vlm.gate_sft_30",
             "--run-dir", str(tmp / "fake_run"), "--label", "J2", "--dry-run"],
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
        cfg_p = tmp / "cfg.json"
        cfg_p.write_text(json.dumps({"model": "Qwen3.5-9B", "algorithm": "orpo", "iters": 40}))
        subprocess.run(
            [sys.executable, "-m", "projets.train_vlm.lancer_dpo", "run",
             "--config", str(cfg_p), "--run-dir", str(tmp / "dpo_run"), "--dry-run"],
            env=env, check=True, stdout=subprocess.DEVNULL,
        )


def main() -> int:
    for fn in (
        test_gate_criteria_and_report,
        test_balanced_bench_selection,
        test_dpo_prepare_and_proxy_audit,
        test_cli_dry_runs,
    ):
        fn()
        print(f"  ✅ {fn.__name__}")
    print("✅ Tous les tests #30 & #33 ont réussi !")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
