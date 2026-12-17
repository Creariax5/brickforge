"""Tests unitaires et dry-run pour le Moteur V2 Visuel (`moteur_v2_visuel.py` & `decodeur_contraint.py`)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from projets.train_vlm.decodeur_contraint import IncrementalBrickValidator
from projets.train_vlm.moteur_v2_visuel import (
    VisualCandidate,
    main as v2_main,
    run_gemma_tournament,
    run_visual_beam_batch,
    validate_and_repair_path,
)

BASE_3P = (
    "a plate 4x4 | blue\n"
    "b brick 1x2 | white\n"
    "a stud stud a hole a 0\n"
    "c slope brick 45 2x2 | red\n"
    "a stud stud g hole a 0\n"
)

EXT_2P = (
    "d tile 2x2 with groove | yellow\n"
    "a stud stud i hole a 0\n"
    "e brick 1x1 | black\n"
    "b stud stud a hole a 0\n"
)


def test_validator_load_prefix_and_continue() -> None:
    with IncrementalBrickValidator(max_identical_chain=6) as val:
        ok, reason = val.load_prefix(BASE_3P)
        assert ok, f"load_prefix failed: {reason}"
        assert val.n_parts == 3, f"expected 3 parts, got {val.n_parts}"
        lines = [l.strip() for l in EXT_2P.splitlines() if l.strip()]
        for i in range(0, len(lines), 2):
            ok_s, r_s = val.try_commit_step(lines[i], lines[i + 1])
            assert ok_s, f"continuation step {i} failed: {r_s}"
        assert val.n_parts == 5


def test_validate_and_repair_with_prefix() -> None:
    full_txt, n_parts, valid, n_colls = validate_and_repair_path(EXT_2P, prefix_text=BASE_3P, max_parts=20)
    assert valid and n_colls == 0 and n_parts == 5, (n_parts, valid, n_colls)
    assert "tile 2x2" in full_txt


def test_gemma_tournament_and_clone_credit() -> None:
    c1 = VisualCandidate("a", 1, None, 0, 0.5, 1, BASE_3P, 3, True, 0, 10.0, mosaic_path="/tmp/a.png")
    c2 = VisualCandidate("b", 1, None, 0, 0.7, 2, BASE_3P + EXT_2P, 5, True, 0, 10.0, mosaic_path="/tmp/b.png")
    c3 = VisualCandidate("a_clone", 1, None, 0, 0.6, 3, BASE_3P, 3, True, 0, 10.0, mosaic_path="/tmp/a.png")

    calls = 0

    def fake_duel(prompt: str, x: VisualCandidate, y: VisualCandidate):
        nonlocal calls
        calls += 1
        return (4.0, 0.0, []) if x.n_parts > y.n_parts else (0.0, 4.0, [])

    ranked, _ = run_gemma_tournament("test", [c1, c2, c3], fake_duel, mode="round-robin")
    assert calls == 1, f"expected 1 deduplicated duel, got {calls}"
    assert ranked[0].cand_id == "b"
    assert ranked[0].gemma_wins == 4.0
    # Clone gets identical credit without wasting Gemma calls
    by_id = {c.cand_id: c for c in ranked}
    assert by_id["a_clone"].gemma_duels == by_id["a"].gemma_duels == 4


def test_visual_beam_rollback_on_degradation() -> None:
    """Vérifie que si Gemma préfère le snapshot propre Stage 1 à une extension Stage 2, le rollback gagne."""
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        from projets.train_vlm.moteur_v2_visuel import FastVisualRenderer

        with FastVisualRenderer(size=128) as rend:
            def gen_fn(reqs):
                out = []
                for r in reqs:
                    pref = r.get("prefix_txt", "")
                    txt = (BASE_3P + EXT_2P) if pref else BASE_3P
                    clean, np_, val, nc = validate_and_repair_path(txt, max_parts=20)
                    mos = tdp / f"{r['cand_id']}.png"
                    rend.render_path_mosaic(clean, mos)
                    out.append(VisualCandidate(
                        r["cand_id"], r["stage"], r.get("parent_id"), r["prompt_idx"],
                        r["temperature"], r["seed"], clean, np_, val, nc, 5.0, mosaic_path=str(mos),
                    ))
                return out

            def judge_prefers_rollback(jobs, tag):
                res = {}
                for j in jobs:
                    cands = [VisualCandidate(**c) for c in j["candidates"]]
                    # Simule Gemma jugeant que l'extension a dégradé le modèle -> préfère `rollback_from` !
                    ranked = sorted(cands, key=lambda c: (bool(c.rollback_from), c.n_parts), reverse=True)
                    res[j["job_id"]] = {
                        "ranked_ids": [c.cand_id for c in ranked],
                        "wins": {c.cand_id: float(len(ranked) - i) for i, c in enumerate(ranked)},
                        "duels": {c.cand_id: 4 for c in ranked},
                    }
                return {"elapsed_s": 0.01, "results": res}

            champs, hist, traces = run_visual_beam_batch(
                ["A blue brick house"],
                gen_fn=gen_fn, judge_fn=judge_prefers_rollback, renderer=rend, work_dir=tdp,
                n_stages=2, chunk_parts=3, init_branches=2, beam_width=1, branch_factor=2,
            )
            assert len(champs) == 1
            assert champs[0].rollback_from is not None, "Expected Gemma rollback snapshot to win Stage 2!"
            assert traces[1]["rollbacks_chosen_by_gemma"] == 1


def test_cli_dry_run_generate_and_compare() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        rc = v2_main([
            "generate", "--dry-run", "--mode", "visual-beam",
            "--prompt", "A small blue house",
            "--stages", "3", "--chunk-parts", "3", "--init-branches", "2", "--beam-width", "1", "--branch-factor", "2",
            "--tile", "128", "--out-dir", str(tdp / "gen_out"),
        ])
        assert rc == 0
        assert (tdp / "gen_out" / "best" / "model.ldr").exists()
        assert (tdp / "gen_out" / "best" / "mosaic.png").exists()
        assert (tdp / "gen_out" / "stages_progression.png").exists()

        pf = tdp / "prompts.json"
        pf.write_text(json.dumps(["A blue locomotive", "A green turtle"]), encoding="utf-8")
        rc2 = v2_main([
            "compare", "--dry-run", "--prompts-file", str(pf),
            "--n-candidates", "2", "--stages", "2", "--chunk-parts", "3",
            "--init-branches", "2", "--beam-width", "1", "--branch-factor", "1",
            "--tile", "128", "--out-dir", str(tdp / "cmp_out"),
        ])
        assert rc2 == 0
        assert (tdp / "cmp_out" / "compare_abc.png").exists()
        rep = json.loads((tdp / "cmp_out" / "compare_report.json").read_text(encoding="utf-8"))
        assert rep["n_prompts"] == 2


if __name__ == "__main__":
    tests = [
        test_validator_load_prefix_and_continue,
        test_validate_and_repair_with_prefix,
        test_gemma_tournament_and_clone_credit,
        test_visual_beam_rollback_on_degradation,
        test_cli_dry_run_generate_and_compare,
    ]
    for fn in tests:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"OK ({len(tests)}/{len(tests)} PASS)")
