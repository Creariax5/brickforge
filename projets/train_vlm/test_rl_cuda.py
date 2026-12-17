"""Tests unitaires pour le pipeline Phase 5 RL CUDA (rl_gemma_direct_cuda.py)."""

from __future__ import annotations

import bricknet
import torch

from projets.train_vlm.relais_gemma import _parse_winner
from projets.train_vlm.rl_gemma_direct_cuda import (
    HeadlessBrickRenderer,
    compute_orpo_loss,
    resolve_bidirectional_verdict,
    sanitize_and_validate_path,
)


def test_orpo_loss_math_and_gradients() -> None:
    lp_w = torch.tensor([-0.35, -0.40], requires_grad=True)
    lp_l = torch.tensor([-0.90, -0.85], requires_grad=True)
    nll_w = -lp_w.mean()
    loss_good, m_good = compute_orpo_loss(lp_w, lp_l, nll_w, beta=0.2)
    assert m_good["pref_acc"] == 1.0, m_good
    assert m_good["odds_margin"] > 0.0, m_good

    # Inverse : rejected meilleur que chosen -> loss OR strictement plus grande
    loss_bad, m_bad = compute_orpo_loss(lp_l.detach().requires_grad_(True), lp_w.detach().requires_grad_(True), -lp_l.detach().mean(), beta=0.2)
    assert m_bad["or_loss"] > m_good["or_loss"], (m_bad, m_good)
    assert m_bad["pref_acc"] == 0.0

    # Gradients doivent pousser lp_w vers le haut (grad < 0) et lp_l vers le bas (grad > 0)
    loss_good.backward()
    assert torch.all(lp_w.grad < 0), lp_w.grad
    assert torch.all(lp_l.grad > 0), lp_l.grad
    print("  [PASS] test_orpo_loss_math_and_gradients")


def test_sanitize_blocks_yaw_pole_and_keeps_valid() -> None:
    lines = ["a brick 1x1 | light bluish gray"]
    yaws = [0, 90, 180, 270, 90, 0, 270, 180, 0, 90]
    for i, y in enumerate(yaws, start=1):
        lines.append(f"{bricknet.tree.i2id(i)} brick 1x1 | light bluish gray")
        lines.append(f"{bricknet.tree.i2id(i - 1)} stud stud a hole a {y}")
    clean, n_act, ok = sanitize_and_validate_path("\n".join(lines), max_parts=50)
    assert ok and n_act == 7, (ok, n_act)
    print(f"  [PASS] test_sanitize_blocks_yaw_pole_and_keeps_valid (tronqué proprement à {n_act} pièces)")


def test_cpu_fallback_renderer_4views() -> None:
    sample = "\n".join([
        "a brick 2x4 | red",
        "b brick 2x2 | blue",
        "a stud stud a hole a 0",
        "c plate 2x2 | yellow",
        "b stud stud a hole a 90",
        "d brick 1x2 | green",
        "c stud stud a hole a 0",
    ])
    rend = HeadlessBrickRenderer.__new__(HeadlessBrickRenderer)
    rend.size = 256
    rend._mgl = None
    rend._cat = None
    views = rend.render_4views(sample)
    assert len(views) == 4
    for v in views:
        assert v.size == (256, 256)
        # Doit contenir des pixels non-fond (la géométrie est bien dessinée)
        extrema = v.getextrema()
        assert any(lo < 200 for lo, _ in extrema), extrema
    print("  [PASS] test_cpu_fallback_renderer_4views (4× 256×256 OK)")


def test_bidirectional_verdict_resolution() -> None:
    # _parse_winner renvoie 'A' pour '1' et 'B' pour '2'
    assert _parse_winner("1") == "A"
    assert _parse_winner("2") == "B"

    # Unanimité en faveur de A : (A,B)->'A' et (B,A)->'B'
    assert resolve_bidirectional_verdict("A", "B", "A", "B") == ("a", "a", "a")
    # Unanimité en faveur de B : (A,B)->'B' et (B,A)->'A'
    assert resolve_bidirectional_verdict("B", "A", "B", "A") == ("b", "b", "b")
    # Un seul axe unanime (l'autre biaisé ou incertain) -> retenu
    assert resolve_bidirectional_verdict("A", "B", "A", "A") == ("a", "a", None)
    assert resolve_bidirectional_verdict(None, None, "B", "A") == ("b", None, "b")
    # Biais de position pur (toujours premier choix) -> rejeté
    assert resolve_bidirectional_verdict("A", "A", "A", "A") == (None, None, None)
    # Conflit DESIGN vs ALIGN -> rejeté
    assert resolve_bidirectional_verdict("A", "B", "B", "A") == (None, "a", "b")
    print("  [PASS] test_bidirectional_verdict_resolution")


if __name__ == "__main__":
    test_orpo_loss_math_and_gradients()
    test_sanitize_blocks_yaw_pole_and_keeps_valid()
    test_cpu_fallback_renderer_4views()
    test_bidirectional_verdict_resolution()
    print("✅ ALL 4 RL CUDA TESTS PASSED!")
