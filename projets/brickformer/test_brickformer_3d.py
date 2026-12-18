"""Tests unitaires pour BrickFormer 3D V1 (`brickformer_3d.py`)."""

from __future__ import annotations

import bricknet
import numpy as np
import torch
from bricknet.core import AxleEdge, BallEdge, FixedEdge, HingeEdge, StudEdge

from projets.brickformer.brickformer_3d import (
    COL_OFF,
    GRID_N,
    K_CTX,
    PART_OFF,
    BrickFormer3D,
    build_7ch_grid,
    build_context_3d,
    compute_loss_and_acc,
    decode_edge_line_5fam,
    encode_edge_5fam,
    generate_from_3d_target,
    voxelize_model_target,
)


def test_5_edge_families_encode_decode() -> None:
    edges = [
        StudEdge(0, 1, 0, 2, 0, 0, yaw=90),
        HingeEdge(0, 1, 1, 0, 0, 0, flip=True, yaw=45),
        BallEdge(0, 1, 0, 1, 0, 0, rx=90, ry=180, rz=0),
        AxleEdge(0, 1, 2, 3, 0, 0, flip=False, yaw=90, slide=0),
        FixedEdge(0, 1, 0, 1, 0, 0),
    ]
    for e in edges:
        enc = encode_edge_5fam(e)
        assert enc is not None, f"encode failed for {e}"
        line = decode_edge_line_5fam(e.parent, *enc)
        assert line is not None and len(line.split()) >= 6, f"bad line: {line}"
    assert "stud stud" in decode_edge_line_5fam(0, *encode_edge_5fam(edges[0]))
    assert "hinge a on" in decode_edge_line_5fam(0, *encode_edge_5fam(edges[1]))
    assert "flip 45" in decode_edge_line_5fam(0, *encode_edge_5fam(edges[1]))
    assert "ball a in" in decode_edge_line_5fam(0, *encode_edge_5fam(edges[2]))
    assert "axle axle" in decode_edge_line_5fam(0, *encode_edge_5fam(edges[3]))
    assert "fixed a in" in decode_edge_line_5fam(0, *encode_edge_5fam(edges[4]))


def test_voxelizer_and_residual_grid() -> None:
    cat = bricknet.load_catalog()
    p0 = cat.name_to_id["plate 4x4"]
    p1 = cat.name_to_id["brick 1x2"]
    mats = np.stack([np.eye(4), np.eye(4)], axis=0)
    mats[1, :3, 3] = [20.0, -24.0, 0.0]
    origin = np.array([-192.0, -192.0, -192.0])
    occ, rgb, jnt = voxelize_model_target([p0, p1], [1, 4], mats, origin, [mats[1, :3, 3]], smooth_sigma=0.9)
    assert occ.shape == (GRID_N, GRID_N, GRID_N)
    assert rgb.shape == (3, GRID_N, GRID_N, GRID_N)
    assert occ.max() > 0.5 and jnt.max() > 0.2
    built = np.zeros_like(occ)
    v7 = build_7ch_grid(occ, rgb, built, jnt)
    assert v7.shape == (7, GRID_N, GRID_N, GRID_N)
    assert float(v7[5].sum()) > 10.0  # résidu manquant non vide !


def test_model_forward_backward_empty_and_nonempty_ctx() -> None:
    model = BrickFormer3D(d_model=128, n_layers=2, n_heads=4)
    B = 4
    vol7 = torch.rand(B, 7, GRID_N, GRID_N, GRID_N)
    ctx_f = torch.zeros(B, K_CTX, 6, dtype=torch.long)
    ctx_x = torch.zeros(B, K_CTX, 3)
    # Row 0 = empty context (root step!), rows 1..3 = 5 bricks placed
    ctx_f[1:, :5, 0] = PART_OFF + 1
    ctx_f[1:, :5, 1] = COL_OFF + 1
    ctx_f[1:, :5, 2:5] = 12
    ctx_f[1:, :5, 5] = 1
    ctx_x[1:, :5] = torch.rand(B - 1, 5, 3)

    act_in = torch.zeros(B, 7, dtype=torch.long)
    act_in[:, 0] = PART_OFF + 2
    act_in[:, 1] = COL_OFF + 2
    tgt = torch.full((B, 8), -100, dtype=torch.long)
    tgt[:, 0] = PART_OFF + 2
    tgt[:, 1] = COL_OFF + 2
    tgt[1:, 2] = 1
    tgt[1:, 3] = 0
    tgt[1:, 4] = 2
    tgt[1:, 5] = 0
    tgt[1:, 6] = 0
    tgt[1:, 7] = 1

    out = model(vol7, ctx_f, ctx_x, act_in)
    loss, m = compute_loss_and_acc(out, tgt)
    assert torch.isfinite(loss), f"non-finite loss: {loss}"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 10 and all(torch.isfinite(g).all() for g in grads)


def test_generate_from_3d_target_pybullet() -> None:
    cat = bricknet.load_catalog()
    top_parts = [cat.name_to_id[n] for n in ("plate 4x4", "brick 1x2", "brick 2x2", "slope brick 45 2x2")]
    top_cols = [1, 4, 15, 14]
    vocab = {"top_parts": top_parts, "top_cols": top_cols}
    model = BrickFormer3D(d_model=64, n_layers=1, n_heads=2).eval()

    origin = np.array([-192.0, -192.0, -192.0])
    mats = np.stack([np.eye(4)], axis=0)
    occ, rgb, jnt = voxelize_model_target([top_parts[0]], [1], mats, origin, smooth_sigma=0.8)
    txt, meta = generate_from_3d_target(
        model, vocab, cat, occ, rgb, jnt, origin,
        max_parts=5, min_parts=3, n_proposals=6, temperature=1.0, seed=7,
    )
    assert meta["n_parts"] >= 1, meta
    assert isinstance(txt, str)


if __name__ == "__main__":
    tests = [
        test_5_edge_families_encode_decode,
        test_voxelizer_and_residual_grid,
        test_model_forward_backward_empty_and_nonempty_ctx,
        test_generate_from_3d_target_pybullet,
    ]
    for fn in tests:
        fn()
        print(f"  PASS {fn.__name__}")
    print(f"OK ({len(tests)}/{len(tests)} PASS)")
