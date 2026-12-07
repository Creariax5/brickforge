"""Convertit des graphes BrickNet (.npz : sft.npz, pt.npz, val.npz) en tableau uint16 K=32
compatible avec data/copilote/jeu2/vocab.json.

    # Tout sft (>= 15 pièces) :
    .venv/bin/python -m copilote.bricknet_conv \
        --npz data/bricknet/sft.npz --min-pieces 15 \
        --sortie data/copilote/bricknet/sft_15p.npy --proc 8

    # Sous-ensemble BrickHeadz (légendes sft ou >=4× 22885 dans pt) :
    .venv/bin/python -m copilote.bricknet_conv \
        --npz data/bricknet/sft.npz --captions data/bricknet/captions_sft.jsonl.xz \
        --regex-caption "\\bbrickheadz?\\b" --min-pieces 30 \
        --sortie data/copilote/bricknet/sft_bh.npy --proc 8
"""
from __future__ import annotations

import argparse
import json
import lzma
import os
import re
import sys
import time
import types
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np

try:
    from atelier import geom
    from copilote.augmenter import K_OUT, VocLookup
    from copilote.jeu import CTX_T, REP_T
    from copilote.procbrick_conv import _parts_to_rows
except ImportError:
    from brickforge.atelier import geom
    from brickforge.copilote.augmenter import K_OUT, VocLookup
    from brickforge.copilote.jeu import CTX_T, REP_T
    from brickforge.copilote.procbrick_conv import _parts_to_rows


def _bfs_bottom_up(n: int, edges_ab: np.ndarray, ys: np.ndarray) -> list[int]:
    """Ordre connecté (BFS depuis la pièce la plus basse de la plus grande composante, voisins triés bas→haut)."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges_ab:
        ai, bi = int(a), int(b)
        if 0 <= ai < n and 0 <= bi < n and ai != bi:
            adj[ai].append(bi)
            adj[bi].append(ai)
    # Plus grande composante connexe
    vis = [False] * n
    best_comp: list[int] = []
    for i in range(n):
        if vis[i]:
            continue
        comp, q = [], deque([i])
        vis[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp
    if not best_comp:
        return list(range(n))
    # LDraw : +Y va vers le bas, donc y maximal = pièce la plus basse
    start = max(best_comp, key=lambda u: float(ys[u]))
    seen = {start}
    q = deque([start])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        nbrs = [v for v in adj[u] if v not in seen]
        nbrs.sort(key=lambda v: -float(ys[v]))
        for v in nbrs:
            seen.add(v)
            q.append(v)
    return order


def _orient_upright(mats: list[np.ndarray]) -> list[np.ndarray]:
    """Si la majorité des pièces a son axe local +Y aligné sur ±X ou ±Z (racine SNOT couchée), redresse sur +Y."""
    if not mats:
        return mats
    # Axe +Y local de chaque pièce = colonne 1 de R
    axes = np.array([m[:3, 1] for m in mats])
    # Vote sur les 6 directions cardinales (±X, ±Y, ±Z)
    card = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    dots = axes @ card.T
    best = int(np.bincount(np.argmax(dots, axis=1), minlength=6).argmax())
    # index 2 = +Y (déjà droit)
    if best == 2:
        return mats
    # Matrice de rotation cardinale qui envoie card[best] sur [0, 1, 0]
    ROTS = {
        0: np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float),    # +X → +Y (rot +90° Z)
        1: np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float),    # -X → +Y (rot -90° Z)
        3: np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float),   # -Y → +Y (rot 180° X)
        4: np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),    # +Z → +Y (rot -90° X)
        5: np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),    # -Z → +Y (rot +90° X)
    }
    T = np.eye(4)
    T[:3, :3] = ROTS[best]
    return [T @ m for m in mats]


_VOC: VocLookup | None = None
_K: int = K_OUT
_BN = None
_STEMS: tuple[str, ...] = ()


def _init_worker(mots, K: int):
    global _VOC, _K, _BN, _STEMS
    _VOC, _K = VocLookup(mots), K
    sys.modules["pybullet"] = types.ModuleType("pybullet")
    import bricknet
    _BN = bricknet
    _STEMS = bricknet.load_catalog().id_to_stem


def _build_graph(item):
    pids, cols, ek, ei, ey, ef, er = item
    n = len(pids)
    adj: list[list[int]] = [[] for _ in range(n)]
    edges_ab = ei[:, [0, 2]] if len(ek) else np.zeros((0, 2), np.int32)
    for a, b in edges_ab:
        ai, bi = int(a), int(b)
        if 0 <= ai < n and 0 <= bi < n and ai != bi:
            adj[ai].append(bi)
            adj[bi].append(ai)
    vis = [False] * n
    comps = []
    for i in range(n):
        if vis[i]:
            continue
        comp, q = [], deque([i])
        vis[i] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = True
                    q.append(v)
        comps.append(tuple(sorted(comp)))
    from bricknet.core import Graph
    from bricknet.graph import Kind
    kind_names = {int(k): k.name.lower() for k in Kind}
    dtype = np.dtype([("a", "<i4"), ("b", "<i4"), ("a_conn", "<i4"), ("b_conn", "<i4"),
                      ("family", "<U8"), ("yaw", "<f8"), ("flip", "?"), ("rot", "<f8", (3,))])
    edges = np.empty(len(ek), dtype=dtype)
    if len(ek):
        edges["a"] = ei[:, 0]
        edges["a_conn"] = ei[:, 1]
        edges["b"] = ei[:, 2]
        edges["b_conn"] = ei[:, 3]
        edges["family"] = [kind_names[int(k)] for k in ek]
        edges["yaw"] = ey
        edges["flip"] = ef
        edges["rot"] = er
    g = Graph(part_ids=tuple(int(x) for x in pids), colors=tuple(int(x) for x in cols),
              transforms=None, edges=edges, components=tuple(comps))
    return g, edges_ab


def _worker_batch(items: list):
    cols_n = 1 + _K * CTX_T + 1 + REP_T
    out = []
    tot_p, tot_q, err = 0, 0, 0
    for item in items:
        try:
            g, edges_ab = _build_graph(item)
            mats = _orient_upright(_BN.decode_graph(g))
            ys = np.array([m[1, 3] for m in mats])
            order = _bfs_bottom_up(len(g.part_ids), edges_ab, ys)
            parts = []
            for u in order:
                stem = _STEMS[g.part_ids[u]].lower()
                if not geom.ldraw_exists(stem):
                    continue
                m = mats[u]
                parts.append({
                    "part": stem,
                    "color": int(g.colors[u]),
                    "m": [*m[:3, 3].tolist(), *m[:3, :3].ravel().tolist()],
                })
            rows, np_, nq = _parts_to_rows(parts, _VOC, _K)
            if len(rows):
                out.append(rows)
            tot_p += np_
            tot_q += nq
        except Exception:  # noqa: BLE001
            err += 1
    arr = np.concatenate(out) if out else np.zeros((0, cols_n), np.uint16)
    return arr, tot_p, tot_q, err


def selectionner(npz_path: Path, min_pieces: int, max_pieces: int, min_22885: int,
                 captions: Path | None, regex_caption: str | None, n_max: int | None, graine: int) -> list[int]:
    sys.modules.setdefault("pybullet", types.ModuleType("pybullet"))
    import bricknet
    cat = bricknet.load_catalog()
    z = np.load(npz_path)
    n_ptr = z["node_ptr"]
    n_parts = np.diff(n_ptr)
    mask = (n_parts >= min_pieces) & (n_parts <= max_pieces)
    if min_22885 > 0:
        id22 = cat.stem_to_id["22885"]
        has22 = (z["part_ids"] == id22).astype(np.int32)
        cs = np.concatenate([[0], np.cumsum(has22)])
        mask &= (cs[n_ptr[1:]] - cs[n_ptr[:-1]]) >= min_22885
    if captions is not None and regex_caption:
        rx = re.compile(regex_caption, re.I)
        with lzma.open(captions, "rt", encoding="utf-8") as f:
            caps = [json.loads(l)["caption"] for l in f]
        k_per = len(caps) // len(n_parts)
        assert k_per * len(n_parts) == len(caps), f"captions ({len(caps)}) != k * graphs ({len(n_parts)})"
        cmask = np.array([any(rx.search(c) for c in caps[k_per * i:k_per * (i + 1)]) for i in range(len(n_parts))], dtype=bool)
        mask &= cmask
    idxs = np.where(mask)[0]
    rng = np.random.default_rng(graine)
    rng.shuffle(idxs)
    if n_max is not None and len(idxs) > n_max:
        idxs = idxs[:n_max]
    return [int(i) for i in idxs]


def _extraire_lots(npz_path: Path, indices: list[int], bloc: int) -> list[list]:
    """Charge l'archive .npz UNE SEULE FOIS dans le parent, découpe uniquement les modèles sélectionnés et libère la RAM."""
    import gc
    with np.load(npz_path) as z:
        n_ptr = z["node_ptr"]
        e_ptr = z["edge_ptr"]
        part_ids = z["part_ids"]
        colors = z["colors"]
        edge_kind = z["edge_kind"]
        edge_idx = z["edge_idx"]
        edge_yaw = z["edge_yaw"]
        edge_flip = z["edge_flip"]
        edge_rot = z["edge_rot"]
        batches, cur = [], []
        for idx in indices:
            n0, n1 = int(n_ptr[idx]), int(n_ptr[idx + 1])
            e0, e1 = int(e_ptr[idx]), int(e_ptr[idx + 1])
            cur.append((
                part_ids[n0:n1].copy(), colors[n0:n1].copy(),
                edge_kind[e0:e1].copy(), edge_idx[e0:e1].copy(),
                edge_yaw[e0:e1].copy(), edge_flip[e0:e1].copy(), edge_rot[e0:e1].copy(),
            ))
            if len(cur) >= bloc:
                batches.append(cur)
                cur = []
        if cur:
            batches.append(cur)
        del n_ptr, e_ptr, part_ids, colors, edge_kind, edge_idx, edge_yaw, edge_flip, edge_rot
    gc.collect()
    return batches


def convertir(npz_path: Path, jeu: Path, sortie: Path, indices: list[int], proc: int = 4, bloc: int = 50) -> dict:
    t0 = time.time()
    mots = json.loads((jeu / "vocab.json").read_text())["mots"]
    batches = _extraire_lots(npz_path, indices, bloc)
    chunks, tot_p, tot_q, tot_err, faits = [], 0, 0, 0, 0
    with Pool(proc, initializer=_init_worker, initargs=(mots, K_OUT)) as pool:
        for arr, np_, nq, err in pool.imap_unordered(_worker_batch, batches):
            if len(arr):
                chunks.append(arr)
            tot_p += np_
            tot_q += nq
            tot_err += err
            faits += bloc
            if faits % 2000 < bloc or faits >= len(indices):
                dt = time.time() - t0
                f_cur = min(faits, len(indices))
                print(f"{f_cur}/{len(indices)} modèles ; {tot_q} questions ; {f_cur / max(dt, 1):.1f} mod/s ; {dt / 60:.1f} min",
                      flush=True)
    if sortie.suffix != ".npy":
        sortie = sortie.with_suffix(".npy")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    cols_n = 1 + K_OUT * CTX_T + 1 + REP_T
    tout = np.concatenate(chunks) if chunks else np.zeros((0, cols_n), np.uint16)
    np.save(sortie, tout)
    meta = {
        "source": str(npz_path), "modeles": len(indices), "K": K_OUT,
        "pieces_cibles": tot_p, "questions": len(tout),
        "taux_garde": round(len(tout) / max(1, tot_p), 4),
        "erreurs": tot_err, "secondes": round(time.time() - t0, 1),
        "taille_Mo": round(sortie.stat().st_size / 1e6, 1),
    }
    sortie.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print("CONV " + json.dumps(meta, ensure_ascii=False), flush=True)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--jeu", type=Path, default=Path("data/copilote/jeu2"))
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--min-pieces", type=int, default=15)
    p.add_argument("--max-pieces", type=int, default=300)
    p.add_argument("--min-22885", type=int, default=0)
    p.add_argument("--captions", type=Path)
    p.add_argument("--regex-caption", type=str)
    p.add_argument("--n", type=int, help="nombre max de modèles à convertir (tirés au sort)")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--proc", type=int, default=8)
    p.add_argument("--bloc", type=int, default=100)
    a = p.parse_args()
    idxs = selectionner(a.npz, a.min_pieces, a.max_pieces, a.min_22885, a.captions, a.regex_caption, a.n, a.graine)
    print(f"Sélectionnés : {len(idxs)} modèles depuis {a.npz}", flush=True)
    convertir(a.npz, a.jeu, a.sortie, idxs, proc=a.proc, bloc=a.bloc)
