"""Convertit des modèles ProcBrick (ou un dossier de fichiers .ldr/.mpd, ex. BrickNet) en tableau uint16 K=32,
directement en mémoire, compatible avec data/copilote/jeu2/vocab.json.

    # Sur le Mac (dans bnvenv, qui a procbrick + bricknet) :
    ~/bnvenv/bin/python -m copilote.procbrick_conv \
        --src data/brickflow/train/pt --n 50000 --sortie data/copilote/procbrick/train_50k.npy --proc 10

    # Pour un dossier LDraw (ex. BrickNet dès réception) :
    python -m copilote.procbrick_conv \
        --ldraw data/bricknet_ldr --sortie data/copilote/bricknet/train.npy --proc 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from brickforge import omr
from atelier import geom
from copilote.augmenter import K_OUT, VocLookup, questions_k
from copilote.donnees import accroches
from copilote.jeu import CTX_T, REP_T, vraie_piece


def _parse_ldr_text(txt: str) -> list[dict]:
    parts = []
    for line in txt.splitlines():
        toks = line.strip().split()
        if len(toks) < 15 or toks[0] != "1":
            continue
        col = int(toks[1], 0)
        m = [float(v) for v in toks[2:14]]
        part = " ".join(toks[14:]).lower().replace("\\", "/")
        if part.endswith(".dat"):
            part = part[:-4]
        if "/" in part:
            part = part.rsplit("/", 1)[-1]
        if geom.ldraw_exists(part):
            parts.append({"part": part, "color": col, "m": m})
    return parts


def _parts_to_rows(parts: list[dict], voc: VocLookup, K: int = K_OUT) -> tuple[np.ndarray, int, int]:
    """Parts list → questions uint16 (K=32), en gardant les cibles connues du vocabulaire."""
    parts = [p for p in parts if vraie_piece(p["part"])]
    cols = 1 + K * CTX_T + 1 + REP_T
    if len(parts) < 2:
        return np.zeros((0, cols), np.uint16), 0, 0
    acc = accroches(parts)
    seq = []
    for i, p in enumerate(parts):
        R, t = geom.Rt(p["m"])
        o = geom.orient_names(R)
        s = {
            "id": f"p{i + 1}", "piece": p["part"], "couleur": p["color"],
            "x": t[0] / geom.STUD, "z": t[2] / geom.STUD, "k": -t[1] / geom.PLATE,
            "haut": o["haut"], "avant": o["avant"],
        }
        if o["haut"].startswith("~") or o["avant"].startswith("~"):
            s["R"] = [round(v, 4) for v in R.ravel()]
        a = acc[i]
        if a is not None:
            s["accroche"] = {
                "sur": f"p{a['sur'] + 1}",
                **{k: a[k] for k in ("point", "mon", "sens", "rot", "glisse", "liens", "erreur")},
            }
        seq.append(s)
    rows = questions_k(seq, voc, K)
    n_brut = len(rows)
    if n_brut:
        inc = voc.inc
        # écarte les questions dont la pièce cible ou les points d'accroche sont hors vocabulaire
        rep = rows[:, -REP_T:]
        ok = (rep[:, 0] != inc) & (rep[:, 3] != inc) & (rep[:, 4] != inc)
        rows = rows[ok]
    return rows, len(parts) - 1, len(rows)


_VOC: VocLookup | None = None
_SRC: str = ""
_BN_DATA: str = ""
_K: int = K_OUT
_BN = None
_PB = None


def _init_pb(mots, src, bn_data, K):
    global _VOC, _SRC, _BN_DATA, _K, _BN, _PB
    _VOC, _SRC, _BN_DATA, _K = VocLookup(mots), src, bn_data, K
    sys.modules["pybullet"] = types.ModuleType("pybullet")
    os.environ["BRICKNET_DATA"] = bn_data
    import bricknet
    import procbrick
    _BN, _PB = bricknet, procbrick


def _worker_pb(plage: tuple[int, int]):
    a, b = plage
    cols = 1 + _K * CTX_T + 1 + REP_T
    trees = _PB.load_trees(_SRC, range(a, b), parts=100)
    out = []
    tot_p, tot_q, err = 0, 0, 0
    for t in trees:
        try:
            g = _BN.tree_to_graph(t)
            parts = _parse_ldr_text(_BN.graph_to_ldr(g))
            rows, np_, nq = _parts_to_rows(parts, _VOC, _K)
            if len(rows):
                out.append(rows)
            tot_p += np_
            tot_q += nq
        except Exception:  # noqa: BLE001
            err += 1
    arr = np.concatenate(out) if out else np.zeros((0, cols), np.uint16)
    return arr, tot_p, tot_q, err


def _init_ldr(mots, K):
    global _VOC, _K
    _VOC, _K = VocLookup(mots), K


def _worker_ldr(chemin: str):
    cols = 1 + _K * CTX_T + 1 + REP_T
    try:
        main, files = omr.parse_mpd(Path(chemin))
        parts = [p for p in omr.flatten(main, files) if geom.ldraw_exists(p["part"])]
        rows, np_, nq = _parts_to_rows(parts, _VOC, _K)
        return rows, np_, nq, 0
    except Exception:  # noqa: BLE001
        return np.zeros((0, cols), np.uint16), 0, 0, 1


def convertir_procbrick(src: Path, bn_data: Path, jeu: Path, sortie: Path, n: int, debut: int = 0,
                        proc: int = 10, bloc: int = 250) -> dict:
    t0 = time.time()
    mots = json.loads((jeu / "vocab.json").read_text())["mots"]
    plages = [(i, min(i + bloc, debut + n)) for i in range(debut, debut + n, bloc)]
    chunks, tot_p, tot_q, tot_err, faits = [], 0, 0, 0, 0
    with Pool(proc, initializer=_init_pb, initargs=(mots, str(src), str(bn_data), K_OUT)) as pool:
        for arr, np_, nq, err in pool.imap_unordered(_worker_pb, plages):
            if len(arr):
                chunks.append(arr)
            tot_p += np_
            tot_q += nq
            tot_err += err
            faits += bloc
            if faits % 5000 < bloc:
                dt = time.time() - t0
                print(f"{min(faits, n)}/{n} modèles ; {tot_q} questions ; {min(faits, n)/max(dt,1):.1f} mod/s ; {dt/60:.1f} min",
                      flush=True)
    if sortie.suffix != ".npy":
        sortie = sortie.with_suffix(".npy")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    full = np.concatenate(chunks) if chunks else np.zeros((0, 1 + K_OUT * CTX_T + 1 + REP_T), np.uint16)
    np.save(sortie, full)
    stats = {
        "source": str(src), "debut": debut, "modeles": n, "K": K_OUT,
        "pieces_cibles": int(tot_p), "questions": int(len(full)),
        "taux_garde": round(len(full) / max(1, tot_p), 4),
        "erreurs": int(tot_err), "secondes": round(time.time() - t0, 1),
        "taille_Mo": round(sortie.stat().st_size / 1e6, 1),
    }
    sortie.with_suffix(".json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


def convertir_ldraw(dossier: Path, jeu: Path, sortie: Path, maxi: int | None = None, proc: int = 10) -> dict:
    t0 = time.time()
    mots = json.loads((jeu / "vocab.json").read_text())["mots"]
    fichiers = sorted([str(p) for p in dossier.rglob("*.ldr")] + [str(p) for p in dossier.rglob("*.mpd")])[:maxi]
    chunks, tot_p, tot_q, tot_err = [], 0, 0, 0
    with Pool(proc, initializer=_init_ldr, initargs=(mots, K_OUT)) as pool:
        for idx, (arr, np_, nq, err) in enumerate(pool.imap_unordered(_worker_ldr, fichiers, chunksize=8), 1):
            if len(arr):
                chunks.append(arr)
            tot_p += np_
            tot_q += nq
            tot_err += err
            if idx % 2000 == 0:
                print(f"{idx}/{len(fichiers)} fichiers ; {tot_q} questions ; {(time.time()-t0)/60:.1f} min", flush=True)
    if sortie.suffix != ".npy":
        sortie = sortie.with_suffix(".npy")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    full = np.concatenate(chunks) if chunks else np.zeros((0, 1 + K_OUT * CTX_T + 1 + REP_T), np.uint16)
    np.save(sortie, full)
    stats = {
        "source": str(dossier), "fichiers": len(fichiers), "K": K_OUT,
        "pieces_cibles": int(tot_p), "questions": int(len(full)),
        "taux_garde": round(len(full) / max(1, tot_p), 4),
        "erreurs": int(tot_err), "secondes": round(time.time() - t0, 1),
        "taille_Mo": round(sortie.stat().st_size / 1e6, 1),
    }
    sortie.with_suffix(".json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--src", help="dossier ProcBrick train/pt")
    a.add_argument("--bn-data", default="data/brickflow_bn")
    a.add_argument("--ldraw", help="dossier de fichiers .ldr/.mpd (ex. BrickNet)")
    a.add_argument("--jeu", default="data/copilote/jeu2")
    a.add_argument("--sortie", required=True)
    a.add_argument("--n", type=int, help="nombre de modèles (ProcBrick : 50 000 par défaut ; --ldraw : tous)")
    a.add_argument("--debut", type=int, default=0)
    a.add_argument("--proc", type=int, default=10)
    x = a.parse_args()
    if x.src:
        res = convertir_procbrick(Path(x.src), Path(x.bn_data), Path(x.jeu), Path(x.sortie), x.n or 50000, x.debut, x.proc)
    elif x.ldraw:
        res = convertir_ldraw(Path(x.ldraw), Path(x.jeu), Path(x.sortie), x.n, x.proc)
    else:
        raise SystemExit("Préciser --src (ProcBrick) ou --ldraw (dossier .ldr/.mpd)")
    print("CONV " + json.dumps(res, ensure_ascii=False))
