"""Augmentation des données OMR (entraînement seulement, même vocabulaire et même séparation que jeu2).

Deux sources propres à partir de data/copilote/sequences (aucune fuite vers val/test) :
  1. melange_etapes : dans chaque étape de notice LEGO (sous, etape), l'ordre des pièces est mélangé
                      par tri topologique aléatoire respectant toutes les dépendances intra-étape
                      (chaque pièce reste accrochée sur sa porteuse déjà posée, l'ordre officiel des étapes est intact).
  2. sous_modeles   : chaque sous-ensemble MPD (tête, jambe, aile, châssis…) d'au moins 6 pièces et strictement
                      plus petit que le modèle complet (< 85 %) est extrait comme modèle autonome.

Stockage compact à K=32 (468 octets/question au lieu de 1 364 à K=96) : 3× moins de disque et de RAM.

    .venv/bin/python -m copilote.augmenter --jeu data/copilote/jeu2 --sortie data/copilote/jeu2_aug
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from copilote.jeu import (
    CTX_T, GLISSE_PAS, PORTEE, RECENTES, REP_T, ROOT, ROT_FINE, SEQ, TEST_IMPOSE, _orient, _partie, vraie_piece,
)

K_OUT = 32


class VocLookup:
    def __init__(self, mots: list[str]):
        self.mots = mots
        self.id = {m: i for i, m in enumerate(mots)}
        self.inc = self.id["<inconnu>"]

    def __call__(self, m: str) -> int:
        return self.id.get(m, self.inc)


def melanger_etapes(pieces: list[dict], rng: np.random.Generator) -> list[dict]:
    """Mélange l'ordre à l'intérieur de chaque bloc (sous, etape) par tri topologique aléatoire valide."""
    out = []
    i, n = 0, len(pieces)
    while i < n:
        cle = (pieces[i].get("sous", ""), pieces[i].get("etape", 0))
        j = i + 1
        while j < n and (pieces[j].get("sous", ""), pieces[j].get("etape", 0)) == cle:
            j += 1
        bloc = pieces[i:j]
        i = j
        if len(bloc) <= 1:
            out.extend(bloc)
            continue
        id_pos = {p["id"]: k for k, p in enumerate(bloc)}
        enf: list[list[int]] = [[] for _ in range(len(bloc))]
        deg = [0] * len(bloc)
        for k, p in enumerate(bloc):
            a = p.get("accroche")
            if a and a["sur"] in id_pos:
                par = id_pos[a["sur"]]
                if par != k:
                    enf[par].append(k)
                    deg[k] += 1
        prets = [k for k in range(len(bloc)) if deg[k] == 0]
        ordre = []
        while prets:
            pick = int(rng.integers(0, len(prets)))
            u = prets.pop(pick)
            ordre.append(bloc[u])
            for v in enf[u]:
                deg[v] -= 1
                if deg[v] == 0:
                    prets.append(v)
        if len(ordre) == len(bloc):
            out.extend(ordre)
        else:
            out.extend(bloc)
    return out


def questions_k(pieces: list[dict], voc: VocLookup, K: int = K_OUT) -> np.ndarray:
    """Construit les questions uint16 (1 + K*CTX_T + 1 + REP_T) à partir d'une liste de pièces."""
    P = [p for p in pieces if vraie_piece(p["piece"])]
    n = len(P)
    cols = 1 + K * CTX_T + 1 + REP_T
    if n < 2:
        return np.zeros((0, cols), np.uint16)
    idx = {p["id"]: i for i, p in enumerate(P)}
    xyz = np.array([[p["x"], p["k"], p["z"]] for p in P], float)
    pos = xyz * np.array([1.0, 0.4, 1.0])
    tP = np.array([voc(f"P:{p['piece']}") for p in P])
    tC = np.array([voc(f"C:{p['couleur']}") for p in P])
    tO = np.array([voc(_orient(p)) for p in P])
    PAR = [idx.get(p["accroche"]["sur"], -1) if "accroche" in p else -1 for p in P]
    x0, y0, z0 = voc("X:0"), voc("Y:0"), voc("Z:0")
    bos, sep = voc("<bos>"), voc("<sep>")
    rows = []
    for i in range(1, n):
        a = P[i].get("accroche")
        if a is None or a["sur"] not in idx:
            continue
        j = idx[a["sur"]]
        rec = np.arange(i - 1, max(-1, i - 1 - RECENTES), -1)
        if i > RECENTES:
            dist = np.linalg.norm(pos[: i - RECENTES] - pos[i - 1], axis=1)
            m = min(K - len(rec), len(dist))
            proches = np.argpartition(dist, m - 1)[:m] if m < len(dist) else np.arange(len(dist))
            proches = proches[np.argsort(dist[proches], kind="stable")]
            ctx = np.concatenate([rec, proches])
        else:
            ctx = rec
        w = np.where(ctx == j)[0]
        if not len(w):
            continue
        dlt = xyz[ctx] - xyz[i - 1]
        row = np.zeros(cols, np.int64)
        row[0] = bos
        c = row[1:1 + K * CTX_T].reshape(K, CTX_T)
        L = len(ctx)
        c[:L, 0], c[:L, 1], c[:L, 5] = tP[ctx], tC[ctx], tO[ctx]
        rang = {int(q): s for s, q in enumerate(ctx)}
        for s, q in enumerate(ctx):
            pq = PAR[q]
            if pq >= 0 and pq in rang:
                c[s, 6] = voc(f"S:{rang[pq]}")
        c[:L, 2] = x0 + np.clip(np.round(dlt[:, 0] * 2), -2 * PORTEE, 2 * PORTEE).astype(int)
        c[:L, 3] = y0 + np.clip(np.round(dlt[:, 1]), -48, 48).astype(int)
        c[:L, 4] = z0 + np.clip(np.round(dlt[:, 2] * 2), -2 * PORTEE, 2 * PORTEE).astype(int)
        row[1 + K * CTX_T] = sep
        rot = int(round(a["rot"] / ROT_FINE) * ROT_FINE) % 360
        row[-REP_T:] = [
            tP[i], tC[i], voc(f"S:{int(w[0])}"), voc(f"N:{a['point']}"), voc(f"N:{a['mon']}"),
            voc("D:+" if a["sens"] > 0 else "D:-"), voc(f"R:{rot}"),
            voc(f"G:{int(np.clip(round(a['glisse'] / GLISSE_PAS), -80, 80))}"),
        ]
        rows.append(row)
    return np.array(rows, np.uint16) if rows else np.zeros((0, cols), np.uint16)


def extraire_sous(pieces: list[dict], min_p: int = 6, max_frac: float = 0.85) -> list[list[dict]]:
    """Extrait les sous-ensembles autonomes (tête, jambe, aile…) d'au moins min_p pièces."""
    groupes: dict[str, list[dict]] = defaultdict(list)
    for p in pieces:
        s = p.get("sous")
        if s:
            groupes[s].append(p)
    n = len(pieces)
    return [g for g in groupes.values() if min_p <= len(g) < max_frac * n]


_VOC: VocLookup | None = None
_K_PERM: int = 4
_K_PERM_SOUS: int = 2
_K_OUT: int = K_OUT


def _init(mots, k_perm, k_perm_sous, k_out):
    global _VOC, _K_PERM, _K_PERM_SOUS, _K_OUT
    _VOC, _K_PERM, _K_PERM_SOUS, _K_OUT = VocLookup(mots), k_perm, k_perm_sous, k_out


def _traiter(args):
    chemin, graine = args
    d = json.loads(Path(chemin).read_text())
    pieces = d.get("pieces") or []
    if len(pieces) < 2:
        cols = 1 + _K_OUT * CTX_T + 1 + REP_T
        z = np.zeros((0, cols), np.uint16)
        return z, z, 0
    rng = np.random.default_rng(graine)
    etapes_list = [questions_k(pieces, _VOC, _K_OUT)]
    for _ in range(_K_PERM):
        etapes_list.append(questions_k(melanger_etapes(pieces, rng), _VOC, _K_OUT))
    sous = extraire_sous(pieces)
    sous_list = []
    for sub in sous:
        sous_list.append(questions_k(sub, _VOC, _K_OUT))
        for _ in range(_K_PERM_SOUS):
            sous_list.append(questions_k(melanger_etapes(sub, rng), _VOC, _K_OUT))
    cols = 1 + _K_OUT * CTX_T + 1 + REP_T
    arr_e = np.concatenate(etapes_list) if etapes_list else np.zeros((0, cols), np.uint16)
    arr_s = np.concatenate(sous_list) if sous_list else np.zeros((0, cols), np.uint16)
    return arr_e, arr_s, len(sous)


def construire(jeu: Path, sortie: Path, k_perm: int = 4, k_perm_sous: int = 2, proc: int = 8) -> dict:
    t0 = time.time()
    mots = json.loads((jeu / "vocab.json").read_text())["mots"]
    idx = json.loads((ROOT / "data" / "omr" / "index.json").read_text())
    bh = sorted(s["num"] for s in idx if "brickheadz" in (s.get("theme") or "").lower())
    bh_test = set(sorted(bh, key=lambda s: hashlib.sha1(s.encode()).hexdigest())[:8])

    fichiers = sorted(SEQ.glob("*.json"))
    bh_set = set(bh) - bh_test - TEST_IMPOSE
    train_files = [(str(f), i + 1) for i, f in enumerate(fichiers) if _partie(f.stem, bh_test) == "train"]
    sortie.mkdir(parents=True, exist_ok=True)
    with Pool(proc, initializer=_init, initargs=(mots, k_perm, k_perm_sous, K_OUT)) as pool:
        res = pool.map(_traiter, train_files, chunksize=4)

    cols = 1 + K_OUT * CTX_T + 1 + REP_T
    arr_e = np.concatenate([r[0] for r in res]) if res else np.zeros((0, cols), np.uint16)
    arr_s = np.concatenate([r[1] for r in res]) if res else np.zeros((0, cols), np.uint16)
    n_sous = sum(r[2] for r in res)
    bh_chunks = [r[0] for (chemin, _), r in zip(train_files, res) if Path(chemin).stem.split("__")[0] in bh_set and len(r[0])]
    arr_bh = np.concatenate(bh_chunks) if bh_chunks else np.zeros((0, 1 + K_OUT * CTX_T + 1 + REP_T), np.uint16)
    np.save(sortie / "train_etapes.npy", arr_e)
    np.save(sortie / "train_sous.npy", arr_s)
    np.save(sortie / "train_bh.npy", arr_bh)
    stats = {
        "modeles_train": len(train_files),
        "modeles_bh_train": len(bh_chunks),
        "K": K_OUT,
        "k_perm_etapes": k_perm,
        "k_perm_sous": k_perm_sous,
        "questions_etapes": int(len(arr_e)),
        "sous_modeles": int(n_sous),
        "questions_sous": int(len(arr_s)),
        "questions_bh": int(len(arr_bh)),
        "secondes": round(time.time() - t0, 1),
    }
    (sortie / "stats_aug.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--jeu", default="data/copilote/jeu2")
    a.add_argument("--sortie", default="data/copilote/jeu2_aug")
    a.add_argument("--k-perm", type=int, default=4)
    a.add_argument("--k-perm-sous", type=int, default=2)
    a.add_argument("--proc", type=int, default=8)
    x = a.parse_args()
    print(json.dumps(construire(Path(x.jeu), Path(x.sortie), x.k_perm, x.k_perm_sous, x.proc),
                     ensure_ascii=False, indent=1))
