"""Copilote spatial, étape 2 : le jeu d'entraînement, à partir des séquences de donnees.py.

Une question = « voilà les pièces autour de l'endroit où l'on construit ; quelle pièce poser, et où l'accrocher ? ».
    contexte : K pièces déjà posées (les plus proches de la dernière posée, plus les dernières posées), chacune en
               6 jetons : pièce, couleur, x, y, z (relatifs à la dernière posée), orientation ;
    réponse  : 8 jetons : pièce, couleur, porteuse (n° de la pièce du contexte), son point, mon point, sens,
               rotation autour de l'axe, glissement le long de l'axe.
L'accroche est relative à la porteuse : elle ne change pas quand on tourne le modèle ; les positions du contexte, si.
On tourne donc chaque question d'un quart de tour au hasard pendant l'entraînement (tables de correspondance des
jetons X, Z et O dans vocab.json), sans rien stocker de plus.
On retire les « fausses pièces » : primitives LDraw (dossier p/), segments de câbles et de tuyaux souples (titre en
« ~ », LSynth). Une pièce accrochée sur l'une d'elles devient une pièce sans accroche (contexte seulement).
Ordre des jetons : pièce et couleur d'abord. Le même modèle répond donc aussi à « où poser CETTE pièce ? » : on lui
impose la pièce et la couleur, il donne l'accroche (c'est l'usage depuis l'Atelier).

Séparation par set (jamais une question d'un set de test dans l'entraînement) ; 8 BrickHeadz toujours en test.

    .venv/bin/python -m copilote.jeu            # → data/copilote/jeu_nouveau/{train,val,test}.npy, vocab.json
    .venv/bin/python -m copilote.jeu --sortie data/copilote/jeu3
Défaut volontairement neuf : data/copilote/jeu (vocabulaire de run2, 6 champs, lu par le builder) n'est pas écrasé.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from brickforge.racine import RACINE

from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from atelier import geom
from brickforge.ldlib import _find

ROOT = RACINE
SEQ = ROOT / "data" / "copilote" / "sequences"
JEU = ROOT / "data" / "copilote" / "jeu_nouveau"     # jamais data/copilote/jeu (run2) par défaut
K = 96                 # pièces de contexte (les variantes à 48 prennent les 48 premières : même ordre)
RECENTES = 8           # dont les dernières posées, toujours
PORTEE = 32            # positions relatives bornées à ± 32 tenons / ± 48 plates
CTX_T, REP_T = 7, 8     # contexte : pièce, couleur, x, y, z, orientation, porteuse (n° dans le contexte)
SNAPS_MAX = 192         # points d'accroche décrits par leur géométrie (variante « points géométriques »)
GENRES = ["creux", "tenon", "barre", "clip"]
DIRS = ["haut", "bas", "avant", "arrière", "gauche", "droite"]
ORIENTS = [f"{h}/{a}" for h in DIRS for a in DIRS if {h, a} not in ({"haut", "bas"}, {"avant", "arrière"}, {"gauche", "droite"}) and h != a]
ROT_FINE = 5           # rotations libres : par pas de 5°
GLISSE_PAS = 0.05      # glissement : par pas de 0,05 tenon, ± 4 tenons


class Vocab:
    def __init__(self, pieces, couleurs, points):
        self.mots = ["<pad>", "<bos>", "<sep>", "<inconnu>"]
        self.mots += [f"P:{p}" for p in pieces] + [f"C:{c}" for c in couleurs]
        self.mots += [f"X:{v}" for v in range(-2 * PORTEE, 2 * PORTEE + 1)]          # demi-tenons
        self.mots += [f"Y:{v}" for v in range(-48, 49)]                               # plates
        self.mots += [f"Z:{v}" for v in range(-2 * PORTEE, 2 * PORTEE + 1)]
        self.mots += [f"O:{o}" for o in ORIENTS] + ["O:autre"]
        self.mots += [f"S:{i}" for i in range(K)] + [f"N:{n}" for n in points]
        self.mots += ["D:+", "D:-"] + [f"R:{r}" for r in range(0, 360, ROT_FINE)]
        self.mots += [f"G:{g}" for g in range(-80, 81)]
        self.id = {m: i for i, m in enumerate(self.mots)}

    def __call__(self, m):
        return self.id.get(m, 3)

    def save(self, path):
        path.write_text(json.dumps({"mots": self.mots, "K": K, "CTX_T": CTX_T, "REP_T": REP_T}, ensure_ascii=False))


@lru_cache(maxsize=None)
def vraie_piece(p: str) -> bool:
    f = _find(p + ".dat")
    if f is None or "/p/" in str(f).replace("\\", "/") or "_-_ls" in p:
        return False
    return not geom.part_title(p).startswith("~")


def _orient(p) -> str:
    if "R" in p or p["haut"].startswith("~") or p["avant"].startswith("~"):
        return "O:autre"
    return f"O:{p['haut']}/{p['avant']}"


def tables_quart(voc: "Vocab") -> dict:
    """Pour l'augmentation : jeton → jeton après un quart de tour autour de la verticale (x, z) → (−z, x)."""
    T = np.arange(len(voc.mots))
    TX, TZ = T.copy(), T.copy()                      # X:v → Z:v (z' = x) ; Z:v → X:−v (x' = −z)
    for v in range(-2 * PORTEE, 2 * PORTEE + 1):
        TX[voc(f"X:{v}")] = voc(f"Z:{v}")
        TZ[voc(f"Z:{v}")] = voc(f"X:{-v}")
    tour = {"avant": "droite", "droite": "arrière", "arrière": "gauche", "gauche": "avant"}
    for o in ORIENTS:
        h, a = o.split("/")
        T[voc(f"O:{o}")] = voc(f"O:{tour.get(h, h)}/{tour.get(a, a)}")
    return {"X": TX.tolist(), "Z": TZ.tolist(), "O": T.tolist()}


def questions(d: dict, voc: Vocab):
    """Les questions d'une séquence (tableau uint16), et le nombre de porteuses restées hors du contexte."""
    P = [p for p in d["pieces"] if vraie_piece(p["piece"])]
    n = len(P)
    if n < 2:
        return np.zeros((0, 1 + K * CTX_T + 1 + REP_T), np.uint16), 0
    idx = {p["id"]: i for i, p in enumerate(P)}
    xyz = np.array([[p["x"], p["k"], p["z"]] for p in P], float)
    pos = xyz * np.array([1.0, 0.4, 1.0])                      # en tenons (1 plate = 0,4 tenon)
    tP = np.array([voc(f"P:{p['piece']}") for p in P])
    tC = np.array([voc(f"C:{p['couleur']}") for p in P])
    tO = np.array([voc(_orient(p)) for p in P])
    PAR = [idx.get(p["accroche"]["sur"], -1) if "accroche" in p else -1 for p in P]
    x0, y0, z0 = voc("X:0"), voc("Y:0"), voc("Z:0")
    rows, hors = [], 0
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
            hors += 1
            continue
        dlt = xyz[ctx] - xyz[i - 1]
        row = np.zeros(1 + K * CTX_T + 1 + REP_T, np.int64)
        row[0] = voc("<bos>")
        c = row[1:1 + K * CTX_T].reshape(K, CTX_T)
        L = len(ctx)
        c[:L, 0], c[:L, 1], c[:L, 5] = tP[ctx], tC[ctx], tO[ctx]
        rang = {int(q): s for s, q in enumerate(ctx)}
        for s, q in enumerate(ctx):                                # les liens du graphe à l'intérieur du contexte
            pq = PAR[q]
            if pq >= 0 and pq in rang:
                c[s, 6] = voc(f"S:{rang[pq]}")
        c[:L, 2] = x0 + np.clip(np.round(dlt[:, 0] * 2), -2 * PORTEE, 2 * PORTEE).astype(int)
        c[:L, 3] = y0 + np.clip(np.round(dlt[:, 1]), -48, 48).astype(int)
        c[:L, 4] = z0 + np.clip(np.round(dlt[:, 2] * 2), -2 * PORTEE, 2 * PORTEE).astype(int)
        row[1 + K * CTX_T] = voc("<sep>")
        rot = int(round(a["rot"] / ROT_FINE) * ROT_FINE) % 360
        row[-REP_T:] = [tP[i], tC[i], voc(f"S:{int(w[0])}"), voc(f"N:{a['point']}"), voc(f"N:{a['mon']}"),
                        voc("D:+" if a["sens"] > 0 else "D:-"), voc(f"R:{rot}"),
                        voc(f"G:{int(np.clip(round(a['glisse'] / GLISSE_PAS), -80, 80))}")]
        rows.append(row)
    return (np.array(rows, np.uint16) if rows else np.zeros((0, 1 + K * CTX_T + 1 + REP_T), np.uint16)), hors


_VOC = None


def _init(voc):
    global _VOC
    _VOC = voc


def _q(f):
    return questions(json.loads(Path(f).read_text()), _VOC)


TEST_IMPOSE = {"41624-1"}     # le Mickey de la note 24 : jamais en entraînement ni en validation


def _partie(fichier: str, bh_test: set) -> str:
    s = fichier.split("__")[0]
    if s in bh_test or s in TEST_IMPOSE:
        return "test"
    h = int(hashlib.sha1(s.encode()).hexdigest(), 16) % 100
    return "test" if h < 4 else "val" if h < 8 else "train"


def tables_points(voc: Vocab) -> dict:
    """Pour chaque jeton pièce : ses points d'accroche (jeton N:…) et leur géométrie (position/20, axe, genre, type)."""
    from atelier.engine import named_snaps
    V = len(voc.mots)
    tok = np.zeros((V, SNAPS_MAX), np.int32)
    geo = np.zeros((V, SNAPS_MAX, 12), np.float32)
    complet = np.zeros(V, bool)
    for m in voc.mots:
        if not m.startswith("P:"):
            continue
        i = voc(m)
        try:
            sn = named_snaps(m[2:])
        except Exception:  # noqa: BLE001
            continue
        complet[i] = 0 < len(sn) <= SNAPS_MAX
        for j, s in enumerate(sn[:SNAPS_MAX]):
            mot_n = f"N:{s['name']}"
            if mot_n not in voc.id:
                continue
            tok[i, j] = voc.id[mot_n]
            a = s["axis"] / (np.linalg.norm(s["axis"]) or 1)
            g = [0.0] * 5
            g[GENRES.index(s["kind"]) if s["kind"] in GENRES else 4] = 1.0
            geo[i, j] = [*(s["pos"] / 20.0), *a, 1.0 if s["g"] == "M" else -1.0, *g]
    return {"tok": tok, "geo": geo, "complet": complet}


def construire(maxi: int | None = None, proc: int = 10, sortie: Path = JEU) -> dict:
    JEU = Path(sortie)
    fichiers = sorted(SEQ.glob("*.json"))[:maxi]
    idx = json.loads((ROOT / "data" / "omr" / "index.json").read_text())
    bh = sorted(s["num"] for s in idx if "brickheadz" in (s.get("theme") or "").lower())
    bh_test = set(sorted(bh, key=lambda s: hashlib.sha1(s.encode()).hexdigest())[:8])
    seqs = {f.stem: json.loads(f.read_text()) for f in fichiers}
    seqs = {n: d for n, d in seqs.items() if d.get("pieces")}
    parties = {n: _partie(n, bh_test) for n in seqs}
    # vocabulaire appris sur l'entraînement seulement (une pièce jamais vue = <inconnu>)
    pieces, couleurs, points = Counter(), Counter(), Counter()
    for n, d in seqs.items():
        if parties[n] != "train":
            continue
        for p in d["pieces"]:
            if not vraie_piece(p["piece"]):
                continue
            pieces[p["piece"]] += 1
            couleurs[p["couleur"]] += 1
            if "accroche" in p:
                points[p["accroche"]["point"]] += 1
                points[p["accroche"]["mon"]] += 1
    voc = Vocab([p for p, c in pieces.most_common() if c >= 2], [c for c, _ in couleurs.most_common()],
                [p for p, _ in points.most_common()])
    JEU.mkdir(parents=True, exist_ok=True)
    voc.save(JEU / "vocab.json")
    (JEU / "quart.json").write_text(json.dumps(tables_quart(voc)))
    np.savez_compressed(JEU / "points.npz", **tables_points(voc))
    stats = {"sets_test_brickheadz": sorted(bh_test), "test_impose": sorted(TEST_IMPOSE), "vocab": len(voc.mots)}
    noms = {f.stem: str(f) for f in fichiers}
    with Pool(proc, initializer=_init, initargs=(voc,)) as pool:
        for part in ("train", "val", "test"):
            liste = [noms[n] for n in seqs if parties[n] == part]
            res = pool.map(_q, liste, chunksize=2)
            arr = np.concatenate([r[0] for r in res]) if res else np.zeros((0, 1 + K * CTX_T + 1 + REP_T), np.uint16)
            np.save(JEU / f"{part}.npy", arr)
            stats[part] = {"modeles": len(liste), "questions": len(arr), "porteuse_hors_contexte": sum(r[1] for r in res)}
    (JEU / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--max", type=int)
    a.add_argument("--sortie", default=str(JEU), help="dossier du jeu (défaut : data/copilote/jeu_nouveau)")
    x = a.parse_args()
    print(json.dumps(construire(x.max, sortie=Path(x.sortie)), ensure_ascii=False, indent=1))
