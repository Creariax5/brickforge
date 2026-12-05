"""Copilote spatial, étape 1 : les données.

Tous les sets officiels modélisés en LDraw (OMR, library.ldraw.org/omr, licence CCAL 2.0), traduits dans le langage de
l'Atelier. Pour chaque pièce, dans l'ordre de la notice : sa référence, sa couleur et surtout son ACCROCHE sur une
pièce déjà posée (« son F1 sur p17.M3, tournée de 90°, glissée de 0,5 tenon ») : pas de grille, une charnière inclinée
ou une patte en biais s'écrivent comme le reste, et la pose se reconstruit exactement (même calcul que attach). En
information seulement : sa place sur la grille et son
orientation (où pointent son haut et son avant ; matrice exacte R si elle n'est pas droite). La place est celle de
l'origine LDraw de la pièce (en général le centre du dessus du corps, à la base des tenons) : x, z en tenons, k en
plates, dans le repère du modèle (grille recalée, pièce la plus basse à k = 0). C'est sans perte et exact pour toutes
les pièces, rondes comprises ; l'Atelier passe de l'un à l'autre (coin bas du corps) par la boîte de la pièce.

    .venv/bin/python -m brickforge.copilote.donnees telecharger      # les .mpd manquants (une fois, poli : 1 s par set)
    .venv/bin/python -m brickforge.copilote.donnees inventaire       # séquences + chiffres

Sorties (hors dépôt) : data/copilote/sequences/<fichier>.json et data/copilote/inventaire.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from brickforge import omr
from brickforge.atelier import geom
from brickforge.atelier.engine import named_snaps
from brickforge.buildcheck import _match

ROOT = Path(__file__).resolve().parents[2]
OMR = ROOT / "data" / "omr"
SORTIE = ROOT / "data" / "copilote"


def telecharger(maxi: int | None = None) -> None:
    from app import explorer
    sets = [s for s in explorer.index() if s.get("id")]
    erreurs, faits = [], 0
    for n, s in enumerate(sets[:maxi]):
        d = explorer._dir(s["num"])
        if d.exists() and any(d.glob("*.mpd")):
            continue
        try:
            explorer.ensure_set(s["num"])
            faits += 1
        except Exception as e:  # noqa: BLE001
            erreurs.append((s["num"], str(e)[:120]))
        if n % 25 == 0:
            print(f"{n}/{len(sets)} ; téléchargés : {faits} ; erreurs : {len(erreurs)}", flush=True)
        time.sleep(1.0)
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "erreurs_telechargement.json").write_text(json.dumps(erreurs, ensure_ascii=False, indent=1))
    print(f"fini : {faits} sets téléchargés, {len(erreurs)} erreurs", flush=True)


def _frac_mode(v: np.ndarray, pas: float) -> float:
    """Décalage le plus fréquent de la grille du modèle (certains modèles ne sont pas centrés sur un tenon)."""
    f = np.round(np.mod(v, pas), 2) % pas
    return Counter(f.tolist()).most_common(1)[0][0] if len(f) else 0.0


def _angle(Rs: np.ndarray, a: np.ndarray) -> float:
    u = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(a, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = Rs @ u
    return float(np.degrees(np.arctan2(np.cross(u, v) @ a, u @ v)))


def _pose_depuis(T_pos, T_ax, s, sign, spin, glisse):
    """La pose (R, t) d'une pièce dont le point s est accroché sur un point (T_pos, T_ax) : même calcul que l'Atelier."""
    R0 = geom.align(s["axis"], sign * T_ax)
    R = geom.rot_axis(T_ax, spin) @ R0
    return R, T_pos - R @ s["pos"] + T_ax * glisse * 20.0


VERSION = 2          # 2 : accroches dans le repère de la porteuse


def accroches(parts: list[dict]) -> list[dict | None]:
    """Pour chaque pièce, dans l'ordre : son accroche sur une pièce déjà posée, ou None.
    {"sur": indice de la pièce porteuse, "point": son point (« M3 »), "mon": point de la pièce (« F1 »), "sens": ±1,
     "rot": rotation autour de l'axe (degrés), "glisse": glissement le long de l'axe (tenons), "liens": nombre de
     points reliés aux pièces déjà posées, "erreur": écart entre la pose reconstruite et la vraie (LDU)}.
    La porteuse choisie est la pièce déjà posée qui partage le plus de points avec elle (la plus récente à égalité).
    Tout est exprimé dans le repère de la porteuse : tourner le modèle entier ne change aucune accroche."""
    ws = []                                   # (pièce, point nommé, position monde, axe monde)
    for i, p in enumerate(parts):
        R, t = geom.Rt(p["m"])
        for s in named_snaps(p["part"]):
            a = R @ s["axis"]
            ws.append((i, s, R @ s["pos"] + t, a / (np.linalg.norm(a) or 1)))
    out: list[dict | None] = [None] * len(parts)
    if not ws:
        return out
    P = np.array([w[2] for w in ws])
    AX = np.array([w[3] for w in ws])
    G = np.array([w[1]["g"] == "M" for w in ws])
    L = np.array([w[1]["raw"]["len"] for w in ws])
    OWN = np.array([w[0] for w in ws])
    tree = cKDTree(P)
    reach = max(w[1]["raw"]["len"] for w in ws) * 2 + 2
    par_piece: dict[int, list[int]] = {}
    for n, w in enumerate(ws):
        par_piece.setdefault(w[0], []).append(n)
    for i, p in enumerate(parts):
        liens = []
        for n in par_piece.get(i, []):
            _, s, x, a = ws[n]
            near = np.array(tree.query_ball_point(x, reach), dtype=int)
            if not len(near):
                continue
            # tri grossier vectorisé avant le contrôle exact : pièce déjà posée, genre opposé, axes alignés, à portée
            ok = ((OWN[near] < i) & (G[near] != (s["g"] == "M")) & (np.abs(AX[near] @ a) >= 0.9)
                  & (np.linalg.norm(P[near] - x, axis=1) <= L[near] + s["raw"]["len"] + 3))
            for m in near[ok]:
                j, sj, xj, aj = ws[m]
                if _match(xj, aj, sj["raw"], x, a, s["raw"]):
                    liens.append((j, sj, xj, aj, s))
        if not liens:
            continue
        compte: dict[int, int] = {}
        for l in liens:
            compte[l[0]] = compte.get(l[0], 0) + 1
        j = max(compte, key=lambda q: (compte[q], q))
        # tout dans le repère de la porteuse : l'accroche ne dépend plus de l'orientation du modèle dans le monde
        Rw, tw = geom.Rt(p["m"])
        Rp, tp = geom.Rt(parts[j]["m"])
        R, t = Rp.T @ Rw, Rp.T @ (tw - tp)
        best = None
        for _, sj, xj, aj, s in (l for l in liens if l[0] == j):
            xj, aj = Rp.T @ (xj - tp), Rp.T @ aj
            sign = 1.0 if (R @ s["axis"]) @ aj > 0 else -1.0
            R0 = geom.align(s["axis"], sign * aj)
            spin = _angle(R @ R0.T, aj)
            if abs(spin - round(spin / 90) * 90) < 0.05:
                spin = float(round(spin / 90) * 90 % 360)
            glisse = float((R @ s["pos"] + t - xj) @ aj / 20.0)
            glisse = 0.0 if abs(glisse) < 0.005 else round(glisse, 3)
            R2, t2 = _pose_depuis(xj, aj, s, sign, spin, glisse)
            err = float(np.abs(t2 - t).max() + np.abs(R2 - R).max() * 20)
            cand = {"sur": j, "point": sj["name"], "mon": s["name"], "sens": int(sign), "rot": round(spin, 2),
                    "glisse": glisse, "liens": len(liens), "erreur": round(err, 2)}
            if best is None or err < best["erreur"]:
                best = cand
            if err < 0.1:
                break
        out[i] = best
    return out


def traduire(mpd: Path) -> dict:
    main, files = omr.parse_mpd(mpd)
    tout = omr.flatten(main, files)
    inconnues = Counter(p["part"] for p in tout if not geom.ldraw_exists(p["part"]))
    parts = [p for p in tout if geom.ldraw_exists(p["part"])]
    acc = accroches(parts)
    seq = []
    for i, p in enumerate(parts):
        R, t = geom.Rt(p["m"])
        o = geom.orient_names(R)
        s = {"id": f"p{i + 1}", "piece": p["part"], "couleur": p["color"], "etape": p["step"], "sous": p["sub"],
             "x": t[0] / geom.STUD, "z": t[2] / geom.STUD, "k": -t[1] / geom.PLATE, "haut": o["haut"], "avant": o["avant"]}
        if o["haut"].startswith("~") or o["avant"].startswith("~"):
            s["R"] = [round(v, 4) for v in R.ravel()]          # orientation hors des 24 droites : matrice exacte
        a = acc[i]
        if a is not None:
            s["accroche"] = {"sur": f"p{a['sur'] + 1}", **{k: a[k] for k in ("point", "mon", "sens", "rot", "glisse", "liens", "erreur")}}
        seq.append(s)
    if seq:
        # position (information, pas la cible) : repère du modèle, grille recalée, pièce la plus basse à k = 0
        for c, pas in (("x", 0.5), ("z", 0.5)):
            dec = _frac_mode(np.array([s[c] for s in seq]), pas)
            for s in seq:
                s[c] -= dec
        k0 = min(s["k"] for s in seq)
        dk = _frac_mode(np.array([s["k"] - k0 for s in seq]), 1.0)
        for s in seq:
            s["k"] -= k0 + dk
            for c in ("x", "z", "k"):
                s[c] = geom.r2(s[c])
    return {"version": VERSION, "fichier": mpd.stem, "set": mpd.parent.name, "pieces": seq, "inconnues": dict(inconnues),
            "etapes": max((s["etape"] for s in seq), default=-1) + 1}


def _un(mpd: Path):
    js = SORTIE / "sequences" / f"{mpd.parent.name}__{mpd.stem}.json"
    try:
        d = json.loads(js.read_text()) if js.exists() and js.stat().st_mtime >= mpd.stat().st_mtime else None
        if d is None or d.get("version") != VERSION:                       # sinon déjà traduit : relance rapide
            d = traduire(mpd)
            js.write_text(json.dumps(d, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        return {"fichier": mpd.stem, "erreur": str(e)[:200]}
    seq = d["pieces"]
    sur_grille = sum(1 for s in seq if not (s["x"] % 0.5 or s["z"] % 0.5 or s["k"] % 1))
    fine = sum(1 for s in seq if all(abs(v - round(v)) < 0.02 for v in (s["x"] * 10, s["z"] * 10, s["k"] * 4)))
    hors_grille = len(seq) - fine
    hors_axes = sum(1 for s in seq if s["haut"].startswith("~") or s["avant"].startswith("~"))
    acc = [s["accroche"] for s in seq if "accroche" in s]
    return {"fichier": mpd.stem, "set": d["set"], "poses": len(seq), "etapes": d["etapes"],
            "accrochees": len(acc), "exactes": sum(a["erreur"] < 0.1 for a in acc),
            "rot_libre": sum(a["rot"] % 90 != 0 for a in acc), "glisse": sum(a["glisse"] != 0 for a in acc),
            "sans_accroche": Counter(s["piece"] for s in seq if "accroche" not in s), "sur_grille": sur_grille,
            "grille_fine": fine - sur_grille, "hors_grille": hors_grille,
            "hors_axes": hors_axes, "inconnues": sum(d["inconnues"].values()),
            "refs": Counter(s["piece"] for s in seq), "couleurs": Counter(s["couleur"] for s in seq)}


def inventaire(proc: int = 8) -> dict:
    (SORTIE / "sequences").mkdir(parents=True, exist_ok=True)
    mpds = sorted(OMR.rglob("*.mpd"))
    with Pool(proc) as pool:
        res = pool.map(_un, mpds, chunksize=4)
    ok = [r for r in res if "erreur" not in r]
    refs, coul, sans = Counter(), Counter(), Counter()
    for r in ok:
        refs.update(r.pop("refs"))
        coul.update(r.pop("couleurs"))
        sans.update(r.pop("sans_accroche"))
    poses = sum(r["poses"] for r in ok)
    tailles = sorted(r["poses"] for r in ok)
    out = {
        "fichiers": len(mpds), "modeles_lus": len(ok), "erreurs": [r for r in res if "erreur" in r][:50],
        "sets": len({r["set"] for r in ok}), "poses": poses, "etapes": sum(r["etapes"] for r in ok),
        "pieces_differentes": len(refs), "couleurs": len(coul),
        "pieces_vues_1_fois": sum(1 for n in refs.values() if n == 1),
        "pieces_couvrant_90pc": next(i + 1 for i, c in enumerate(np.cumsum(sorted(refs.values(), reverse=True)))
                                     if c >= 0.9 * poses) if poses else 0,
        "accrochees": sum(r["accrochees"] for r in ok), "exactes": sum(r["exactes"] for r in ok),
        "rot_libre": sum(r["rot_libre"] for r in ok), "glisse": sum(r["glisse"] for r in ok),
        "top_sans_accroche": [[p, geom.part_title(p), n] for p, n in sans.most_common(20)],
        "sur_grille": sum(r["sur_grille"] for r in ok), "grille_fine": sum(r["grille_fine"] for r in ok),
        "hors_grille": sum(r["hors_grille"] for r in ok), "hors_axes": sum(r["hors_axes"] for r in ok),
        "inconnues": sum(r["inconnues"] for r in ok),
        "taille_modele": {"min": tailles[0], "mediane": tailles[len(tailles) // 2], "max": tailles[-1]} if tailles else {},
        "top_pieces": [[p, geom.part_title(p), n] for p, n in refs.most_common(30)],
        "modeles": ok,
    }
    (SORTIE / "inventaire.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("commande", choices=["telecharger", "inventaire"])
    a.add_argument("--max", type=int)
    a.add_argument("--proc", type=int, default=8)
    x = a.parse_args()
    if x.commande == "telecharger":
        telecharger(x.max)
    else:
        out = inventaire(x.proc)
        json.dump({k: v for k, v in out.items() if k != "modeles"}, sys.stdout, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
