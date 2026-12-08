"""Vérifie la chaîne sans humains : des calibreurs simulés, avec un « vrai » score caché par modèle.

    .venv/bin/python -m calibrage.simuler --calibreurs 6 --votes 300

Chaque calibreur simulé suit le modèle de Bradley-Terry avec du bruit. L'un d'eux répond au hasard,
pour vérifier qu'il est repéré et que son poids baisse. Travaille sur une copie de la base (dossier
temporaire), jamais sur les vrais votes.
"""
import argparse
import math
import random
import shutil
import sqlite3
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calibreurs", type=int, default=6)
    p.add_argument("--votes", type=int, default=300)
    p.add_argument("--graine", type=int, default=1)
    a = p.parse_args()
    rng = random.Random(a.graine)

    from . import config
    tmp = Path(tempfile.mkdtemp())
    con = None
    try:
        if config.BASE.exists():
            src = sqlite3.connect(config.BASE)
            dst = sqlite3.connect(tmp / "calibrage.sqlite")
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
        config.DOSSIER, config.BASE, config.IMAGES = tmp, tmp / "calibrage.sqlite", tmp / "images"
        from . import db, scheduler, scoring

        con = db.connecter()
        con.execute("DELETE FROM votes")
        con.execute("DELETE FROM calibreurs")
        els = [dict(r) for r in con.execute("SELECT * FROM elements WHERE actif=1")]
        vrai = {}
        for e in els:  # officielles > nos modèles > abîmés, avec de la dispersion
            base = {"officielle": 1.5, "notre": 0.0, "abime": -1.0}.get(e["type"], 0)
            vrai[e["id"]] = base + rng.gauss(0, 0.6)
        cals = [db.nouveau_calibreur(con, f"simu{i}") for i in range(a.calibreurs)]
        hasard = cals[-1]
        cache = scoring.Cache()
        import time
        for c in cals:
            for _ in range(a.votes):
                etat = cache.obtenir(con)
                pr = scheduler.prochaine(con, c, etat, rng)
                if not pr:
                    break
                if c == hasard:
                    choix = rng.choice("ab")
                else:
                    d = vrai[pr["a"]] - vrai[pr["b"]]
                    pa = 1 / (1 + math.exp(-d * 1.2))
                    choix = "egal" if abs(d) < 0.08 and rng.random() < 0.5 else ("a" if rng.random() < pa else "b")
                con.execute("INSERT INTO votes(calibreur, question, a, b, choix, temps_ms, controle, trop_rapide, le, vue) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (c, pr["question"], pr["a"], pr["b"], choix, 1500, pr["controle"], 0, time.time(), pr["vue"]))
        con.commit()
        r = scoring.calculer(con)
        sc = r["scores"]["beaute"]
        ids = [i for i in sc if i in vrai]
        def rangs(vals):
            ordre = sorted(range(len(vals)), key=lambda k: vals[k])
            rg = [0] * len(vals)
            for pos, k in enumerate(ordre):
                rg[k] = pos
            return rg
        x, y = rangs([vrai[i] for i in ids]), rangs([sc[i][0] for i in ids])
        n = len(ids)
        rho = 1 - 6 * sum((xi - yi) ** 2 for xi, yi in zip(x, y)) / (n * (n * n - 1)) if n > 2 else float("nan")
        print(f"modèles : {n} · votes : {r['nb_votes']} · corrélation de rang (vrai / estimé, beauté) : {rho:.3f}")
        print(f"accord entre humains simulés : {r['inter_humains']}")
        for c, q in r["calibreurs"].items():
            nom = "HASARD" if c == hasard else c[:6]
            print(f"  {nom:8s} votes={q['votes']:4d} cohérence={q['coherence']} or={q['or']} majorité={q['accord_majorite']} poids={q['poids']}")
    finally:
        if con is not None:
            con.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
