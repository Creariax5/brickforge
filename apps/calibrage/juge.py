"""Faire juger les mêmes paires par une IA, pour mesurer son accord avec les humains.

    .venv/bin/python -m calibrage.juge exporter --n 100 > paires.json
    (un agent juge chaque paire : il voit les deux images et la question, et répond a, b ou egal)
    .venv/bin/python -m calibrage.juge importer --juge sonnet-5.5-v1 votes.json

paires.json : [{question, texte, a, b, image_a, image_b}] (chemins d'images absolus)
votes.json  : [{question, a, b, choix, detail?}]

Pour une mesure honnête, le juge reçoit les images sous des noms neutres et dans un ordre tiré au sort ;
l'export s'en charge (les ids ne sont pas dans les noms de fichiers copiés).
"""
import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

from . import config, db, scoring


def exporter(n, dossier=None, rng=random):
    con = db.connecter()
    try:
        r = scoring.calculer(con)
        els = r["elements"]
        dossier = Path(dossier or (config.DOSSIER / "juge"))
        dossier.mkdir(parents=True, exist_ok=True)
        out = []
        for k, ((q, a, b), _) in enumerate(sorted(r["majorite"].items(), key=lambda kv: -kv[1][1])[:max(0, n)]):
            if q not in config.QUESTIONS or a not in els or b not in els:
                continue
            if rng.random() < 0.5:
                a, b = b, a
            sujet = els[a]["sujet"] or els[b]["sujet"] or ""
            fa, fb = dossier / f"p{k:04d}-1.png", dossier / f"p{k:04d}-2.png"
            shutil.copy(config.IMAGES / els[a]["image"], fa)
            shutil.copy(config.IMAGES / els[b]["image"], fb)
            out.append({"question": q, "texte": config.QUESTIONS[q]["texte"].format(sujet=sujet),
                        "a": a, "b": b, "image_a": str(fa), "image_b": str(fb)})
        return out
    finally:
        con.close()


def importer(juge, votes):
    with db.session() as con:
        for v in votes:
            con.execute("INSERT INTO votes_juge(juge, question, a, b, choix, detail, le) VALUES (?,?,?,?,?,?,?)",
                        (juge, v["question"], v["a"], v["b"], v["choix"], v.get("detail"), time.time()))
    print(f"{len(votes)} votes importés pour {juge}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("exporter"); e.add_argument("--n", type=int, default=100); e.add_argument("--dossier")
    i = sp.add_parser("importer"); i.add_argument("--juge", required=True); i.add_argument("fichier")
    a = p.parse_args()
    if a.cmd == "exporter":
        json.dump(exporter(a.n, a.dossier), sys.stdout, ensure_ascii=False, indent=1)
    else:
        importer(a.juge, json.loads(Path(a.fichier).read_text()))
