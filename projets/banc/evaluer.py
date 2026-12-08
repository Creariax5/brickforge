"""Banc d'essai : juge un modèle (.ldr / .mpd) avec les deux contrôleurs, BrickNet/BrickAgent et notre buildcheck.

    source scripts/brickagent_env.sh && .venv/bin/python -m banc.evaluer data/comparaison/*/*/model.*

Pour chaque fichier : pièces, pièces inconnues de BrickNet, blocs reliés, paires en collision, blocs qui tombent sous
gravité (simulation pybullet de BrickAgent), puis le verdict de buildcheck (pièces qui volent, collisions).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


def _feuilles(texte: str) -> list[tuple[str, np.ndarray, str]]:
    """(couleur, pose 4x4, pièce) de chaque pièce, sous-modèles dépliés ; une pièce non officielle intégrée reste entière."""
    fichiers, nom, tete = {}, None, []
    for ligne in texte.splitlines():
        if ligne.startswith("0 FILE "):
            nom = ligne[7:].strip().lower()
            fichiers.setdefault(nom, [])
            fichiers.setdefault("", fichiers[nom])
        elif ligne.strip() != "0 NOFILE":
            (fichiers.setdefault(nom, []) if nom else tete).append(ligne)
    fichiers = fichiers or {"": tete}

    def deplier(nom, pose, couleur, au_dessus):
        out = []
        for ch in (l.split() for l in fichiers[nom]):
            if len(ch) < 15 or ch[0] != "1":
                continue
            v = np.array(ch[2:14], dtype=float)
            local = np.eye(4)
            local[:3, 3], local[:3, :3] = v[:3], v[3:].reshape(3, 3)
            enfant, c = " ".join(ch[14:]), couleur if ch[1] == "16" else ch[1]
            if enfant.lower() in fichiers and enfant.lower() not in au_dessus and not enfant.lower().endswith(".dat"):
                out += deplier(enfant.lower(), pose @ local, c, (*au_dessus, nom))
            else:
                out.append((c, pose @ local, enfant))
        return out
    return deplier("", np.eye(4), "16", ())


def evaluer(chemin: Path) -> dict:
    from bricknet.collision import colliding_pairs
    from bricknet.data import load_aliases, load_catalog
    from bricknet.graph import parse_ldr
    from brickagent.model import Placed
    from brickagent.physics import _simulate

    cat = load_catalog()
    aliases = load_aliases()
    feuilles = _feuilles(chemin.read_text(errors="replace"))
    tiges, poses_bn = [], []
    for _, mat, p in feuilles:
        t = re.sub(r"\.dat$", "", p.lower().replace("\\", "/").split("/")[-1])
        m_bn = mat
        if t not in cat.stem_to_id and t in aliases:
            t, wrap = aliases[t]
            m_bn = mat @ wrap
        tiges.append(t)
        poses_bn.append(m_bn)
    connues = [i for i, t in enumerate(tiges) if t in cat.stem_to_id]
    r = {"fichier": str(chemin), "pieces": len(feuilles), "inconnues_bricknet": sorted({tiges[i] for i in range(len(tiges)) if i not in set(connues)})}
    lignes = [" ".join(["1", feuilles[i][0], *[f"{x:.6f}" for x in [*poses_bn[i][:3, 3], *poses_bn[i][:3, :3].ravel()]], tiges[i] + ".dat"]) for i in connues]
    g = parse_ldr("0 x\n" + "\n".join(lignes) + "\n")
    r["blocs"] = len(g.components)
    r["collisions_bricknet"] = len(colliding_pairs(g.part_ids, g.transforms) or [])
    placees = [Placed(tiges[i], int(feuilles[i][0]) if feuilles[i][0].isdigit() else 16,
                      tuple(poses_bn[i][:3, :3].ravel()), tuple(poses_bn[i][:3, 3]), (str(i),)) for i in connues]
    try:
        mouv, *_ = _simulate(placees, g.components, max_displacement=3.0)
        r["blocs_qui_tombent"] = int((mouv > 3.0).sum())
    except Exception as e:  # pièce sans forme de collision, etc.
        r["blocs_qui_tombent"] = f"non simulé : {e}"[:120]
    from brickforge import buildcheck
    bc = buildcheck.check([{"part": p.lower() if p.lower().endswith(".dat") else p.lower() + ".dat", "color": c,
                            "m": [*m[:3, 3].tolist(), *m[:3, :3].ravel().tolist()]} for c, m, p in feuilles])
    r["buildcheck"] = {"ok": bc["ok"], "volent": len(bc["floating"]), "collisions": len(bc["collisions"]), "sans_accroche": bc["no_snap"][:8]}
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fichiers", nargs="+", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    res = []
    for f in a.fichiers:
        try:
            res.append(evaluer(f))
        except Exception as e:
            res.append({"fichier": str(f), "erreur": repr(e)[:300]})
        print(json.dumps(res[-1], ensure_ascii=False), flush=True)
    if a.json:
        a.json.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return 1 if any("erreur" in r for r in res) else 0


if __name__ == "__main__":
    sys.exit(main())
