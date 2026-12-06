"""Ajouter des modèles à juger, en local (sans passer par le serveur).

    .venv/bin/python -m calibrage.ajouter manifeste.json
    .venv/bin/python -m calibrage.ajouter --desactiver off-41624-1-0

manifeste.json : liste de {id, fichier, type, sujet?, parent?, meta?, famille?}
  type   : officielle | notre | abime | autre
  famille: brickheadz (défaut) | objets | … ; une paire ne réunit que des modèles de la même famille
  sujet  : nom affiché dans la question de ressemblance ; seuls les modèles de même sujet sont comparés
  parent : pour un « abime », l'id du modèle d'origine (sert aux contrôles « or »)

Chaque image est normalisée : fond blanc, cadrée sur le modèle, carrée, 600 px. Ainsi la taille de l'image
ou la marge ne trahit pas l'origine d'un modèle. Un modèle déjà présent (même id) est mis à jour ; ses votes
restent. Les nouveaux modèles sont proposés en priorité, puisqu'ils ont le moins de comparaisons.
"""
import argparse
import json
import os
import re
from pathlib import Path

from . import config, db

TAILLE = 600


def normaliser(src: Path, dst: Path, masque_haut_gauche=True):
    import cv2  # importés ici : --desactiver doit marcher sur le serveur, qui n'a pas OpenCV
    import numpy as np
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"image illisible : {src}")
    if img.ndim == 3 and img.shape[2] == 4:  # transparence -> blanc
        a = img[:, :, 3:4] / 255.0
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    travail = img.copy()
    travail[:6, :] = 255; travail[-6:, :] = 255; travail[:, :6] = 255; travail[:, -6:] = 255  # cadre du rendu
    if masque_haut_gauche:  # l'étiquette de vue du rendu de l'Atelier (« 3/4 ») ne doit pas compter
        travail[:28, :90] = 255
    fond = np.all(travail > 245, axis=2)
    ys, xs = np.where(~fond)
    if len(xs):
        img = travail[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape[:2]
    cote = int(max(h, w) * 1.08)
    carre = np.full((cote, cote, 3), 255, np.uint8)
    y0, x0 = (cote - h) // 2, (cote - w) // 2
    carre[y0:y0 + h, x0:x0 + w] = img
    cv2.imwrite(str(dst), cv2.resize(carre, (TAILLE, TAILLE), interpolation=cv2.INTER_AREA))


DIFF_MIN = 0.005  # une version abîmée doit changer au moins 0,5 % des pixels, sinon le contrôle « or » ne mesure rien


def difference(a: Path, b: Path):
    """Part des pixels qui changent visiblement entre deux images normalisées (None si l'une manque)."""
    import cv2
    import numpy as np
    ia, ib = cv2.imread(str(a)), cv2.imread(str(b))
    if ia is None or ib is None or ia.shape != ib.shape:
        return None
    return float((np.abs(ia.astype(int) - ib.astype(int)).sum(axis=2) > 60).mean())


def ajouter(manifeste: Path):
    items = json.loads(Path(manifeste).read_text())
    items.sort(key=lambda it: it.get("type") == "abime")  # parents d'abord pour DIFF_MIN
    base = Path(manifeste).parent
    with db.session() as con:
        for it in items:
            if not re.fullmatch(r"\w[\w.-]*", str(it.get("id", ""))):
                raise ValueError(f"id invalide : {it.get('id')}")
            src = Path(it["fichier"])
            if not src.is_absolute():
                src = base / src
            nom = f"{it['id']}.png"
            tmp = config.IMAGES / f".{it['id']}.tmp.png"
            normaliser(src, tmp)
            if it["type"] == "abime" and it.get("parent"):
                d = difference(tmp, config.IMAGES / f"{it['parent']}.png")
                if d is not None and d < DIFF_MIN:
                    print(f"refusé {it['id']} : seulement {d:.2%} de pixels différents de {it['parent']} (dégât invisible)")
                    tmp.unlink(missing_ok=True)
                    continue
            os.replace(tmp, config.IMAGES / nom)
            db.ajouter_element(con, it["id"], nom, it["type"], it.get("sujet"), it.get("parent"), it.get("meta"), famille=it.get("famille"))
            print("ajouté", it["id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifeste", nargs="?")
    p.add_argument("--desactiver", nargs="*", default=[])
    p.add_argument("--publier", action="store_true", help="envoyer ensuite au calibrage en ligne (calibrage.publier)")
    a = p.parse_args()
    if a.manifeste:
        ajouter(Path(a.manifeste))
    if a.desactiver:
        with db.session() as con:
            for i in a.desactiver:
                con.execute("UPDATE elements SET actif=0 WHERE id=?", (i,))
                print("désactivé", i)
    if a.publier:
        from .publier import publier
        publier()
