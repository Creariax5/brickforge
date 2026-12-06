"""Rendus supplémentaires (autres angles) des modèles du calibrage, depuis l'Atelier.

    .venv/bin/python -m calibrage.rendre_vues                    # toutes les vues manquantes des éléments actifs
    .venv/bin/python -m calibrage.rendre_vues --ids off-41624-1-0 --refaire
    .venv/bin/python -m calibrage.rendre_vues --enregistrer data/calibrage/vues.json   # sur le serveur : enregistrer seulement

Chaque vue est un rendu sans règle ni titre, normalisé comme les autres images (fond, cadrage, 600 px), donc rien
ne trahit l'origine d'un modèle. La vue par défaut (« 3/4 ») reste l'image d'origine de l'élément : les votes déjà faits
gardent leur image.
Pour une version abîmée, une vue n'est gardée que si le dégât s'y voit (ajouter.DIFF_MIN) : sinon le contrôle « or »
ne mesurerait rien sous cette vue.
Le modèle de l'Atelier se lit dans meta.modele, sinon l'id d'une version abîmée (« abime-couleurs-X » ->
« cal-ab-couleurs-X »), sinon meta.official (« 41624-1:0 » -> « cal-41624-1-0 »).
Le serveur en ligne n'a pas l'Atelier : on rend en local, puis --publier (ou python -m calibrage.publier) envoie ce
qui manque en ligne par l'API d'administration. --enregistrer reste pour une copie de fichiers faite à la main.
"""
import argparse
import json
from pathlib import Path

from . import config, db

# vue -> caméra (az : 0 = face, 90 = côté droit, 180 = dos ; el > 0 : d'en haut), ou vue nommée de l'Atelier
VUES = {
    "face": {"az": 0, "el": 10},
    "3/4_gauche": {"az": -38, "el": 27},
    "profil": {"az": 90, "el": 8},
    "3/4_dos": "3/4_dos",
}


def nom_fichier(element, vue):
    return f"{element}__{vue.replace('/', '-')}.png"


def modele_de(e):
    meta = json.loads(e["meta"] or "{}")
    if meta.get("modele"):
        return meta["modele"]
    if e["id"].startswith("abime-"):  # avant official : une abîmée garde l'official de son parent dans meta
        return "cal-ab-" + e["id"][len("abime-"):]
    if meta.get("official"):
        return "cal-" + meta["official"].replace(":", "-")
    return None


def rendre(e, vue, tmp: Path):
    import cv2
    from atelier import view
    from atelier.model import Model

    m = Model(modele_de(e))
    cam = VUES[vue]
    if isinstance(cam, dict):
        img, _ = view.render(m.parts, size=800, ruler=False, title=None, camera=cam)
    else:
        img, _ = view.render(m.parts, cam, size=800, ruler=False, title=None)
    cv2.imwrite(str(tmp), img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="*")
    p.add_argument("--refaire", action="store_true")
    p.add_argument("--enregistrer", help="vues.json produit en local : seulement l'inscrire dans la base")
    p.add_argument("--publier", action="store_true", help="envoyer ensuite au calibrage en ligne (calibrage.publier)")
    a = p.parse_args()
    if a.enregistrer:
        lignes = json.loads(Path(a.enregistrer).read_text())
        with db.session() as con:
            connus = {r["id"] for r in con.execute("SELECT id FROM elements")}
            n = 0
            for l in lignes:
                if l["element"] in connus and (config.IMAGES / l["image"]).is_file():
                    db.ajouter_vue(con, l["element"], l["vue"], l["image"])
                    n += 1
        print(f"{n} vues enregistrées sur {len(lignes)}")
        return

    from .ajouter import DIFF_MIN, difference, normaliser

    tmp = config.DOSSIER / "_rendu.png"
    try:
        with db.session() as con:
            els = [dict(r) for r in con.execute("SELECT * FROM elements WHERE actif=1")]
            if a.ids:
                els = [e for e in els if e["id"] in a.ids]
            els.sort(key=lambda e: e["type"] == "abime")  # les parents d'abord : on compare l'abîmée à son parent
            deja = db.vues_par_element(con)
            sortie = []
            for e in els:
                if not modele_de(e):
                    print("sans modèle de l'Atelier :", e["id"])
                    continue
                for vue in VUES:
                    nom = nom_fichier(e["id"], vue)
                    if vue in deja.get(e["id"], {}) and not a.refaire:
                        sortie.append({"element": e["id"], "vue": vue, "image": nom})
                        continue
                    rendre(e, vue, tmp)
                    normaliser(tmp, config.IMAGES / nom, masque_haut_gauche=False)
                    if e["type"] == "abime" and e["parent"]:
                        d = difference(config.IMAGES / nom, config.IMAGES / nom_fichier(e["parent"], vue))
                        if d is None or d < DIFF_MIN:
                            print(f"vue écartée {e['id']} {vue} : dégât invisible ({d})")
                            (config.IMAGES / nom).unlink(missing_ok=True)
                            con.execute("DELETE FROM vues WHERE element=? AND vue=?", (e["id"], vue))
                            continue
                    db.ajouter_vue(con, e["id"], vue, nom)
                    sortie.append({"element": e["id"], "vue": vue, "image": nom})
                con.commit()
                print("rendu", e["id"])
    finally:
        tmp.unlink(missing_ok=True)
    (config.DOSSIER / "vues.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1))
    print(f"{len(sortie)} vues ; liste dans {config.DOSSIER / 'vues.json'}")
    if a.publier:
        from .publier import publier
        publier()


if __name__ == "__main__":
    main()
