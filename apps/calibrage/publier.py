"""Envoie au calibrage en ligne ce que la base locale a de nouveau : modèles, vues, changements (désactivation…).

    .venv/bin/python -m calibrage.publier --essai     # montre ce qui partirait, n'envoie rien
    .venv/bin/python -m calibrage.publier             # envoie

Pourquoi : les rendus se font en local (il faut l'Atelier et LDraw), le serveur n'a ni l'un ni l'autre. Au lieu de
copier des fichiers et de lancer des commandes sur le serveur, on compare les deux inventaires (empreintes des images)
et on envoie seulement la différence, par l'API d'administration. Rien n'est jamais supprimé en ligne, aucun vote
n'est touché ; un élément qui n'existe qu'en ligne est signalé et laissé tel quel. On peut relancer autant qu'on veut.
Une image (ou une vue) qui a déjà des votes en ligne n'est pas remplacée : ces votes portaient sur l'ancienne image.
Mieux vaut un nouvel id (notre-chef-v3) ; --remplacer-image force le remplacement.

Réglages (variables d'environnement, ou fichier .env à la racine du dépôt) :
  CALIBRAGE_DISTANT          adresse du calibrage en ligne (défaut : https://calibrage.claudeforge.app)
  CALIBRAGE_CLE_DISTANTE     clé d'administration du serveur (sa variable CALIBRAGE_ADMIN)
"""
import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


def _racine() -> Path:
    """Racine du dépôt (dossier de CONTRIBUTING.md) ; dans le conteneur, le dossier au-dessus de calibrage/."""
    ici = Path(__file__).resolve()
    return next((p for p in ici.parents if (p / "CONTRIBUTING.md").is_file()), ici.parent.parent)


from . import config, db

RACINE = _racine()
PAQUET = 12  # images par requête


def _reglage(nom, defaut=None):
    if os.environ.get(nom):
        return os.environ[nom]
    env = RACINE / ".env"
    if env.is_file():
        for ligne in env.read_text().splitlines():
            if ligne.startswith(nom + "="):
                return ligne.split("=", 1)[1].strip().strip("\"'")
    return defaut


class Distant:
    def __init__(self):
        self.url = _reglage("CALIBRAGE_DISTANT", "https://calibrage.claudeforge.app").rstrip("/")
        self.cle = _reglage("CALIBRAGE_CLE_DISTANTE")
        if not self.cle:
            raise SystemExit("CALIBRAGE_CLE_DISTANTE manquante (dans .env à la racine du dépôt)")

    def appel(self, chemin, corps=None):
        req = urllib.request.Request(self.url + chemin, headers={"X-Cle-Admin": self.cle, "Content-Type": "application/json"},
                                     data=json.dumps(corps).encode() if corps is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{chemin} : {e.code} {e.read().decode(errors='replace')[:300]}")


def _b64(nom):
    return base64.b64encode((config.IMAGES / nom).read_bytes()).decode()


def _votes(d, vue):
    """Votes en ligne sur cette vue de l'élément ; None si le serveur ne le dit pas (ancienne version) : on suppose oui."""
    return None if "votes" not in d else d["votes"].get(vue, 0)


def differences(local, distant, reactiver=False, remplacer=False):
    """Ce qu'il faut envoyer : éléments (nouveaux, image ou informations changées) et vues (nouvelles ou changées).
    Un élément désactivé en ligne et actif en local n'est pas réactivé (sauf reactiver) : une désactivation en ligne est
    voulue (contrôle cassé…), alors qu'une base locale peut simplement être en retard. Il est rendu dans `bloques`.
    Une image ou une vue changée qui a déjà des votes en ligne n'est pas envoyée (sauf remplacer) : rendue dans
    `proteges` [(id, vue, nombre de votes)]."""
    champs = ("type", "sujet", "parent", "meta", "famille", "actif")
    elements, vues, seulement_en_ligne, bloques, proteges = [], [], sorted(set(distant) - set(local)), [], []
    for i, e in local.items():
        d = distant.get(i)
        if d is not None and not d["actif"] and e["actif"] and not reactiver:
            bloques.append(i)
            continue
        image = e["image"] is not None and (d is None or d["image"] != e["image"])
        if image and d is not None and not remplacer and _votes(d, config.VUE_DEFAUT) != 0:
            proteges.append((i, config.VUE_DEFAUT, _votes(d, config.VUE_DEFAUT)))
            image = False
        infos = d is not None and any(e[c] != d[c] for c in champs)
        if image or infos:
            elements.append((i, image))
        for vue, h in e["vues"].items():
            if h is not None and (d is None or (d["vues"].get(vue) != h)):
                if d is not None and vue in d["vues"] and not remplacer and _votes(d, vue) != 0:
                    proteges.append((i, vue, _votes(d, vue)))
                    continue
                vues.append((i, vue))
    return elements, vues, seulement_en_ligne, bloques, proteges


def publier(essai=False, reactiver=False, remplacer=False):
    dist = Distant()
    with db.session() as con:
        local = db.inventaire(con)
        images = {r["id"]: r["image"] for r in con.execute("SELECT id, image FROM elements")}
        fichiers_vues = {(r["element"], r["vue"]): r["image"] for r in con.execute("SELECT element, vue, image FROM vues")}
    distant = dist.appel("/api/admin/inventaire")["elements"]
    elements, vues, seulement, bloques, proteges = differences(local, distant, reactiver, remplacer)
    print(f"en ligne : {len(distant)} éléments ; à envoyer : {len(elements)} éléments, {len(vues)} vues")
    for i, image in elements:
        print("  élément", i, "(image)" if image else "(informations)")
    if len(vues) <= 20:
        for i, v in vues:
            print("  vue", i, v)
    if seulement:
        print(f"  {len(seulement)} élément(s) seulement en ligne, laissés tels quels :", ", ".join(seulement[:10]))
    if bloques:
        print(f"  {len(bloques)} élément(s) désactivé(s) en ligne mais actif(s) ici, laissés désactivés"
              " (--reactiver pour les rallumer) :", ", ".join(bloques[:10]))
    if proteges:
        print(f"  {len(proteges)} image(s) changée(s) ici mais déjà jugée(s) en ligne, laissées telles quelles"
              " (nouvel id conseillé, ou --remplacer-image) :",
              ", ".join(f"{i} [{v}, {'?' if n is None else n} votes]" for i, v, n in proteges[:10]))
    if essai or not (elements or vues):
        return
    # les éléments d'abord (une vue a besoin de son élément), parents avant versions abîmées
    elements.sort(key=lambda x: local[x[0]]["type"] == "abime")
    for k in range(0, len(elements), PAQUET):
        lot = []
        for i, image in elements[k:k + PAQUET]:
            e = local[i]
            item = {"id": i, **{c: e[c] for c in ("type", "sujet", "parent", "meta", "famille", "actif")}}
            if image:
                item["image_base64"] = _b64(images[i])
                ext = Path(images[i]).suffix.lstrip(".").lower()
                if ext:
                    item["extension"] = ext
            lot.append(item)
        dist.appel("/api/admin/elements", {"elements": lot})
    for k in range(0, len(vues), PAQUET):
        lot = [{"element": i, "vue": v, "image_base64": _b64(fichiers_vues[(i, v)])} for i, v in vues[k:k + PAQUET]]
        dist.appel("/api/admin/vues", {"vues": lot})
    with db.session() as con:
        reste = differences(db.inventaire(con), dist.appel("/api/admin/inventaire")["elements"], reactiver, remplacer)
    print("fait." if not (reste[0] or reste[1]) else f"il reste des différences : {reste[0][:5]} {reste[1][:5]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", action="store_true", help="montrer sans envoyer")
    p.add_argument("--reactiver", action="store_true", help="rallumer en ligne les éléments désactivés là-bas mais actifs ici")
    p.add_argument("--remplacer-image", action="store_true",
                   help="remplacer en ligne une image ou une vue qui a déjà des votes (ils portaient sur l'ancienne)")
    a = p.parse_args()
    publier(a.essai, a.reactiver, a.remplacer_image)


if __name__ == "__main__":
    main()
