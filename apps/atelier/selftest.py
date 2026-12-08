"""Auto-test de l'Atelier : pose, accroche (dessus et SNOT), contrôle, collisions, versions, conflit avec l'app, rendu.
Travaille sur un modèle jetable (« selftest-atelier ») qu'il efface à la fin.

    .venv/bin/python -m atelier.selftest
"""

from __future__ import annotations

import json
import shutil

from atelier import images, tools as T
from atelier.model import BASE, SANDBOX, Conflict
from atelier.priors import brickheadz as BH

NAME = "selftest-atelier"


def main():
    prev = T.CURRENT.read_text() if T.CURRENT.exists() else None
    try:
        r = T.model_new(NAME, overwrite=True)
        assert r["pièces"][0]["emprise"] == {"x": [-3, 3], "z": [-3, 3], "k": [0, 1]}, r

        r = T.place("3001", "rouge", -2, -1, 1)
        assert r["contrôle"]["volent"] == [] and len(r["accroches"]["p1"]) == 8, r
        assert r["pièce"]["emprise"] == {"x": [-2, 2], "z": [-1, 1], "k": [1, 4]}, r

        r = T.place("3005", "jaune", 0, 0, 1)                       # dans la brique rouge : collision
        assert r["contrôle"]["nouveaux_problèmes"]["collisions"], r
        T.model_undo()

        r = T.place("3005", "jaune", 0, 0, 6)                       # en l'air : vole
        assert r["contrôle"]["nouveaux_problèmes"]["volent"] == ["p4"], r
        T.model_undo()

        # deux annulations de suite : on recule de deux actions, sans rétablir ce qu'on vient d'annuler
        T.place("3005", "jaune", -2, -1, 4)
        T.place("3005", "jaune", 1, -1, 4)
        T.model_undo()
        r = T.model_undo()
        assert T.model_summary()["pièces"] == 2, r                  # socle + brique rouge
        assert images.safe_name("3/4") == "3-4" and images.safe_name("concept-3/4-2") == "concept-3-4-2"
        assert "/" not in images.safe_name("../x") and images.safe_name("tête") == "tête"

        r = T.attach("4070", "blanc", "p2.M1")                      # brique à tenon de face, debout sur la rouge
        assert r["pièce"]["haut"] == "haut" and r["contrôle"]["volent"] == [], r
        hl = r["pièce"]["id"]
        side = [f for f in T.free_snaps({"ids": hl}, direction="avant")["points"]]
        assert side, "le tenon de face de la 4070 doit être libre"
        r = T.attach("3070b", "bleu", side[0]["snap"])              # tuile sur le tenon de face (SNOT)
        assert r["pièce"]["haut"] == "avant" and r["contrôle"]["collisions"] == [], r
        try:
            T.attach("3070b", "bleu", side[0]["snap"])
            raise AssertionError("un point occupé doit être refusé")
        except ValueError as e:
            assert "occupé" in str(e)

        try:
            T.delete({"ids": "p2"})
            raise AssertionError("enlever la brique rouge doit être refusé (des pièces voleraient)")
        except ValueError as e:
            assert "voler" in str(e)

        r = T.check()
        assert r["volent"] == [] and r["collisions"] == [], r

        # conflit : le bac à sable est modifié « dans l'app »
        f = SANDBOX / f"{NAME}.json"
        d = json.loads(f.read_text())
        d["parts"][1]["color"] = 14
        d["updated"] = "modifié-par-le-test"
        f.write_text(json.dumps(d))
        try:
            T.recolor({"ids": "p2"}, "vert")
            raise AssertionError("l'écriture doit être refusée après une modification dans l'app")
        except Conflict:
            pass
        assert T.model_summary()["couleurs"].get("14 jaune") == 1

        r = T.render(["face", "3/4"], labels=True)
        assert r["pièces_visibles"]["face"] >= 3, r

        # ---- V1 : orientation voulue, symétrie (y compris Left/Right), couverture, remplissage, articulation
        T.model_new(NAME, overwrite=True)
        r = T.fill({"x": [-2, 2], "z": [-1, 1], "k": [1, 7]}, "rouge")
        assert r["contrôle"]["volent"] == [] and r["ajoutées"] == 2, r
        r = T.place("43722", "bleu", -3, 1, 1)                     # plaque biseautée « Right » à gauche
        r = T.mirror({"ids": r["pièce"]["id"]}, plane_x=0)
        assert r["remplacées_par_leur_miroir"], r                  # devient sa version « Left »
        hl = T.attach("4070", "blanc", T.free_snaps({"part": "3958"}, kind="tenon", direction="haut")["points"][0]["snap"])
        r = T.cover({"all": True}, "haut", "tuiles", "blanc")
        assert r["contrôle"]["volent"] == [] and r["contrôle"]["collisions"] == [] and not r["restés_libres"], r
        stud = T.free_snaps({"ids": hl["pièce"]["id"]}, direction="avant")["points"][0]["snap"]
        r = T.attach("25269", "noir", stud, haut="avant", avant="droite")
        assert r["pièce"]["haut"] == "avant" and r["pièce"]["avant"] == "droite", r
        assert T.check()["résumé"].startswith("contrôle complet vert")
        r = T.compare_volume(f"atelier:{NAME}")
        assert r["volume_commun"] == 1.0, r
        # ---- calage automatique, copie en série, point par position
        T.model_new(NAME, overwrite=True)
        r = T.model_undo()                                         # rien à annuler : reste sur la création (v1)
        assert r["contrôle"]["volent"] == [] and T.model_summary()["pièces"] == 1, r
        for bad in (lambda: T.model_open("sandbox:../model"), lambda: BH.module_parts("41490-1:0")):
            try:
                bad()
                raise AssertionError("référence invalide acceptée")
            except ValueError:
                pass
        if (T.ROOT / "data" / "brickheadz" / "figures.json").exists():
            n = T.official_search("41490")["total"]
            assert n and T.official_search("41490-1")["total"] == n
        r = T.place("3001", "rouge", -2.5, -1, 1)                  # visée à ½ tenon près
        assert r.get("calée") and abs(r["calée"]["dx"]) == 0.5 and r["accroches"], r
        r = T.place("3005", "jaune", -3, -3, 1)
        r = T.copy({"ids": r["pièce"]["id"]}, dx=2, count=2)
        assert r["copies"] == 2 and not r["contrôle"]["volent"] and not r["contrôle"]["collisions"], r
        pts = T.free_snaps(at={"x": 2.5, "z": 2.5, "k": 1}, radius=0.2)["points"]
        assert len(pts) == 1 and pts[0]["at"] == {"x": 2.5, "z": 2.5, "k": 1}, pts
        r = T.place("3005", "bleu", 2, 2, 1.4)                     # visée à ½ plate près : calée sur le tenon
        assert r.get("calée") and r["accroches"], r
        print("auto-test de l'Atelier : tout est bon")
    finally:
        shutil.rmtree(BASE / NAME, ignore_errors=True)
        (SANDBOX / f"{NAME}.json").unlink(missing_ok=True)
        if prev:
            T.CURRENT.write_text(prev)
        else:
            T.CURRENT.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
