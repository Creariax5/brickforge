"""Copilote spatial, étape 4 : le builder. Construit pièce par pièce avec le copilote, vérifié à chaque pose.

Boucle : le copilote propose des accroches (recherche en faisceau sur ses 8 jetons, contraintes : pièce permise, point
qui existe sur la porteuse, genre opposé) → chaque proposition devient une pose réelle (repère de la porteuse) →
contrôle (reliée, aucune collision) → la CIBLE note les poses valides → on garde la meilleure, et on recommence.

La CIBLE est l'interface qui rendra l'entrée libre (texte, image, vidéo, maillage…). Toute entrée se ramène à :
  - pieces_permises()  : quelles pièces (et combien) on peut poser, ou None ;
  - noter(pose)        : préférence entre deux poses valides (remplir une forme, ressembler à une image…) ;
  - finie(etat)        : quand s'arrêter ;
  - condition()        : (plus tard) le vecteur que le copilote conditionné lira directement.
Cibles disponibles : Libre, Sac (un inventaire), Forme (un volume en voxels, par exemple celui d'une officielle) ;
on les combine avec Ensemble. Texte / image / vidéo → voir la note 26 bis (encodeur commun, copilote conditionné).

    python -m copilote.builder --modele data/copilote/run2/modele.pt --cible forme:41624-1 --pieces 80
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from atelier import geom
from atelier.engine import Scene, clash, named_snaps
from brickforge.buildcheck import _bbox_world
from brickforge.racine import RACINE
from copilote.modele import Copilote

DIRS = {"haut", "bas", "avant", "arrière", "gauche", "droite"}


# ------------------------------------------------------------------------------------------------ cibles
class Cible:
    def pieces_permises(self, etat) -> Counter | None:
        return None

    def noter(self, pose: dict, etat) -> float:
        return 0.0

    def finie(self, etat) -> bool:
        return False

    def condition(self):
        return None


class Libre(Cible):
    pass


class Sac(Cible):
    """Un inventaire {(pièce, couleur): nombre} : on ne pose que ce qu'il reste dans le sac."""

    def __init__(self, sac: Counter):
        self.sac = Counter(sac)

    def pieces_permises(self, etat):
        reste = self.sac - Counter((p["part"], p["color"]) for p in etat.parts[etat.socle:])
        return +reste

    def finie(self, etat):
        return not self.pieces_permises(etat)


class Forme(Cible):
    """Un volume à remplir (grille de voxels ½ tenon × ½ plate, comme compare_volume) : on préfère les poses qui
    tombent dans la forme et qui en remplissent le plus ; une pose qui déborde est pénalisée."""

    def __init__(self, ref_parts: list[dict]):
        from brickforge.fill_learn import real_vox
        self.real_vox = real_vox
        self.V = real_vox(ref_parts)

    def noter(self, pose, etat):
        A = self.real_vox([{"part": pose["part"], "color": pose["color"], "m": pose["m"]}])
        n = int(A.sum()) or 1
        dedans = int((A & self.V).sum())
        deja = int((A & etat.vox).sum()) if etat.vox is not None else 0
        return (dedans - deja) / n - 2.0 * (n - dedans) / n


class Ensemble(Cible):
    def __init__(self, *cibles):
        self.cibles = cibles

    def pieces_permises(self, etat):
        out = None
        for c in self.cibles:
            p = c.pieces_permises(etat)
            if p is not None:
                out = p if out is None else (out & p)
        return out

    def noter(self, pose, etat):
        return sum(c.noter(pose, etat) for c in self.cibles)

    def finie(self, etat):
        return any(c.finie(etat) for c in self.cibles)


# ------------------------------------------------------------------------------------------------ copilote
class Moteur:
    def __init__(self, chemin: Path, vocab: Path | None = None, dev="cpu"):
        ck = torch.load(chemin, map_location=dev)
        vocab = vocab or chemin.parent.parent / "jeu" / "vocab.json"
        v = json.loads(Path(vocab).read_text())
        self.mots, self.K, self.CT, self.RT = v["mots"], v["K"], v["CTX_T"], v["REP_T"]
        self.id = {m: i for i, m in enumerate(self.mots)}
        self.net = Copilote(**ck["cfg"]).to(dev).eval()
        self.net.load_state_dict(ck["etat"])
        self.dev = dev
        self.groupes = {}
        for i, m in enumerate(self.mots):
            self.groupes.setdefault(m.split(":")[0] if ":" in m else m, []).append(i)

    def t(self, m):
        return self.id.get(m, 3)

    # contexte : même construction que jeu.questions, sur l'état courant
    def contexte(self, parts: list[dict]) -> tuple[np.ndarray, list[int]]:
        from copilote.jeu import RECENTES, PORTEE, ORIENTS
        if self.CT != 6:   # le builder écrit 6 jetons par pièce (jeu de run2) ; jeu2 en a 7 (porteuse)
            raise ValueError(f"vocabulaire à CTX_T = {self.CT} : le builder ne sait remplir que 6 champs par pièce "
                             "(jeu data/copilote/jeu de run2) ; donner --vocab d'un jeu à 6 champs")
        n = len(parts)
        xyz = np.array([[geom.Rt(p["m"])[1][0] / 20, -geom.Rt(p["m"])[1][1] / 8, geom.Rt(p["m"])[1][2] / 20] for p in parts])
        pos = xyz * np.array([1.0, 0.4, 1.0])
        rec = list(range(n - 1, max(-1, n - 1 - RECENTES), -1))
        if n > RECENTES:
            d = np.linalg.norm(pos[: n - RECENTES] - pos[n - 1], axis=1)
            ctx = rec + [int(i) for i in np.argsort(d, kind="stable")[: self.K - len(rec)]]
        else:
            ctx = rec
        row = np.zeros(1 + self.K * self.CT + 1, np.int64)
        row[0] = self.t("<bos>")
        c = row[1:1 + self.K * self.CT].reshape(self.K, self.CT)
        for s, i in enumerate(ctx):
            p = parts[i]
            dl = xyz[i] - xyz[n - 1]
            o = geom.orient_names(geom.Rt(p["m"])[0])
            ori = f"O:{o['haut']}/{o['avant']}" if f"{o['haut']}/{o['avant']}" in ORIENTS else "O:autre"
            c[s] = [self.t(f"P:{p['part']}"), self.t(f"C:{p['color']}"),
                    self.t(f"X:{int(np.clip(round(dl[0] * 2), -2 * PORTEE, 2 * PORTEE))}"),
                    self.t(f"Y:{int(np.clip(round(dl[1]), -48, 48))}"),
                    self.t(f"Z:{int(np.clip(round(dl[2] * 2), -2 * PORTEE, 2 * PORTEE))}"), self.t(ori)]
        row[-1] = self.t("<sep>")
        return row, ctx

    @torch.no_grad()
    def proposer(self, parts: list[dict], permises: Counter | None, faisceau=24, sortie=48) -> list[dict]:
        """Les meilleures accroches complètes (log-probabilité), en respectant les contraintes de vocabulaire."""
        row, ctx = self.contexte(parts)
        pref = torch.tensor(row, device=self.dev)
        beams = [([], 0.0)]
        for k in range(self.RT):
            seqs = torch.stack([torch.cat([pref, torch.tensor(s + [0] * (self.RT - len(s)), device=self.dev)]) for s, _ in beams])
            lp = torch.log_softmax(self.net(seqs)[:, k].float(), -1).cpu().numpy()
            cand = []
            for (s, sc), l in zip(beams, lp):
                for tok in self._permis(k, s, ctx, parts, permises):
                    cand.append((s + [tok], sc + float(l[tok])))
            cand.sort(key=lambda c: -c[1])
            # diversité : au plus un quart du faisceau pour une même pièce (sinon 48 variantes de la même tuile)
            cap, vus, garde = max(2, faisceau // 4) if k > 0 else 1, Counter(), []
            for c in cand:
                cle = c[0][0]
                if k == 0 or vus[cle] < (cap if k < self.RT - 1 else max(4, sortie // 6)):
                    garde.append(c)
                    vus[cle] += 1
                if len(garde) >= (faisceau if k < self.RT - 1 else sortie):
                    break
            beams = garde
            if not beams:
                return []
        out = []
        for s, sc in beams:
            m = [self.mots[x] for x in s]
            out.append({"part": m[0][2:], "color": int(m[1][2:]), "sur": ctx[int(m[2][2:])], "point": m[3][2:],
                        "mon": m[4][2:], "sens": 1 if m[5] == "D:+" else -1, "rot": float(m[6][2:]),
                        "glisse": int(m[7][2:]) * 0.05, "logp": sc})
        return out

    def _permis(self, k, s, ctx, parts, permises):
        G = self.groupes
        if k == 0:
            if permises is None:
                return G["P"]
            return [self.t(f"P:{p}") for p in {p for p, _ in permises} if f"P:{p}" in self.id]
        if k == 1:
            if permises is None:
                return G["C"]
            piece = self.mots[s[0]][2:]
            return [self.t(f"C:{c}") for p, c in permises if p == piece and f"C:{c}" in self.id]
        if k == 2:
            return [self.t(f"S:{i}") for i in range(len(ctx))]
        if k == 3:
            porteuse = parts[ctx[int(self.mots[s[2]][2:])]]["part"]
            return [self.t(f"N:{n['name']}") for n in named_snaps(porteuse) if f"N:{n['name']}" in self.id]
        if k == 4:
            porteuse = parts[ctx[int(self.mots[s[2]][2:])]]["part"]
            g = next((n["g"] for n in named_snaps(porteuse) if n["name"] == self.mots[s[3]][2:]), None)
            piece = self.mots[s[0]][2:]
            return [self.t(f"N:{n['name']}") for n in named_snaps(piece) if n["g"] != g and f"N:{n['name']}" in self.id]
        return {5: G["D"], 6: G["R"], 7: G["G"]}[k]


# ------------------------------------------------------------------------------------------------ pose et contrôle
def pose_reelle(acc: dict, parts: list[dict]) -> dict | None:
    """Accroche (repère de la porteuse) → pièce posée dans le monde, comme donnees._pose_depuis."""
    p = parts[acc["sur"]]
    sj = next((n for n in named_snaps(p["part"]) if n["name"] == acc["point"]), None)
    s = next((n for n in named_snaps(acc["part"]) if n["name"] == acc["mon"]), None)
    if sj is None or s is None:
        return None
    ax = sj["axis"] / (np.linalg.norm(sj["axis"]) or 1)
    R0 = geom.align(s["axis"], acc["sens"] * ax)
    R = geom.rot_axis(ax, acc["rot"]) @ R0
    t = sj["pos"] - R @ s["pos"] + ax * acc["glisse"] * 20.0
    Rp, tp = geom.Rt(p["m"])
    Rw, tw = geom.clean(Rp @ R), Rp @ t + tp
    return {"part": acc["part"], "color": acc["color"], "m": geom.m_of(Rw, tw)}


def controler(scene: Scene, pose: dict) -> dict:
    box = _bbox_world(pose)
    if box is None:
        return {"ok": False, "liens": 0, "collisions": 0}
    near = scene.near(box)
    links = scene.links_with(pose, near)
    linked = {l[0] for l in links}
    coll = [i for i in near if clash(pose, scene.parts[i], i in linked)]
    return {"ok": bool(linked) and not coll, "liens": len(links), "collisions": len(coll)}


class Etat:
    def __init__(self, socle: list[dict], suivre_volume: bool, real_vox=None):
        self.parts = list(socle)
        self.socle = len(socle)
        self.vox = real_vox(self.parts) if (suivre_volume and real_vox is not None and self.parts) else None
        self.suivre = suivre_volume

    def ajouter(self, pose, real_vox=None):
        pose = dict(pose, id=f"p{len(self.parts) + 1}")
        self.parts.append(pose)
        if self.suivre and real_vox is not None:
            A = real_vox([pose])
            self.vox = A if self.vox is None else (self.vox | A)


def construire(moteur: Moteur, cible: Cible, socle: list[dict], n_pieces: int, journal=print) -> Etat:
    rv = getattr(cible, "real_vox", None) or next((getattr(c, "real_vox", None) for c in getattr(cible, "cibles", ())), None)
    etat = Etat(socle, rv is not None, rv)
    stats = Counter()
    for _ in range(n_pieces):
        if cible.finie(etat):
            break
        scene = Scene([dict(p, id=p.get("id", f"p{i + 1}")) for i, p in enumerate(etat.parts)])
        props = moteur.proposer(etat.parts, cible.pieces_permises(etat))
        best = None
        for rang, a in enumerate(props):
            pose = pose_reelle(a, etat.parts)
            if pose is None:
                stats["point_absent"] += 1
                continue
            c = controler(scene, pose)
            if not c["ok"]:
                stats["collision" if c["collisions"] else "non_reliee"] += 1
                continue
            note = cible.noter(pose, etat) + 0.05 * a["logp"]
            if best is None or note > best[0]:
                best = (note, pose, rang)
        if best is None:
            stats["bloque"] += 1
            break
        etat.ajouter(best[1], rv)
        stats["posees"] += 1
        stats["rang_somme"] += best[2]
        journal(f"{len(etat.parts) - etat.socle:4d}  {best[1]['part']:>10} c{best[1]['color']:<3} rang {best[2]:2d}  note {best[0]:+.2f}")
    etat.stats = dict(stats)
    return etat


def ecrire_ldr(parts: list[dict], chemin: Path):
    chemin.write_text("0 builder copilote\n" + "".join(
        "1 %d %s %s.dat\n" % (p["color"], " ".join("%g" % v for v in p["m"]), p["part"]) for p in parts))


def socle_plaque(cote=6) -> list[dict]:
    """Une plaque de départ (3958 = plate 6 × 6), posée à l'origine."""
    return [{"id": "p1", "part": "3958" if cote == 6 else "3031", "color": 71, "m": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]}]


def _officielle(num: str) -> list[dict]:
    from brickforge import omr
    mpd = next((RACINE / "data" / "omr").rglob(f"{num}*.mpd"), None)
    if mpd is None:
        raise SystemExit(f"set {num} introuvable dans data/omr (hors dépôt : python -m copilote.donnees telecharger)")
    main, files = omr.parse_mpd(mpd)
    return [p for p in omr.flatten(main, files) if geom.ldraw_exists(p["part"])]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--modele", default="data/copilote/run2/modele.pt")
    a.add_argument("--vocab")
    a.add_argument("--cible", default="libre", help="libre | sac:<set> | forme:<set> | sac+forme:<set>")
    a.add_argument("--pieces", type=int, default=60)
    a.add_argument("--sortie", default="data/copilote/builder/essai.ldr")
    x = a.parse_args()
    mot = Moteur(Path(x.modele), Path(x.vocab) if x.vocab else None)
    genre, _, num = x.cible.partition(":")
    socle = socle_plaque()
    cibles = []
    if num:
        ref = _officielle(num)
        socle = [dict(ref[0], id="p1")]               # on part de la première pièce de la référence, dans son repère
        if "sac" in genre:
            cibles.append(Sac(Counter((p["part"], p["color"]) for p in ref[1:])))
        if "forme" in genre:
            cibles.append(Forme(ref))
    cible = Ensemble(*cibles) if cibles else Libre()
    etat = construire(mot, cible, socle, x.pieces)
    out = Path(x.sortie)
    out.parent.mkdir(parents=True, exist_ok=True)
    ecrire_ldr(etat.parts, out)
    print(json.dumps({"posees": len(etat.parts) - etat.socle, "stats": etat.stats, "fichier": str(out)}, ensure_ascii=False))
