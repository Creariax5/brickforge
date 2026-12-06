"""Mesure de survie (connexions et collisions) sur 100 pièces, comparable au tableau 2 de BrickNet.

Compare, sur les mêmes pièces de départ (issues du jeu de test) et avec le même modèle :
  1. libre_ns        : tirage nucleus (top_k=20, top_p=0.95) sans contrôle de collision ni des noms de points
                       (exactement la condition de BrickNet).
  2. libre_ns_points : idem, mais seuls les points d'accroche qui existent sur les pièces sont permis (pas de buildcheck).
  3. buildcheck      : tirage de M candidats + contrôle à chaque pose (reliée, aucune collision) + retour en arrière,
                       puis vérification finale par brickforge.buildcheck.check().

    python -m copilote.survie --modele data/copilote/serie3/r3_32/modele.pt --n 30 --pieces 100
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from brickforge import buildcheck as bc
from atelier import geom
from atelier.engine import clash, named_snaps
from copilote.builder import ecrire_ldr, pose_reelle
from copilote.jeu import ORIENTS, PORTEE, RECENTES
from copilote.variantes import AUTOCAST, BASE, Modele, ORDRES, Tables, appareil

NEG = -1e4
RACINES_DEFAUT = [
    ("3023", 71), ("3022", 71), ("3020", 72), ("3021", 15), ("3004", 4),
    ("3005", 14), ("3003", 1), ("3001", 4), ("3010", 0), ("3024", 15),
    ("3710", 71), ("3666", 72), ("3795", 0), ("3032", 71), ("3031", 72),
    ("3958", 71), ("3034", 72), ("3623", 15), ("3069b", 15), ("2420", 71),
    ("3070b", 15), ("3002", 4), ("3009", 15), ("3008", 71), ("3035", 72),
    ("3036", 71), ("3460", 0), ("3832", 72), ("4070", 71), ("87087", 15),
]


def _racines(jeu: Path, n: int, graine: int = 7) -> list[dict]:
    """Tire n pièces de départ réelles (issues du test quand possible, sinon catalogue standard)."""
    rng = np.random.default_rng(graine)
    voc = json.loads((jeu / "vocab.json").read_text())["mots"]
    cand = []
    test_npy = jeu / "test.npy"
    if test_npy.exists():
        xt = np.load(test_npy, mmap_mode="r")
        idx = rng.permutation(len(xt))[: min(len(xt), n * 10)]
        for i in idx:
            p_tok, c_tok = voc[int(xt[i, 1])], voc[int(xt[i, 2])]
            if p_tok.startswith("P:") and c_tok.startswith("C:"):
                part = p_tok[2:]
                if geom.ldraw_exists(part) and named_snaps(part):
                    cand.append((part, int(c_tok[2:])))
            if len(cand) >= n:
                break
    if len(cand) < n:
        cand += [RACINES_DEFAUT[i % len(RACINES_DEFAUT)] for i in range(n - len(cand))]
    return [{"id": "p1", "part": p, "color": c, "m": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]} for p, c in cand[:n]]


class Simulateur:
    """Moteur d'inférence pour les modèles de variantes.py (pointeur, K variable, CTX_T=7)."""

    def __init__(self, modele_path: Path, jeu: Path, dev=None):
        self.dev = dev or appareil()
        self.T = Tables(jeu, self.dev)
        ck = torch.load(modele_path, map_location=self.dev)
        self.cfg = dict(BASE, **ck["cfg"])
        self.K = self.cfg["K"]
        self.ordre = ORDRES[self.cfg["ordre"]]
        self.net = Modele(self.cfg, len(self.T.mots), self.T).to(self.dev).eval()
        self.net.load_state_dict(ck["etat"])
        self.groupes: dict[str, torch.Tensor] = {}
        tmp: dict[str, list[int]] = {}
        for i, m in enumerate(self.T.mots):
            tmp.setdefault(m.split(":")[0] if ":" in m else m, []).append(i)
        for k, v in tmp.items():
            self.groupes[k] = torch.tensor(v, dtype=torch.long, device=self.dev)
        self.masque_groupe: dict[int, torch.Tensor] = {}
        V = len(self.T.mots)
        for f, pre in ((0, "P"), (1, "C"), (2, "S"), (3, "N"), (4, "N"), (5, "D"), (6, "R"), (7, "G")):
            m = torch.full((V,), NEG, device=self.dev)
            m[self.groupes[pre]] = 0.0
            self.masque_groupe[f] = m
        self._snaps_cache: dict[str, list[dict]] = {}

    def _snaps(self, part: str) -> list[dict]:
        if part not in self._snaps_cache:
            self._snaps_cache[part] = named_snaps(part) if geom.ldraw_exists(part) else []
        return self._snaps_cache[part]

    def contexte(self, parts: list[dict], parents: list[int]) -> tuple[torch.Tensor, list[int]]:
        """Construit ctx (1, K, 7) comme jeu.questions()."""
        T = self.T
        n = len(parts)
        xyz = np.array([[geom.Rt(p["m"])[1][0] / 20.0, -geom.Rt(p["m"])[1][1] / 8.0, geom.Rt(p["m"])[1][2] / 20.0]
                        for p in parts], float)
        pos = xyz * np.array([1.0, 0.4, 1.0])
        rec = list(range(n - 1, max(-1, n - 1 - RECENTES), -1))
        if n > RECENTES:
            d = np.linalg.norm(pos[: n - RECENTES] - pos[n - 1], axis=1)
            ctx_idx = rec + [int(i) for i in np.argsort(d, kind="stable")[: self.K - len(rec)]]
        else:
            ctx_idx = rec
        c = np.zeros((self.K, 7), np.int64)
        rang = {q: s for s, q in enumerate(ctx_idx)}
        x0, y0, z0 = T.id["X:0"], T.id["Y:0"], T.id["Z:0"]
        dlt = xyz[ctx_idx] - xyz[n - 1]
        for s, q in enumerate(ctx_idx):
            p = parts[q]
            o = geom.orient_names(geom.Rt(p["m"])[0])
            ori = f"O:{o['haut']}/{o['avant']}" if f"{o['haut']}/{o['avant']}" in ORIENTS else "O:autre"
            c[s, 0] = T.id.get(f"P:{p['part']}", T.inconnu)
            c[s, 1] = T.id.get(f"C:{p['color']}", T.inconnu)
            c[s, 2] = x0 + int(np.clip(round(dlt[s, 0] * 2), -2 * PORTEE, 2 * PORTEE))
            c[s, 3] = y0 + int(np.clip(round(dlt[s, 1]), -48, 48))
            c[s, 4] = z0 + int(np.clip(round(dlt[s, 2] * 2), -2 * PORTEE, 2 * PORTEE))
            c[s, 5] = T.id.get(ori, T.inconnu)
            pq = parents[q]
            if pq >= 0 and pq in rang:
                c[s, 6] = T.id[f"S:{rang[pq]}"]
        return torch.from_numpy(c[None]).to(self.dev), ctx_idx

    def _nucleus(self, logits: torch.Tensor, top_k: int = 20, top_p: float = 0.95) -> tuple[torch.Tensor, torch.Tensor]:
        """Tire un jeton par ligne avec nucleus sampling (top-k + top-p) et renvoie (tok, logp)."""
        lp = torch.log_softmax(logits, dim=-1)
        k = min(top_k, logits.shape[-1])
        vals, idx = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        keep = cum - probs <= top_p
        keep[:, 0] = True
        probs = probs * keep
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(probs, 1)
        tok = torch.gather(idx, 1, pick)[:, 0]
        tok_lp = torch.gather(lp, 1, tok[:, None])[:, 0]
        return tok, tok_lp

    @torch.no_grad()
    def tirer_lot(self, parts: list[dict], parents: list[int], m: int = 1, contraindre_points: bool = False,
                  top_k: int = 20, top_p: float = 0.95, premier_glouton: bool = False) -> list[dict]:
        """Tire m propositions d'accroche en parallèle (un seul lot GPU/MPS)."""
        T = self.T
        ctx, ctx_idx = self.contexte(parts, parents)
        cc = ctx.expand(m, -1, -1)
        rep = torch.zeros((m, 8), dtype=torch.long, device=self.dev)
        sc = torch.zeros((m,), dtype=torch.float32, device=self.dev)
        L = len(ctx_idx)
        V = len(T.mots)
        masque_S = torch.full((V,), NEG, device=self.dev)
        masque_S[T.colS[:L]] = 0.0

        for k in range(8):
            f = self.ordre[k]
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=AUTOCAST):
                lg = self.net(cc, rep)[:, k].float()
            if f == 2:
                lg = lg + masque_S
            elif contraindre_points and f in (3, 4):
                # contraint N: aux vrais points de la porteuse (3) et aux points de genre opposé de la pièce (4)
                # (seulement quand les champs requis ont déjà été tirés)
                mask = torch.full((m, V), NEG, device=self.dev)
                k_sur = self.ordre.index(2)
                k_piece = self.ordre.index(0)
                k_son = self.ordre.index(3)
                rep_cpu = rep.cpu().numpy()
                for b in range(m):
                    ok = []
                    if f == 3 and k_sur < k:
                        s_slot = int(rep_cpu[b, k_sur]) - T.S0
                        if 0 <= s_slot < L:
                            port = parts[ctx_idx[s_slot]]["part"]
                            ok = [T.id[f"N:{n['name']}"] for n in self._snaps(port) if f"N:{n['name']}" in T.id]
                    elif f == 4 and k_sur < k and k_piece < k and k_son < k:
                        s_slot = int(rep_cpu[b, k_sur]) - T.S0
                        p_name = T.mots[int(rep_cpu[b, k_piece])][2:]
                        son_name = T.mots[int(rep_cpu[b, k_son])][2:]
                        if 0 <= s_slot < L:
                            port = parts[ctx_idx[s_slot]]["part"]
                            g = next((n["g"] for n in self._snaps(port) if n["name"] == son_name), None)
                            if g is not None:
                                ok = [T.id[f"N:{n['name']}"] for n in self._snaps(p_name)
                                      if n["g"] != g and f"N:{n['name']}" in T.id]
                    if ok:
                        mask[b, ok] = 0.0
                    else:
                        mask[b] = self.masque_groupe[f]
                lg = lg + mask
            else:
                lg = lg + self.masque_groupe[f]

            tok, lp = self._nucleus(lg, top_k=top_k, top_p=top_p)
            if premier_glouton:
                lp0 = torch.log_softmax(lg[0], dim=-1)
                t0 = int(lg[0].argmax())
                tok[0] = t0
                lp[0] = lp0[t0]
            rep[:, k] = tok
            sc = sc + lp

        # remettre dans l'ordre canonique CHAMPS [piece, couleur, porteuse, son_point, mon_point, sens, rot, glisse]
        inv = [self.ordre.index(f) for f in range(8)]
        rep_c = rep[:, inv].cpu().numpy()
        sc_c = sc.cpu().numpy()
        out = []
        vus = set()
        for b in np.argsort(-sc_c):
            cle = tuple(int(x) for x in rep_c[b])
            if cle in vus:
                continue
            vus.add(cle)
            mots = [T.mots[x] for x in cle]
            slot = int(mots[2][2:])
            if slot >= L:
                continue
            out.append({
                "part": mots[0][2:], "color": int(mots[1][2:]), "sur": ctx_idx[slot],
                "point": mots[3][2:], "mon": mots[4][2:], "sens": 1 if mots[5] == "D:+" else -1,
                "rot": float(mots[6][2:]), "glisse": int(mots[7][2:]) * 0.05,
                "logp": float(sc_c[b]), "cle": cle,
            })
        return out


class SceneRapide:
    """Contrôle incrémental (connexions + collisions) identique à builder.controler mais O(1) par ajout."""

    def __init__(self, parts: list[dict]):
        self.parts = list(parts)
        self.boxes = [bc._bbox_world(p) for p in self.parts]
        self.snaps = [self._ws(p) for p in self.parts]

    @staticmethod
    def _ws(p: dict):
        R, t = geom.Rt(p["m"])
        out = []
        for s in named_snaps(p["part"]):
            a = R @ s["axis"]
            a = a / (np.linalg.norm(a) or 1.0)
            out.append((R @ s["pos"] + t, a, s["raw"]))
        return out

    def ajouter(self, pose: dict):
        self.parts.append(pose)
        self.boxes.append(bc._bbox_world(pose))
        self.snaps.append(self._ws(pose))

    def retirer(self):
        self.parts.pop()
        self.boxes.pop()
        self.snaps.pop()

    def controler(self, pose: dict) -> dict:
        box = bc._bbox_world(pose)
        if box is None:
            return {"ok": False, "liens": 0, "collisions": 0}
        lo, hi = box[0], box[1]
        near = []
        for i, b in enumerate(self.boxes):
            if b is not None and (np.minimum(hi, b[1]) - np.maximum(lo, b[0]) > -4.0).all():
                near.append(i)
        wc = self._ws(pose)
        linked = set()
        liens = 0
        for i in near:
            wn = self.snaps[i]
            for pc, xc, sc in wc:
                for pn, xn, sn in wn:
                    if np.abs(pc - pn).max() <= 45.0 and bc._match(pc, xc, sc, pn, xn, sn):
                        linked.add(i)
                        liens += 1
        coll = 0
        for i in near:
            is_l = i in linked
            if clash(pose, self.parts[i], is_l):
                coll += 1
            elif not is_l:
                bi = self.boxes[i]
                if bi is not None and ((np.minimum(hi, bi[1]) - np.maximum(lo, bi[0])) > bc.PEN_LDU).all():
                    if bc._penetration(pose, self.parts[i]) + bc._penetration(self.parts[i], pose) >= bc.COLL_MIN:
                        coll += 1
        return {"ok": bool(linked) and coll == 0, "liens": liens, "collisions": coll}


def simuler_libre(sim: Simulateur, racine: dict, pieces: int, contraindre_points: bool,
                  top_k: int = 20, top_p: float = 0.95) -> dict:
    """Génération sans buildcheck : mesure survie_connexion et survie_collision (sur `pieces` pièces, racine incluse)."""
    parts = [dict(racine)]
    parents = [-1]
    scene = SceneRapide(parts)
    survie_conn = 1
    survie_coll = 1
    coll_cassee = False
    cause = "fini"
    for _ in range(pieces - 1):
        cands = sim.tirer_lot(parts, parents, m=1, contraindre_points=contraindre_points, top_k=top_k, top_p=top_p)
        if not cands:
            if not coll_cassee:
                cause = "aucun_candidat"
            break
        acc = cands[0]
        pose = pose_reelle(acc, parts)
        if pose is None:
            if not coll_cassee:
                cause = "point_absent"
            break
        c = scene.controler(pose)
        if c["liens"] == 0:
            if not coll_cassee:
                cause = "non_reliee"
            break
        survie_conn += 1
        if not coll_cassee:
            if c["collisions"] > 0:
                coll_cassee = True
                cause = "collision"
            else:
                survie_coll += 1
        pose = dict(pose, id=f"p{len(parts) + 1}")
        parts.append(pose)
        parents.append(acc["sur"])
        scene.ajouter(pose)
    return {"survie_connexion": survie_conn, "survie_collision": survie_coll, "cause": cause}


def simuler_buildcheck(sim: Simulateur, racine: dict, pieces: int, m: int = 32, max_retours: int = 10,
                       top_k: int = 20, top_p: float = 0.95) -> dict:
    """Génération guidée par buildcheck à chaque pose + retour en arrière si bloqué."""
    parts = [dict(racine)]
    parents = [-1]
    scene = SceneRapide(parts)
    bannis: list[set] = [set()]
    stats = Counter()
    retours = 0
    while len(parts) < pieces:
        cands = sim.tirer_lot(parts, parents, m=m, contraindre_points=True, top_k=top_k, top_p=top_p,
                              premier_glouton=True)
        choisi = None
        for rang, acc in enumerate(cands):
            if acc["cle"] in bannis[-1]:
                continue
            pose = pose_reelle(acc, parts)
            if pose is None:
                stats["point_absent"] += 1
                continue
            c = scene.controler(pose)
            if c["ok"]:
                choisi = (acc, pose, rang)
                break
            stats["collision" if c["collisions"] else "non_reliee"] += 1
        if choisi is not None:
            acc, pose, rang = choisi
            pose = dict(pose, id=f"p{len(parts) + 1}")
            parts.append(pose)
            parents.append(acc["sur"])
            scene.ajouter(pose)
            bannis[-1].add(acc["cle"])
            bannis.append(set())
            stats["rang_somme"] += rang
            stats["posees"] += 1
        elif retours < max_retours and len(parts) > 1:
            parts.pop()
            parents.pop()
            scene.retirer()
            bannis.pop()
            retours += 1
            stats["retours"] += 1
        else:
            stats["bloque"] += 1
            break
    verif = bc.check(parts)
    return {
        "survie_collision": len(parts),
        "buildcheck_ok": bool(verif["ok"]),
        "collisions_finales": len(verif["collisions"]),
        "flottantes_finales": len(verif["floating"]),
        "retours": retours,
        "rejets_collision": int(stats["collision"]),
        "rejets_non_relie": int(stats["non_reliee"]),
        "rang_moyen": round(stats["rang_somme"] / max(1, stats["posees"]), 2),
        "parts": parts,
    }


def evaluer(modele_path: Path, jeu: Path, n: int = 30, pieces: int = 100, m: int = 32,
            modes: tuple[str, ...] = ("libre_ns", "libre_ns_points", "buildcheck"),
            sauver_ldr: Path | None = None) -> dict:
    t0 = time.time()
    sim = Simulateur(modele_path, jeu)
    racines = _racines(jeu, n)
    out = {"modele": str(modele_path), "n": n, "pieces_cible": pieces, "m_candidats": m, "modes": {}}

    for mode in modes:
        torch.manual_seed(42)
        np.random.seed(42)
        tm = time.time()
        essais = []
        for idx, r in enumerate(racines):
            if mode == "libre_ns":
                e = simuler_libre(sim, r, pieces, contraindre_points=False)
            elif mode == "libre_ns_points":
                e = simuler_libre(sim, r, pieces, contraindre_points=True)
            else:
                e = simuler_buildcheck(sim, r, pieces, m=m)
                if sauver_ldr is not None and idx < 5:
                    sauver_ldr.mkdir(parents=True, exist_ok=True)
                    ecrire_ldr(e["parts"], sauver_ldr / f"survie_{idx:02d}.ldr")
                e.pop("parts", None)
            essais.append(e)
        sc = np.array([e["survie_collision"] for e in essais], float)
        resume = {
            "survie_collision_moy": round(float(sc.mean()), 2),
            "survie_collision_med": round(float(np.median(sc)), 1),
            "taux_100": round(float((sc >= pieces).mean()), 3),
            "secondes": round(time.time() - tm, 1),
        }
        if mode != "buildcheck":
            sn = np.array([e["survie_connexion"] for e in essais], float)
            resume["survie_connexion_moy"] = round(float(sn.mean()), 2)
            resume["causes"] = dict(Counter(e["cause"] for e in essais))
        else:
            resume["certifies_buildcheck"] = round(float(np.mean([e["buildcheck_ok"] for e in essais])), 3)
            resume["collisions_finales_tot"] = int(sum(e["collisions_finales"] for e in essais))
            resume["flottantes_finales_tot"] = int(sum(e["flottantes_finales"] for e in essais))
            resume["rejets_collision_moy"] = round(float(np.mean([e["rejets_collision"] for e in essais])), 1)
            resume["retours_moy"] = round(float(np.mean([e["retours"] for e in essais])), 2)
            resume["rang_moyen"] = round(float(np.mean([e["rang_moyen"] for e in essais])), 2)
        out["modes"][mode] = resume
        print(f"[{mode}] {json.dumps(resume, ensure_ascii=False)}", flush=True)

    out["secondes_tot"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--modele", required=True)
    a.add_argument("--jeu", default="data/copilote/jeu2")
    a.add_argument("--n", type=int, default=30)
    a.add_argument("--pieces", type=int, default=100)
    a.add_argument("--m", type=int, default=32)
    a.add_argument("--sortie")
    a.add_argument("--ldr")
    x = a.parse_args()
    res = evaluer(Path(x.modele), Path(x.jeu), n=x.n, pieces=x.pieces, m=x.m,
                  sauver_ldr=Path(x.ldr) if x.ldr else None)
    if x.sortie:
        Path(x.sortie).parent.mkdir(parents=True, exist_ok=True)
        Path(x.sortie).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("SURVIE " + json.dumps(res, ensure_ascii=False))
