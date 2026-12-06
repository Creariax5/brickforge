"""Scores et qualité.

- Bradley-Terry (algorithme MM) par question : un score par élément, avec une incertitude.
  Un « égal » compte une demi-victoire de chaque côté. Chaque vote est pondéré par la fiabilité
  de son calibreur.
- Fiabilité d'un calibreur : cohérence avec lui-même (paires répétées), réussite des paires « or »,
  accord avec la majorité des autres.
- Accord humains / juge IA : sur les paires où les humains ont une majorité nette.
"""
import math
import threading
import time
from collections import defaultdict

from . import config


def _paire(a, b):
    return (a, b) if a < b else (b, a)


def gagnant(v):
    """Renvoie (gagnant, perdant) ou None pour un égal."""
    if v["choix"] == "egal":
        return None
    return (v["a"], v["b"]) if v["choix"] == "a" else (v["b"], v["a"])


def bradley_terry(votes, poids=None, iterations=300, prior=1.0):
    """votes : liste de dict (a, b, choix, calibreur). Renvoie {element: (score_elo, ecart_type, n)}.
    prior : victoires virtuelles contre un adversaire moyen, pour que les éléments peu jugés restent près
    de la moyenne au lieu de partir à l'infini."""
    poids = poids or {}
    victoires = defaultdict(float)
    rencontres = defaultdict(float)   # (i, j) trié -> nombre pondéré de matchs
    n = defaultdict(int)
    for v in votes:
        w = poids.get(v.get("calibreur"), 1.0)
        a, b = v["a"], v["b"]
        rencontres[_paire(a, b)] += w
        n[a] += 1
        n[b] += 1
        g = gagnant(v)
        if g is None:
            victoires[a] += 0.5 * w
            victoires[b] += 0.5 * w
        else:
            victoires[g[0]] += w
    elements = set(n)
    if not elements:
        return {}
    p = {e: 1.0 for e in elements}
    voisins = defaultdict(list)
    for (i, j), m in rencontres.items():
        voisins[i].append((j, m))
        voisins[j].append((i, m))
    for _ in range(iterations):
        nouveau = {}
        for i in elements:
            denom = sum(m / (p[i] + p[j]) for j, m in voisins[i]) + 2 * prior / (p[i] + 1.0)
            nouveau[i] = (victoires[i] + prior) / denom
        # normalisation : moyenne géométrique = 1
        g = math.exp(sum(math.log(x) for x in nouveau.values()) / len(nouveau))
        delta = max(abs(nouveau[i] / g - p[i]) for i in elements)
        p = {i: nouveau[i] / g for i in elements}
        if delta < 1e-7:
            break
    res = {}
    for i in elements:
        info = sum(m * p[i] * p[j] / (p[i] + p[j]) ** 2 for j, m in voisins[i]) + prior * p[i] / (p[i] + 1) ** 2 * 2
        sd = 1 / math.sqrt(info) if info > 0 else float("inf")
        res[i] = (1500 + 400 * math.log10(p[i]), 400 / math.log(10) * sd, n[i])
    return res


def qualite_calibreurs(votes):
    """Renvoie {calibreur: {...mesures..., 'poids': w}}."""
    par = defaultdict(list)
    for v in votes:
        par[v["calibreur"]].append(v)
    # vote d'origine (hors contrôles) par calibreur et paire
    origine = {}
    for v in sorted(votes, key=lambda x: x["le"]):
        if v["controle"] is None:
            origine.setdefault((v["calibreur"], v["question"], _paire(v["a"], v["b"])), v)
    # majorité des autres par paire
    parpaire = defaultdict(list)
    for v in votes:
        if v["controle"] is None:
            parpaire[(v["question"], _paire(v["a"], v["b"]))].append(v)
    res = {}
    for c, vs in par.items():
        rep_ok = rep_n = or_ok = or_n = maj_ok = maj_n = 0
        rapides = sum(v["trop_rapide"] for v in vs)
        for v in vs:
            if v["controle"] == "repetition":
                o = origine.get((c, v["question"], _paire(v["a"], v["b"])))
                if o:
                    rep_n += 1
                    rep_ok += int(gagnant(o) == gagnant(v))
            elif v["controle"] == "or":
                if v["attendu"] is None:
                    continue
                or_n += 1
                g = gagnant(v)
                or_ok += int(g is not None and g[0] == v["attendu"])
            else:
                autres = [x for x in parpaire[(v["question"], _paire(v["a"], v["b"]))] if x["calibreur"] != c]
                if len(autres) >= 2:
                    cpt = defaultdict(int)
                    for x in autres:
                        cpt[gagnant(x)] += 1
                    top, nb = max(cpt.items(), key=lambda kv: kv[1])
                    if nb > len(autres) / 2 and top is not None:
                        maj_n += 1
                        maj_ok += int(gagnant(v) == top)
        w = 1.0
        if or_n >= 4 and or_ok / or_n < 0.6:
            w *= 0.2
        if rep_n >= 4:
            w *= 0.5 + 0.5 * (rep_ok / rep_n)
        if maj_n >= 10 and maj_ok / maj_n < 0.55:
            w *= 0.5
        if len(vs) and rapides / len(vs) > 0.3:
            w *= 0.5
        res[c] = {
            "votes": len(vs),
            "coherence": (rep_ok / rep_n) if rep_n else None, "repetitions": rep_n,
            "or": (or_ok / or_n) if or_n else None, "controles_or": or_n,
            "accord_majorite": (maj_ok / maj_n) if maj_n else None, "comparables": maj_n,
            "trop_rapides": rapides,
            "poids": round(w, 3),
        }
    return res


def majorite_humaine(votes, poids, min_calibreurs=2):
    """{(question, a, b trié): (gagnant, poids_total)} pour les paires avec une majorité pondérée nette (> 60 %)
    et au moins min_calibreurs calibreurs distincts (hors contrôles or et répétitions)."""
    tas = defaultdict(lambda: defaultdict(float))
    cals = defaultdict(set)
    for v in votes:
        if v["controle"] is not None:
            continue
        k = (v["question"],) + _paire(v["a"], v["b"])
        tas[k][gagnant(v)] += poids.get(v["calibreur"], 1.0)
        cals[k].add(v["calibreur"])
    res = {}
    for k, cpt in tas.items():
        if len(cals[k]) < min_calibreurs:
            continue
        total = sum(cpt.values())
        top, w = max(cpt.items(), key=lambda kv: kv[1])
        if top is not None and total > 0 and w / total > 0.6:
            res[k] = (top[0], total)
    return res


def accord_juges(votes_juge, majorite):
    par = defaultdict(lambda: [0, 0, 0])   # accord, désaccord, égal
    for v in votes_juge:
        k = (v["question"],) + _paire(v["a"], v["b"])
        if k not in majorite:
            continue
        g = gagnant(v)
        if g is None:
            par[v["juge"]][2] += 1
        elif g[0] == majorite[k][0]:
            par[v["juge"]][0] += 1
        else:
            par[v["juge"]][1] += 1
    return {j: {"accord": a, "desaccord": d, "egal": e, "taux": a / (a + d + e) if (a + d + e) else None} for j, (a, d, e) in par.items()}


def accord_inter_humains(votes):
    """Proportion de paires de votes concordants entre deux calibreurs différents sur la même paire."""
    parpaire = defaultdict(list)
    for v in votes:
        if v["controle"] is None:
            parpaire[(v["question"], _paire(v["a"], v["b"]))].append(v)
    ok = tot = 0
    for vs in parpaire.values():
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                if vs[i]["calibreur"] != vs[j]["calibreur"]:
                    tot += 1
                    ok += int(gagnant(vs[i]) == gagnant(vs[j]))
    return {"paires_de_votes": tot, "accord": ok / tot if tot else None}


class Cache:
    """Recalcule les scores au plus toutes les 15 s ou tous les 25 votes."""
    def __init__(self):
        self.t = 0
        self.n = -1
        self.val = None
        self._lock = threading.Lock()

    def obtenir(self, con, force=False):
        with self._lock:
            n = con.execute("SELECT COUNT(*) FROM votes").fetchone()[0]
            if force or self.val is None or n - self.n >= 25 or time.time() - self.t > 15:
                self.val = calculer(con)
                self.n, self.t = n, time.time()
            return self.val


def charger_votes(con):
    els = {r["id"]: dict(r) for r in con.execute("SELECT * FROM elements")}
    vs = []
    for r in con.execute("SELECT * FROM votes ORDER BY le"):
        v = dict(r)
        if v["controle"] == "or":
            ea, eb = els.get(v["a"], {}), els.get(v["b"], {})
            if ea.get("type") == "abime" and ea.get("parent") == v["b"]:
                v["attendu"] = v["b"]
            elif eb.get("type") == "abime" and eb.get("parent") == v["a"]:
                v["attendu"] = v["a"]
            else:
                v["attendu"] = v["a"] if ea.get("type") == "officielle" else v["b"] if eb.get("type") == "officielle" else None
            # contrôle sur une version abîmée désactivée (dégât invisible, par exemple) : il ne mesure rien, on l'écarte
            if not (ea.get("actif", 1) and eb.get("actif", 1)):
                v["attendu"] = None
        vs.append(v)
    return vs, els


def calculer(con):
    votes, els = charger_votes(con)
    qual = qualite_calibreurs(votes)
    poids = {c: q["poids"] for c, q in qual.items()}
    scores = {}
    for q in config.QUESTIONS:
        scores[q] = bradley_terry([v for v in votes if v["question"] == q and v["controle"] is None], poids)
    maj = majorite_humaine(votes, poids)
    juges = [dict(r) for r in con.execute("SELECT * FROM votes_juge")]
    return {
        "scores": scores,
        "calibreurs": qual,
        "majorite": maj,
        "juges": accord_juges(juges, maj),
        "inter_humains": accord_inter_humains(votes),
        "nb_votes": len(votes),
        "elements": els,
    }
