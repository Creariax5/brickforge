"""Choix de la prochaine paire pour un calibreur.

Ordre de priorité, tiré au sort selon les parts de config :
1. contrôle de répétition : une paire déjà jugée par ce calibreur, côtés inversés ;
2. contrôle « or » : une officielle contre sa version abîmée (réponse attendue connue) ;
3. recouvrement : une paire déjà jugée par 1 ou 2 autres personnes, pour croiser les avis ;
4. exploration : l'élément le moins jugé (les nouveaux passent en premier), contre un élément de score
   proche (les paires serrées apprennent le plus), jamais une paire déjà vue par ce calibreur.

Une paire ne réunit que des modèles de la même famille. Elle est montrée sous une vue que les deux modèles ont,
tirée au sort ; une répétition reprend la vue du vote d'origine.
"""
import random
from collections import defaultdict

from . import config


def _paire(a, b):
    return (a, b) if a < b else (b, a)


def paires_permises(question, els):
    regle = config.QUESTIONS[question]["paires"]
    ids = [e["id"] for e in els]
    if regle == "toutes":
        return None  # trop nombreuses pour être listées ; on tire au sort
    par_sujet = defaultdict(list)
    for e in els:
        if e["sujet"]:
            par_sujet[e["sujet"]].append(e["id"])
    out = []
    fam = {e["id"]: e.get("famille") for e in els}
    for groupe in par_sujet.values():
        for i in range(len(groupe)):
            for j in range(i + 1, len(groupe)):
                if fam[groupe[i]] == fam[groupe[j]]:
                    out.append(_paire(groupe[i], groupe[j]))
    return out


def choisir_vue(vues, a, b, rng=random):
    communes = sorted(set(vues.get(a, {})) & set(vues.get(b, {}))) or [config.VUE_DEFAUT]
    return rng.choice(communes)


def prochaine(con, calibreur, etat, rng=random, questions=None):
    p = _prochaine(con, calibreur, etat, rng, questions=questions)
    if p and not p.get("vue"):
        from . import db
        p["vue"] = choisir_vue(db.vues_par_element(con), p["a"], p["b"], rng)
    return p


def _prochaine(con, calibreur, etat, rng=random, questions=None):
    els = [dict(r) for r in con.execute("SELECT * FROM elements WHERE actif=1")]
    if len(els) < 2:
        return None
    parid = {e["id"]: e for e in els}
    mes = [dict(r) for r in con.execute("SELECT question, a, b, choix, controle, vue FROM votes WHERE calibreur=?", (calibreur,))]
    vus = {(v["question"],) + _paire(v["a"], v["b"]) for v in mes}
    nmes = len(mes)

    # question (jamais de mutation de config.QUESTIONS : sûr sous concurrence)
    source_qs = list(config.QUESTIONS) if questions is None else [q for q in questions if q in config.QUESTIONS]
    qs = [q for q in source_qs if q != "ressemblance" or paires_permises(q, els)]
    if not qs:
        return None
    question = rng.choices(qs, weights=[config.QUESTIONS[q]["poids"] for q in qs])[0]

    def emballer(a, b, controle=None):
        if rng.random() < 0.5:
            a, b = b, a
        return {"question": question, "a": a, "b": b, "controle": controle}

    tirage = rng.random()
    p_rep = config.PART_CONTROLE_REPETITION
    p_or = p_rep + config.PART_CONTROLE_OR
    p_rec = p_or + config.PART_RECOUVREMENT

    # 1. répétition
    if tirage < p_rep and nmes >= config.MIN_VOTES_AVANT_REPETITION:
        deja = [v for v in mes if v["question"] == question and v["controle"] is None and v["a"] in parid and v["b"] in parid]
        deja_rep = {_paire(v["a"], v["b"]) for v in mes if v["question"] == question and v["controle"] == "repetition"}
        deja = [v for v in deja if _paire(v["a"], v["b"]) not in deja_rep]
        if deja:
            v = rng.choice(deja)
            return {"question": question, "a": v["b"], "b": v["a"], "controle": "repetition", "vue": v["vue"] or config.VUE_DEFAUT}
    # 2. or
    elif tirage < p_or:
        ors = [(e["parent"], e["id"]) for e in els if e["type"] == "abime" and e["parent"] in parid]
        if question == "ressemblance":
            ors = [p for p in ors if parid[p[0]]["sujet"]]
        if ors:
            non_vus = [p for p in ors if (question,) + _paire(p[0], p[1]) not in vus]
            a, b = rng.choice(non_vus or ors)
            return emballer(a, b, "or")

    # paires ordinaires permises pour cette question
    permises = paires_permises(question, els)
    permises_set = set(permises) if permises is not None else None
    compte = defaultdict(int)
    for r in con.execute("SELECT a, b, calibreur FROM votes WHERE question=? AND controle IS NULL", (question,)):
        compte[_paire(r["a"], r["b"])] += 1

    # 3. recouvrement
    if p_or <= tirage < p_rec:
        cand = [p for p, n in compte.items() if 0 < n < config.VOTES_CIBLE_PAR_PAIRE and (question,) + p not in vus
                and p[0] in parid and p[1] in parid and (permises_set is None or p in permises_set)
                and parid[p[0]]["famille"] == parid[p[1]]["famille"]]
        if cand:
            a, b = rng.choice(cand)
            return emballer(a, b)

    # 4. exploration
    scores = (etat or {}).get("scores", {}).get(question, {})
    njuge = defaultdict(int)
    for (a, b), n in compte.items():
        njuge[a] += n
        njuge[b] += n
    if permises is not None:
        libres = [p for p in permises if (question,) + p not in vus and p[0] in parid and p[1] in parid]
        if not libres:
            autres_qs = [q for q in qs if q != question]
            return _prochaine(con, calibreur, etat, rng, questions=autres_qs) if autres_qs else None
        libres.sort(key=lambda p: (njuge[p[0]] + njuge[p[1]], rng.random()))
        a, b = libres[0] if rng.random() < 0.7 else rng.choice(libres[: max(1, len(libres) // 3)])
        return emballer(a, b)
    ids = sorted(parid, key=lambda i: (njuge[i], rng.random()))
    for a in ids:
        sa = scores.get(a, (1500, 0, 0))[0]
        autres = [b for b in parid if b != a and (question,) + _paire(a, b) not in vus
                  and parid[b]["famille"] == parid[a]["famille"]]
        if not autres:
            continue
        autres.sort(key=lambda b: abs(scores.get(b, (1500, 0, 0))[0] - sa) + rng.random() * 150)
        return emballer(a, autres[0])
    autres_qs = [q for q in qs if q != question]
    return _prochaine(con, calibreur, etat, rng, questions=autres_qs) if autres_qs else None
