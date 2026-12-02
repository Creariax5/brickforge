"""Serveur de la page de calibrage.

Lancer en local :
    .venv/bin/python -m calibrage.server            # http://127.0.0.1:8100
En ligne : voir calibrage/README.md (hôte, clé d'admin, données hors dépôt).
"""
import base64
import json
import os
import re
import time
from pathlib import Path

from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from . import config, db, scheduler, scoring

ICI = Path(__file__).resolve().parent
STATIQUE = ICI / "static"
app = FastAPI(title="Brick Forge — calibrage du juge")
CACHE = scoring.Cache()

SERVIES = """CREATE TABLE IF NOT EXISTS servies (
    calibreur TEXT PRIMARY KEY, question TEXT, a TEXT, b TEXT, controle TEXT, le REAL)"""


def _con():
    con = db.connecter()
    con.execute(SERVIES)
    return con


def _calibreur(con, jeton):
    r = con.execute("SELECT * FROM calibreurs WHERE id=?", (jeton,)).fetchone()
    if not r:
        raise HTTPException(401, "calibreur inconnu : recharge la page pour te réinscrire")
    return dict(r)


def _admin(cle):
    if not config.CLE_ADMIN or cle != config.CLE_ADMIN:
        raise HTTPException(403, "clé d'administration absente ou fausse (variable CALIBRAGE_ADMIN)")


def _element_public(e):
    return {"id": e["id"], "url": f"/img/{e['image']}"}


def _servir(con, jeton):
    etat = CACHE.obtenir(con)
    p = scheduler.prochaine(con, jeton, etat)
    if not p:
        return None
    con.execute("INSERT OR REPLACE INTO servies VALUES (?,?,?,?,?,?)", (jeton, p["question"], p["a"], p["b"], p["controle"], time.time()))
    con.commit()
    els = {r["id"]: dict(r) for r in con.execute("SELECT * FROM elements WHERE id IN (?,?)", (p["a"], p["b"]))}
    sujet = els[p["a"]]["sujet"] or els[p["b"]]["sujet"] or ""
    texte = config.QUESTIONS[p["question"]]["texte"].format(sujet=sujet)
    # le contrôle n'est jamais envoyé au navigateur
    return {"question": p["question"], "texte": texte, "a": _element_public(els[p["a"]]), "b": _element_public(els[p["b"]])}


def _compteur(con, jeton):
    return con.execute("SELECT COUNT(*) FROM votes WHERE calibreur=?", (jeton,)).fetchone()[0]


@app.get("/")
def page():
    return FileResponse(STATIQUE / "index.html")


@app.get("/stats")
def page_stats():
    return FileResponse(STATIQUE / "stats.html")


@app.get("/static/{nom}")
def statique(nom: str):
    f = STATIQUE / nom
    if not re.fullmatch(r"[\w.-]+", nom) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/img/{nom}")
def image(nom: str):
    f = config.IMAGES / nom
    if not re.fullmatch(r"[\w.-]+", nom) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/calibreur")
def inscrire(corps: dict = Body(...)):
    with db.session() as con:
        return {"jeton": db.nouveau_calibreur(con, str(corps.get("pseudo", "")))}


@app.get("/api/suivante")
def suivante(jeton: str):
    con = _con()
    try:
        c = _calibreur(con, jeton)
        return {"paire": _servir(con, jeton), "votes": _compteur(con, jeton), "pseudo": c["pseudo"]}
    finally:
        con.close()


@app.post("/api/vote")
def voter(corps: dict = Body(...)):
    jeton, choix = corps.get("jeton"), corps.get("choix")
    if choix not in ("a", "b", "egal"):
        raise HTTPException(400, "choix : a, b ou egal")
    con = _con()
    try:
        _calibreur(con, jeton)
        s = con.execute("SELECT * FROM servies WHERE calibreur=?", (jeton,)).fetchone()
        if not s or s["a"] != corps.get("a") or s["b"] != corps.get("b"):
            raise HTTPException(409, "cette paire n'est plus celle qui t'a été servie")
        t = int(corps.get("temps_ms") or 0)
        con.execute(
            "INSERT INTO votes(calibreur, question, a, b, choix, temps_ms, controle, trop_rapide, le) VALUES (?,?,?,?,?,?,?,?,?)",
            (jeton, s["question"], s["a"], s["b"], choix, t, s["controle"], int(0 < t < config.TEMPS_MIN_MS), time.time()),
        )
        con.execute("DELETE FROM servies WHERE calibreur=?", (jeton,))
        con.commit()
        return {"paire": _servir(con, jeton), "votes": _compteur(con, jeton)}
    finally:
        con.close()


@app.get("/api/stats")
def stats():
    con = _con()
    try:
        r = CACHE.obtenir(con, force=True)
        pseudos = {x["id"]: x["pseudo"] for x in con.execute("SELECT id, pseudo FROM calibreurs")}
    finally:
        con.close()
    els = r["elements"]
    classements = {}
    for q, sc in r["scores"].items():
        classements[q] = sorted(
            [{"id": i, "score": round(s, 1), "incertitude": round(sd, 1), "comparaisons": n,
              "type": els[i]["type"], "sujet": els[i]["sujet"], "url": f"/img/{els[i]['image']}"}
             for i, (s, sd, n) in sc.items() if i in els],
            key=lambda x: -x["score"])
    # jamais les jetons en public : seulement les pseudos
    cal = [dict(pseudo=pseudos.get(c, "?"), **q) for c, q in r["calibreurs"].items()]
    cal.sort(key=lambda x: -x["votes"])
    return {
        "votes": r["nb_votes"], "elements": len([e for e in els.values() if e["actif"]]),
        "classements": classements, "calibreurs": cal,
        "inter_humains": r["inter_humains"], "juges": r["juges"],
        "paires_avec_majorite": len(r["majorite"]),
    }


# --- administration (clé dans l'en-tête X-Cle-Admin) ---

@app.post("/api/admin/elements")
def admin_elements(corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {elements: [{id, type, sujet?, parent?, meta?, image_base64, extension}]}"""
    _admin(x_cle_admin)
    ajoutes = []
    with db.session() as con:
        for e in corps.get("elements", []):
            if not re.fullmatch(r"[\w.-]+", e["id"]):
                raise HTTPException(400, f"id invalide : {e['id']}")
            nom = f"{e['id']}.{e.get('extension', 'png')}"
            (config.IMAGES / nom).write_bytes(base64.b64decode(e["image_base64"]))
            db.ajouter_element(con, e["id"], nom, e["type"], e.get("sujet"), e.get("parent"), e.get("meta"))
            ajoutes.append(e["id"])
    return {"ajoutes": ajoutes}


@app.get("/api/admin/paires_pour_juge")
def admin_paires(n: int = 50, x_cle_admin: str = Header("")):
    """Paires à faire juger par une IA : d'abord celles où les humains ont une majorité nette."""
    _admin(x_cle_admin)
    con = _con()
    try:
        r = CACHE.obtenir(con, force=True)
        els = r["elements"]
        deja = {(v["juge"], v["question"], v["a"], v["b"]) for v in con.execute("SELECT * FROM votes_juge")}
    finally:
        con.close()
    out = []
    for (q, a, b), (g, poids) in sorted(r["majorite"].items(), key=lambda kv: -kv[1][1]):
        sujet = els[a]["sujet"] or els[b]["sujet"] or ""
        out.append({"question": q, "texte": config.QUESTIONS[q]["texte"].format(sujet=sujet),
                    "a": a, "b": b, "image_a": els[a]["image"], "image_b": els[b]["image"]})
        if len(out) >= n:
            break
    return {"paires": out, "deja_jugees": len(deja)}


@app.post("/api/admin/juge")
def admin_juge(corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {juge, votes: [{question, a, b, choix, detail?}]}"""
    _admin(x_cle_admin)
    with db.session() as con:
        for v in corps.get("votes", []):
            con.execute("INSERT INTO votes_juge(juge, question, a, b, choix, detail, le) VALUES (?,?,?,?,?,?,?)",
                        (corps["juge"], v["question"], v["a"], v["b"], v["choix"], v.get("detail"), time.time()))
    return {"ok": True}


@app.get("/api/admin/export")
def admin_export(x_cle_admin: str = Header("")):
    _admin(x_cle_admin)
    con = _con()
    try:
        return JSONResponse({
            "elements": [dict(r) for r in con.execute("SELECT * FROM elements")],
            "votes": [dict(r) for r in con.execute("SELECT * FROM votes")],
            "votes_juge": [dict(r) for r in con.execute("SELECT * FROM votes_juge")],
            "calibreurs": [{"id": r["id"], "pseudo": r["pseudo"], "cree_le": r["cree_le"]} for r in con.execute("SELECT * FROM calibreurs")],
        })
    finally:
        con.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("CALIBRAGE_HOTE", "127.0.0.1"), port=int(os.environ.get("CALIBRAGE_PORT", "8100")), log_level="warning")
