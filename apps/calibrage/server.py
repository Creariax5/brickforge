"""Serveur de la page de calibrage.

Lancer en local :
    .venv/bin/python -m calibrage.server            # http://127.0.0.1:8100
En ligne : voir apps/calibrage/README.md et deploy/calibrage/ (connexion Google, droits, données hors dépôt).
Avec CALIBRAGE_GOOGLE_CLIENT_ID défini, chaque calibreur se connecte avec Google (auth.py) ; sinon, simple pseudo.
"""
import base64
import json
import os
import re
import secrets
import time
from pathlib import Path

from html import escape

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from . import auth, config, db, scheduler, scoring

ICI = Path(__file__).resolve().parent
STATIQUE = ICI / "static"
auth.verifier_config()
app = FastAPI(title="Brick Forge — calibrage du juge", docs_url=None, redoc_url=None, openapi_url=None)
CACHE = scoring.Cache()

SERVIES = """CREATE TABLE IF NOT EXISTS servies (
    calibreur TEXT PRIMARY KEY, question TEXT, a TEXT, b TEXT, controle TEXT, le REAL, vue TEXT)"""


def _con():
    con = db.connecter()
    con.execute(SERVIES)
    db._colonne(con, "servies", "vue", "TEXT")
    return con


def _calibreur(con, jeton):
    r = con.execute("SELECT * FROM calibreurs WHERE id=?", (jeton,)).fetchone()
    if not r:
        raise HTTPException(401, "calibreur inconnu : recharge la page pour te réinscrire")
    return dict(r)


def _jeton(con, request, jeton):
    """Connecté avec Google : le calibreur lié au compte. En local : le jeton envoyé par le navigateur."""
    s = auth.exiger(request, "testeur")
    if s is None:
        return jeton
    j = db.calibreur_google(con, s["email"], s["nom"])
    con.commit()
    return j


def _admin(cle, request=None, role="admin"):
    """Clé d'administration (scripts), ou session Google avec le rôle demandé."""
    if config.CLE_ADMIN and secrets.compare_digest(cle.encode(), config.CLE_ADMIN.encode()):
        return
    if request is not None and auth.active():
        s = auth.session(request)
        if s and role in s["roles"]:
            return
    raise HTTPException(403, "accès refusé : clé d'administration (X-Cle-Admin) ou compte autorisé")


def _element_public(e, image=None):
    return {"id": e["id"], "url": f"img/{image or e['image']}"}


def _servir(con, jeton):
    etat = CACHE.obtenir(con)
    p = scheduler.prochaine(con, jeton, etat)
    if not p:
        return None
    con.execute("INSERT OR REPLACE INTO servies(calibreur, question, a, b, controle, le, vue) VALUES (?,?,?,?,?,?,?)",
                (jeton, p["question"], p["a"], p["b"], p["controle"], time.time(), p["vue"]))
    con.commit()
    els = {r["id"]: dict(r) for r in con.execute("SELECT * FROM elements WHERE id IN (?,?)", (p["a"], p["b"]))}
    sujet = els[p["a"]]["sujet"] or els[p["b"]]["sujet"] or ""
    texte = config.QUESTIONS[p["question"]]["texte"].format(sujet=sujet)
    # le contrôle n'est jamais envoyé au navigateur
    vues = db.vues_par_element(con)
    ia, ib = vues.get(p["a"], {}).get(p["vue"]), vues.get(p["b"], {}).get(p["vue"])
    # le contrôle n'est jamais envoyé au navigateur ; la vue non plus (inutile pour juger)
    return {"question": p["question"], "texte": texte, "a": _element_public(els[p["a"]], ia), "b": _element_public(els[p["b"]], ib)}


def _compteur(con, jeton):
    return con.execute("SELECT COUNT(*) FROM votes WHERE calibreur=?", (jeton,)).fetchone()[0]


@app.middleware("http")
async def pas_d_indexation(request, suite):
    rep = await suite(request)
    rep.headers["X-Robots-Tag"] = "noindex, nofollow"
    return rep


@app.get("/")
def page():
    return FileResponse(STATIQUE / "index.html")


@app.get("/stats")
def page_stats(request: Request):
    if auth.active():
        s = auth.session(request)
        if not s or "lecteur" not in s["roles"]:
            return RedirectResponse("./")
    return FileResponse(STATIQUE / "stats.html")


# --- connexion Google (version en ligne) ---

@app.get("/api/moi")
def moi(request: Request):
    if not auth.active():
        return {"mode": "local"}
    s = auth.session(request)
    if not s:
        return {"mode": "google", "connecte": False}
    return {"mode": "google", "connecte": True, "nom": s["nom"], "email": s["email"], "roles": sorted(s["roles"])}


@app.get("/auth/google")
def connexion():
    if not auth.active():
        raise HTTPException(404)
    etat = auth.nouvel_etat()
    rep = RedirectResponse(auth.url_google(etat))
    rep.set_cookie(auth.COOKIE_ETAT, etat, max_age=600, httponly=True, secure=True, samesite="lax")
    return rep


def _page_refus(email):
    return HTMLResponse(
        '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/static/style.css">'
        '<section><h1>Accès pas encore ouvert</h1><p>Le compte <b>' + escape(email) + '</b> n\'a pas encore accès au calibrage. '
        'Envoie cette adresse à Florian pour qu\'il l\'ajoute.</p><p><a href="/auth/deconnexion">Changer de compte</a></p></section>',
        status_code=403)


@app.get("/auth/google/callback")
def connexion_retour(request: Request, code: str = "", state: str = ""):
    if not auth.active():
        raise HTTPException(404)
    attendu = request.cookies.get(auth.COOKIE_ETAT)
    if not code or not attendu or not secrets.compare_digest(state.encode(), attendu.encode()):
        return RedirectResponse("../../")
    ident = auth.identite(code)
    if not auth.roles(ident["email"]):
        rep = _page_refus(ident["email"])
    else:
        rep = RedirectResponse("../../")
        rep.set_cookie(auth.COOKIE, auth.signer({**ident, "exp": int(time.time()) + auth.DUREE}),
                       max_age=auth.DUREE, httponly=True, secure=True, samesite="lax")
    rep.delete_cookie(auth.COOKIE_ETAT)
    return rep


@app.get("/auth/deconnexion")
def deconnexion():
    rep = RedirectResponse("../")
    rep.delete_cookie(auth.COOKIE)
    return rep


@app.get("/static/{nom}")
def statique(nom: str):
    f = STATIQUE / nom
    if not re.fullmatch(r"[\w.-]+", nom) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/img/{nom}")
def image(nom: str, request: Request):
    auth.exiger(request, "testeur")
    f = config.IMAGES / nom
    if not re.fullmatch(r"[\w.-]+", nom) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/calibreur")
def inscrire(corps: dict = Body(...)):
    if auth.active():
        raise HTTPException(400, "en ligne, on se connecte avec Google")
    with db.session() as con:
        return {"jeton": db.nouveau_calibreur(con, str(corps.get("pseudo", "")))}


@app.get("/api/suivante")
def suivante(request: Request, jeton: str = ""):
    con = _con()
    try:
        jeton = _jeton(con, request, jeton)
        c = _calibreur(con, jeton)
        return {"paire": _servir(con, jeton), "votes": _compteur(con, jeton), "pseudo": c["pseudo"]}
    finally:
        con.close()


@app.post("/api/vote")
def voter(request: Request, corps: dict = Body(...)):
    choix = corps.get("choix")
    if choix not in ("a", "b", "egal"):
        raise HTTPException(400, "choix : a, b ou egal")
    con = _con()
    try:
        jeton = _jeton(con, request, corps.get("jeton"))
        _calibreur(con, jeton)
        s = con.execute("SELECT * FROM servies WHERE calibreur=?", (jeton,)).fetchone()
        if not s or s["a"] != corps.get("a") or s["b"] != corps.get("b"):
            raise HTTPException(409, "cette paire n'est plus celle qui t'a été servie")
        t = int(corps.get("temps_ms") or 0)
        con.execute(
            "INSERT INTO votes(calibreur, question, a, b, choix, temps_ms, controle, trop_rapide, le, vue) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (jeton, s["question"], s["a"], s["b"], choix, t, s["controle"], int(0 < t < config.TEMPS_MIN_MS), time.time(), s["vue"]),
        )
        con.execute("DELETE FROM servies WHERE calibreur=?", (jeton,))
        con.commit()
        return {"paire": _servir(con, jeton), "votes": _compteur(con, jeton)}
    finally:
        con.close()


@app.get("/api/stats")
def stats(request: Request):
    auth.exiger(request, "lecteur")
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
              "type": els[i]["type"], "sujet": els[i]["sujet"], "url": f"img/{els[i]['image']}"}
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


# --- administration : clé dans l'en-tête X-Cle-Admin, ou compte Google admin (lecteur pour l'export) ---

EXTENSIONS = ("png", "jpg", "jpeg", "webp")


@app.post("/api/admin/elements")
def admin_elements(request: Request, corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {elements: [{id, type, sujet?, parent?, meta?, famille?, actif?, image_base64?, extension?}]}
    Sans image_base64, seules les informations changent (par exemple actif : 0 pour désactiver) ; l'image reste."""
    _admin(x_cle_admin, request)
    ajoutes = []
    with db.session() as con:
        for e in corps.get("elements", []):
            # pas d'id « . » ni « .. », extension connue : le fichier reste dans IMAGES
            if not re.fullmatch(r"\w[\w.-]*", e["id"]):
                raise HTTPException(400, f"id invalide : {e['id']}")
            if e.get("extension", "png") not in EXTENSIONS:
                raise HTTPException(400, f"extension invalide : {e.get('extension')}")
            if e.get("image_base64"):
                nom = f"{e['id']}.{e.get('extension', 'png')}"
                (config.IMAGES / nom).write_bytes(base64.b64decode(e["image_base64"]))
            else:
                r = con.execute("SELECT image FROM elements WHERE id=?", (e["id"],)).fetchone()
                if not r:
                    raise HTTPException(400, f"nouvel élément sans image : {e['id']}")
                nom = r["image"]
            db.ajouter_element(con, e["id"], nom, e["type"], e.get("sujet"), e.get("parent"), e.get("meta"),
                               actif=bool(e.get("actif", True)), famille=e.get("famille"))
            ajoutes.append(e["id"])
    return {"ajoutes": ajoutes}


@app.post("/api/admin/vues")
def admin_vues(request: Request, corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {vues: [{element, vue, image_base64}]} — autres rendus d'éléments déjà présents."""
    _admin(x_cle_admin, request)
    ajoutees = []
    with db.session() as con:
        connus = {r["id"] for r in con.execute("SELECT id FROM elements")}
        for v in corps.get("vues", []):
            if v["element"] not in connus:
                raise HTTPException(400, f"élément inconnu : {v['element']}")
            if not re.fullmatch(r"[\w/.-]+", v["vue"]) or v["vue"] == config.VUE_DEFAUT:
                raise HTTPException(400, f"vue invalide : {v['vue']}")
            nom = f"{v['element']}__{v['vue'].replace('/', '-')}.png"
            (config.IMAGES / nom).write_bytes(base64.b64decode(v["image_base64"]))
            db.ajouter_vue(con, v["element"], v["vue"], nom)
            ajoutees.append([v["element"], v["vue"]])
    return {"ajoutees": ajoutees}


@app.get("/api/admin/inventaire")
def admin_inventaire(request: Request, x_cle_admin: str = Header("")):
    """Ce que le serveur a : éléments (informations + empreinte de l'image) et vues. Sert à calibrage.publier."""
    _admin(x_cle_admin, request)
    con = _con()
    try:
        return {"elements": db.inventaire(con)}
    finally:
        con.close()


@app.get("/api/admin/paires_pour_juge")
def admin_paires(request: Request, n: int = 50, x_cle_admin: str = Header("")):
    """Paires à faire juger par une IA : d'abord celles où les humains ont une majorité nette."""
    _admin(x_cle_admin, request, "lecteur")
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
def admin_juge(request: Request, corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {juge, votes: [{question, a, b, choix, detail?}]}"""
    _admin(x_cle_admin, request, "lecteur")
    with db.session() as con:
        for v in corps.get("votes", []):
            con.execute("INSERT INTO votes_juge(juge, question, a, b, choix, detail, le) VALUES (?,?,?,?,?,?,?)",
                        (corps["juge"], v["question"], v["a"], v["b"], v["choix"], v.get("detail"), time.time()))
    return {"ok": True}


@app.get("/api/admin/export")
def admin_export(request: Request, x_cle_admin: str = Header("")):
    """Toute la base, sans les emails : de quoi refaire les scores ou entraîner un modèle de préférence."""
    _admin(x_cle_admin, request, "lecteur")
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
