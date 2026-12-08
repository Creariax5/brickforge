"""Serveur de la page de calibrage.

Lancer en local :
    .venv/bin/python -m calibrage.server            # http://127.0.0.1:8100
En ligne : voir apps/calibrage/README.md et deploy/calibrage/ (connexion Google, droits, données hors dépôt).
Avec CALIBRAGE_GOOGLE_CLIENT_ID défini, chaque calibreur se connecte avec Google (auth.py) ; sinon, simple pseudo.
"""
import base64
import binascii
import hashlib
import os
import random
import re
import secrets
import tempfile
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

def _con():
    return db.connecter()


def _ecrire_atomique(dest: Path, octets: bytes):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(octets)
        nom_tmp = tmp.name
    os.replace(nom_tmp, dest)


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
        '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="../../static/style.css">'
        '<section><h1>Accès pas encore ouvert</h1><p>Le compte <b>' + escape(email) + '</b> n\'a pas encore accès au calibrage. '
        'Envoie cette adresse à Florian pour qu\'il l\'ajoute.</p><p><a href="../../auth/deconnexion">Changer de compte</a></p></section>',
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
@app.post("/auth/deconnexion")
def deconnexion():
    rep = RedirectResponse("../", status_code=303)
    rep.delete_cookie(auth.COOKIE, httponly=True, secure=True, samesite="lax")
    return rep


@app.get("/static/{nom}")
def statique(nom: str):
    f = (STATIQUE / nom).resolve()
    if not re.fullmatch(r"\w[\w.-]*", nom) or f.parent != STATIQUE.resolve() or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/img/{nom}")
def image(nom: str, request: Request):
    auth.exiger(request, "testeur")
    f = (config.IMAGES / nom).resolve()
    if not re.fullmatch(r"\w[\w.-]*", nom) or f.parent != config.IMAGES.resolve() or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, headers={"Cache-Control": "private, max-age=0, must-revalidate"})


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
    try:
        t = int(corps.get("temps_ms") or 0)
    except (TypeError, ValueError):
        raise HTTPException(400, "temps_ms invalide")
    con = _con()
    try:
        jeton = _jeton(con, request, corps.get("jeton"))
        _calibreur(con, jeton)
        q_req = corps.get("question")
        if q_req is not None:
            s = con.execute(
                "DELETE FROM servies WHERE calibreur=? AND a=? AND b=? AND question=? RETURNING *",
                (jeton, corps.get("a"), corps.get("b"), q_req),
            ).fetchone()
        else:
            s = con.execute(
                "DELETE FROM servies WHERE calibreur=? AND a=? AND b=? RETURNING *",
                (jeton, corps.get("a"), corps.get("b")),
            ).fetchone()
        if not s:
            raise HTTPException(409, "cette paire n'est plus celle qui t'a été servie")
        maintenant = time.time()
        serveur_ms = max(0, int((maintenant - (s["le"] or maintenant)) * 1000))
        t_eff = min(t, serveur_ms) if t > 0 else serveur_ms
        con.execute(
            "INSERT INTO votes(calibreur, question, a, b, choix, temps_ms, controle, trop_rapide, le, vue) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (jeton, s["question"], s["a"], s["b"], choix, t_eff, s["controle"], int(t_eff < config.TEMPS_MIN_MS), maintenant, s["vue"]),
        )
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
    items = corps.get("elements", [])
    if not isinstance(items, list):
        raise HTTPException(400, "elements doit être une liste")
    prepares = []
    with db.session() as con:
        for e in items:
            if not isinstance(e, dict) or "id" not in e or "type" not in e:
                raise HTTPException(400, "élément incomplet (id et type requis)")
            if not isinstance(e["id"], str) or not re.fullmatch(r"\w[\w.-]*", e["id"]):
                raise HTTPException(400, f"id invalide : {e['id']}")
            ext = e.get("extension", "png")
            if ext not in EXTENSIONS:
                raise HTTPException(400, f"extension invalide : {ext}")
            if e.get("image_base64"):
                try:
                    octets = base64.b64decode(e["image_base64"], validate=True)
                except (ValueError, binascii.Error):
                    raise HTTPException(400, f"image_base64 invalide pour {e['id']}")
                nom = f"{e['id']}.{ext}"
            else:
                r = con.execute("SELECT image FROM elements WHERE id=?", (e["id"],)).fetchone()
                if not r:
                    raise HTTPException(400, f"nouvel élément sans image : {e['id']}")
                octets = None
                nom = r["image"]
            prepares.append((e, nom, octets))
        for _, nom, octets in prepares:
            if octets is not None:
                _ecrire_atomique(config.IMAGES / nom, octets)
        ajoutes = []
        for e, nom, _ in prepares:
            db.ajouter_element(con, e["id"], nom, e["type"], e.get("sujet"), e.get("parent"), e.get("meta"),
                               actif=bool(e.get("actif", True)), famille=e.get("famille"))
            ajoutes.append(e["id"])
    return {"ajoutes": ajoutes}


@app.post("/api/admin/vues")
def admin_vues(request: Request, corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {vues: [{element, vue, image_base64}]} — autres rendus d'éléments déjà présents."""
    _admin(x_cle_admin, request)
    items = corps.get("vues", [])
    if not isinstance(items, list):
        raise HTTPException(400, "vues doit être une liste")
    prepares = []
    with db.session() as con:
        connus = {r["id"] for r in con.execute("SELECT id FROM elements")}
        for v in items:
            if not isinstance(v, dict) or not {"element", "vue", "image_base64"} <= v.keys():
                raise HTTPException(400, "vue incomplète (element, vue, image_base64 requis)")
            if v["element"] not in connus:
                raise HTTPException(400, f"élément inconnu : {v['element']}")
            if not isinstance(v["vue"], str) or not re.fullmatch(r"\w[\w/.-]*", v["vue"]) or ".." in v["vue"] or v["vue"] == config.VUE_DEFAUT:
                raise HTTPException(400, f"vue invalide : {v['vue']}")
            try:
                octets = base64.b64decode(v["image_base64"], validate=True)
            except (ValueError, binascii.Error):
                raise HTTPException(400, f"image_base64 invalide pour {v['element']}/{v['vue']}")
            nom = f"{v['element']}__{v['vue'].replace('/', '-')}.png"
            prepares.append((v, nom, octets))
        for _, nom, octets in prepares:
            _ecrire_atomique(config.IMAGES / nom, octets)
        ajoutees = []
        for v, nom, _ in prepares:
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
        if len(out) >= max(0, n):
            break
        if q not in config.QUESTIONS or a not in els or b not in els:
            continue
        if random.random() < 0.5:
            a, b = b, a
        sujet = els[a]["sujet"] or els[b]["sujet"] or ""
        out.append({"question": q, "texte": config.QUESTIONS[q]["texte"].format(sujet=sujet),
                    "a": a, "b": b, "image_a": els[a]["image"], "image_b": els[b]["image"]})
    return {"paires": out, "deja_jugees": len(deja)}


@app.post("/api/admin/juge")
def admin_juge(request: Request, corps: dict = Body(...), x_cle_admin: str = Header("")):
    """corps : {juge, votes: [{question, a, b, choix, detail?}]}"""
    _admin(x_cle_admin, request, "lecteur")
    juge = corps.get("juge")
    votes = corps.get("votes", [])
    if not juge or not isinstance(juge, str) or not isinstance(votes, list):
        raise HTTPException(400, "juge et votes requis")
    for v in votes:
        if not isinstance(v, dict) or not {"question", "a", "b", "choix"} <= v.keys() or v["choix"] not in ("a", "b", "egal"):
            raise HTTPException(400, "vote juge invalide")
    with db.session() as con:
        for v in votes:
            con.execute("INSERT INTO votes_juge(juge, question, a, b, choix, detail, le) VALUES (?,?,?,?,?,?,?)",
                        (juge, v["question"], v["a"], v["b"], v["choix"], v.get("detail"), time.time()))
    return {"ok": True}


@app.get("/api/admin/export")
def admin_export(request: Request, x_cle_admin: str = Header("")):
    """Toute la base, sans les emails ni les jetons de session : de quoi refaire les scores ou entraîner un modèle."""
    if auth.active():
        _admin(x_cle_admin, request, "lecteur")
    elif config.CLE_ADMIN and x_cle_admin:
        _admin(x_cle_admin, request, "lecteur")
    con = _con()
    try:
        # pseudonyme stable des calibreurs pour ne pas exposer leurs jetons locaux
        alias = lambda cid: hashlib.sha256(cid.encode()).hexdigest()[:12]
        votes_out = []
        for r in con.execute("SELECT * FROM votes"):
            d = dict(r)
            d["calibreur"] = alias(d["calibreur"])
            votes_out.append(d)
        return JSONResponse({
            "elements": [dict(r) for r in con.execute("SELECT * FROM elements")],
            "vues": [dict(r) for r in con.execute("SELECT * FROM vues")],
            "votes": votes_out,
            "votes_juge": [dict(r) for r in con.execute("SELECT * FROM votes_juge")],
            "calibreurs": [{"id": alias(r["id"]), "pseudo": r["pseudo"], "cree_le": r["cree_le"]}
                           for r in con.execute("SELECT * FROM calibreurs")],
        })
    finally:
        con.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("CALIBRAGE_HOTE", "127.0.0.1"), port=int(os.environ.get("CALIBRAGE_PORT", "8100")), log_level="warning")
