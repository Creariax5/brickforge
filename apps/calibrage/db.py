"""Base SQLite. Le schéma reste simple et portable (PostgreSQL plus tard si besoin)."""
import hashlib
import json
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager

from . import config

_INIT_LOCK = threading.Lock()
_INITIALISEES: set[str] = set()

SCHEMA = """
CREATE TABLE IF NOT EXISTS elements (
    id          TEXT PRIMARY KEY,          -- identifiant stable, ex. « off-41624-1-0 »
    image       TEXT NOT NULL,             -- nom du fichier dans IMAGES
    type        TEXT NOT NULL,             -- officielle | notre | abime | autre
    sujet       TEXT,                      -- ex. « Mickey Mouse » ; NULL = pas de question de ressemblance
    parent      TEXT,                      -- pour un « abime » : l'élément d'origine
    meta        TEXT NOT NULL DEFAULT '{}',-- JSON libre : modèle, version, note, vue…
    actif       INTEGER NOT NULL DEFAULT 1,
    ajoute_le   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS calibreurs (
    id          TEXT PRIMARY KEY,          -- jeton anonyme gardé par le navigateur
    pseudo      TEXT NOT NULL,
    cree_le     REAL NOT NULL,
    meta        TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS votes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    calibreur   TEXT NOT NULL REFERENCES calibreurs(id),
    question    TEXT NOT NULL,
    a           TEXT NOT NULL REFERENCES elements(id),  -- montré à gauche
    b           TEXT NOT NULL REFERENCES elements(id),  -- montré à droite
    choix       TEXT NOT NULL CHECK (choix IN ('a','b','egal')),
    temps_ms    INTEGER,
    controle    TEXT,                      -- NULL | repetition | or
    trop_rapide INTEGER NOT NULL DEFAULT 0,
    le          REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS votes_paire ON votes(question, a, b);
CREATE INDEX IF NOT EXISTS votes_calibreur ON votes(calibreur);
-- Autres rendus d'un élément (même modèle, autre angle ou autre style). La vue par défaut est elements.image.
CREATE TABLE IF NOT EXISTS vues (
    element     TEXT NOT NULL REFERENCES elements(id),
    vue         TEXT NOT NULL,             -- ex. « face », « profil », « 3/4_dos »
    image       TEXT NOT NULL,
    PRIMARY KEY (element, vue)
);
-- Votes d'un juge automatique (IA), sur les mêmes paires, pour mesurer l'accord avec les humains.
CREATE TABLE IF NOT EXISTS votes_juge (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    juge        TEXT NOT NULL,             -- ex. « sonnet-5.5-aveugle-v1 »
    question    TEXT NOT NULL,
    a           TEXT NOT NULL,
    b           TEXT NOT NULL,
    choix       TEXT NOT NULL CHECK (choix IN ('a','b','egal')),
    detail      TEXT,
    le          REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS servies (
    calibreur   TEXT PRIMARY KEY,
    question    TEXT,
    a           TEXT,
    b           TEXT,
    controle    TEXT,
    le          REAL,
    vue         TEXT
);
"""


def _initialiser(con):
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    # version en ligne : un calibreur connecté avec Google est retrouvé par son email (jamais affiché ni exporté)
    if "email" not in {r["name"] for r in con.execute("PRAGMA table_info(calibreurs)")}:
        con.execute("ALTER TABLE calibreurs ADD COLUMN email TEXT")
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS calibreurs_email ON calibreurs(email) WHERE email IS NOT NULL")
    # vues et familles : colonnes ajoutées après coup (les anciens votes ont vue NULL = vue par défaut)
    _colonne(con, "elements", "famille", f"TEXT NOT NULL DEFAULT '{config.FAMILLE_DEFAUT}'")
    _colonne(con, "votes", "vue", "TEXT")
    _colonne(con, "servies", "vue", "TEXT")
    con.commit()


def connecter():
    cle = str(config.BASE.resolve())
    if cle not in _INITIALISEES:
        with _INIT_LOCK:
            if cle not in _INITIALISEES:
                config.DOSSIER.mkdir(parents=True, exist_ok=True)
                config.IMAGES.mkdir(parents=True, exist_ok=True)
                con_init = sqlite3.connect(config.BASE, timeout=10)
                con_init.row_factory = sqlite3.Row
                try:
                    _initialiser(con_init)
                finally:
                    con_init.close()
                _INITIALISEES.add(cle)
    con = sqlite3.connect(config.BASE, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def _colonne(con, table, nom, decl):
    if nom not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})")}:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {nom} {decl}")


@contextmanager
def session():
    con = connecter()
    try:
        yield con
        con.commit()
    finally:
        con.close()


def ajouter_element(con, id, image, type, sujet=None, parent=None, meta=None, actif=True, famille=None):
    con.execute(
        "INSERT INTO elements(id, image, type, sujet, parent, meta, actif, ajoute_le, famille) VALUES (?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET image=excluded.image, type=excluded.type, sujet=excluded.sujet, "
        "parent=excluded.parent, meta=excluded.meta, actif=excluded.actif, famille=excluded.famille",
        (id, image, type, sujet, parent, json.dumps(meta or {}, ensure_ascii=False), int(actif), time.time(),
         famille or config.FAMILLE_DEFAUT),
    )


def ajouter_vue(con, element, vue, image):
    con.execute("INSERT INTO vues(element, vue, image) VALUES (?,?,?) ON CONFLICT(element, vue) DO UPDATE SET image=excluded.image",
                (element, vue, image))


def empreinte(nom):
    """sha256 d'une image du dossier IMAGES (None si absente)."""
    f = config.IMAGES / nom
    return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None


def inventaire(con):
    """{id: {type, sujet, parent, meta, famille, actif, image: empreinte, vues: {vue: empreinte}, votes: {vue: n}}} : de
    quoi comparer deux bases (locale et en ligne) sans rien transférer d'autre. votes compte les votes humains où
    l'élément apparaît, par vue (vue par défaut comprise) : une image déjà jugée ne doit pas changer en silence."""
    out = {}
    for r in con.execute("SELECT * FROM elements"):
        out[r["id"]] = {"type": r["type"], "sujet": r["sujet"], "parent": r["parent"], "meta": json.loads(r["meta"] or "{}"),
                        "famille": r["famille"], "actif": r["actif"], "image": empreinte(r["image"]), "vues": {},
                        "votes": {}}
    for r in con.execute("SELECT element, vue, image FROM vues"):
        if r["element"] in out:
            out[r["element"]]["vues"][r["vue"]] = empreinte(r["image"])
    for r in con.execute("SELECT el, COALESCE(vue, ?) AS v, COUNT(*) AS n FROM "
                         "(SELECT a AS el, vue FROM votes UNION ALL SELECT b, vue FROM votes) GROUP BY el, v",
                         (config.VUE_DEFAUT,)):
        if r["el"] in out:
            out[r["el"]]["votes"][r["v"]] = r["n"]
    return out


def vues_par_element(con):
    """{element: {vue: image}}, vue par défaut comprise."""
    out = {r["id"]: {config.VUE_DEFAUT: r["image"]} for r in con.execute("SELECT id, image FROM elements")}
    for r in con.execute("SELECT element, vue, image FROM vues"):
        out.setdefault(r["element"], {})[r["vue"]] = r["image"]
    return out


def nouveau_calibreur(con, pseudo):
    jeton = secrets.token_urlsafe(18)
    con.execute("INSERT INTO calibreurs(id, pseudo, cree_le) VALUES (?,?,?)", (jeton, pseudo.strip()[:40] or "anonyme", time.time()))
    return jeton


def elements_actifs(con):
    return [dict(r) for r in con.execute("SELECT * FROM elements WHERE actif=1")]


def calibreur_google(con, email, nom):
    """Le jeton du calibreur lié à cet email, créé à la première connexion (atomique sous concurrence)."""
    r = con.execute("SELECT id FROM calibreurs WHERE email=?", (email,)).fetchone()
    if r:
        return r["id"]
    jeton = secrets.token_urlsafe(18)
    con.execute(
        "INSERT INTO calibreurs(id, pseudo, cree_le, email) VALUES (?,?,?,?) "
        "ON CONFLICT(email) WHERE email IS NOT NULL DO NOTHING",
        (jeton, nom.strip()[:40] or "anonyme", time.time(), email),
    )
    return con.execute("SELECT id FROM calibreurs WHERE email=?", (email,)).fetchone()["id"]
