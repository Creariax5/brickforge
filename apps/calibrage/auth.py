"""Connexion Google pour la version en ligne du calibrage.

Même principe que nos autres apps (CRM, Radar) : OAuth Google limité à l'identité (openid email profile),
puis un cookie de session signé HMAC. Les droits viennent de listes d'emails ou de domaines (config.py) :
- testeur : juge des paires ;
- lecteur : voit les résultats et exporte les votes (équipe IA) ;
- admin   : tout.
Sans CALIBRAGE_GOOGLE_CLIENT_ID, `active()` est faux et le calibrage reste en mode local (pseudo, pas de connexion).
URI de redirection à autoriser dans le client OAuth : <CALIBRAGE_URL>/auth/google/callback
"""
import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
import urllib.parse
import urllib.request

from fastapi import HTTPException, Request

from . import config

COOKIE = "calibrage_session"
COOKIE_ETAT = "calibrage_oauth"
DUREE = 30 * 24 * 3600


def active():
    return bool(config.GOOGLE_CLIENT_ID)


def verifier_config():
    if not active():
        return
    manque = [n for n, v in [("CALIBRAGE_GOOGLE_CLIENT_SECRET", config.GOOGLE_CLIENT_SECRET), ("CALIBRAGE_URL", config.URL_PUBLIQUE)] if not v]
    if manque:
        raise RuntimeError("connexion Google : il manque " + ", ".join(manque))
    try:
        secret = base64.b64decode(config.SECRET_SESSION or "", validate=True)
    except (ValueError, binascii.Error) as e:
        raise RuntimeError("CALIBRAGE_SECRET_SESSION n'est pas du base64 valide") from e
    if len(secret) < 32:
        raise RuntimeError("CALIBRAGE_SECRET_SESSION doit faire au moins 32 octets en base64 (openssl rand -base64 32)")


def _cle():
    return base64.b64decode(config.SECRET_SESSION)


def signer(donnees: dict) -> str:
    corps = base64.urlsafe_b64encode(json.dumps(donnees, separators=(",", ":")).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(hmac.new(_cle(), corps.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    return f"{corps}.{sig}"


def lire(valeur: str | None) -> dict | None:
    if not valeur or "." not in valeur:
        return None
    corps, sig = valeur.rsplit(".", 1)
    attendu = base64.urlsafe_b64encode(hmac.new(_cle(), corps.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    if not hmac.compare_digest(sig.encode(), attendu.encode()):
        return None
    try:
        d = json.loads(base64.urlsafe_b64decode(corps + "=" * (-len(corps) % 4)))
    except Exception:
        return None
    return d if isinstance(d, dict) and d.get("exp", 0) > time.time() else None


def _dans(email, liste):
    return "*" in liste or email in liste or ("@" + email.split("@")[-1]) in liste


def roles(email: str) -> set:
    r = set()
    if _dans(email, config.ADMINS):
        r |= {"admin", "lecteur", "testeur"}
    if _dans(email, config.LECTEURS):
        r |= {"lecteur", "testeur"}
    if _dans(email, config.TESTEURS):
        r.add("testeur")
    return r


def session(request: Request) -> dict | None:
    """La session courante ({email, nom, exp}) ; les rôles sont relus à chaque requête, pour qu'un retrait d'accès compte tout de suite."""
    s = lire(request.cookies.get(COOKIE))
    if s:
        s["roles"] = roles(s["email"])
    return s


def exiger(request: Request, role: str) -> dict | None:
    """En mode local, ne vérifie rien et renvoie None."""
    if not active():
        return None
    s = session(request)
    if not s:
        raise HTTPException(401, "connecte-toi avec Google")
    if role not in s["roles"]:
        raise HTTPException(403, "ton compte n'a pas accès à cette partie")
    return s


def _redirection():
    return config.URL_PUBLIQUE + "/auth/google/callback"


def url_google(etat: str) -> str:
    q = urllib.parse.urlencode({
        "client_id": config.GOOGLE_CLIENT_ID, "redirect_uri": _redirection(), "response_type": "code",
        "scope": "openid email profile", "state": etat, "prompt": "select_account",
    })
    return "https://accounts.google.com/o/oauth2/v2/auth?" + q


def nouvel_etat() -> str:
    return secrets.token_urlsafe(24)


def identite(code: str) -> dict:
    """Échange le code contre l'identité Google. Renvoie {email, nom}."""
    corps = urllib.parse.urlencode({
        "code": code, "client_id": config.GOOGLE_CLIENT_ID, "client_secret": config.GOOGLE_CLIENT_SECRET,
        "redirect_uri": _redirection(), "grant_type": "authorization_code",
    }).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request("https://oauth2.googleapis.com/token", data=corps), timeout=10) as r:
            jeton = json.load(r)["access_token"]
        req = urllib.request.Request("https://openidconnect.googleapis.com/v1/userinfo", headers={"Authorization": "Bearer " + jeton})
        with urllib.request.urlopen(req, timeout=10) as r:
            info = json.load(r)
    except Exception:
        raise HTTPException(400, "échange avec Google refusé, réessaie")
    email = (info.get("email") or "").lower()
    if not email or not info.get("email_verified"):
        raise HTTPException(403, "adresse Google non vérifiée")
    return {"email": email, "nom": info.get("given_name") or info.get("name") or email.split("@")[0]}
