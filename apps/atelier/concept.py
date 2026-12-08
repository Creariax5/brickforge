"""Concepts Gemini (cahier des charges §11.2), selon le protocole de la note 00 :
  - le prompt de référence de Florian, tel quel ; une seule chose changée à la fois (`variation`) ;
  - une vue par conversation neuve, avec le concept toujours joint (jamais une autre vue générée) ;
  - le résultat est rangé comme « inspiration » : il guide la conception, il n'est jamais une cible de mesure.

Clé : variable d'environnement GEMINI_API_KEY (jamais dans le dépôt). Modèle : GEMINI_IMAGE_MODEL
(défaut : gemini-2.5-flash-image). Chaque appel est noté dans data/atelier/<modèle>/concepts.jsonl.

Bibliothèque, sans commande : importée par atelier.tools (outil concept_generate).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

PROMPT = ("Fait une image de cette image en lego. Seulement le principal objet ou personne de l'image, il doit être fait "
          "a 100% de briques de lego. utiliser des pièces variées (pentes, arrondis, SNOT), pas seulement des briques "
          "rectangulaires. Un petit set 80 a 100 pieces. Fais que des trucs coherents entre eux avec des vraies pieces")
VIEW_PROMPT = ("Voici un modèle LEGO (image jointe). Montre exactement ce même modèle, avec les mêmes pièces et les mêmes "
               "couleurs, vu {vue}. Fond blanc uni, tout le modèle visible.")
VUES = {"face": "de face", "dos": "de dos", "droite": "de profil, côté droit", "gauche": "de profil, côté gauche",
        "dessus": "du dessus", "3/4": "de trois quarts avant, légèrement d'en haut"}


def generate(m, source_img: Path, out_name: str, view: str | None = None, variation: str | None = None) -> dict:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY n'est pas défini : ajoute la clé dans l'environnement de Claude Code "
                         "(jamais dans le dépôt), puis relance le serveur de l'Atelier")
    model = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")
    if view:
        if view not in VUES:
            raise ValueError(f"vue inconnue : {', '.join(VUES)}")
        prompt = VIEW_PROMPT.format(vue=VUES[view])
    else:
        prompt = PROMPT
    if variation:
        prompt += " " + variation.strip()
    data = source_img.read_bytes()
    ext_in = source_img.suffix.lower()
    mime = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext_in, "image/jpeg")
    body = {"contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}]}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ValueError(f"Gemini a refusé la demande ({e.code}) : {e.read()[:300].decode(errors='ignore')}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise ValueError(f"Gemini injoignable : {e}") from e
    img = None
    mime_out = "image/png"
    text = []
    content = ((res.get("candidates") or [{}])[0].get("content") or {})
    for part in content.get("parts") or []:
        inline = part.get("inlineData") or part.get("inline_data")
        if inline:
            img = base64.b64decode(inline["data"])
            mime_out = inline.get("mimeType") or inline.get("mime_type") or "image/png"
        elif part.get("text"):
            text.append(part["text"])
    if img is None:
        raise ValueError("Gemini n'a pas renvoyé d'image" + (f" : {' '.join(text)[:300]}" if text else ""))
    d = m.dir / "images"
    d.mkdir(parents=True, exist_ok=True)
    ext_out = {"image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}.get(mime_out.lower(), ".png")
    out = d / f"{out_name}{ext_out}"
    out.write_bytes(img)
    with open(m.dir / "concepts.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "model": model, "source": source_img.name,
                            "view": view, "variation": variation, "prompt": prompt, "out": out.name}, ensure_ascii=False) + "\n")
    return {"fichier": str(out), "prompt": prompt, "modèle_gemini": model, "texte": " ".join(text)[:300]}
