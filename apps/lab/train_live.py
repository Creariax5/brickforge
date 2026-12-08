"""Suivi de l'apprentissage du remplissage (note 13) : l'état est écrit sur le Mac Studio par brickforge.fill_learn
et recopié ici toutes les 20 s par scripts/sync_fill_train.sh.

    GET /api/train-fill/status           → status.json + constructions disponibles
    GET /api/train-fill/model/{file}     → pièces d'une construction (pour la vue 3D)

Sans commande propre : routes montées par lab.server (.venv/bin/python -m lab.server).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from brickforge.racine import RACINE

from fastapi import APIRouter, HTTPException

ROOT = RACINE
RUN = ROOT / "data" / "brickheadz" / "fill_train"
router = APIRouter()


@router.get("/api/train-fill/status")
def status():
    f = RUN / "status.json"
    if not f.exists():
        return {"stage": "pas encore lancé", "models": []}
    try:
        s = json.loads(f.read_text())
    except (OSError, ValueError):
        return {"stage": "synchronisation en cours", "models": []}
    s["synced"] = f.stat().st_mtime
    s["now"] = time.time()
    models = []
    for m in sorted((RUN / "models").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(m.read_text())
        except ValueError:
            continue
        models.append({"file": m.name, "name": d.get("name"), "tag": d.get("tag"), "score": d.get("score"), "sil": d.get("sil"), "n": d.get("n")})
    s["models"] = models
    return s


@router.get("/api/train-fill/model/{file}")
def model(file: str):
    if not file or file in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]+", file):
        raise HTTPException(400, "nom de fichier invalide")
    base = (RUN / "models").resolve()
    f = (base / file).resolve()
    if not f.is_relative_to(base) or not f.is_file():
        raise HTTPException(404, "construction inconnue")
    try:
        return json.loads(f.read_text())
    except ValueError:
        raise HTTPException(503, "fichier en cours d'écriture, réessaie")
