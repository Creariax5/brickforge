"""API proxy live pour le dashboard d'entraînement RunPod intégré à Brick Forge Lab."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/runpod", tags=["runpod"])

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "out" / "runpod_audit"
TUNNEL_BASE = "http://127.0.0.1:8766"

_ACCOUNT_CACHE: dict[str, object] = {"ts": 0.0, "data": None}


def _read_runpod_key() -> str:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return ""
    for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("RUNPOD_API_KEY="):
            return line.split("=", 1)[1].strip()
    return ""


def _proxy_get(path: str, timeout: float = 4.0):
    req = urllib.request.Request(f"{TUNNEL_BASE}{path}", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"offline": True, "error": str(exc)}


@router.get("/runs")
def runpod_runs():
    res = _proxy_get("/api/runs")
    if isinstance(res, dict) and res.get("offline"):
        return {"offline": True, "error": res.get("error", "tunnel inactif"), "runs": []}
    return {"offline": False, "runs": res}


@router.get("/run")
def runpod_run(name: str = Query(..., min_length=1)):
    q = urllib.parse.urlencode({"name": name})
    res = _proxy_get(f"/api/run?{q}")
    if isinstance(res, dict) and res.get("offline"):
        return res
    # Enrichit avec le solde réel RunPod si dispo
    acc = runpod_account()
    if acc and not acc.get("error") and isinstance(res, dict):
        res["account"] = acc
    return res


@router.get("/account")
def runpod_account():
    now = time.time()
    if _ACCOUNT_CACHE["data"] is not None and (now - float(_ACCOUNT_CACHE["ts"])) < 45.0:
        return _ACCOUNT_CACHE["data"]
    api_key = _read_runpod_key()
    if not api_key:
        return {"error": "RUNPOD_API_KEY absent dans .env"}
    query = """{
      myself {
        clientBalance
        currentSpendPerHr
        pods {
          id name desiredStatus costPerHr
          machine { gpuDisplayName }
          runtime { uptimeInSeconds }
        }
      }
    }"""
    try:
        req = urllib.request.Request(
            "https://api.runpod.io/graphql",
            data=json.dumps({"query": query}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "brickforge-lab/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        me = (raw.get("data") or {}).get("myself") or {}
        data = {
            "balance_usd": round(float(me.get("clientBalance") or 0.0), 2),
            "spend_per_hr": round(float(me.get("currentSpendPerHr") or 0.0), 2),
            "pods": me.get("pods") or [],
        }
        _ACCOUNT_CACHE["ts"] = now
        _ACCOUNT_CACHE["data"] = data
        return data
    except Exception as exc:
        return {"error": str(exc)}


@router.get("/audits")
def runpod_audits():
    """Retourne la liste chronologique des audits 3D (4 axes + erreurs collisions + galerie) stockés dans out/runpod_audit/."""
    if not AUDIT_DIR.exists():
        return {"audits": []}
    out = []
    for p in sorted(AUDIT_DIR.glob("step_*/audit_3d.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            gal = (d.get("gen_3d") or {}).get("gallery_file")
            if gal and (p.parent / gal).exists():
                d["gallery_url"] = f"/api/runpod/audit-img/{p.parent.name}/{gal}"
            out.append(d)
        except Exception:
            pass
    out.sort(key=lambda x: int(x.get("step") or 0))
    return {"audits": out}


@router.get("/audit-img/{step_dir}/{fname}")
def runpod_audit_img(step_dir: str, fname: str):
    if "/" in step_dir or ".." in step_dir or "/" in fname or ".." in fname:
        raise HTTPException(400, "invalid path")
    p = (AUDIT_DIR / step_dir / fname).resolve()
    if not str(p).startswith(str(AUDIT_DIR.resolve())) or not p.exists():
        raise HTTPException(404, "image not found")
    return FileResponse(p)
