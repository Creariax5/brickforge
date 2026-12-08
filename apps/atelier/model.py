"""Modèle de l'Atelier sur disque : pièces, versions, journal, et miroir dans le bac à sable de Brick Forge Lab.

    data/atelier/<nom>/model.json           état courant (pièces, version, repères, problèmes connus)
    data/atelier/<nom>/versions/v0007.json  chaque version : action, paramètres, pièces, contrôle
    data/atelier/<nom>/journal.jsonl        une ligne par action (pour rejouer une conception)
    creations/<nom>.json                    le même modèle au format du bac à sable : Florian le voit dans l'app

Écritures concurrentes (cahier des charges §11.6) : si le bac à sable a été modifié dans l'app depuis la dernière
écriture de l'Atelier, la modification de l'app devient une nouvelle version et l'action en cours est refusée, avec ce
qui a changé ; Claude relit et refait son action sur la bonne base.

Bibliothèque, sans commande : importée par atelier.tools (et atelier.selftest).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

from atelier.engine import Scene
from atelier.geom import ROOT

BASE = ROOT / "data" / "atelier"
SANDBOX = ROOT / "creations"


class Conflict(Exception):
    pass


def _write(path: Path, data) -> None:
    """Écriture atomique (fichier temporaire unique puis renommage) : rien n'est perdu si le serveur s'arrête."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as tmp:
        tmp.write(json.dumps(data, ensure_ascii=False))
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def check_name(name: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,59}", name or ""):
        raise ValueError("nom de modèle invalide : minuscules, chiffres, - et _ (60 caractères au plus)")
    return name


def diff(a: list[dict], b: list[dict]) -> dict:
    A, B = {p["id"]: p for p in a}, {p["id"]: p for p in b}
    out = {"ajoutées": [i for i in B if i not in A], "enlevées": [i for i in A if i not in B],
           "déplacées": [], "recolorées": [], "remplacées": []}
    for i in A.keys() & B.keys():
        pa, pb = A[i], B[i]
        if pa["part"] != pb["part"]:
            out["remplacées"].append(i)
        if any(abs(x - y) > 0.01 for x, y in zip(pa["m"], pb["m"])):
            out["déplacées"].append(i)
        if pa["color"] != pb["color"]:
            out["recolorées"].append(i)
    for k in ("déplacées", "recolorées", "remplacées"):
        out[k].sort(key=lambda s: (len(s), s))
    return {k: v for k, v in out.items() if v}


class Model:
    def __init__(self, name: str):
        self.name = check_name(name)
        self.dir = BASE / name
        self.state = json.loads((self.dir / "model.json").read_text())

    # ---------------------------------------------------------------- création / liste
    @classmethod
    def exists(cls, name: str) -> bool:
        return (BASE / check_name(name) / "model.json").exists()

    @classmethod
    def create(cls, name: str, parts: list[dict], action: str, params: dict, overwrite=False) -> "Model":
        check_name(name)
        d = BASE / name
        if (d / "model.json").exists() and not overwrite:
            raise ValueError(f"le modèle « {name} » existe déjà (model_open pour le reprendre)")
        if (SANDBOX / f"{name}.json").exists() and not (d / "model.json").exists() and not overwrite:
            raise ValueError(f"le bac à sable a déjà une création « {name} » : choisis un autre nom, ou ouvre-la avec "
                             f"model_open('sandbox:{name}')")
        keep_images, keep_cams = {}, {}
        if (d / "model.json").exists() and overwrite:
            # on repart de zéro (versions, journal) mais on garde les images de référence et leurs caméras
            import shutil
            old = json.loads((d / "model.json").read_text())
            keep_images, keep_cams = old.get("images", {}), old.get("cameras", {})
            shutil.rmtree(d / "versions", ignore_errors=True)
            (d / "journal.jsonl").unlink(missing_ok=True)
        n = 0
        for p in parts:
            p.setdefault("id", f"p{n + 1}")
            n += 1
        nxt = 1 + max([int(p["id"][1:]) for p in parts if re.fullmatch(r"p\d+", p["id"])] or [0])
        state = {"name": name, "created": datetime.now().isoformat(timespec="seconds"), "version": 0, "parts": [],
                 "next_id": nxt, "marks": {}, "images": keep_images, "cameras": keep_cams,
                 "problems": {"floating": [], "collisions": []},
                 "sandbox_seen": None}
        _write(d / "model.json", state)
        m = cls(name)
        m.commit(action, params, parts, touched=None)
        return m

    @staticmethod
    def list() -> list[dict]:
        out = []
        for f in sorted(BASE.glob("*/model.json"), key=lambda f: -f.stat().st_mtime):
            s = json.loads(f.read_text())
            out.append({"name": s["name"], "version": s["version"], "parts": len(s["parts"])})
        return out

    # ---------------------------------------------------------------- accès
    @property
    def parts(self) -> list[dict]:
        return self.state["parts"]

    @property
    def version(self) -> int:
        return self.state["version"]

    def new_id(self) -> str:
        i = self.state["next_id"]
        self.state["next_id"] = i + 1
        return f"p{i}"

    def scene(self, parts=None) -> Scene:
        return Scene(self.parts if parts is None else parts)

    def load_version(self, v: int) -> dict:
        f = self.dir / "versions" / f"v{v:04d}.json"
        if not f.exists():
            raise ValueError(f"version v{v} introuvable (versions : v1 à v{self.version})")
        return json.loads(f.read_text())

    # ---------------------------------------------------------------- écriture
    def commit(self, action: str, params: dict, parts: list[dict], touched=None, removed=()) -> dict:
        """Enregistre une nouvelle version et renvoie le contrôle : pièces qui volent (tout le modèle) et collisions
        (recalculées pour les pièces touchées, gardées pour les autres)."""
        t0 = time.time()
        sc = Scene(parts)
        if touched is None:
            r = sc.check()
            coll = r["collisions"]
        else:
            touched = [t for t in touched if t in sc.index]
            r = sc.check(touched=touched)
            gone = set(touched) | set(removed)
            keep = [c for c in self.state["problems"]["collisions"] if c[0] not in gone and c[1] not in gone]
            coll = keep + r["collisions"]
        prev = self.state["problems"]
        problems = {"floating": r["floating"], "collisions": coll}
        v = self.version + 1
        self.state.update({"version": v, "parts": parts, "problems": problems})
        rec = {"version": v, "time": datetime.now().isoformat(timespec="seconds"), "action": action, "params": params,
               "parts": parts, "problems": problems}
        _write(self.dir / "versions" / f"v{v:04d}.json", rec)
        with open(self.dir / "journal.jsonl", "a") as f:
            f.write(json.dumps({k: rec[k] for k in ("version", "time", "action", "params")}, ensure_ascii=False) + "\n")
        self._mirror()
        _write(self.dir / "model.json", self.state)
        pf, pc = set(prev["floating"]), {tuple(c[:2]) for c in prev["collisions"]}
        return {"version": v, "pièces": len(parts),
                "volent": problems["floating"], "collisions": problems["collisions"],
                "nouveaux_problèmes": {"volent": [i for i in problems["floating"] if i not in pf],
                                       "collisions": [c for c in problems["collisions"] if tuple(c[:2]) not in pc]},
                "no_snap": r["no_snap"], "durée_s": round(time.time() - t0, 2)}

    def save_state(self):
        _write(self.dir / "model.json", self.state)

    # ---------------------------------------------------------------- bac à sable de l'app
    def _mirror(self):
        bad = set(self.state["problems"]["floating"]) | {i for c in self.state["problems"]["collisions"] for i in c[:2]}
        doc = {"name": self.name, "atelier": {"version": self.version},
               "parts": [{"id": p["id"], "part": p["part"], "color": p["color"], "m": p["m"], "src": "atelier",
                          "status": "bad" if p["id"] in bad else "ok"} for p in self.parts],
               "updated": datetime.now().isoformat(timespec="seconds") + f".{self.version}"}
        _write(SANDBOX / f"{self.name}.json", doc)
        self.state["sandbox_seen"] = doc["updated"]

    def sync_external(self) -> dict | None:
        """Si l'app a modifié le bac à sable, absorbe la modification (nouvelle version) et renvoie ce qui a changé."""
        f = SANDBOX / f"{self.name}.json"
        if not f.exists():
            return None
        doc = json.loads(f.read_text())
        if doc.get("updated") == self.state.get("sandbox_seen"):
            return None
        old = {p["id"]: p for p in self.parts}
        parts, used = [], set()
        for p in doc.get("parts", []):
            pid = p.get("id")
            if not pid or pid in used:
                pid = self.new_id()
            used.add(pid)
            q = {"id": pid, "part": p["part"], "color": int(p.get("color", 71)), "m": [float(v) for v in p["m"]]}
            for k in ("group", "note"):
                if pid in old and k in old[pid]:
                    q[k] = old[pid][k]
            parts.append(q)
        max_n = max([int(p["id"][1:]) for p in parts if re.fullmatch(r"p\d+", p["id"])] or [0])
        if max_n >= self.state.get("next_id", 1):
            self.state["next_id"] = max_n + 1
        d = diff(self.parts, parts)
        if not d:
            self.state["sandbox_seen"] = doc.get("updated")
            self.save_state()
            return None
        res = self.commit("modifié dans l'app", {}, parts, touched=None)
        return {"version": res["version"], "changements": d}

    def guard(self):
        """À appeler avant toute écriture : refuse si l'app a modifié le modèle entre-temps."""
        ext = self.sync_external()
        if ext:
            raise Conflict(f"le modèle a été modifié dans l'app (nouvelle version v{ext['version']} : "
                           f"{json.dumps(ext['changements'], ensure_ascii=False)}). Relis-le, puis refais ton action.")
