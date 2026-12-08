"""API de haut niveau de l'Atelier : une fonction par outil. Le serveur MCP (server.py) n'est qu'une couche fine
au-dessus ; les scripts de recherche appellent les mêmes fonctions.

Chaque fonction renvoie un dict JSON (et parfois le chemin d'une image). Toute modification du modèle renvoie le
contrôle (rien ne vole ? collisions ?) et ce qui est nouveau depuis la version d'avant.

Sélection de pièces (paramètre `select`, un dict ; les critères se cumulent) :
  {"ids": "p3,p7,p10-p14"} ou {"ids": ["p3", "p7"]}, {"group": "cheveux"}, {"part": "3070b"}, {"color": "bleu marine"},
  {"box": {"x": [0, 2], "z": [-1, 1], "k": [30, 40]}}   (pièces dont le centre est dans la boîte, en tenons / plates)
  {"visible": true}  (pièces visibles de l'extérieur, sous 7 angles ; false : les pièces cachées)
  {"all": true}

Bibliothèque, sans commande : importée par atelier.server et les scripts ; essai : .venv/bin/python -m atelier.selftest
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from atelier import catalog, colors, engine, geom
from atelier.model import BASE, SANDBOX, Conflict, Model, check_name, diff
from atelier.view import montage, render as _render

ROOT = geom.ROOT
CURRENT = BASE / "current.txt"


# ==================================================================== modèle courant

def _current(model: str | None = None) -> Model:
    name = model or (CURRENT.read_text().strip() if CURRENT.exists() else "")
    if not name:
        raise ValueError("aucun modèle ouvert : model_new ou model_open d'abord")
    if not Model.exists(name):
        raise ValueError(f"modèle inconnu : {name} (model_list pour la liste)")
    return Model(name)


def _set_current(name: str):
    BASE.mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(name)


def _piece_line(p) -> dict:
    R, t = geom.Rt(p["m"])
    lo, hi = geom.world_body_box(p["part"], R, t)
    out = {"id": p["id"], "part": p["part"], "nom": geom.part_title(p["part"]), "couleur": colors.label(p["color"]),
           "emprise": geom.grid_box(lo, hi), **geom.orient_names(R)}
    for k in ("group", "note"):
        if p.get(k):
            out[k] = p[k]
    return out


def _ids_expr(expr) -> set:
    if isinstance(expr, (list, tuple)):
        items = [str(i) for i in expr]
    else:
        items = [s.strip() for s in str(expr).split(",") if s.strip()]
    out = set()
    for it in items:
        m = re.fullmatch(r"p?(\d+)\s*-\s*p?(\d+)", it)
        if m:
            out |= {f"p{i}" for i in range(int(m.group(1)), int(m.group(2)) + 1)}
        else:
            out.add(it if it.startswith("p") or not it.isdigit() else f"p{it}")
    return out


_SELECT_KEYS = {"ids", "group", "part", "color", "visible", "box", "all"}


def select_ids(parts, select) -> list[str]:
    if not select:
        raise ValueError("sélection vide : précise ids, group, part, color, box ou all")
    if isinstance(select, str):
        select = json.loads(select) if select.strip().startswith("{") else {"ids": select}
    if not isinstance(select, dict):
        raise ValueError("select doit être un dictionnaire ou une liste d'ids")
    bad_keys = set(select) - _SELECT_KEYS
    if bad_keys:
        raise ValueError(f"clé(s) de sélection inconnue(s) : {', '.join(sorted(bad_keys))} "
                         f"(attendues : {', '.join(sorted(_SELECT_KEYS))})")
    active = [k for k in select if k != "all" and select[k] is not None]
    if not active and select.get("all") is not True:
        raise ValueError("sélection vide : précise ids, group, part, color, visible, box ou all=true")
    keep = list(parts)
    if select.get("ids") is not None:
        raw_ids = select["ids"]
        want = _ids_expr(raw_ids)
        missing = want - {p["id"] for p in parts}
        raw_items = [str(x).strip() for x in raw_ids] if isinstance(raw_ids, (list, tuple)) else [s.strip() for s in str(raw_ids).split(",")]
        if missing and not any(re.fullmatch(r"p?\d+\s*-\s*p?\d+", s) for s in raw_items):
            raise ValueError(f"pièces inconnues : {', '.join(sorted(missing))}")
        keep = [p for p in keep if p["id"] in want]
    if "group" in select and select["group"] is not None:
        if not select["group"]:
            raise ValueError("group ne peut pas être vide")
        keep = [p for p in keep if p.get("group") == select["group"]]
    if "part" in select and select["part"] is not None:
        if not str(select["part"]).strip():
            raise ValueError("part ne peut pas être vide")
        keep = [p for p in keep if p["part"] == str(select["part"])]
    if select.get("color") is not None:
        c = colors.resolve(select["color"])
        keep = [p for p in keep if p["color"] == c]
    if select.get("visible") is not None:
        from atelier.priors.brickheadz import visible_ids
        vis = visible_ids(parts)
        keep = [p for p in keep if (p["id"] in vis) == bool(select["visible"])]
    if select.get("box"):
        b = select["box"]
        res = []
        for p in keep:
            R, t = geom.Rt(p["m"])
            lo, hi = geom.world_body_box(p["part"], R, t)
            c = (lo + hi) / 2
            g = {"x": c[0] / 20, "z": c[2] / 20, "k": -c[1] / 8}
            if all(b[a][0] <= g[a] <= b[a][1] for a in ("x", "z", "k") if a in b):
                res.append(p)
        keep = res
    return [p["id"] for p in keep]


def _scene_result(m: Model, res: dict, extra: dict | None = None) -> dict:
    out = dict(extra or {})
    out["contrôle"] = {k: res[k] for k in ("version", "pièces", "volent", "collisions", "nouveaux_problèmes", "durée_s")}
    if res.get("no_snap"):
        out["contrôle"]["sans_point_d_accroche"] = res["no_snap"]
    ok = not res["volent"] and not res["collisions"]
    out["résumé"] = (f"v{res['version']} · {res['pièces']} pièces · " +
                     ("contrôle vert : rien ne vole, aucune collision" if ok else
                      f"{len(res['volent'])} pièce(s) volent, {len(res['collisions'])} collision(s)"))
    return out


def _links_desc(sc: engine.Scene, cand: dict, exclude_idx=()):
    box = engine._bbox_world(cand)
    near = [i for i in sc.near(box) if i not in exclude_idx]
    ls = sc.links_with(cand, near)
    out = {}
    for i, mine, theirs in ls:
        out.setdefault(sc.parts[i]["id"], []).append(f"{mine}→{theirs}")
    ground = bool(abs(box[1][1]) < 1.0)
    return out, ground


# ==================================================================== modèles

def model_list() -> dict:
    cur = CURRENT.read_text().strip() if CURRENT.exists() else None
    return {"modèles": Model.list(), "courant": cur}


def _base_parts(base_part, base_color, w=None, d=None):
    if not base_part:
        return []
    part = str(base_part)
    R = geom.orient()
    lo, hi = geom.body_box(part)
    sx, sz = (hi[0] - lo[0]) / 20, (hi[2] - lo[2]) / 20
    t = geom.pose_at(part, -sx / 2, -sz / 2, 0, R)
    return [{"id": "p1", "part": part, "color": colors.resolve(base_color), "m": geom.m_of(R, t), "group": "socle"}]


def model_new(name: str, base_part: str | None = "3958", base_color="noir", overwrite: bool = False) -> dict:
    """Nouveau modèle. Par défaut un socle 6 × 6 (3958) noir centré en x = z = 0, posé sur la table (k = 0 à 1)."""
    parts = _base_parts(base_part, base_color)
    m = Model.create(name, parts, "model_new", {"base_part": base_part, "base_color": base_color}, overwrite=overwrite)
    _set_current(name)
    return {"modèle": name, "version": m.version, "pièces": [_piece_line(p) for p in m.parts],
            "app": f"Brick Forge Lab → Bac à sable → « {name} » (mis à jour en direct)"}


def _ground(parts):
    ys = [engine._bbox_world(p)[1][1] for p in parts if engine._bbox_world(p) is not None]
    dy = -max(ys) if ys else 0.0
    return [{**p, "m": [p["m"][0], p["m"][1] + dy, p["m"][2]] + list(p["m"][3:])} for p in parts]


def official_search(query: str = "", limit: int = 20) -> dict:
    """BrickHeadz officielles (101 figurines) dont le nom du set contient la requête."""
    figs = json.loads((ROOT / "data" / "brickheadz" / "figures.json").read_text())
    q = geom.norm(query)
    out = [{"id": f"{f['num']}:{f['fig']}", "set": f["set"], "figurine": f"{f['fig'] + 1}/{f.get('nfigs', 1)}",
            "pièces": len(f["placed"]), "année": f.get("year")}
           for f in figs if not q or q in geom.norm(f["set"]) or q in geom.norm(f["num"])]
    return {"officielles": out[:limit], "total": len(out),
            "note": "id = « set:n° de figurine » (0 = première). model_open('official:<id>') l'importe."}


def model_open(source: str, name: str | None = None, overwrite: bool = False) -> dict:
    """Ouvre ou importe un modèle.
    source : « atelier:<nom> » (ou juste le nom), « official:<set>:<fig> », « sandbox:<nom> », « ldr:<chemin .ldr/.mpd> »."""
    kind, _, ref = source.partition(":")
    if not ref:
        kind, ref = "atelier", source
    if kind == "atelier":
        m = Model(check_name(ref))
        ext = m.sync_external()
        _set_current(m.name)
        out = model_summary(m.name)
        if ext:
            out["modifié_dans_l_app"] = ext
        return out
    if kind == "official":
        figs = json.loads((ROOT / "data" / "brickheadz" / "figures.json").read_text())
        f = next((x for x in figs if f"{x['num']}:{x['fig']}" == ref), None)
        if f is None:
            raise ValueError(f"officielle inconnue : {ref} (official_search pour chercher)")
        parts = [{"part": p["part"], "color": int(p.get("color", 71)), "m": [float(v) for v in p["m"]]} for p in f["placed"]]
        name = name or re.sub(r"[^a-z0-9]+", "-", geom.norm(f"{f['set']}-{f['fig'] + 1}"))[:50].strip("-")
    elif kind == "sandbox":
        if not re.fullmatch(r"[\w-][\w.-]*", ref):                 # pas de chemin : rien hors du bac à sable
            raise ValueError(f"création du bac à sable invalide : {ref}")
        f = SANDBOX / f"{ref}.json"
        if not f.exists():
            raise ValueError(f"création inconnue dans le bac à sable : {ref}")
        doc = json.loads(f.read_text())
        parts = [{"part": p["part"], "color": int(p.get("color", 71)), "m": [float(v) for v in p["m"]]} for p in doc["parts"]]
        name = name or re.sub(r"[^a-z0-9_]+", "-", ref.lower())[:50].strip("-") + "-atelier"
    elif kind == "ldr":
        from lab.sandbox_api import parse_ldr
        path = Path(ref)
        parts = parse_ldr(path.read_text(errors="ignore"))
        name = name or re.sub(r"[^a-z0-9]+", "-", path.stem.lower())[:50].strip("-")
    else:
        raise ValueError("source inconnue : atelier:, official:, sandbox:, ldr:")
    if not parts:
        raise ValueError("aucune pièce dans la source")
    parts = _ground(parts)
    for i, p in enumerate(parts):
        p["id"] = f"p{i + 1}"
    Model.create(name, parts, "model_open", {"source": source}, overwrite=overwrite)
    _set_current(name)
    return model_summary(name)


def model_summary(model: str | None = None, detail: bool = False) -> dict:
    m = _current(model)
    ps = m.parts
    out = {"modèle": m.name, "version": m.version, "pièces": len(ps), "références": len({(p["part"], p["color"]) for p in ps})}
    if ps:
        boxes = [geom.world_body_box(p["part"], *geom.Rt(p["m"])) for p in ps]
        lo = np.min([b[0] for b in boxes], 0)
        hi = np.max([b[1] for b in boxes], 0)
        out["emprise"] = geom.grid_box(lo, hi)
    out["groupes"] = dict(Counter(p.get("group", "—") for p in ps))
    out["couleurs"] = {colors.label(c): n for c, n in Counter(p["color"] for p in ps).most_common()}
    pr = m.state["problems"]
    out["contrôle"] = {"volent": pr["floating"], "collisions": pr["collisions"]}
    if m.state["marks"]:
        out["repères"] = m.state["marks"]
    if detail:
        out["liste"] = [_piece_line(p) for p in ps]
    return out


def model_parts(select=None, model: str | None = None, limit: int = 80) -> dict:
    m = _current(model)
    ids = set(select_ids(m.parts, select)) if select else {p["id"] for p in m.parts}
    rows = [_piece_line(p) for p in m.parts if p["id"] in ids]
    return {"pièces": rows[:limit], "total": len(rows)}


def model_history(model: str | None = None, limit: int = 20) -> dict:
    m = _current(model)
    f = m.dir / "journal.jsonl"
    lines = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return {"version": m.version, "repères": m.state["marks"],
            "journal": [{"v": x["version"], "action": x["action"], "params": x["params"]} for x in lines[-limit:]]}


def model_goto(version: int, model: str | None = None, _action: str = "model_goto") -> dict:
    """Revient à une version (crée une nouvelle version identique : rien n'est perdu)."""
    m = _current(model)
    m.guard()
    rec = m.load_version(int(version))
    res = m.commit(_action, {"version": int(version)}, rec["parts"], touched=None)
    return _scene_result(m, res, {"retour_à": f"v{version}", "changements": diff(m.load_version(res["version"] - 1)["parts"],
                                                                                   rec["parts"])})


def model_undo(steps: int = 1, model: str | None = None) -> dict:
    """Annule les dernières actions. Une version créée par une annulation renvoie à la version qu'elle rétablit :
    deux annulations de suite reculent de deux actions (au lieu de rétablir ce qu'on vient d'annuler)."""
    m = _current(model)
    n_steps = int(steps)
    if n_steps <= 0:
        return model_summary(m.name)
    v = m.version
    for _ in range(n_steps):
        while v > 1:                                       # v1 : première version (création)
            rec = m.load_version(v)
            if rec["action"] != "model_undo":
                break
            v = int(rec["params"]["version"])
        v = max(1, v - 1)
    return model_goto(v, m.name, _action="model_undo")


def model_mark(label: str, model: str | None = None) -> dict:
    m = _current(model)
    m.state["marks"][f"v{m.version}"] = label
    m.save_state()
    return {"repère": f"v{m.version}", "label": label}


def model_diff(a: int, b: int | None = None, model: str | None = None) -> dict:
    m = _current(model)
    pa = m.load_version(int(a))["parts"]
    pb = m.parts if b is None else m.load_version(int(b))["parts"]
    return {"de": f"v{a}", "à": f"v{b if b is not None else m.version}", "changements": diff(pa, pb)}


def model_export(fmt: str = "ldr", model: str | None = None) -> dict:
    if fmt not in ("ldr", "json"):
        raise ValueError(f"format d'export inconnu « {fmt} » (attendu : ldr ou json)")
    m = _current(model)
    out = m.dir / "export"
    out.mkdir(exist_ok=True)
    if fmt == "json":
        f = out / f"{m.name}-v{m.version}.json"
        f.write_text(json.dumps({"placed": m.parts}, ensure_ascii=False))
    else:
        from brickforge.assemble import to_ldr
        f = out / f"{m.name}-v{m.version}.ldr"
        f.write_text(to_ldr({"parts": m.parts}, m.name))
    return {"fichier": str(f.relative_to(ROOT)), "pièces": len(m.parts)}


def bom(model: str | None = None) -> dict:
    m = _current(model)
    c = Counter((p["part"], p["color"]) for p in m.parts)
    rows = [{"part": p, "nom": geom.part_title(p), "couleur": colors.label(col), "nb": n}
            for (p, col), n in sorted(c.items(), key=lambda t: (-t[1], t[0]))]
    return {"pièces": len(m.parts), "références": len({p for p, _ in c}), "lignes": rows}


# ==================================================================== catalogue

def _bh_parts() -> set:
    f = ROOT / "data" / "brickheadz" / "figures.json"
    if not f.exists():
        return set()
    if not hasattr(_bh_parts, "cache"):
        _bh_parts.cache = {p["part"] for x in json.loads(f.read_text()) for p in x["placed"]}
    return _bh_parts.cache


def part_search(query: str = "", w: int | None = None, d: int | None = None, rare: bool = False,
                brickheadz: bool = False, limit: int = 15) -> dict:
    res = catalog.search(query, w, d, rare=rare, prefer=_bh_parts() if brickheadz else None, limit=limit)
    bh = _bh_parts()
    for r in res:
        if r["part"] in bh:
            r["brickheadz"] = True
    return {"résultats": res, "note": "« sets » = nombre de sets officiels où la pièce apparaît (Rebrickable)."}


def part_info(part: str, image: bool = True) -> dict:
    part = str(part)
    if not geom.ldraw_exists(part):
        raise ValueError(f"pièce LDraw inconnue : {part} (part_search pour chercher)")
    lo, hi = geom.body_box(part)
    ci = catalog.info(part) or {}
    snaps = []
    for s in engine.named_snaps(part):
        snaps.append({"nom": s["name"], "type": s["kind"], "dir": geom.dir_name(engine.opening(s)),
                      "at": geom.to_grid(s["pos"] - np.array([lo[0], hi[1], lo[2]]))})
    out = {"part": part, "nom": geom.part_title(part), "sets": ci.get("sets", 0),
           "taille": {"x": geom.r2((hi[0] - lo[0]) / 20), "z": geom.r2((hi[2] - lo[2]) / 20), "k": geom.r2((hi[1] - lo[1]) / 8)},
           "couleurs_existantes": [colors.label(c) for c in ci.get("colors", [])[:20]],
           "points": snaps,
           "repère": "taille et positions des points dans l'orientation de base (haut = haut, avant = avant), "
                     "mesurées depuis le coin bas (x min, z min, dessous) du corps de la pièce. "
                     "Pour une pente : l'avant est le côté bas."}
    if image:
        p = {"id": "p0", "part": part, "color": 71, "m": [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]}
        ims = [_render([p], v, size=300, ruler=False, title=v)[0] for v in ("3/4", "3/4_dos", "face", "dessous")]
        out["image"] = _save_img(montage(ims, 4), BASE / "_parts" / f"{part}.png")
    return out


def color_find(query: str, part: str | None = None) -> dict:
    """Couleur LDraw à partir d'un nom (français / anglais) ou d'un « #RRGGBB » ; avec `part`, seulement les couleurs
    qui existent pour cette pièce."""
    among = None
    if part:
        among = [c for c in (catalog.info(str(part)) or {}).get("colors", []) if c in colors.LD]
    s = str(query).strip()
    if re.fullmatch(r"#?[0-9A-Fa-f]{6}", s) and among:
        c = colors.nearest_hex(s, among)
    else:
        c = colors.resolve(query)
        if among and c not in among:
            alt = colors.nearest_hex(colors.LD[c]["hex"], among)
            return {"couleur": colors.label(c), "existe_pour_la_pièce": False, "plus_proche_qui_existe": colors.label(alt)}
    return {"couleur": colors.label(c), "hex": "#" + colors.LD[c]["hex"],
            **({"existe_pour_la_pièce": c in among} if among else {})}


def _color_ok(part, code) -> str | None:
    ci = catalog.info(str(part))
    if ci and ci["colors"] and code not in ci["colors"]:
        alt = colors.nearest_hex(colors.LD[code]["hex"], [c for c in ci["colors"] if c in colors.LD])
        return (f"attention : {part} n'existe pas en {colors.label(code)} dans les sets officiels ; "
                f"la plus proche qui existe : {colors.label(alt)}")
    return None


# ==================================================================== poser

def _new_piece(m: Model, part, color, R, t, group=None, note=None) -> dict:
    p = {"id": m.new_id(), "part": str(part), "color": colors.resolve(color), "m": geom.m_of(R, t)}
    if group:
        p["group"] = group
    if note:
        p["note"] = note
    return p


def _strict_guard(m: Model, parts: list[dict], touched: list[str]) -> None:
    """Refuse immédiatement (sans enregistrer) si la modification crée une pièce volante ou une collision."""
    r = engine.Scene(parts).check(touched=touched)
    prev_f = set(m.state["problems"]["floating"])
    prev_c = {tuple(c[:2]) for c in m.state["problems"]["collisions"]}
    new_f = [i for i in r["floating"] if i not in prev_f]
    new_c = [c for c in r["collisions"] if tuple(c[:2]) not in prev_c]
    if new_f or new_c:
        reasons = []
        if new_f:
            reasons.append(f"ne clique pas (pièce(s) volante(s) : {', '.join(new_f)})")
        if new_c:
            desc = ", ".join(f"{a}×{b} ({v} vox)" for a, b, v in new_c[:5])
            reasons.append(f"collision(s) : {desc}")
        raise ValueError("pose refusée (mode strict) — " + " ; ".join(reasons))


def _finish_add(m: Model, p: dict, action: str, params: dict, dry_run: bool, extra=None,
                strict: bool = False) -> dict:
    sc = m.scene()
    links, ground = _links_desc(sc, p)
    info = {"pièce": _piece_line(p), "accroches": links, "au_sol": ground}
    warn = _color_ok(p["part"], p["color"])
    if warn:
        info["couleur"] = warn
    if extra:
        info.update(extra)
    if dry_run:
        tmp = engine.Scene(m.parts + [p])
        r = tmp.check(touched=[p["id"]])
        info["essai"] = {"volerait": p["id"] in r["floating"], "collisions": [c for c in r["collisions"] if p["id"] in c[:2]]}
        info["résumé"] = "essai seulement (rien n'est enregistré)"
        m.state["next_id"] -= 1
        return info
    if strict:
        try:
            _strict_guard(m, m.parts + [p], [p["id"]])
        except ValueError:
            m.state["next_id"] -= 1
            raise
    res = m.commit(action, params, m.parts + [p], touched=[p["id"]])
    return _scene_result(m, res, info)


def place(part: str, color, x: float, z: float, k: float, haut: str = "haut", avant: str = "avant",
          group: str | None = None, note: str | None = None, dry_run: bool = False, model: str | None = None,
          snap: bool = True, strict: bool = False) -> dict:
    """Pose une pièce sur la grille : coin (x min, z min) de son corps en (x, z), dessous à la hauteur k.
    snap=true : si la pose ne tient à rien (ou traverse une pièce), elle est calée sur la liaison valide la plus proche
    (translation d'au plus ½ tenon environ, orientation inchangée) ; le décalage appliqué est indiqué.
    strict=true : refuse immédiatement (sans modifier le modèle) si la pièce vole ou traverse une autre pièce."""
    m = _current(model)
    m.guard()
    R = geom.orient(haut, avant)
    t = geom.pose_at(str(part), float(x), float(z), float(k), R)
    extra = None
    if snap:
        r = engine.snap_pose(m.scene(), str(part), colors.resolve(color), R, t)
        if r is not None and np.abs(r[1]).max() > 0.01:
            t = r[0]
            extra = {"calée": {"dx": geom.r2(r[1][0] / 20), "dz": geom.r2(r[1][2] / 20), "dk": geom.r2(-r[1][1] / 8)}}
        elif r is None:
            extra = {"calage": "aucune liaison valide à moins d'½ tenon : pièce posée telle quelle"}
    p = _new_piece(m, part, color, R, t, group, note)
    params = {"part": str(part), "color": p["color"], "x": x, "z": z, "k": k, "haut": haut, "avant": avant,
              "group": group, "note": note, "snap": snap}
    return _finish_add(m, p, "place", params, dry_run, extra, strict=strict)


def _option_desc(c, part):
    lo, hi = geom.world_body_box(part, c["R"], np.array(c["m"][:3]))
    d = {"emprise": geom.grid_box(lo, hi), **geom.orient_names(c["R"]), "mon_point": c["my_snap"],
         "accroches": len(c["links"]), "pièces_reliées": sorted({l[0] for l in c["links"]}), "ok": c["ok"]}
    if c["collisions"]:
        d["collisions"] = c["collisions"]
    return d


def attach_options(part: str, to: str, color=71, my_snap: str | None = None, limit: int = 10,
                   model: str | None = None) -> dict:
    """Toutes les façons valides d'accrocher `part` sur le point `to` (« p17.M3 »), numérotées pour attach(option=n)."""
    m = _current(model)
    sc = m.scene()
    cands = engine.attach_candidates(sc, str(part), colors.resolve(color), to, my_snap, want=limit)
    opts = []
    for i, c in enumerate(cands[:limit]):
        d = _option_desc(c, str(part))
        d["pièces_reliées"] = [sc.parts[j]["id"] for j in d["pièces_reliées"]]
        opts.append({"option": i, **d})
    return {"options": opts, "total_essayées": len(cands)}


def attach(part: str, color, to: str, my_snap: str | None = None, option: int | None = None, spin: float | None = None,
           group: str | None = None, note: str | None = None, dry_run: bool = False, model: str | None = None,
           slide: float = 0.0, haut: str | None = None, avant: str | None = None) -> dict:
    """Accroche `part` par un de ses points (my_snap, ex. « F1 » ; sinon le meilleur) sur le point libre `to` d'une pièce
    posée (ex. « p17.M3 »). L'Atelier calcule la position et l'orientation. Sans `option`, prend la meilleure : reliée au
    plus de pièces, sans collision, debout de préférence."""
    m = _current(model)
    m.guard()
    sc = m.scene()
    code = colors.resolve(color)
    want = 200 if (haut or avant) else max(12, int(option) + 1 if option is not None else 12)
    cands = engine.attach_candidates(sc, str(part), code, to, my_snap, spin=spin, want=want, slide=float(slide or 0))
    if haut or avant:                                   # orientation voulue : on ne garde que les poses qui la respectent
        wh = geom.dir_name(geom.dir_vec(haut)) if haut else None
        wa = geom.dir_name(geom.dir_vec(avant)) if avant else None
        keep = [c for c in cands if (wh is None or geom.orient_names(c["R"])["haut"] == wh)
                and (wa is None or geom.orient_names(c["R"])["avant"] == wa)]
        if not keep:
            seen = sorted({(geom.orient_names(c["R"])["haut"], geom.orient_names(c["R"])["avant"]) for c in cands})
            raise ValueError(f"aucune pose de {part} sur {to} avec haut={haut}, avant={avant} ; poses possibles (haut, avant) : {seen}")
        cands = keep
    if not cands:
        raise ValueError(f"aucune façon d'accrocher {part} sur {to} (genres ou types de points incompatibles)")
    occ = _occupant(sc, to)
    if occ:
        raise ValueError(f"le point {to} est déjà occupé par {occ} (free_snaps pour les points libres)")
    if option is not None:
        if not 0 <= int(option) < len(cands):
            raise ValueError(f"option {option} inconnue : 0 à {len(cands) - 1} (attach_options pour la liste)")
        c = cands[int(option)]
    else:
        c = cands[0]
    if not c["ok"] and option is None:
        bad = [_option_desc(x, str(part)) for x in cands[:3]]
        for x in bad:
            x["pièces_reliées"] = [sc.parts[j]["id"] for j in x["pièces_reliées"]]
        raise ValueError(f"aucune option sans collision pour {part} sur {to} ; meilleures essayées : "
                         f"{json.dumps(bad, ensure_ascii=False)}")
    R = c["R"]
    p = _new_piece(m, part, code, R, np.array(c["m"][:3]), group, note)
    p["m"] = c["m"]
    n_ok = sum(x["ok"] for x in cands)
    params = {"part": str(part), "color": code, "to": to, "my_snap": c["my_snap"], "option": option, "spin": spin,
              "slide": slide, "haut": haut, "avant": avant, "group": group, "note": note}
    extra = {"options_valides": n_ok, "choisie": cands.index(c)}
    if n_ok > 1 and option is None:
        extra["autres"] = "d'autres poses valides existent : attach_options pour les voir, attach(option=n) pour en choisir une"
    return _finish_add(m, p, "attach", params, dry_run, extra)


def _occupant(sc: engine.Scene, to: str) -> str | None:
    """Pièce déjà accrochée sur le point `to`, s'il y en a une (une barre glissante peut porter plusieurs clips)."""
    pid, _, sname = to.partition(".")
    i = sc.index[pid]
    tp = sc.parts[i]
    j = next(n for n, s in enumerate(engine.named_snaps(tp["part"])) if s["name"].lower() == sname.lower())
    _, pos, ax, raw = sc.wsnaps(tp)[j]
    if raw.get("slide"):
        return None
    for k in sc.near((pos - 1, pos + 1), margin=24, exclude={i}):
        for _, p2, a2, r2 in sc.wsnaps(sc.parts[k]):
            if np.abs(p2 - pos).max() < max(30.0, raw["len"] + r2["len"] + engine.POS_TOL) and engine._match(pos, ax, raw, p2, a2, r2):
                return sc.parts[k]["id"]
    return None


def free_snaps(select=None, kind: str | None = None, direction: str | None = None, accessible: bool = True,
               outside: bool | None = None, limit: int = 60, model: str | None = None, at: dict | None = None,
               radius: float = 0.6) -> dict:
    """Points d'accroche libres (personne n'y est accroché), sur les pièces sélectionnées (toutes par défaut).
    kind : tenon, creux, clip, barre ; direction : haut, bas, avant, arrière, gauche, droite ; accessible : seulement
    ceux devant lesquels il n'y a pas de matière."""
    m = _current(model)
    sc = m.scene()
    ids = set(select_ids(m.parts, select)) if select else {p["id"] for p in m.parts}
    _, used = sc.connections()
    idxs = [sc.index[i] for i in ids]
    fs = sc.free_snaps(idxs, used, accessible=accessible)
    if kind:
        fs = [f for f in fs if f["kind"] == kind]
    if direction:
        dn = geom.dir_name(geom.dir_vec(direction))
        fs = [f for f in fs if f["dir"] == dn]
    if outside is not None:
        fs = [f for f in fs if f["dehors"] == bool(outside)]
    if at:                                              # points près d'une position {x, z, k} (tenons, plates)
        def dist(f):
            return np.sqrt(sum(((f["at"][a] - at[a]) * (1 if a != "k" else 0.4)) ** 2 for a in ("x", "z", "k") if a in at))
        fs = sorted([f for f in fs if dist(f) <= radius], key=dist)
    else:
        fs.sort(key=lambda f: (-f["at"]["k"], f["at"]["z"], f["at"]["x"]))
    return {"points": fs[:limit], "total": len(fs)}


# ==================================================================== modifier

def _apply(m: Model, ids: list[str], fn, action: str, params: dict, dry_run=False, removed=(),
           strict: bool = False):
    new = []
    for p in m.parts:
        if p["id"] in ids:
            q = fn(dict(p))
            if q is not None:
                new.append(q)
        else:
            new.append(p)
    touched = [i for i in ids if i not in removed]
    if dry_run:
        r = engine.Scene(new).check(touched=touched)
        return {"essai": {"volent": r["floating"], "collisions": r["collisions"]}, "résumé": "essai seulement"}
    if strict:
        _strict_guard(m, new, touched)
    res = m.commit(action, params, new, touched=touched, removed=removed)
    return _scene_result(m, res, {"pièces_touchées": len(ids)})


def move(select, dx: float = 0, dz: float = 0, dk: float = 0, dry_run: bool = False, model: str | None = None,
         strict: bool = False) -> dict:
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select)
    d = np.array([dx * 20, -dk * 8, dz * 20])

    def fn(p):
        p["m"] = geom.m_of(geom.Rt(p["m"])[0], np.array(p["m"][:3]) + d)
        return p
    return _apply(m, ids, fn, "move", {"select": select, "dx": dx, "dz": dz, "dk": dk}, dry_run, strict=strict)


def copy(select, dx: float = 0, dz: float = 0, dk: float = 0, count: int = 1, group: str | None = None,
         dry_run: bool = False, model: str | None = None, strict: bool = False) -> dict:
    """Copie des pièces `count` fois, chaque copie décalée de (dx, dz) tenons et dk plates de la précédente (une rangée de
    briques, des jambes, des rangs de tuiles). Un seul contrôle à la fin."""
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select)
    src = [p for p in m.parts if p["id"] in ids]
    saved_next = m.state["next_id"]
    new = []
    for n in range(1, int(count) + 1):
        d = np.array([dx * 20 * n, -dk * 8 * n, dz * 20 * n])
        for p in src:
            R, t = geom.Rt(p["m"])
            q = {**p, "id": m.new_id(), "m": geom.m_of(R, t + d)}
            if group:
                q["group"] = group
            new.append(q)
    info = {"copies": len(new), "ids": f"{new[0]['id']} à {new[-1]['id']}" if new else ""}
    if dry_run:
        r = engine.Scene(m.parts + new).check(touched=[q["id"] for q in new])
        info["essai"] = {"volent": r["floating"], "collisions": r["collisions"]}
        m.state["next_id"] = saved_next
        return info
    if strict:
        try:
            _strict_guard(m, m.parts + new, [q["id"] for q in new])
        except ValueError:
            m.state["next_id"] = saved_next
            raise
    res = m.commit("copy", {"select": select, "dx": dx, "dz": dz, "dk": dk, "count": count}, m.parts + new,
                   touched=[q["id"] for q in new])
    return _scene_result(m, res, info)


def rotate(select, deg: float = 90, axis: str = "haut", pivot: dict | None = None, dry_run: bool = False,
           model: str | None = None, about: str | None = None, strict: bool = False) -> dict:
    """Tourne les pièces autour d'un axe (haut = vertical ; droite = axe x ; avant = axe z), d'un angle en degrés
    (anti-horaire vu depuis le bout de l'axe : axe haut, 90° envoie la droite vers l'arrière), autour de `pivot` {x, z, k} (centre de la sélection par défaut)."""
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select)
    sel = [p for p in m.parts if p["id"] in ids]
    if about:                                          # articulation : autour de l'axe d'un point d'accroche (« p12.M3 »)
        pid_, _, sn = about.partition(".")
        sc = m.scene()
        if pid_ not in sc.index:
            raise ValueError(f"pièce inconnue : {pid_}")
        tp = sc.parts[sc.index[pid_]]
        j = next((n for n, x in enumerate(engine.named_snaps(tp["part"])) if x["name"].lower() == sn.lower()), None)
        if j is None:
            raise ValueError(f"point inconnu : {about}")
        _, P, AX, _ = sc.wsnaps(tp)[j]
        Q = geom.rot_axis(AX, deg)

        def fn(p):
            R, t = geom.Rt(p["m"])
            p["m"] = geom.m_of(Q @ R, Q @ (t - P) + P)
            return p
        return _apply(m, ids, fn, "rotate", {"select": select, "deg": deg, "about": about}, dry_run, strict=strict)
    if pivot:
        P = np.array([pivot.get("x", 0) * 20, -pivot.get("k", 0) * 8, pivot.get("z", 0) * 20])
    else:
        if not sel:
            raise ValueError("aucune pièce sélectionnée")
        bx = [geom.world_body_box(p["part"], *geom.Rt(p["m"])) for p in sel]
        P = (np.min([b[0] for b in bx], 0) + np.max([b[1] for b in bx], 0)) / 2
    Q = geom.rot_axis(geom.dir_vec(axis), deg)           # LDraw est direct : anti-horaire vu depuis le bout de l'axe

    def fn(p):
        R, t = geom.Rt(p["m"])
        p["m"] = geom.m_of(Q @ R, Q @ (t - P) + P)
        return p
    return _apply(m, ids, fn, "rotate", {"select": select, "deg": deg, "axis": axis, "pivot": pivot}, dry_run,
                  strict=strict)


def delete(select, force: bool = False, model: str | None = None) -> dict:
    """Enlève des pièces. Refuse (sauf force) si cela fait voler d'autres pièces, et dit lesquelles."""
    m = _current(model)
    m.guard()
    ids = set(select_ids(m.parts, select))
    rest = [p for p in m.parts if p["id"] not in ids]
    sc = engine.Scene(rest)
    edges, _ = sc.connections()
    fl = set(sc.grounded_roots(edges))
    before = set(m.state["problems"]["floating"])
    newly = [rest[i]["id"] for i in fl if rest[i]["id"] not in before]
    if newly and not force:
        raise ValueError(f"enlever ces pièces ferait voler : {', '.join(newly)} (force=true pour enlever quand même)")
    return _apply(m, list(ids), lambda p: None, "delete", {"select": select, "force": force}, removed=ids)


def recolor(select, color, model: str | None = None) -> dict:
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select)
    code = colors.resolve(color)

    def fn(p):
        p["color"] = code
        return p
    out = _apply(m, ids, fn, "recolor", {"select": select, "color": code})
    warns = sorted({w for p in m.parts if p["id"] in ids for w in [_color_ok(p["part"], code)] if w})
    if warns:
        out["couleur"] = warns[:5]
    return out


def replace(select, part: str, model: str | None = None, strict: bool = False) -> dict:
    """Remplace la pièce (même position, même orientation, même couleur) : ex. tuile 1 × 1 → tuile ronde 1 × 1."""
    m = _current(model)
    m.guard()
    if not geom.ldraw_exists(str(part)):
        raise ValueError(f"pièce LDraw inconnue : {part}")
    ids = select_ids(m.parts, select)

    def fn(p):
        p["part"] = str(part)
        return p
    out = _apply(m, ids, fn, "replace", {"select": select, "part": str(part)}, strict=strict)
    warns = sorted({w for p in m.parts if p["id"] in ids for w in [_color_ok(str(part), p["color"])] if w})
    if warns:
        out["couleur"] = warns[:5]
    return out


def set_group(select, group: str | None = None, note: str | None = None, model: str | None = None) -> dict:
    """Range des pièces dans un groupe nommé (tête, cheveux, corps…) et/ou leur met une note."""
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select)

    def fn(p):
        if group is not None:
            p["group"] = group
        if note is not None:
            p["note"] = note
        return p
    new = [fn(dict(p)) if p["id"] in ids else p for p in m.parts]
    res = m.commit("set_group", {"select": select, "group": group, "note": note}, new, touched=[])
    return _scene_result(m, res, {"pièces": len(ids), "group": group, "note": note})


# ==================================================================== contrôle et vues

def check(model: str | None = None) -> dict:
    """Contrôle complet par le moteur réel : rien ne vole ? aucune collision ? (obligatoire avant de présenter un modèle)."""
    m = _current(model)
    sc = m.scene()
    r = sc.check()
    m.state["problems"] = {"floating": r["floating"], "collisions": r["collisions"]}
    m.save_state()
    ok = not r["floating"] and not r["collisions"]
    return {"version": m.version, "pièces": len(m.parts), "liaisons": r["links"], "volent": r["floating"],
            "collisions": r["collisions"], "sans_point_d_accroche": r["no_snap"],
            "résumé": "contrôle complet vert : rien ne vole, aucune collision" if ok else
                      f"{len(r['floating'])} pièce(s) volent, {len(r['collisions'])} collision(s)"}


def _save_img(img, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return str(path)


def render(views=("face", "droite", "dessus", "3/4"), highlight=None, labels=None, only=None, cut_k: float | None = None,
           size: int = 420, model: str | None = None) -> dict:
    """Rendu rapide sous plusieurs vues (une image en mosaïque). highlight / only : sélections ; labels : true (toutes les
    pièces visibles) ou une sélection ; cut_k : cache tout ce qui est au-dessus de la hauteur k (voir l'intérieur)."""
    m = _current(model)
    parts = m.parts
    if isinstance(views, str):
        views = [v.strip() for v in views.split(",") if v.strip()]
    if not views:
        raise ValueError("aucune vue demandée")
    shown = parts
    if only:
        keep = set(select_ids(parts, only))
        shown = [p for p in parts if p["id"] in keep]
    if cut_k is not None:
        shown = [p for p in shown if geom.world_body_box(p["part"], *geom.Rt(p["m"]))[1][1] > -cut_k * 8 + 0.5]
    hl = set(select_ids(parts, highlight)) if highlight else None
    lab = True if labels is True else (set(select_ids(parts, labels)) if labels else None)
    ims, vis = [], {}
    for v in views:
        im, visible = _render(shown, v, size=size, highlight=hl, labels=lab, frame_parts=shown if only else parts, title=v)
        ims.append(im)
        vis[v] = len(visible)
    path = _save_img(montage(ims, 2 if len(ims) > 1 else 1), m.dir / "renders" / f"v{m.version:04d}-{'_'.join(views).replace('/', '-')}.png")
    return {"image": path, "version": m.version, "pièces_visibles": vis,
            "lecture": "règles : x et z en tenons, k en plates ; numéros = ids des pièces (sans le « p »)"}




# ==================================================================== images et comparaisons (V1)

def image_load(path: str, name: str | None = None, kind: str = "inspiration", model: str | None = None) -> dict:
    """Ajoute une image de référence au modèle : photo, reference (vraie LEGO) ou inspiration (concept IA)."""
    from atelier import images
    m = _current(model)
    return images.register(m, path, name, kind)


def image_zoom(name: str, box=None, model: str | None = None) -> dict:
    from atelier import images
    m = _current(model)
    img, info = images.zoom(m, name, box)
    info["image"] = _save_img(img, m.dir / "renders" / f"zoom-{name}-{'_'.join(map(str, info['zone']))}.png")
    return info


def image_regions(name: str, n: int = 8, box=None, model: str | None = None) -> dict:
    from atelier import images
    m = _current(model)
    img, info = images.regions(m, name, n, box)
    info["image"] = _save_img(img, m.dir / "renders" / f"zones-{name}.png")
    return info


def compare_image(name: str, refit: bool = False, model: str | None = None, camera: dict | None = None) -> dict:
    from atelier import compare
    m = _current(model)
    img, res = compare.compare_image(m, name, refit, hint=camera)
    res["image"] = _save_img(img, m.dir / "renders" / f"v{m.version:04d}-compare-{name}.png")
    return res


def side_by_side(name: str, model: str | None = None) -> dict:
    from atelier import compare
    m = _current(model)
    img, res = compare.side_by_side(m, name)
    res["image"] = _save_img(img, m.dir / "renders" / f"v{m.version:04d}-cote-a-cote-{name}.png")
    return res


def _ref_parts(ref: str):
    kind, _, r = ref.partition(":")
    if kind == "official":
        from atelier.priors import brickheadz as BH
        f = BH.fig(r)
        return BH._parts_of(f), f"{f['set']} ({f['fig'] + 1}/{f.get('nfigs', 1)})"
    if kind == "atelier":
        return Model(r).parts, r
    raise ValueError("référence : « official:<set>:<fig> » ou « atelier:<nom> »")


def compare_volume(ref: str, model: str | None = None) -> dict:
    """Volume commun avec une vraie LEGO (mesure principale du cahier) ou un autre modèle de l'Atelier."""
    from atelier import compare
    m = _current(model)
    parts, label = _ref_parts(ref)
    res = compare.compare_volume(m.parts, parts)
    res.update({"référence": label, "version": m.version})
    return res


def concept_generate(source: str, out_name: str | None = None, view: str | None = None, variation: str | None = None,
                     model: str | None = None) -> dict:
    """Concept Gemini (protocole de la note 00) à partir d'une image du modèle (nom) ou d'un fichier ; rangé en inspiration."""
    from atelier import concept, images
    m = _current(model)
    if source in m.state.get("images", {}):
        src = m.dir / "images" / m.state["images"][source]["file"]
    else:
        src = Path(source).expanduser()
        if not src.exists():
            raise ValueError(f"source inconnue : {source}")
    out_name = images.safe_name(out_name or f"concept-{view or 'principal'}-{len(m.state.get('images', {})) + 1}")
    res = concept.generate(m, src, out_name, view, variation)
    images.register(m, res["fichier"], out_name, "inspiration")
    res["image"] = res["fichier"]
    res["nom"] = out_name
    return res


# ==================================================================== construction (V1)

def mirror(select, plane_x: float = 0.0, copy: bool = True, dry_run: bool = False, model: str | None = None,
           strict: bool = False) -> dict:
    """Reflète des pièces par le plan x = plane_x (gauche ↔ droite) : copy=true ajoute les copies (construire un côté,
    puis l'autre), false les déplace. Les pièces asymétriques sont remplacées par leur version miroir (Left ↔ Right)."""
    from atelier import build
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select)
    saved_next = m.state["next_id"]
    new, skipped = [], []
    for p in [q for q in m.parts if q["id"] in ids]:
        q = build.mirror_pose(p, float(plane_x))
        if q is None:
            skipped.append(p["id"])
            continue
        if copy:
            q = {**q, "id": m.new_id()}
            if any(engine.same(q, o) for o in m.parts):       # pièce sur le plan de symétrie : déjà là
                m.state["next_id"] -= 1
                continue
        new.append(q)
    if copy:
        parts = m.parts + new
        touched = [q["id"] for q in new]
    else:
        rep = {q["id"]: q for q in new}
        parts = [rep.get(p["id"], p) for p in m.parts]
        touched = list(rep)
    info = {"pièces_reflétées": len(new), "remplacées_par_leur_miroir": sorted({q["part"] for q in new} - {p["part"] for p in m.parts if p["id"] in ids})}
    if skipped:
        info["sans_miroir_connu"] = skipped
    if dry_run:
        r = engine.Scene(parts).check(touched=touched)
        info["essai"] = {"volent": r["floating"], "collisions": r["collisions"]}
        m.state["next_id"] = saved_next
        return info
    if strict:
        try:
            _strict_guard(m, parts, touched)
        except ValueError:
            m.state["next_id"] = saved_next
            raise
    res = m.commit("mirror", {"select": select, "plane_x": plane_x, "copy": copy}, parts, touched=touched)
    return _scene_result(m, res, info)


def cover(select=None, direction: str = "haut", kind: str = "tuiles", color="gris clair", max_size=(2, 4),
          group: str | None = None, model: str | None = None) -> dict:
    """Couvre les tenons libres (et visibles) tournés vers `direction` des pièces sélectionnées, avec des tuiles (surface
    lisse) ou des plaques, les plus grandes d'abord. Chaque tuile est accrochée et vérifiée par le moteur."""
    from atelier import build
    m = _current(model)
    m.guard()
    ids = select_ids(m.parts, select) if select else [p["id"] for p in m.parts]
    code = colors.resolve(color)
    k_norm = str(kind).strip().lower()
    if k_norm in ("tuile", "tuiles"):
        k_norm = "tuiles"
    elif k_norm in ("plaque", "plaques"):
        k_norm = "plaques"
    else:
        raise ValueError(f"kind inconnu « {kind} » (attendu : tuiles ou plaques)")
    added, left = build.cover(m.scene(), ids, direction, k_norm, code,
                              m.new_id, tuple(max_size))
    if group:
        for p in added:
            p["group"] = group
    if not added:
        return {"résumé": "aucun tenon libre à couvrir dans cette direction", "restés_libres": left[:20]}
    res = m.commit("cover", {"select": select, "direction": direction, "kind": k_norm, "color": code,
                             "max_size": list(max_size), "group": group}, m.parts + added,
                   touched=[p["id"] for p in added])
    return _scene_result(m, res, {"ajoutées": [f"{p['id']} {p['part']}" for p in added], "restés_libres": left[:20]})


def fill(box: dict, color="gris clair", bricks: bool = True, group: str | None = None, model: str | None = None) -> dict:
    """Remplit les cases libres d'une boîte {x: [a, b], z: [a, b], k: [a, b]} de briques et plaques (intérieur caché)."""
    from atelier import build
    m = _current(model)
    m.guard()
    code = colors.resolve(color)
    added = build.fill_box(m.scene(), box, code, m.new_id, bricks)
    if group:
        for p in added:
            p["group"] = group
    if not added:
        return {"résumé": "la boîte est déjà pleine"}
    res = m.commit("fill", {"box": box, "color": code, "bricks": bricks, "group": group}, m.parts + added,
                   touched=[p["id"] for p in added])
    return _scene_result(m, res, {"ajoutées": len(added)})


# ==================================================================== a priori BrickHeadz (V1)

def prior_nearest(image: str | None = None, source: str | None = None, k: int = 5, exclude_set: str | None = None,
                  model: str | None = None) -> dict:
    """BrickHeadz officielles les plus proches : d'une image du modèle (silhouette de face + couleurs), ou d'une forme
    (source = « model » pour le modèle courant, « official:<id> », « atelier:<nom> » : volume commun, note 15)."""
    from atelier import images
    from atelier.priors import brickheadz as BH
    if image:
        m = _current(model)
        img, _ = images.get(m, image)
        res = BH.nearest_image(img, images.mask(m, image), k, exclude_set)
        return {"plus_proches": res, "selon": "silhouette de face (60 %) et couleurs visibles (40 %)"}
    if source in (None, "model"):
        parts = _current(model).parts
    else:
        parts, _ = _ref_parts(source)
        if source.startswith("official:") and not exclude_set:
            exclude_set = source.split(":")[1]
    return {"plus_proches": BH.nearest_model(parts, k, exclude_set), "selon": "volume commun (vraie forme, note 15)"}


def prior_skeleton(official: str, name: str, overwrite: bool = False) -> dict:
    """Nouveau modèle à partir de la structure cachée d'une officielle (noyau de tête, cadre du corps) et de son socle :
    tout ce qui se voit est à refaire."""
    from atelier.priors import brickheadz as BH
    parts, f, struct = BH.skeleton(official)
    parts = _ground([dict(p) for p in parts])
    struct = set(struct)
    for i, p in enumerate(parts):
        p["group"] = "structure visible" if p["id"] in struct else "squelette"
        p["id"] = f"p{i + 1}"
    m = Model.create(name, parts, "prior_skeleton", {"official": official}, overwrite=overwrite)
    e = next(x for x in BH.index()[0] if x["id"] == official)
    m.state["head_y"] = e.get("head_y")                    # bas de tête de l'officielle : sert à recaler les modules de tête
    m.save_state()
    _set_current(name)
    out = model_summary(name)
    out["source"] = (f"{f['set']} ({f['fig'] + 1}/{f.get('nfigs', 1)}) : pièces cachées, socle, et {len(struct)} pièces "
                     f"visibles qui portent la structure (groupe « structure visible » : à recolorer ou remplacer)")
    return out


def prior_modules(query: str = "", zone: str | None = None, color=None, limit: int = 8) -> dict:
    """Modules des 101 BrickHeadz (les pièces visibles d'une zone d'une figurine) : zone = dessus (cheveux, chapeau),
    face, tete, corps, bras, jambes, socle, hors. Recherche par mots (set, pièces, couleurs), avec vignettes."""
    from atelier.priors import brickheadz as BH
    mods = BH.search_modules(query, zone, color, limit)
    out = {"modules": [{"id": mod["id"], "set": e["set"], "zone": mod["zone"], "pièces": mod["n"], "couleurs": mod["couleurs"],
                        "détail": mod["pièces"]} for e, mod in mods]}
    im = BH.thumbs(mods)
    if im is not None:
        out["image"] = _save_img(im, BASE / "_modules" / f"{re.sub(r'[^a-z0-9]+', '-', geom.norm(query or zone or 'tous'))}.png")
    return out


def prior_insert(module: str, recolor: dict | None = None, dx: float = 0, dz: float = 0, dk: float = 0,
                 replace: bool = False, group: str | None = None, dry_run: bool = False, model: str | None = None) -> dict:
    """Greffe un module BrickHeadz sur le modèle (zones de tête recalées sur le bas de tête du modèle). recolor :
    {"ancienne couleur": "nouvelle"} ; replace=true : enlève d'abord les pièces visibles du modèle qui occupent la place
    du module."""
    from atelier.priors import brickheadz as BH
    m = _current(model)
    m.guard()
    ps, mod, dy = BH.aligned_module(module, m.parts, dx, dz, dk, m.state.get("head_y"))
    cmap = {colors.resolve(a): colors.resolve(b) for a, b in (recolor or {}).items()}
    new, recolored, twin_ids = [], [], set()
    base = [dict(p) for p in m.parts]
    for p in ps:
        col = cmap.get(p["color"], p["color"])
        twin = next((q for q in base if engine.same(q, p)), None)
        if twin is not None:                               # déjà là (structure du squelette) : on prend sa couleur
            twin_ids.add(twin["id"])
            if twin["color"] != col:
                twin["color"] = col
                recolored.append(twin["id"])
            continue
        new.append({"id": m.new_id(), "part": p["part"], "color": col, "m": p["m"], "group": group or mod["zone"]})
    removed = []
    if replace and new:                                    # module déjà entièrement là : rien à remplacer
        lo = np.min([geom.world_body_box(p["part"], *geom.Rt(p["m"]))[0] for p in new], 0) - 2
        hi = np.max([geom.world_body_box(p["part"], *geom.Rt(p["m"]))[1] for p in new], 0) + 2
        from atelier.priors.brickheadz import visible_ids
        vis = visible_ids(base)
        for p in base:
            if p["id"] not in vis or p["id"] in twin_ids:
                continue
            a, b = geom.world_body_box(p["part"], *geom.Rt(p["m"]))
            c = (a + b) / 2
            if (c >= lo).all() and (c <= hi).all():
                removed.append(p["id"])
        base = [p for p in base if p["id"] not in removed]
    parts = base + new
    info = {"module": module, "ajoutées": len(new), "déjà_là_recolorées": recolored, "enlevées": removed,
            "recalage_tête_plates": geom.r2(-dy / 8)}
    if dry_run:
        r = engine.Scene(parts).check(touched=[p["id"] for p in new])
        info["essai"] = {"volent": r["floating"], "collisions": r["collisions"]}
        return info
    res = m.commit("prior_insert", {"module": module, "recolor": recolor, "dx": dx, "dz": dz, "dk": dk,
                                    "replace": replace, "group": group},
                   parts, touched=[p["id"] for p in new] + recolored, removed=removed)
    return _scene_result(m, res, info)


__all__ = [n for n in dir() if not n.startswith("_")]
_ = Conflict
