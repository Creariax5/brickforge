"""Couche « Corps & Réflexes » stricte au-dessus de l'Atelier Brick Forge.

Rôle :
- Garantir le rejet immédiat (zéro mutation du modèle) dès qu'une pose ou modification ne clique pas
  (pièce volante), traverse une autre pièce (collision), ou sort de la boîte réservée d'un membre.
- Fournir un retour actionnable : cause exacte + points d'accroche libres les plus proches.
- Ajouter la proprioception spatiale (cartes 2D ASCII par face ou par tranche k) et le batch transactionnel.
- Exposer les schémas d'outils normalisés pour les agents (bâtisseur de membre, finisseur).

Utilisation : importé par `orchestrateur.runner` et `orchestrateur.selftest`.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from atelier import colors, engine, geom, tools as T
from atelier.model import Model

# Verrou global autour des écritures sur `atelier.tools` (qui utilise un modèle courant de module).
# Les appels LLM réseau restent pleinement parallèles ; seules les courtes opérations disque sont sérialisées.
_ATELIER_LOCK = threading.RLock()


@dataclass
class BoxConstraint:
    """Budget spatial attribué à un sous-agent (en tenons x/z et plates k)."""

    x: tuple[float, float]
    z: tuple[float, float]
    k: tuple[float, float]
    margin_stud: float = 0.5
    margin_plate: float = 1.0
    forbidden: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None, forbidden: list[dict] | None = None) -> "BoxConstraint | None":
        if not d:
            return None
        return cls(
            x=(float(d["x"][0]), float(d["x"][1])),
            z=(float(d["z"][0]), float(d["z"][1])),
            k=(float(d["k"][0]), float(d["k"][1])),
            forbidden=list(forbidden or []),
        )

    def check_grid_box(self, gbox: dict) -> str | None:
        """Retourne un message d'erreur si la pièce sort de la boîte autorisée ou entre dans une zone interdite."""
        gx0, gx1 = gbox["x"]
        gz0, gz1 = gbox["z"]
        gk0, gk1 = gbox["k"]
        mx, mz, mk = self.margin_stud, self.margin_stud, self.margin_plate
        outs = []
        if gx0 < self.x[0] - mx or gx1 > self.x[1] + mx:
            outs.append(f"x={gbox['x']} hors [{self.x[0]}, {self.x[1]}]")
        if gz0 < self.z[0] - mz or gz1 > self.z[1] + mz:
            outs.append(f"z={gbox['z']} hors [{self.z[0]}, {self.z[1]}]")
        if gk0 < self.k[0] - mk or gk1 > self.k[1] + mk:
            outs.append(f"k={gbox['k']} hors [{self.k[0]}, {self.k[1]}]")
        if outs:
            return "hors boîte réservée : " + ", ".join(outs)

        eps = 0.25
        for fb in self.forbidden:
            fx0, fx1 = fb["box"]["x"]
            fz0, fz1 = fb["box"]["z"]
            fk0, fk1 = fb["box"]["k"]
            ox = min(gx1, fx1) - max(gx0, fx0)
            oz = min(gz1, fz1) - max(gz0, fz0)
            ok = min(gk1, fk1) - max(gk0, fk0)
            if ox > eps and oz > eps and ok > 0.5:
                return f"empiète sur la zone réservée du membre « {fb['member']} » ({fb['box']})"
        return None


def _classify_error(msg: str) -> str:
    low = msg.lower()
    if "hors boîte" in low or "empiète" in low:
        return "hors_zone"
    if "collision" in low:
        return "collision"
    if "ne clique pas" in low or "volante" in low or "voler" in low or "incompatibles" in low:
        return "ne_clique_pas"
    if "occupé" in low:
        return "point_occupe"
    return "erreur_outil"


class StrictAtelierSession:
    """Session outillée attachée à un modèle Atelier précis, en mode strict permanent."""

    def __init__(
        self,
        model_name: str,
        default_group: str | None = None,
        box_constraint: BoxConstraint | None = None,
        protected_ids: set[str] | None = None,
    ):
        self.model_name = model_name
        self.default_group = default_group
        self.box_constraint = box_constraint
        self.protected_ids = set(protected_ids or ())
        self.done_summary: dict[str, Any] | None = None
        self.stats: dict[str, Any] = {
            "calls": 0,
            "mutations_ok": 0,
            "mutations_rejected": 0,
            "reject_causes": {},
            "renders": 0,
        }

    # ------------------------------------------------------------------ aides internes

    def _model(self) -> Model:
        return Model(self.model_name)

    def _record_reject(self, cause: str) -> None:
        self.stats["mutations_rejected"] += 1
        self.stats["reject_causes"][cause] = self.stats["reject_causes"].get(cause, 0) + 1

    def _nearest_snaps_hint(self, at: dict | None = None, limit: int = 6) -> list[dict]:
        """Points d'accroche libres les plus proches pour guider immédiatement la correction."""
        try:
            fs = T.free_snaps(
                model=self.model_name,
                accessible=True,
                at=at,
                radius=2.5 if at else 0.6,
                limit=limit,
            )
            pts = fs.get("points", [])
            if not pts and at is not None:
                pts = T.free_snaps(model=self.model_name, accessible=True, limit=limit).get("points", [])
            return [{"snap": p["snap"], "kind": p["kind"], "dir": p["dir"], "at": p["at"]} for p in pts[:limit]]
        except Exception:
            return []

    def _check_box_of_ids(self, ids: list[str]) -> str | None:
        if not self.box_constraint or not ids:
            return None
        m = self._model()
        by_id = {p["id"]: p for p in m.parts}
        for pid in ids:
            p = by_id.get(pid)
            if not p:
                continue
            lo, hi = geom.world_body_box(p["part"], *geom.Rt(p["m"]))
            err = self.box_constraint.check_grid_box(geom.grid_box(lo, hi))
            if err:
                return f"{pid} ({p['part']}) {err}"
        return None

    def _check_not_protected(self, select: Any) -> str | None:
        if not self.protected_ids:
            return None
        m = self._model()
        ids = set(T.select_ids(m.parts, select))
        hit = sorted(ids & self.protected_ids)
        if hit:
            return f"modification interdite sur les pièces parentes déjà figées : {', '.join(hit[:8])}"
        return None

    def _rollback_to(self, version: int) -> None:
        m = self._model()
        if m.version != version:
            T.model_goto(version, model=self.model_name)

    def _compact_result(self, d: dict) -> dict:
        d = dict(d)
        c = d.get("contrôle")
        if isinstance(c, dict) and not c.get("volent") and not c.get("collisions"):
            d.pop("contrôle", None)
        acc = d.get("accroches")
        if isinstance(acc, dict):
            d["accroches"] = {pid: len(v) for pid, v in acc.items()}
        pc = d.get("pièce")
        if isinstance(pc, dict):
            d["pièce"] = {k: v for k, v in pc.items() if k != "nom"}
        return d

    # ------------------------------------------------------------------ proprioception 2D

    def spatial_map(
        self,
        face: str = "face",
        k: float | None = None,
        box: dict | None = None,
    ) -> dict:
        """Carte 2D ASCII compacte (proprioception spatiale) montrant occupation et points libres.

        - face = 'face' | 'dos' | 'droite' | 'gauche' : grille (axe horizontal × hauteur k en plates)
        - face = 'dessus' | 'tranche' : grille horizontale (x × z en tenons), optionnellement filtrée autour de k.
        Symboles : '.' vide, '#' occupé (hors groupe courant), '@' pièce du groupe courant, '*' snap libre accessible.
        """
        m = self._model()
        sc = m.scene()
        _, used = sc.connections()
        free = sc.free_snaps(list(range(len(m.parts))), used, accessible=True)

        # Emprises en grille de chaque pièce
        pboxes = []
        for p in m.parts:
            lo, hi = geom.world_body_box(p["part"], *geom.Rt(p["m"]))
            gb = geom.grid_box(lo, hi)
            pboxes.append((p, gb))

        if box:
            x0, x1 = int(np.floor(box["x"][0])), int(np.ceil(box["x"][1]))
            z0, z1 = int(np.floor(box["z"][0])), int(np.ceil(box["z"][1]))
            k0, k1 = int(np.floor(box["k"][0])), int(np.ceil(box["k"][1]))
        elif self.box_constraint:
            x0, x1 = int(np.floor(self.box_constraint.x[0])) - 1, int(np.ceil(self.box_constraint.x[1])) + 1
            z0, z1 = int(np.floor(self.box_constraint.z[0])) - 1, int(np.ceil(self.box_constraint.z[1])) + 1
            k0, k1 = max(0, int(np.floor(self.box_constraint.k[0])) - 1), int(np.ceil(self.box_constraint.k[1])) + 1
        elif pboxes:
            x0 = int(np.floor(min(gb["x"][0] for _, gb in pboxes))) - 1
            x1 = int(np.ceil(max(gb["x"][1] for _, gb in pboxes))) + 1
            z0 = int(np.floor(min(gb["z"][0] for _, gb in pboxes))) - 1
            z1 = int(np.ceil(max(gb["z"][1] for _, gb in pboxes))) + 1
            k0 = 0
            k1 = int(np.ceil(max(gb["k"][1] for _, gb in pboxes))) + 2
        else:
            x0, x1, z0, z1, k0, k1 = -4, 4, -4, 4, 0, 12

        # Bornage pour garder la carte lisible et peu coûteuse en tokens
        x1 = min(x1, x0 + 24)
        z1 = min(z1, z0 + 24)
        k1 = min(k1, k0 + 36)

        f = face.lower().strip()
        lines: list[str] = []
        snaps_shown: list[str] = []

        if f in ("dessus", "tranche"):
            k_min = (k - 0.5) if k is not None else k0
            k_max = (k + 1.5) if k is not None else k1
            header = "z\\x " + "".join(f"{x:+3d}"[1:] if abs(x) < 10 else f"{x:2d}" for x in range(x0, x1))
            lines.append(header)
            for zv in range(z0, z1):
                row = []
                for xv in range(x0, x1):
                    cell = "."
                    for p, gb in pboxes:
                        if gb["x"][0] < xv + 0.8 and gb["x"][1] > xv + 0.2 and gb["z"][0] < zv + 0.8 and gb["z"][1] > zv + 0.2:
                            if gb["k"][0] < k_max and gb["k"][1] > k_min:
                                cell = "@" if (self.default_group and p.get("group") == self.default_group) else "#"
                    for s in free:
                        sa = s["at"]
                        if xv <= sa["x"] < xv + 1 and zv <= sa["z"] < zv + 1 and k_min <= sa["k"] <= k_max:
                            if f == "dessus" and s["dir"] != "haut":
                                continue
                            cell = "*"
                            if len(snaps_shown) < 18:
                                snaps_shown.append(f"{s['snap']}({s['dir']}@{sa['x']},{sa['z']},{sa['k']})")
                            break
                    row.append(f" {cell}")
                lines.append(f"{zv:+3d} " + "".join(row))
            desc = f"vue={f} (k={k if k is not None else f'{k0}..{k1}'}, x={x0}..{x1}, z={z0}..{z1})"
        else:
            # Projection verticale : face/dos -> axe X vs K ; droite/gauche -> axe Z vs K
            use_x = f in ("face", "dos", "avant", "arriere", "arrière")
            want_dir = {"face": "avant", "avant": "avant", "dos": "arrière", "arriere": "arrière",
                        "arrière": "arrière", "droite": "droite", "gauche": "gauche"}.get(f, "avant")
            h0, h1 = (x0, x1) if use_x else (z0, z1)
            ax_name = "x" if use_x else "z"
            header = f"k\\{ax_name} " + "".join(f"{h:+3d}"[1:] if abs(h) < 10 else f"{h:2d}" for h in range(h0, h1))
            lines.append(header)
            for kv in range(k1 - 1, k0 - 1, -1):
                row = []
                for hv in range(h0, h1):
                    cell = "."
                    for p, gb in pboxes:
                        if gb["k"][0] < kv + 0.8 and gb["k"][1] > kv + 0.2:
                            a0, a1 = gb[ax_name]
                            if a0 < hv + 0.8 and a1 > hv + 0.2:
                                cell = "@" if (self.default_group and p.get("group") == self.default_group) else "#"
                    for s in free:
                        sa = s["at"]
                        if hv <= sa[ax_name] < hv + 1 and kv <= sa["k"] < kv + 1 and s["dir"] == want_dir:
                            cell = "*"
                            if len(snaps_shown) < 18:
                                snaps_shown.append(f"{s['snap']}({s['dir']}@{sa['x']},{sa['z']},{sa['k']})")
                            break
                    row.append(f" {cell}")
                lines.append(f"{kv:3d} " + "".join(row))
            desc = f"vue={f} ({ax_name}={h0}..{h1}, k={k0}..{k1})"

        return {
            "ok": True,
            "carte": desc + "\n" + "\n".join(lines),
            "legende": "'.' vide | '#' existant | '@' ce membre | '*' snap libre dans cette direction",
            "snaps_sur_carte": snaps_shown,
        }

    # ------------------------------------------------------------------ exécution d'un outil

    def execute(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Exécute un outil strict et renvoie (dict_reponse, liste_chemins_images)."""
        self.stats["calls"] += 1
        args = dict(args or {})

        if name == "done":
            with _ATELIER_LOCK:
                chk = T.check(model=self.model_name)
            if chk["volent"] or chk["collisions"]:
                self._record_reject("check_final_invalide")
                return (
                    {
                        "ok": False,
                        "erreur": "impossible de terminer : le contrôle physique n'est pas vert",
                        "volent": chk["volent"],
                        "collisions": chk["collisions"],
                    },
                    [],
                )
            self.done_summary = {
                "resume": args.get("resume", ""),
                "points_sortie_libres": args.get("points_sortie_libres", []),
                "choix_pieces": args.get("choix_pieces", []),
            }
            return {"ok": True, "termine": True, "contrôle": chk["résumé"]}, []

        with _ATELIER_LOCK:
            return self._dispatch_locked(name, args)

    def _dispatch_locked(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        imgs: list[str] = []

        # --- Lecture / catalogue / perception ---
        try:
            if name == "part_search":
                res = T.part_search(
                    query=args.get("query", ""),
                    w=args.get("w"),
                    d=args.get("d"),
                    rare=bool(args.get("rare", False)),
                    brickheadz=bool(args.get("brickheadz", False)),
                    limit=int(args.get("limit", 12)),
                )
                return {"ok": True, **res}, []

            if name == "part_info":
                res = T.part_info(str(args["part"]), image=bool(args.get("image", False)))
                if res.get("image"):
                    imgs.append(res["image"])
                return {"ok": True, **res}, imgs

            if name == "color_find":
                res = T.color_find(str(args["query"]), part=args.get("part"))
                return {"ok": True, **res}, []

            if name == "model_summary":
                res = T.model_summary(model=self.model_name, detail=bool(args.get("detail", False)))
                return {"ok": True, **res}, []

            if name == "model_parts":
                res = T.model_parts(
                    select=args.get("select"),
                    model=self.model_name,
                    limit=int(args.get("limit", 60)),
                )
                return {"ok": True, **res}, []

            if name == "free_snaps":
                res = T.free_snaps(
                    select=args.get("select"),
                    kind=args.get("kind"),
                    direction=args.get("direction"),
                    accessible=bool(args.get("accessible", True)),
                    outside=args.get("outside"),
                    at=args.get("at"),
                    radius=float(args.get("radius", 1.2)),
                    limit=int(args.get("limit", 40)),
                    model=self.model_name,
                )
                return {"ok": True, **res}, []

            if name == "attach_options":
                res = T.attach_options(
                    part=str(args["part"]),
                    to=str(args["to"]),
                    color=args.get("color", 71),
                    my_snap=args.get("my_snap"),
                    limit=int(args.get("limit", 8)),
                    model=self.model_name,
                )
                return {"ok": True, **res}, []

            if name == "spatial_map":
                res = self.spatial_map(
                    face=str(args.get("face", "face")),
                    k=args.get("k"),
                    box=args.get("box"),
                )
                return res, []

            if name == "render":
                self.stats["renders"] += 1
                res = T.render(
                    views=args.get("views", ["face", "droite", "dessus", "3/4"]),
                    highlight=args.get("highlight"),
                    labels=args.get("labels", True),
                    only=args.get("only"),
                    cut_k=args.get("cut_k"),
                    size=int(args.get("size", 380)),
                    model=self.model_name,
                )
                if res.get("image"):
                    imgs.append(res["image"])
                return {"ok": True, **res}, imgs

            if name == "check":
                res = T.check(model=self.model_name)
                return {"ok": True, **res}, []

            if name == "prior_modules":
                res = T.prior_modules(
                    query=args.get("query", ""),
                    zone=args.get("zone"),
                    color=args.get("color"),
                    limit=int(args.get("limit", 6)),
                )
                if res.get("image"):
                    imgs.append(res["image"])
                return {"ok": True, **res}, imgs

            if name == "build_batch":
                return self._run_batch(args), []

            # --- Mutations strictes ---
            return self._run_strict_mutation(name, args), []

        except Exception as e:
            cause = _classify_error(str(e))
            self._record_reject(cause)
            at_hint = None
            if "x" in args and "z" in args and "k" in args:
                at_hint = {"x": args["x"], "z": args["z"], "k": args["k"]}
            out: dict[str, Any] = {
                "ok": False,
                "cause": cause,
                "erreur": str(e),
                "modele_modifie": False,
            }
            if cause in ("ne_clique_pas", "collision", "point_occupe"):
                out["snaps_libres_proches"] = self._nearest_snaps_hint(at=at_hint)
            return out, []

    def _run_strict_mutation(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        m_before = self._model()
        v_before = m_before.version
        group = args.get("group") or self.default_group

        if name in ("move", "rotate", "delete", "recolor", "replace"):
            prot = self._check_not_protected(args.get("select"))
            if prot:
                raise ValueError(prot)

        if name == "place":
            res = T.place(
                part=str(args["part"]),
                color=args["color"],
                x=float(args["x"]),
                z=float(args["z"]),
                k=float(args["k"]),
                haut=str(args.get("haut", "haut")),
                avant=str(args.get("avant", "avant")),
                group=group,
                note=args.get("note"),
                dry_run=False,
                model=self.model_name,
                snap=bool(args.get("snap", True)),
                strict=True,
            )
            new_ids = [res["pièce"]["id"]]

        elif name == "attach":
            res = T.attach(
                part=str(args["part"]),
                color=args["color"],
                to=str(args["to"]),
                my_snap=args.get("my_snap"),
                option=args.get("option"),
                spin=args.get("spin"),
                slide=float(args.get("slide", 0.0)),
                haut=args.get("haut"),
                avant=args.get("avant"),
                group=group,
                note=args.get("note"),
                dry_run=False,
                model=self.model_name,
            )
            # Vérification de sûreté supplémentaire (ex. si option explicite passée en collision)
            m_after = self._model()
            if m_after.state["problems"]["floating"] or m_after.state["problems"]["collisions"]:
                fl = m_after.state["problems"]["floating"]
                co = m_after.state["problems"]["collisions"]
                self._rollback_to(v_before)
                raise ValueError(f"pose refusée (mode strict) — volent={fl}, collisions={co}")
            new_ids = [res["pièce"]["id"]]

        elif name == "move":
            res = T.move(
                select=args["select"],
                dx=float(args.get("dx", 0)),
                dz=float(args.get("dz", 0)),
                dk=float(args.get("dk", 0)),
                dry_run=False,
                model=self.model_name,
                strict=True,
            )
            new_ids = T.select_ids(self._model().parts, args["select"])

        elif name == "copy":
            res = T.copy(
                select=args["select"],
                dx=float(args.get("dx", 0)),
                dz=float(args.get("dz", 0)),
                dk=float(args.get("dk", 0)),
                count=int(args.get("count", 1)),
                group=group,
                dry_run=False,
                model=self.model_name,
                strict=True,
            )
            m_after = self._model()
            old_ids = {p["id"] for p in m_before.parts}
            new_ids = [p["id"] for p in m_after.parts if p["id"] not in old_ids]

        elif name == "rotate":
            res = T.rotate(
                select=args["select"],
                deg=float(args.get("deg", 90)),
                axis=str(args.get("axis", "haut")),
                pivot=args.get("pivot"),
                about=args.get("about"),
                dry_run=False,
                model=self.model_name,
                strict=True,
            )
            new_ids = T.select_ids(self._model().parts, args["select"])

        elif name == "mirror":
            res = T.mirror(
                select=args["select"],
                plane_x=float(args.get("plane_x", 0.0)),
                copy=bool(args.get("copy", True)),
                dry_run=False,
                model=self.model_name,
                strict=True,
            )
            m_after = self._model()
            old_ids = {p["id"] for p in m_before.parts}
            new_ids = [p["id"] for p in m_after.parts if p["id"] not in old_ids]
            if group and new_ids:
                T.set_group({"ids": ",".join(new_ids)}, group=group, model=self.model_name)

        elif name == "delete":
            res = T.delete(select=args["select"], force=False, model=self.model_name)
            new_ids = []

        elif name == "recolor":
            res = T.recolor(select=args["select"], color=args["color"], model=self.model_name)
            new_ids = []

        elif name == "replace":
            res = T.replace(select=args["select"], part=str(args["part"]), model=self.model_name, strict=True)
            new_ids = T.select_ids(self._model().parts, args["select"])

        elif name == "cover":
            res = T.cover(
                select=args.get("select"),
                direction=str(args.get("direction", "haut")),
                kind=str(args.get("kind", "tuiles")),
                color=args.get("color", "gris clair"),
                max_size=tuple(args.get("max_size", [2, 4])),
                group=group,
                model=self.model_name,
            )
            m_after = self._model()
            old_ids = {p["id"] for p in m_before.parts}
            new_ids = [p["id"] for p in m_after.parts if p["id"] not in old_ids]

        elif name == "fill":
            res = T.fill(
                box=args["box"],
                color=args.get("color", "gris clair"),
                bricks=bool(args.get("bricks", True)),
                group=group,
                model=self.model_name,
            )
            m_after = self._model()
            old_ids = {p["id"] for p in m_before.parts}
            new_ids = [p["id"] for p in m_after.parts if p["id"] not in old_ids]
            # Vérification stricte de fill
            if m_after.state["problems"]["floating"] or m_after.state["problems"]["collisions"]:
                self._rollback_to(v_before)
                raise ValueError("fill refusé (mode strict) : pièces volantes ou collisions créées")

        else:
            raise ValueError(f"outil inconnu : {name}")

        # Vérification de la boîte réservée (si active pour ce sous-agent)
        box_err = self._check_box_of_ids(new_ids)
        if box_err:
            self._rollback_to(v_before)
            raise ValueError(box_err)

        self.stats["mutations_ok"] += 1
        return {"ok": True, **self._compact_result(res)}

    def _run_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        """Exécute un lot d'opérations de pose strictes en une seule passe (max 25 ops)."""
        ops = args.get("ops") or []
        if not isinstance(ops, list) or not ops:
            raise ValueError("build_batch attend une liste non vide `ops`")
        if len(ops) > 25:
            raise ValueError("build_batch est limité à 25 opérations par appel pour garder le contrôle fin")

        atomic = bool(args.get("atomic", False))
        stop_on_error = bool(args.get("stop_on_error", True))
        v_start = self._model().version
        results = []
        allowed = {"attach", "place", "mirror", "cover", "fill", "recolor", "replace", "delete", "move", "rotate", "copy"}

        for idx, op in enumerate(ops):
            op_name = op.get("op") or op.get("tool")
            op_args = {k: v for k, v in op.items() if k not in ("op", "tool")}
            if op_name not in allowed:
                err = f"opération #{idx} non autorisée dans build_batch : {op_name}"
                self._record_reject("erreur_outil")
                if atomic:
                    self._rollback_to(v_start)
                    return {"ok": False, "rollback": True, "echec_index": idx, "erreur": err}
                results.append({"index": idx, "op": op_name, "ok": False, "erreur": err})
                if stop_on_error:
                    break
                continue

            try:
                r = self._run_strict_mutation(op_name, op_args)
                summary = {"index": idx, "op": op_name, "ok": True}
                if "pièce" in r:
                    summary["id"] = r["pièce"]["id"]
                    summary["emprise"] = r["pièce"].get("emprise")
                results.append(summary)
            except Exception as e:
                cause = _classify_error(str(e))
                self._record_reject(cause)
                at_hint = {"x": op_args["x"], "z": op_args["z"], "k": op_args["k"]} if all(k in op_args for k in ("x", "z", "k")) else None
                fail_entry = {
                    "index": idx,
                    "op": op_name,
                    "ok": False,
                    "cause": cause,
                    "erreur": str(e),
                    "snaps_libres_proches": self._nearest_snaps_hint(at=at_hint, limit=4),
                }
                if atomic:
                    self._rollback_to(v_start)
                    return {
                        "ok": False,
                        "rollback": True,
                        "reussies_avant_rollback": sum(1 for x in results if x["ok"]),
                        "echec": fail_entry,
                    }
                results.append(fail_entry)
                if stop_on_error:
                    break

        ok_count = sum(1 for x in results if x["ok"])
        fail_count = sum(1 for x in results if not x["ok"])
        return {
            "ok": fail_count == 0,
            "reussies": ok_count,
            "echecs": fail_count,
            "details": results,
        }


# ==================================================================== Schémas JSON d'outils


def tool_declarations(role: str = "member") -> list[dict[str, Any]]:
    """Déclarations d'outils normalisées (converties ensuite pour Anthropic / OpenAI / Gemini)."""
    tools = [
        {
            "name": "part_search",
            "description": "Cherche des pièces LDraw par mots-clés (FR/EN), dimensions w/d. Privilégie les pièces courantes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Mots-clés, ex: 'pente courbe 1x2', 'brique tenon face 1x1', 'tuile ronde'"},
                    "w": {"type": "integer", "description": "Largeur souhaitée en tenons (optionnel)"},
                    "d": {"type": "integer", "description": "Profondeur souhaitée en tenons (optionnel)"},
                    "brickheadz": {"type": "boolean", "description": "Remonter en priorité les pièces vues dans les BrickHeadz"},
                    "limit": {"type": "integer", "description": "Nombre max de résultats (défaut 12)"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "part_info",
            "description": "Fiche détaillée d'une pièce LDraw : dimensions (x, z, k), couleurs existantes et points d'accroche nommés (M1.., F1..).",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "string", "description": "Référence LDraw (ex: '3004', '11477', '87087')"},
                    "image": {"type": "boolean", "description": "Générer une vignette 4 angles (false par défaut pour économiser le contexte)"},
                },
                "required": ["part"],
            },
        },
        {
            "name": "color_find",
            "description": "Résout un nom de couleur ou #RRGGBB vers le code LDraw exact et vérifie s'il existe pour une pièce.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Nom de couleur (ex: 'blanc', 'brun-roux', 'chair claire') ou '#RRGGBB'"},
                    "part": {"type": "string", "description": "Référence LDraw optionnelle pour vérifier l'existence de la couleur"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "free_snaps",
            "description": "Liste les points d'accroche libres (ex: 'p17.M3') où tu peux accrocher une pièce avec attach().",
            "parameters": {
                "type": "object",
                "properties": {
                    "select": {"type": "object", "description": "Filtre optionnel: {'group': '...'}, {'ids': 'p1,p2'}, {'box': {'x':[a,b],'z':[a,b],'k':[a,b]}}"},
                    "kind": {"type": "string", "description": "tenon | creux | clip | barre"},
                    "direction": {"type": "string", "description": "haut | bas | avant | arrière | gauche | droite"},
                    "outside": {"type": "boolean", "description": "True pour ne garder que les points visibles de l'extérieur"},
                    "at": {"type": "object", "description": "Position cible {'x': float, 'z': float, 'k': float} pour trier par proximité"},
                    "radius": {"type": "number", "description": "Rayon de recherche en tenons autour de `at` (défaut 1.5)"},
                    "limit": {"type": "integer", "description": "Max résultats (défaut 40)"},
                },
            },
        },
        {
            "name": "spatial_map",
            "description": "Carte 2D ASCII compacte (proprioception) d'une face ou d'une tranche k montrant vide (.), occupé (#/@) et snaps libres (*).",
            "parameters": {
                "type": "object",
                "properties": {
                    "face": {"type": "string", "enum": ["face", "dos", "droite", "gauche", "dessus", "tranche"]},
                    "k": {"type": "number", "description": "Hauteur k en plates (utile pour face='tranche')"},
                },
                "required": ["face"],
            },
        },
        {
            "name": "attach_options",
            "description": "Liste les poses possibles (sans collision) pour accrocher `part` sur le point `to` avant de choisir avec attach(option=n).",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "to": {"type": "string", "description": "Point libre cible, ex: 'p12.M3'"},
                    "my_snap": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["part", "to"],
            },
        },
        {
            "name": "attach",
            "description": "OUTIL PRINCIPAL : accroche une pièce sur un point libre existant (ex: to='p12.M3'). Rejet immédiat sans modification si collision ou incompatible.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "color": {"type": "string", "description": "Nom ou code LDraw"},
                    "to": {"type": "string", "description": "Point d'accroche libre (ex: 'p12.M3')"},
                    "my_snap": {"type": "string", "description": "Point de la nouvelle pièce (ex: 'F1'), optionnel"},
                    "option": {"type": "integer", "description": "Index renvoyé par attach_options"},
                    "haut": {"type": "string", "description": "Direction souhaitée du haut de la pièce (haut|bas|avant|arrière|gauche|droite)"},
                    "avant": {"type": "string", "description": "Direction souhaitée de l'avant de la pièce"},
                    "spin": {"type": "number", "description": "Angle libre autour de l'axe du point (charnière/clip)"},
                    "note": {"type": "string"},
                },
                "required": ["part", "color", "to"],
            },
        },
        {
            "name": "place",
            "description": "Pose une pièce par coordonnées grille (x, z en tenons, k en plates). MODE STRICT : refusé immédiatement si elle ne clique sur rien ou traverse une pièce.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "string"},
                    "color": {"type": "string"},
                    "x": {"type": "number"},
                    "z": {"type": "number"},
                    "k": {"type": "number"},
                    "haut": {"type": "string"},
                    "avant": {"type": "string"},
                    "snap": {"type": "boolean", "description": "Calage auto sur la liaison valide à <=0.5 tenon (défaut true)"},
                    "note": {"type": "string"},
                },
                "required": ["part", "color", "x", "z", "k"],
            },
        },
        {
            "name": "build_batch",
            "description": "Exécute un lot ordonné de 2 à 25 opérations strictes (attach, place, mirror, cover, fill, delete, recolor...) en un seul tour. Chaque op est vérifiée ; s'arrête dès la première erreur.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ops": {
                        "type": "array",
                        "items": {"type": "object", "description": "Dict avec clé 'op' ('attach'|'place'|'mirror'|'cover'|'fill'|'recolor'|'delete'...) + paramètres de l'op"},
                    },
                    "atomic": {"type": "boolean", "description": "True = rollback complet du batch si une op échoue (défaut false)"},
                    "stop_on_error": {"type": "boolean", "description": "True = arrête au premier échec en gardant les ops précédentes valides (défaut true)"},
                },
                "required": ["ops"],
            },
        },
        {
            "name": "mirror",
            "description": "Reflète gauche <-> droite par le plan x=plane_x (remplace automatiquement les pièces asymétriques Left/Right). Mode strict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "select": {"type": "object"},
                    "plane_x": {"type": "number"},
                    "copy": {"type": "boolean"},
                },
                "required": ["select"],
            },
        },
        {
            "name": "cover",
            "description": "Couvre les tenons libres visibles d'une direction avec des tuiles (lissage) ou des plaques.",
            "parameters": {
                "type": "object",
                "properties": {
                    "select": {"type": "object"},
                    "direction": {"type": "string"},
                    "kind": {"type": "string", "enum": ["tuiles", "plaques"]},
                    "color": {"type": "string"},
                },
                "required": ["direction", "color"],
            },
        },
        {
            "name": "fill",
            "description": "Remplit l'intérieur caché d'une boîte {x:[a,b], z:[a,b], k:[a,b]} avec briques/plaques.",
            "parameters": {
                "type": "object",
                "properties": {
                    "box": {"type": "object"},
                    "color": {"type": "string"},
                    "bricks": {"type": "boolean"},
                },
                "required": ["box", "color"],
            },
        },
        {
            "name": "delete",
            "description": "Supprime des pièces de ton périmètre. Refusé si cela fait voler d'autres pièces.",
            "parameters": {
                "type": "object",
                "properties": {"select": {"type": "object"}},
                "required": ["select"],
            },
        },
        {
            "name": "recolor",
            "description": "Recolore des pièces sélectionnées.",
            "parameters": {
                "type": "object",
                "properties": {
                    "select": {"type": "object"},
                    "color": {"type": "string"},
                },
                "required": ["select", "color"],
            },
        },
        {
            "name": "replace",
            "description": "Remplace des pièces par une autre référence (même position/orientation). Mode strict.",
            "parameters": {
                "type": "object",
                "properties": {
                    "select": {"type": "object"},
                    "part": {"type": "string"},
                },
                "required": ["select", "part"],
            },
        },
        {
            "name": "model_parts",
            "description": "Liste les pièces posées (filtrables par group, part, color, box).",
            "parameters": {
                "type": "object",
                "properties": {
                    "select": {"type": "object"},
                    "limit": {"type": "integer"},
                },
            },
        },
        {
            "name": "render",
            "description": "Rend une mosaïque de vues (face, droite, dos, dessus, 3/4) avec graduations et numéros de pièces.",
            "parameters": {
                "type": "object",
                "properties": {
                    "views": {"type": "array", "items": {"type": "string"}},
                    "only": {"type": "object", "description": "Ne montrer que cette sélection (ex: {'group': 'tete'})"},
                    "highlight": {"type": "object", "description": "Mettre cette sélection en valeur et pâlir le reste"},
                    "labels": {"type": "boolean"},
                    "cut_k": {"type": "number"},
                },
            },
        },
        {
            "name": "done",
            "description": "Déclare ton travail terminé après vérification visuelle. Vérifie buildcheck=vert automatiquement.",
            "parameters": {
                "type": "object",
                "properties": {
                    "resume": {"type": "string", "description": "Résumé court de ce que tu as construit ou corrigé"},
                    "points_sortie_libres": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Snaps clés laissés libres pour les membres suivants (ex: ['p14.M1', 'p14.M2'])",
                    },
                    "choix_pieces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Solutions/détournements de pièces notables utilisés",
                    },
                },
                "required": ["resume"],
            },
        },
    ]

    if role == "finisher":
        # Le finisseur peut aussi déplacer/tourner et consulter le résumé complet
        tools.extend(
            [
                {
                    "name": "move",
                    "description": "Déplace des pièces de (dx, dz, dk). Mode strict (refusé si collision ou vol).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "select": {"type": "object"},
                            "dx": {"type": "number"},
                            "dz": {"type": "number"},
                            "dk": {"type": "number"},
                        },
                        "required": ["select"],
                    },
                },
                {
                    "name": "rotate",
                    "description": "Tourne des pièces (axe ou point d'accroche `about`). Mode strict.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "select": {"type": "object"},
                            "deg": {"type": "number"},
                            "axis": {"type": "string"},
                            "about": {"type": "string"},
                        },
                        "required": ["select"],
                    },
                },
                {
                    "name": "model_summary",
                    "description": "Résumé global du modèle : groupes, couleurs, emprise, nombre de pièces.",
                    "parameters": {"type": "object", "properties": {}},
                },
            ]
        )
    return tools
