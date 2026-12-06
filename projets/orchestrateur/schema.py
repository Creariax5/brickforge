"""Schémas de données et validation du plan d'architecture (conception, membres, boîtes, DAG).

Rôle :
- Formaliser le contrat de la Phase 0 (Architecte) : fiche d'identité + liste des membres importants +
  descriptions détaillées + boîtes englobantes réservées + liaisons d'entrée/sortie + dépendances.
- Valider le graphe (absence de cycles, références valides, cohérence des boîtes) et calculer les
  vagues d'exécution parallélisables (`compute_waves`).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


def _slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", s.lower().strip()).strip("_")
    return s or "membre"


@dataclass
class ConceptSheet:
    """Fiche de conception structurée (alignée sur docs/checklist-conception.md)."""

    sujet: str
    format_gabarit: str
    traits_signature: list[str]
    test_silhouette: str
    palette_3_couleurs: list[str]
    proportions_cibles: str
    surprise_lego: str
    ce_qu_on_laisse_tomber: list[str] = field(default_factory=list)
    pieges_a_eviter: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any], sujet_fallback: str = "") -> "ConceptSheet":
        return cls(
            sujet=str(d.get("sujet") or sujet_fallback),
            format_gabarit=str(d.get("format_gabarit") or "libre"),
            traits_signature=[str(x) for x in (d.get("traits_signature") or [])],
            test_silhouette=str(d.get("test_silhouette") or ""),
            palette_3_couleurs=[str(x) for x in (d.get("palette_3_couleurs") or [])],
            proportions_cibles=str(d.get("proportions_cibles") or ""),
            surprise_lego=str(d.get("surprise_lego") or ""),
            ce_qu_on_laisse_tomber=[str(x) for x in (d.get("ce_qu_on_laisse_tomber") or [])],
            pieges_a_eviter=[str(x) for x in (d.get("pieges_a_eviter") or [])],
        )


@dataclass
class MemberSpec:
    """Cahier des charges complet d'un membre, transmis à son sous-agent sans historique."""

    id: str
    nom: str
    depends_on: list[str]
    description_detaillee: str
    traits_cles: list[str]
    couleurs: list[str]
    boite: dict[str, list[float]]  # {"x": [a, b], "z": [a, b], "k": [a, b]}
    liaison_entree: str
    liaison_sortie: str
    symetrie_miroir: bool = False
    budget_pieces: int = 25

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MemberSpec":
        mid = _slug(str(d.get("id") or d.get("nom") or "membre"))
        raw_box = d.get("boite") or {"x": [-4, 4], "z": [-4, 4], "k": [0, 30]}
        box: dict[str, list[float]] = {}
        for ax in ("x", "z", "k"):
            vals = raw_box.get(ax) or ([-4, 4] if ax != "k" else [0, 30])
            a, b = float(vals[0]), float(vals[1])
            box[ax] = [min(a, b), max(a, b)]
        deps = [_slug(str(x)) for x in (d.get("depends_on") or []) if str(x).strip()]
        return cls(
            id=mid,
            nom=str(d.get("nom") or mid),
            depends_on=deps,
            description_detaillee=str(d.get("description_detaillee") or ""),
            traits_cles=[str(x) for x in (d.get("traits_cles") or [])],
            couleurs=[str(x) for x in (d.get("couleurs") or [])],
            boite=box,
            liaison_entree=str(d.get("liaison_entree") or ""),
            liaison_sortie=str(d.get("liaison_sortie") or ""),
            symetrie_miroir=bool(d.get("symetrie_miroir", False)),
            budget_pieces=max(4, int(d.get("budget_pieces") or 25)),
        )


@dataclass
class ArchitecturePlan:
    """Plan complet produit par l'Architecte en Phase 0."""

    conception: ConceptSheet
    base_part: str | None
    base_color: str
    membres: list[MemberSpec]

    @classmethod
    def from_dict(cls, d: dict[str, Any], sujet_fallback: str = "") -> "ArchitecturePlan":
        conception = ConceptSheet.from_dict(d.get("conception") or {}, sujet_fallback=sujet_fallback)
        raw_base = d.get("base_part", "3958")
        if raw_base in ("", "none", "null", "vide", False):
            base_part = None
        else:
            base_part = str(raw_base)
        base_color = str(d.get("base_color") or "noir")
        membres = [MemberSpec.from_dict(m) for m in (d.get("membres") or [])]
        if not membres:
            raise ValueError("le plan d'architecture ne contient aucun membre")
        # Déduplique les ids si besoin
        seen: set[str] = set()
        for m in membres:
            base_id = m.id
            n = 2
            while m.id in seen:
                m.id = f"{base_id}_{n}"
                n += 1
            seen.add(m.id)
        return cls(conception=conception, base_part=base_part, base_color=base_color, membres=membres)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def member_by_id(self, mid: str) -> MemberSpec:
        for m in self.membres:
            if m.id == mid:
                return m
        raise KeyError(f"membre inconnu : {mid}")

    def validate_and_waves(self) -> tuple[list[list[MemberSpec]], list[str]]:
        """Valide le DAG, calcule les vagues d'exécution et renvoie (vagues, avertissements)."""
        warnings: list[str] = []
        by_id = {m.id: m for m in self.membres}

        # Nettoie les dépendances inconnues (ex: 'socle' si le socle est la base_part)
        for m in self.membres:
            valid_deps = []
            for dep in m.depends_on:
                if dep == m.id:
                    warnings.append(f"membre « {m.id} » dépendait de lui-même (ignoré)")
                elif dep not in by_id:
                    warnings.append(f"membre « {m.id} » dépend de « {dep} » (supposé déjà sur le socle)")
                else:
                    valid_deps.append(dep)
            m.depends_on = valid_deps

        # Tri topologique par vagues (Kahn)
        done: set[str] = set()
        remaining = list(self.membres)
        waves: list[list[MemberSpec]] = []

        while remaining:
            ready = [m for m in remaining if all(d in done for d in m.depends_on)]
            if not ready:
                cycle_ids = [m.id for m in remaining]
                raise ValueError(f"cycle détecté dans les dépendances des membres : {cycle_ids}")
            waves.append(ready)
            for m in ready:
                done.add(m.id)
            remaining = [m for m in remaining if m.id not in done]

        # Contrôle de chevauchement entre boîtes d'une même vague (risque de collision à l'agrégation)
        for wi, wave in enumerate(waves):
            for i in range(len(wave)):
                for j in range(i + 1, len(wave)):
                    a, b = wave[i], wave[j]
                    ox = min(a.boite["x"][1], b.boite["x"][1]) - max(a.boite["x"][0], b.boite["x"][0])
                    oz = min(a.boite["z"][1], b.boite["z"][1]) - max(a.boite["z"][0], b.boite["z"][0])
                    ok = min(a.boite["k"][1], b.boite["k"][1]) - max(a.boite["k"][0], b.boite["k"][0])
                    if ox > 0.5 and oz > 0.5 and ok > 1.0:
                        warnings.append(
                            f"vague {wi + 1} : chevauchement de boîtes entre « {a.id} » et « {b.id} » "
                            f"(Δx={ox:.1f}, Δz={oz:.1f}, Δk={ok:.1f}) — l'agrégateur surveillera la jonction"
                        )

        return waves, warnings
