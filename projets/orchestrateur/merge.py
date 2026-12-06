"""Gestion des forks par membre et agrégation vérifiée par vagues (DAG).

Rôle :
- Cloner l'état consolidé du modèle principal vers un modèle isolé pour chaque sous-agent d'une vague.
- Fusionner proprement les nouvelles pièces construites par tous les sous-agents d'une vague dans le
  modèle principal, avec réattribution d'IDs uniques, conservation du `group` par membre, et contrôle
  physique complet (`buildcheck`).
- Détecter précisément quels membres entrent en collision lors d'une fusion parallèle afin que
  l'orchestrateur puisse rejouer automatiquement les membres conflictuels en mode séquentiel.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from atelier import engine, tools as T
from atelier.model import Model
from orchestrateur.strict_atelier import _ATELIER_LOCK


@dataclass
class WaveMergeReport:
    ok: bool
    merged_members: list[str] = field(default_factory=list)
    conflicting_members: list[str] = field(default_factory=list)
    added_parts: int = 0
    floating: list[str] = field(default_factory=list)
    collisions: list[list[Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def clone_model(source_name: str, target_name: str) -> set[str]:
    """Crée un fork isolé `target_name` contenant exactement les pièces actuelles de `source_name`.

    Retourne l'ensemble des IDs de pièces déjà présents (pièces parentes protégées pour le sous-agent).
    """
    with _ATELIER_LOCK:
        src = Model(source_name)
        parts_copy = copy.deepcopy(src.parts)
        Model.create(
            target_name,
            parts_copy,
            action="fork_membre",
            params={"source": source_name, "source_version": src.version},
            overwrite=True,
        )
        return {p["id"] for p in parts_copy}


def extract_new_parts(fork_name: str, parent_ids: set[str], member_id: str) -> list[dict[str, Any]]:
    """Extrait uniquement les pièces créées par le sous-agent dans son fork, étiquetées par son groupe."""
    with _ATELIER_LOCK:
        m = Model(fork_name)
        added = []
        for p in m.parts:
            if p["id"] not in parent_ids:
                q = copy.deepcopy(p)
                q["group"] = q.get("group") or member_id
                added.append(q)
        return added


def merge_member_into(main_name: str, new_parts: list[dict[str, Any]], member_id: str) -> tuple[bool, dict[str, Any]]:
    """Tente de fusionner les pièces d'un seul membre dans `main_name` avec vérification stricte.

    Si la fusion crée une pièce volante ou une collision, elle est annulée et (False, details) est renvoyé.
    """
    with _ATELIER_LOCK:
        m = Model(main_name)
        if not new_parts:
            return True, {"added": 0, "floating": [], "collisions": []}

        saved_next = m.state["next_id"]
        tagged = []
        for p in new_parts:
            q = copy.deepcopy(p)
            q["id"] = m.new_id()
            q["group"] = member_id
            tagged.append(q)

        candidate_parts = m.parts + tagged
        chk = engine.Scene(candidate_parts).check()
        if chk["floating"] or chk["collisions"]:
            m.state["next_id"] = saved_next
            return False, {
                "added": len(tagged),
                "floating": chk["floating"],
                "collisions": chk["collisions"],
            }

        m.commit(
            action="merge_member",
            params={"member": member_id, "added": len(tagged)},
            parts=candidate_parts,
            touched=[q["id"] for q in tagged],
        )
        return True, {"added": len(tagged), "floating": [], "collisions": []}


def merge_wave(
    main_name: str,
    member_forks: list[tuple[str, str, set[str]]],
) -> WaveMergeReport:
    """Agrège tous les membres d'une vague dans `main_name` un par un, en isolant les éventuels conflits.

    `member_forks` : liste de `(member_id, fork_model_name, parent_ids)`.
    Les membres qui cliquent proprement sans collision sont commités ; ceux qui entrent en collision avec
    un membre précédent de la même vague sont listés dans `conflicting_members` pour re-construction
    séquentielle propre sur le modèle déjà fusionné.
    """
    report = WaveMergeReport(ok=True)
    for member_id, fork_name, parent_ids in member_forks:
        new_parts = extract_new_parts(fork_name, parent_ids, member_id)
        if not new_parts:
            report.notes.append(f"membre « {member_id} » n'a ajouté aucune pièce")
            report.merged_members.append(member_id)
            continue

        ok, info = merge_member_into(main_name, new_parts, member_id)
        if ok:
            report.merged_members.append(member_id)
            report.added_parts += info["added"]
            report.notes.append(f"membre « {member_id} » fusionné proprement (+{info['added']} pièces)")
        else:
            report.ok = False
            report.conflicting_members.append(member_id)
            report.floating.extend(info["floating"])
            report.collisions.extend(info["collisions"])
            report.notes.append(
                f"conflit d'agrégation pour « {member_id} » "
                f"(volent={len(info['floating'])}, collisions={len(info['collisions'])}) -> re-construction séquentielle requise"
            )

    # Contrôle final complet sur le modèle principal
    with _ATELIER_LOCK:
        chk = T.check(model=main_name)
        report.floating = chk["volent"]
        report.collisions = chk["collisions"]
    return report
