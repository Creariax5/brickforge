"""Auto-test complet hors-ligne de l'orchestrateur (MockLLM, 0 token API).

Vérifie de bout en bout sur le vrai moteur Atelier (`buildcheck`, Shadow Library, rendus) :
  1. Validation du plan Architecte + découpage en vagues (DAG) ;
  2. Rejet strict immédiat (pièce volante, collision, hors boîte) sans mutation du modèle ;
  3. Proprioception 2D (`spatial_map`) et batch transactionnel (`build_batch`) ;
  4. Sous-agents isolés sans historique en 2 vagues (tronc puis 2 bras en parallèle) ;
  5. Agrégation vérifiée par `buildcheck` ;
  6. Juge amnésique avant/après + Agent de finitions + garde-fou anti-régression ;
  7. Génération du `rapport.html` et export `.ldr`.

Commande :
    .venv/bin/python -m orchestrateur.selftest
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orchestrateur.llm import LLMResponse, Message, ToolCall
from orchestrateur.runner import BrickOrchestrator, OrchestratorConfig


class _MockLLM:
    """Faux LLM déterministe qui joue les 4 rôles (Architecte, Membres, Juge, Finisseur)."""

    provider = "mock"
    model = "mock-selftest-v1"

    def __init__(self) -> None:
        self.step: dict[str, int] = {}

    def _next(self, key: str) -> int:
        n = self.step.get(key, 0) + 1
        self.step[key] = n
        return n

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        keep_last_images: int = 2,
    ) -> LLMResponse:
        # 1. Architecte
        if "Architecte LEGO" in system:
            plan = {
                "conception": {
                    "sujet": "mini robot de test",
                    "format_gabarit": "figurine libre",
                    "traits_signature": ["corps bleu", "tete jaune", "deux bras rouges"],
                    "test_silhouette": "silhouette en T symetrique",
                    "palette_3_couleurs": ["bleu", "jaune", "rouge"],
                    "proportions_cibles": "corps 2x2, bras lateraux 1x1, hauteur totale 10 plates",
                    "surprise_lego": "tuile lisse sur le sommet",
                    "ce_qu_on_laisse_tomber": ["details des pieds"],
                    "pieges_a_eviter": ["bras qui flottent"],
                },
                "base_part": "3958",
                "base_color": "noir",
                "membres": [
                    {
                        "id": "corps",
                        "nom": "Corps central",
                        "depends_on": [],
                        "description_detaillee": "Pilier central 2x2 bleu de k=1 a k=7 pose sur le socle 6x6.",
                        "traits_cles": ["corps bleu 2x2"],
                        "couleurs": ["bleu"],
                        "boite": {"x": [-1.5, 1.5], "z": [-1.5, 1.5], "k": [1, 8]},
                        "liaison_entree": "Pose au centre du socle 6x6 a k=1.",
                        "liaison_sortie": "Tenons libres en haut a k=7.",
                        "symetrie_miroir": False,
                        "budget_pieces": 4,
                    },
                    {
                        "id": "tete",
                        "nom": "Tete",
                        "depends_on": ["corps"],
                        "description_detaillee": "Bloc tete jaune 2x2 pose sur le haut du corps a k=7.",
                        "traits_cles": ["tete jaune"],
                        "couleurs": ["jaune"],
                        "boite": {"x": [-1.5, 1.5], "z": [-1.5, 1.5], "k": [7, 12]},
                        "liaison_entree": "Sur les tenons du haut du corps a k=7.",
                        "liaison_sortie": "Aucune.",
                        "symetrie_miroir": False,
                        "budget_pieces": 3,
                    },
                    {
                        "id": "antenne_droite",
                        "nom": "Borne droite",
                        "depends_on": ["corps"],
                        "description_detaillee": "Plot rouge 1x1 pose sur le socle a droite du corps (x=2, z=0, k=1).",
                        "traits_cles": ["plot rouge droit"],
                        "couleurs": ["rouge"],
                        "boite": {"x": [1.5, 3.0], "z": [-1.5, 1.5], "k": [1, 6]},
                        "liaison_entree": "Sur le socle 6x6 a x=2, z=0, k=1.",
                        "liaison_sortie": "Aucune.",
                        "symetrie_miroir": False,
                        "budget_pieces": 2,
                    },
                ],
            }
            return LLMResponse(text=json.dumps(plan, ensure_ascii=False), tool_calls=[], input_tokens=100, output_tokens=200)

        # 2. Juge aveugle
        if "observateur indépendant" in system:
            n = self._next("judge_blind")
            res = {
                "hypotheses": [{"sujet": "mini robot", "confiance_pct": 75 if n == 1 else 90}],
                "ce_qui_aide": ["couleurs franches", "silhouette nette"],
                "ce_qui_gene": ["sommet brut"] if n == 1 else [],
                "note_beaute_sur_10": 6.5 if n == 1 else 8.0,
                "note_proportions_sur_10": 7.0 if n == 1 else 8.5,
                "commentaire_general": "Test hors-ligne OK.",
            }
            return LLMResponse(text=json.dumps(res, ensure_ascii=False), tool_calls=[], input_tokens=80, output_tokens=60)

        # 3. Juge critique DA
        if "Directeur Artistique LEGO chevronné" in system:
            n = self._next("judge_crit")
            res = {
                "reconnaissance_ok": True,
                "score_reconnaissance_pct": 75 if n == 1 else 90,
                "note_beaute_sur_10": 6.5 if n == 1 else 8.0,
                "note_proportions_sur_10": 7.0 if n == 1 else 8.5,
                "score_global_sur_100": 72 if n == 1 else 86,
                "points_forts": ["corps bleu solide"],
                "defauts_prioritaires": (
                    [{"zone": "tete", "probleme": "tenons apparents dessus", "action_recommandee": "lisser le dessus en tuiles"}]
                    if n == 1
                    else []
                ),
            }
            return LLMResponse(text=json.dumps(res, ensure_ascii=False), tool_calls=[], input_tokens=90, output_tokens=70)

        # 4. Finisseur
        if "Agent de Finitions" in system:
            t = self._next("finisher")
            if t == 1:
                return LLMResponse(
                    text="Je lisse le dessus de la tête avec une tuile.",
                    tool_calls=[
                        ToolCall("f1", "cover", {"select": {"group": "tete"}, "direction": "haut", "kind": "tuiles", "color": "jaune"})
                    ],
                )
            return LLMResponse(
                text="Finitions terminées.",
                tool_calls=[ToolCall("f2", "done", {"resume": "Dessus de la tête lissé en tuiles jaunes."})],
            )

        # 5. Sous-agents membres (identifiés uniquement par le brief initial)
        first_txt = messages[0].text
        if "group = `corps`" in first_txt:
            t = self._next("corps")
            if t == 1:
                # Teste volontairement une pose VOLANTE (doit être REJETÉE immédiatement en mode strict !)
                return LLMResponse(
                    text="Test d'une pose volante qui doit être bloquée + proprioception.",
                    tool_calls=[
                        ToolCall("c1", "place", {"part": "3003", "color": "bleu", "x": -1, "z": -1, "k": 15}),
                        ToolCall("c2", "spatial_map", {"face": "face"}),
                    ],
                )
            if t == 2:
                # Pose valide en batch : deux briques 2x2 empilées (k=1 et k=4)
                return LLMResponse(
                    text="Je pose le corps 2x2 bleu en batch.",
                    tool_calls=[
                        ToolCall(
                            "c3",
                            "build_batch",
                            {
                                "ops": [
                                    {"op": "place", "part": "3003", "color": "bleu", "x": -1, "z": -1, "k": 1},
                                    {"op": "place", "part": "3003", "color": "bleu", "x": -1, "z": -1, "k": 4},
                                ]
                            },
                        )
                    ],
                )
            return LLMResponse(
                text="Corps terminé.",
                tool_calls=[ToolCall("c4", "done", {"resume": "Corps 2x2 bleu posé de k=1 à k=7."})],
            )

        if "group = `tete`" in first_txt:
            t = self._next("tete")
            if t == 1:
                return LLMResponse(
                    text="Je pose la tête jaune 2x2 sur le corps.",
                    tool_calls=[ToolCall("t1", "place", {"part": "3003", "color": "jaune", "x": -1, "z": -1, "k": 7})],
                )
            return LLMResponse(
                text="Tête terminée.",
                tool_calls=[ToolCall("t2", "done", {"resume": "Tête jaune 2x2 posée sur le corps."})],
            )

        if "group = `antenne_droite`" in first_txt:
            t = self._next("antenne_droite")
            if t == 1:
                # Teste une pose HORS BOÎTE (x=-3) -> doit être rejetée, puis pose valide à x=2
                return LLMResponse(
                    text="Je teste la limite de boîte puis je pose le plot rouge.",
                    tool_calls=[
                        ToolCall("a1", "place", {"part": "3005", "color": "rouge", "x": -3, "z": 0, "k": 1}),
                        ToolCall("a2", "place", {"part": "3005", "color": "rouge", "x": 2, "z": 0, "k": 1}),
                    ],
                )
            return LLMResponse(
                text="Plot droit terminé.",
                tool_calls=[ToolCall("a3", "done", {"resume": "Plot rouge 1x1 posé à droite."})],
            )

        return LLMResponse(text="Fin.", tool_calls=[ToolCall("z1", "done", {"resume": "OK"})])


def main() -> int:
    mock = _MockLLM()
    cfg = OrchestratorConfig(
        subject="mini robot de test",
        run_name="selftest-orch",
        provider="anthropic",
        parallel_waves=True,
        max_turns_member=6,
        max_turns_finisher=4,
    )
    orch = BrickOrchestrator(
        cfg,
        llm_builder=mock,
        llm_architect=mock,
        llm_judge=mock,
        llm_finisher=mock,
    )
    res = orch.run()
    chk = res["check"]
    assert not chk["volent"] and not chk["collisions"], f"buildcheck rouge : {chk}"
    assert Path(res["rapport"]).exists(), "rapport.html manquant"
    # Vérifie que les rejets stricts (volant + hors_zone) ont bien fonctionné
    total_rejected = sum(m["stats"]["mutations_rejected"] for m in orch.trace.members)
    assert total_rejected >= 2, f"attendu >= 2 rejets stricts, obtenu {total_rejected}"
    assert orch.trace.anti_regression and orch.trace.anti_regression["kept"] == "after"
    print(f"SELFTEST ORCHESTRATEUR OK : {chk['pièces']} pièces, {total_rejected} rejets stricts vérifiés, rapport={res['rapport']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
