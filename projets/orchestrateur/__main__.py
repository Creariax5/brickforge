"""Point d'entrée CLI de l'orchestrateur LEGO multi-agents.

Exemples :
    python -m orchestrateur "un chef cuisinier style BrickHeadz" --name exp-chef --provider anthropic
    python -m orchestrateur "Donald Duck" --image imgs/lego_bh_donald/photo.jpg --name exp-donald --provider gemini
    python -m orchestrateur "une tortue verte" --name exp-tortue --provider openai --model gpt-4.1 --dry-run-plan
"""

from __future__ import annotations

import argparse
import json
import sys

from orchestrateur.runner import BrickOrchestrator, OrchestratorConfig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m orchestrateur",
        description="Orchestrateur multi-agents LEGO (Architecte -> Sous-agents isolés -> Agrégation -> Juge -> Finitions)",
    )
    ap.add_argument("subject", help="Sujet à concevoir (ex: 'un chef cuisinier style BrickHeadz')")
    ap.add_argument("--name", required=True, help="Nom du modèle dans l'Atelier / Bac à sable (minuscules, -, _)")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "gemini"])
    ap.add_argument("--model", default=None, help="Modèle LLM par défaut (ex: claude-sonnet-4-5, gpt-4.1, gemini-2.5-pro)")
    ap.add_argument("--architect-model", default=None, help="Modèle dédié pour la Phase 0 (Architecte)")
    ap.add_argument("--judge-model", default=None, help="Modèle dédié pour le Juge amnésique")
    ap.add_argument("--finisher-model", default=None, help="Modèle dédié pour l'Agent de finitions")
    ap.add_argument("--image", default=None, help="Chemin d'une image de référence optionnelle")
    ap.add_argument("--constraints", default="", help="Contraintes supplémentaires pour l'Architecte")
    ap.add_argument("--sequential", action="store_true", help="Désactive le parallélisme au sein d'une vague")
    ap.add_argument("--max-turns-member", type=int, default=18, help="Tours max par sous-agent membre (défaut 18)")
    ap.add_argument("--max-turns-finisher", type=int, default=12, help="Tours max pour l'agent de finitions (défaut 12)")
    ap.add_argument("--dry-run-plan", action="store_true", help="S'arrête après la Phase 0 (plan + vagues + rapport)")
    ap.add_argument("--skip-finisher", action="store_true", help="Saute l'Agent de finitions")
    ap.add_argument("--skip-judge", action="store_true", help="Saute le Juge amnésique")
    args = ap.parse_args(argv)

    cfg = OrchestratorConfig(
        subject=args.subject,
        run_name=args.name,
        provider=args.provider,
        model=args.model,
        architect_model=args.architect_model,
        judge_model=args.judge_model,
        finisher_model=args.finisher_model,
        ref_image=args.image,
        extra_constraints=args.constraints,
        parallel_waves=not args.sequential,
        max_turns_member=args.max_turns_member,
        max_turns_finisher=args.max_turns_finisher,
        dry_run_plan=args.dry_run_plan,
        skip_finisher=args.skip_finisher,
        skip_judge=args.skip_judge,
    )
    res = BrickOrchestrator(cfg).run()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
