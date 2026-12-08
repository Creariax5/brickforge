"""Orchestrateur LEGO multi-agents pour Brick Forge.

Pipeline complet :
  0. Architecte (sans outils de pose) -> fiche de conception + membres + contrats d'interface + vagues (DAG)
  1..K. Sous-agents bâtisseurs (sans historique, isolés par membre) -> construction stricte (rejet immédiat si
        ça ne clique pas, si ça traverse ou si ça sort de la zone) + proprioception 2D + batch transactionnel
  K+1. Agrégation par vagues -> fusion vérifiée par buildcheck (résolution automatique des conflits d'interface)
  K+2. Juge amnésique (test de reconnaissance à l'aveugle + critique proportions/beauté)
  K+3. Agent de finitions -> retouches ciblées + re-jugement + garde-fou anti-régression
  K+4. Rapport visuel complet (rapport.html + trace JSONL + rendus de chaque étape)

Lancement :
    python -m orchestrateur "un chef cuisinier style BrickHeadz" --name exp-chef --provider anthropic
    python -m orchestrateur.selftest
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
