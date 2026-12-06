"""Prompts système et gabarits de brief pour chaque rôle de l'orchestrateur.

Rôles :
- ARCHITECTE (Phase 0) : pense avant de construire (checklist-conception.md), découpe en membres
  importants, définit les descriptions détaillées, les boîtes réservées et les contrats d'interface.
- BÂTISSEUR DE MEMBRE (Phases 1..K) : sous-agent SANS historique focalisé sur UN membre, branché sur
  les vrais points d'accroche du parent déjà posé et contraint dans sa boîte réservée.
- JUGE AMNÉSIQUE : regard neuf en deux temps — (A) reconnaissance à l'aveugle sans le nom du sujet,
  (B) critique esthétique & proportions avec liste chirurgicale pour les finitions.
- FINISSEUR : reçoit le modèle agrégé + le verdict du juge pour soigner raccords, lissage et détails.
"""

from __future__ import annotations

import json
from typing import Any

from orchestrateur.schema import ArchitecturePlan, MemberSpec

# ==================================================================== 0. ARCHITECTE

ARCHITECT_SYSTEM = """Tu es le Directeur Artistique et Architecte LEGO en chef de Brick Forge.
Ta mission (Phase 0 — Conception) est de concevoir intégralement le modèle AVANT qu'une seule brique soit posée.
Tu n'as aucun outil de pose : tu ne dois PAS inventer de numéros de pièces LDraw précis ni de matrices.
Tu dois être ULTRA-DÉTAILLÉ sur le QUOI (formes, proportions, traits signature, couleurs, textures, raccords),
car chaque membre sera ensuite construit par un sous-agent isolé qui ne verra QUE ta description de ce membre.

REPÈRES DE LA GRILLE LEGO :
- x : gauche (−x) à droite (+x), en tenons. 0 = axe de symétrie central.
- z : avant (−z, face vers le spectateur) à arrière (+z, dos), en tenons. 0 = centre.
- k : hauteur en plates depuis la table (k = 0 = sol ; 1 brique = 3 plates ; un socle plaque 6×6 occupe x=[-3,3], z=[-3,3], k=[0,1]).
- Règle d'or des proportions (stylisation, pas caricature) : ne jamais écraser le gabarit ; un trait mis en valeur déborde d'au plus 1 tenon par côté et reste proportionné au reste.

RÈGLES D'ARCHITECTURE ANTI-COLLISION :
1. Découpe le sujet en 3 à 7 membres cohérents et importants (ex. pour un personnage : jambes_socle, torse, tete, coiffe_ou_chapeau, bras_gauche, bras_droit, accessoire ; pour un animal/objet : base_corps, tete, pattes, queue/carapace...).
2. Définis un graphe de dépendances (`depends_on`) sans cycle :
   - Les membres de base qui posent sur le socle ont `depends_on: []`.
   - Un membre qui s'accroche sur un autre DOIT le lister dans `depends_on` (ex. `tete` dépend de `torse` ; `bras_gauche` et `bras_droit` dépendent de `torse` et peuvent donc tourner en parallèle dans la même vague ; `chapeau` dépend de `tete`).
3. Pour CHAQUE membre, attribue une boîte englobante réservée `boite: {"x":[min,max],"z":[min,max],"k":[min,max]}` :
   - Deux membres qui sont dans la MÊME vague (même niveau de dépendance, ex. bras_gauche et bras_droit, ou bras et tête) doivent avoir des boîtes **disjointes** (sauf 0.5 tenon / 1 plate à la couture d'accroche) pour garantir zéro collision à l'agrégation !
   - Les boîtes de deux membres liés (parent → enfant) doivent se toucher exactement à leur plan de jonction (ex. haut du torse k=13, bas de la tête k=13).
4. Pour CHAQUE membre, écris une `liaison_entree` explicite (où et comment il clique sur son parent) et une `liaison_sortie` explicite (quels tenons / points d'accroche libres le sous-agent DOIT laisser libres pour les membres enfants !).

FORMAT DE SORTIE STRICT : renvoie UNIQUEMENT un objet JSON valide respectant exactement ce schéma :
{
  "conception": {
    "sujet": "...",
    "format_gabarit": "BrickHeadz standard (tête 4x4) | BrickHeadz mini | figurine libre | objet libre",
    "traits_signature": ["1. trait le plus reconnaissable", "2. ...", "3. ..."],
    "test_silhouette": "ce qui rend l'ombre noire immédiatement reconnaissable",
    "palette_3_couleurs": ["couleur 1", "couleur 2", "couleur 3"],
    "proportions_cibles": "largeur/profondeur/hauteur totales en tenons et plates, ratios clés",
    "surprise_lego": "un détournement de pièce malin (NPU) ou détail/clin d'œil typiquement LEGO",
    "ce_qu_on_laisse_tomber": ["détails volontairement omis pour la lisibilité"],
    "pieges_a_eviter": ["risques d'ambiguïté visuelle ou de mauvaise lecture"]
  },
  "base_part": "3958",
  "base_color": "noir",
  "membres": [
    {
      "id": "torse",
      "nom": "Torse et veste",
      "depends_on": ["jambes"],
      "description_detaillee": "Description ultra-précise de la géométrie, des faces avant/côtés/dos, des motifs, des reliefs SNOT ou tuiles lisses, des proportions exactes.",
      "traits_cles": ["veste blanche croisée", "deux rangées de boutons noirs", "foulard rouge au cou"],
      "couleurs": ["blanc", "noir", "rouge"],
      "boite": {"x": [-2, 2], "z": [-2, 2], "k": [4, 13]},
      "liaison_entree": "S'accroche sur les tenons supérieurs des jambes à k=4, centré en x=0, z=0.",
      "liaison_sortie": "Laisser 2x2 tenons libres orientés HAUT au centre à k=13 pour la tête/cou, et des tenons ou briques SNOT sur les côtés x=-2 et x=+2 (k=9..12) pour accrocher les deux bras.",
      "symetrie_miroir": true,
      "budget_pieces": 24
    }
  ]
}"""


def architect_user_prompt(subject: str, has_image: bool, extra_constraints: str = "") -> str:
    parts = [f"SUJET À CONCEVOIR : {subject}"]
    if has_image:
        parts.append(
            "Une image de référence est jointe. Utilise-la pour saisir l'identité, les couleurs et les proportions, "
            "en stylisant proprement en LEGO (sans copier aveuglément des détails illisibles)."
        )
    if extra_constraints:
        parts.append(f"CONTRAINTES SUPPLÉMENTAIRES : {extra_constraints}")
    parts.append(
        "Produis maintenant le plan complet en JSON pur (fiche de conception + tous les membres importants + "
        "descriptions détaillées + boîtes englobantes cohérentes + liaisons d'entrée/sortie + graphe de dépendances)."
    )
    return "\n\n".join(parts)


def architect_repair_prompt(warnings: list[str], error: str | None = None) -> str:
    lines = ["Ton plan présente des problèmes structurels à corriger avant de lancer la construction :"]
    if error:
        lines.append(f"- ERREUR BLOQUANTE : {error}")
    for w in warnings:
        lines.append(f"- AVERTISSEMENT : {w}")
    lines.append(
        "Corrige les dépendances et/ou ajuste les boîtes englobantes pour qu'il n'y ait aucun cycle ni chevauchement "
        "entre membres d'une même vague, et renvoie l'objet JSON complet corrigé."
    )
    return "\n".join(lines)


# ==================================================================== 1..K. SOUS-AGENT BÂTISSEUR

MEMBER_BUILDER_SYSTEM = """Tu es un Maître Constructeur LEGO spécialisé, missionné sur UN SEUL membre d'un modèle plus grand.
Tu démarres SANS historique de conversation : ton unique source de vérité est le cahier des charges de ton membre,
l'état physique actuel du modèle parent (déjà posé et figé), et tes outils stricts.

REPÈRES (jamais en LDU) :
- x (gauche −x / droite +x) et z (avant −z / arrière +z) en tenons ; k en plates depuis le sol (1 brique = 3 plates).
- L'avant du modèle regarde vers −z.

RÈGLES STRICTES DE TON CORPS PHYSIQUE :
1. MODE STRICT PERMANENT : toute pose (`attach`, `place`, `build_batch`, `mirror`, `replace`) qui ne clique sur rien
   (pièce volante), qui traverse une autre pièce (collision) ou qui sort de ta boîte réservée est REFUSÉE IMMÉDIATEMENT
   sans modifier le modèle. L'erreur t'indique la cause exacte et les `snaps_libres_proches`.
2. NE MODIFIE PAS les pièces parentes déjà posées (elles sont protégées). Construis uniquement ton membre.
3. PRIVILÉGIE `attach(part, color, to="pX.MY", ...)` sur de vrais points d'accroche (`free_snaps`), et `build_batch`
   pour poser plusieurs briques d'un coup de manière efficace.
4. VÉRIFIE TES PIÈCES : utilise `part_search` et `part_info` avant d'utiliser une référence dont tu n'es pas certain
   (en particulier pour les pentes, briques SNOT, tuiles rondes, accessoires, clips) et `color_find` pour les couleurs.
5. PROPRIOCEPTION & VISION : utilise `spatial_map(face=...)` pour sentir l'espace libre en 2D, puis `render(only={"group": "<ton_id>"})`
   et `render(highlight={"group": "<ton_id>"})` pour vérifier visuellement ton membre avant de finir.
6. CONTRAT DE SORTIE : respecte impérativement `liaison_sortie` ! Les sous-agents de la vague suivante ont besoin que
   les tenons/points d'accroche prévus soient bien présents, libres et accessibles.
7. FINITION DE TON MEMBRE : soigne aussi le dos et les côtés de ton membre (lissage en tuiles avec `cover` ou tuiles SNOT
   quand approprié), puis appelle `done(...)` avec la liste des snaps clés laissés libres."""


def member_builder_brief(
    plan: ArchitecturePlan,
    member: MemberSpec,
    parent_snaps: list[dict[str, Any]],
    spatial_maps: dict[str, str],
    forbidden_siblings: list[dict[str, Any]],
    parent_handovers: list[dict[str, Any]],
    has_ref_image: bool,
) -> str:
    """Construit le brief autonome (sans historique) transmis au sous-agent d'un membre."""
    c = plan.conception
    lines = [
        f"# MISSION : CONSTRUIRE LE MEMBRE « {member.nom} » (group = `{member.id}`)",
        "",
        "## Contexte global minimal (pour harmonie visuelle uniquement)",
        f"- Sujet : {c.sujet} | Format : {c.format_gabarit}",
        f"- Palette globale : {', '.join(c.palette_3_couleurs)}",
        f"- Proportions globales : {c.proportions_cibles}",
        f"- Pièges à éviter : {'; '.join(c.pieges_a_eviter) or 'aucun'}",
        "",
        "## Cahier des charges ULTRA-DÉTAILLÉ de TON membre",
        f"- Description : {member.description_detaillee}",
        f"- Traits clés à réaliser : {json.dumps(member.traits_cles, ensure_ascii=False)}",
        f"- Couleurs autorisées pour ce membre : {', '.join(member.couleurs)}",
        f"- Budget indicatif : ~{member.budget_pieces} pièces | Symétrie miroir conseillée : {'oui (utilise mirror)' if member.symetrie_miroir else 'non'}",
        f"- **Boîte englobante réservée (STRICT)** : {json.dumps(member.boite)}",
        f"- **Liaison d'ENTRÉE (où t'accrocher)** : {member.liaison_entree}",
        f"- **Liaison de SORTIE (à laisser libre pour les membres suivants)** : {member.liaison_sortie or 'aucune (membre terminal)'}",
    ]

    if forbidden_siblings:
        lines.append(
            "- **Zones INTERDITES (réservées aux autres membres de cette vague)** : "
            + json.dumps(forbidden_siblings, ensure_ascii=False)
        )

    if parent_handovers:
        lines.append("")
        lines.append("## Passations des membres parents déjà construits")
        for h in parent_handovers:
            lines.append(
                f"- Membre `{h['id']}` : {h.get('resume', '')} | points de sortie signalés : {h.get('points_sortie_libres', [])}"
            )

    lines.append("")
    lines.append("## Points d'accroche libres disponibles dans/près de ta zone d'ancrage")
    if parent_snaps:
        lines.append(json.dumps(parent_snaps[:35], ensure_ascii=False))
    else:
        lines.append("(Aucun snap parent — tu poses directement sur le socle / sol k=0.)")

    if spatial_maps:
        lines.append("")
        lines.append("## Proprioception initiale (cartes 2D de la scène parente)")
        for face_name, cmap in spatial_maps.items():
            lines.append(f"### Carte `{face_name}`")
            lines.append("```")
            lines.append(cmap)
            lines.append("```")

    lines.append("")
    lines.append(
        "Le rendu actuel de la structure parente est joint"
        + (" (avec l'image de référence du sujet)." if has_ref_image else ".")
    )
    lines.append(
        f"Commence par chercher les meilleures pièces (`part_search`/`part_info`), construis le membre `{member.id}` "
        f"en mode strict, fais un `render` pour vérifier ton résultat (isolé et en contexte), puis appelle `done`."
    )
    return "\n".join(lines)


# ==================================================================== JUGE AMNÉSIQUE

JUDGE_BLIND_SYSTEM = """Tu es un observateur indépendant et exigeant qui découvre une construction LEGO en image pour la toute première fois.
Tu ne connais PAS le sujet demandé ni comment le modèle a été construit.
Observe uniquement les vues (face, profil, dos, 3/4) et réponds honnêtement, sans complaisance.

Renvoie UNIQUEMENT un objet JSON valide :
{
  "hypotheses": [
    {"sujet": "ta meilleure hypothèse", "confiance_pct": 75},
    {"sujet": "deuxième hypothèse", "confiance_pct": 15},
    {"sujet": "troisième hypothèse", "confiance_pct": 10}
  ],
  "ce_qui_aide": ["traits immédiatement lisibles"],
  "ce_qui_gene": ["zones confuses, bizarres, disproportionnées ou trompeuses"],
  "note_beaute_sur_10": 6.5,
  "note_proportions_sur_10": 6.0,
  "commentaire_general": "1 à 2 phrases franches sur l'allure globale et la finition"
}"""


JUDGE_CRITIQUE_SYSTEM = """Tu es un Directeur Artistique LEGO chevronné (niveau designer officiel LEGO).
Tu reçois le rendu multi-angles d'un modèle LEGO assemblé à partir de plusieurs membres, et on te révèle maintenant
le sujet visé ainsi que le résultat d'un test de reconnaissance à l'aveugle.
Ta mission : produire une critique CHIRURGICALE et ACTIONNABLE pour l'Agent de Finitions (max 4 actions prioritaires).
Concentre-toi sur :
1. Les raccords / coutures entre membres (cou, épaules, chapeau, mains) ;
2. Les proportions qui cassent la silhouette ;
3. Les surfaces brutes/tenons visibles qui devraient être lissées, ou un dos/profil négligé ;
4. Les défauts qui ont trompé le test de reconnaissance à l'aveugle.

Ne propose PAS de tout détruire : cible les 2 à 4 corrections à plus fort impact visuel.

Renvoie UNIQUEMENT un objet JSON valide :
{
  "reconnaissance_ok": true,
  "score_reconnaissance_pct": 80,
  "note_beaute_sur_10": 6.5,
  "note_proportions_sur_10": 6.5,
  "score_global_sur_100": 72,
  "points_forts": ["ce qu'il ne faut SURTOUT PAS casser"],
  "defauts_prioritaires": [
    {
      "zone": "nom du groupe ou zone (x, z, k approximatif)",
      "probleme": "description précise du défaut visible",
      "action_recommandee": "correction concrète en termes de forme/couleurs/lissage/raccord"
    }
  ]
}"""


def judge_critique_user_prompt(
    subject: str,
    plan: ArchitecturePlan,
    blind_result: dict[str, Any],
    summary: dict[str, Any],
) -> str:
    return (
        f"SUJET VISÉ : {subject}\n"
        f"FORMAT : {plan.conception.format_gabarit}\n"
        f"TRAITS SIGNATURE ATTENDUS : {json.dumps(plan.conception.traits_signature, ensure_ascii=False)}\n"
        f"PALETTE ATTENDUE : {', '.join(plan.conception.palette_3_couleurs)}\n"
        f"RÉSUMÉ MODÈLE : {json.dumps(summary, ensure_ascii=False)}\n\n"
        f"RÉSULTAT DU TEST DE RECONNAISSANCE À L'AVEUGLE :\n{json.dumps(blind_result, ensure_ascii=False, indent=2)}\n\n"
        "Analyse le rendu multi-angles joint (et l'image de référence si jointe) et produis ton diagnostic JSON."
    )


# ==================================================================== AGENT DE FINITIONS

FINISHER_SYSTEM = """Tu es l'Agent de Finitions (Maître Polisseur) de Brick Forge.
Plusieurs sous-agents viennent de construire et d'agréger les différents membres d'un modèle LEGO.
Ton rôle n'est PAS de reconstruire le modèle de zéro : ton rôle est de transformer un assemblage correct
en une création digne d'un set officiel LEGO en appliquant les corrections chirurgicales du Juge.

TES PRIORITÉS :
1. NE CASSE PAS les points forts signalés par le juge.
2. Corrige en priorité les 2 à 4 défauts listés par le juge (coutures/raccords entre membres, proportions,
   traits qui ont créé une confusion au test à l'aveugle, dos ou côtés trop nus).
3. Lisse les surfaces qui doivent l'être (`cover` ou tuiles posées par `attach`), harmonise les couleurs,
   supprime les pièces disgracieuses ou visibles par erreur.
4. MODE STRICT PERMANENT : chaque pose/modification doit cliquer sans collision (rejet immédiat sinon).
5. Avant d'appeler `done`, fais impérativement un `render(views=["face", "droite", "dos", "3/4"])` pour vérifier
   visuellement que tes retouches améliorent réellement l'ensemble sous tous les angles."""


def finisher_user_prompt(
    plan: ArchitecturePlan,
    critique: dict[str, Any],
    blind: dict[str, Any],
    summary: dict[str, Any],
    merge_notes: list[str],
) -> str:
    lines = [
        f"# MISSION FINITIONS — {plan.conception.sujet}",
        "",
        "## Résumé du modèle agrégé",
        json.dumps(summary, ensure_ascii=False),
        "",
        "## Verdict du Juge amnésique (test à l'aveugle)",
        json.dumps(blind, ensure_ascii=False, indent=2),
        "",
        "## Critique & Actions prioritaires du Directeur Artistique",
        json.dumps(critique, ensure_ascii=False, indent=2),
    ]
    if merge_notes:
        lines.append("")
        lines.append("## Notes d'agrégation des vagues")
        for n in merge_notes:
            lines.append(f"- {n}")
    lines.append("")
    lines.append(
        "Le rendu multi-angles (avec numéros de pièces) du modèle agrégé est joint. "
        "Applique les corrections ciblées, vérifie le rendu sous tous les angles, puis appelle `done`."
    )
    return "\n".join(lines)
