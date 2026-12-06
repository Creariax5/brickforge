---
title: "Orchestrateur multi-agents LEGO et mode strict : premier essai sur un piano droit"
date: 2026-12-06
authors: Enzo BAZIN, Antigravity (Google DeepMind)
status: en cours
summary: "On introduit un orchestrateur multi-agents (Architecte -> sous-agents isolés par membre en vagues parallèles -> agrégation vérifiée par buildcheck -> Juge amnésique -> Finitions avec garde-fou anti-régression) couplé à un mode strict permanent de l'Atelier (rejet immédiat si une pièce vole, traverse ou sort de sa boîte). Premier essai complet hors BrickHeadz sur un piano droit avec tabouret : 94 pièces, 132 liaisons, contrôle vert, reconnaissance à l'aveugle passant de 92 % (68/100) à 98 % (84/100) après finitions."
cover: /research/assets/31-cover.png
tags: orchestrateur, multi-agents, atelier, mode strict, buildcheck, juge amnésique, objet libre
metrics: piano droit = 94 pièces, 132 liaisons, 0 collision, 0 pièce volante ; juge amnésique = 92 % → 98 % (score 68 → 84/100, beauté 6,5 → 8,5/10) ; agrégation = 0 conflit sur 2 vagues
---

## Objectif
Dans les notes 20 à 24, un seul agent construisait tout le modèle dans une conversation unique : le contexte s'encombrait vite, les erreurs physiques s'accumulaient avant d'être corrigées, et la réflexion globale se mélangeait avec la pose pièce par pièce.

On teste une nouvelle méthode universelle (objectif 2 : n'importe quel objet, ici **un piano droit noir avec son tabouret**) implémentée dans `projets/orchestrateur/` et `apps/atelier/tools.py` :
1. **Mode strict permanent de l'Atelier** (`StrictAtelierSession`) : chaque pose ou modification est vérifiée immédiatement par le moteur réel (`buildcheck` + LDCad Shadow Library). Si une pièce vole, entre en collision ou sort de sa boîte réservée, l'opération est refusée sans muter le modèle, avec retour sur la cause et les points d'accroche libres les plus proches.
2. **Découpage multi-agents par vagues (DAG)** :
   - **Phase 0 (Architecte)** : fiche de conception, liste de membres, boîtes spatiales réservées, contrats d'interface (`liaison_entree` / `liaison_sortie`) et tri topologique en vagues parallélisables (`ArchitecturePlan.validate_and_waves()`).
   - **Phases 1..K (Sous-agents bâtisseurs isolés)** : chaque sous-agent démarre **sans historique** sur un fork isolé (`merge.clone_model`) avec sa boîte réservée et les zones interdites de ses voisins de vague.
   - **Agrégation (`merge.merge_wave`)** : fusion membre par membre vérifiée par `buildcheck`, avec détection des conflits éventuels.
   - **Juge amnésique** : un agent neuf ne reçoit que le rendu PNG (sans savoir ce que le modèle est censé représenter) et produit une reconnaissance à l'aveugle + critique proportions/beauté.
   - **Agent de finitions + garde-fou anti-régression** : retouches ciblées d'après la critique du Juge, suivies d'un second Juge amnésique sur le rendu final.

## Méthode et protocole honnête de cet essai
Le code du dépôt (`python -m orchestrateur`) appelle les API REST officielles (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) via `orchestrateur/llm.py` et `runner.py`.

Pour tester la méthode sans clé API externe (sur l'abonnement IDE), cet essai a exécuté **la même chaîne de phases et les mêmes modules métier** (`ArchitecturePlan.validate_and_waves()`, `StrictAtelierSession`, `merge.clone_model`, `merge.merge_wave`, `buildcheck`, `RunTrace.write_html_report()`), mais en remplaçant la boucle API `runner.py` par des **sous-agents Antigravity isolés** appelant `StrictAtelierSession.execute()` via un petit pont CLI :
- **Ce qui est identique au pipeline** : même validation DAG, même mode strict permanent avec `BoxConstraint` et `protected_ids`, même isolation sans historique par membre, même parallélisme par vague, même agrégation `buildcheck`, même Juge réellement aveugle (contexte vierge, uniquement l'image PNG), même rapport HTML final.
- **Ce qui diffère du CLI `runner.py`** : la Phase 0 (Architecte) a été rédigée après consultation du catalogue LDraw, les sous-agents disposaient de `read_file` pour inspecter leurs rendus PNG intermédiaires, et le comptage automatique de tokens/événements de `llm.py` n'a pas été exercé. Un essai complet via `python -m orchestrateur` (API directe) reste donc à faire pour mesurer le coût exact en tokens et la robustesse autonome des prompts `prompts.py`.

## Découpage en 2 vagues (Phase 0)
Socle : plaque 8 × 8 beige (`41539`, `x ∈ [-4, 4]`, `z ∈ [-4, 4]`). Validation du DAG : **0 avertissement**.

| Vague | Membre | Boîte réservée (`x`, `z`, `k`) | Pièces ajoutées | Rôle |
|---|---|---|---|---|
| 1 | `caisse_basse` | `[-4, 4]`, `[-4, 1]`, `[1, 10]` | +22 | Caisse noire croisée, 2 consoles avant, 3 pédales dorées (`54200` en `142` sur jumper `15573`) |
| 1 | `tabouret` | `[-2.5, 2.5]`, `[1.5, 4]`, `[1, 8]` | +17 | Tabouret 4 pieds noirs devant le clavier, assise capitonnée rouge foncé (`320`) |
| 2 | `clavier` | `[-4, 4]`, `[-1, 1.5]`, `[10, 14]` | +12 | Plateforme 2 × 8, joues courbes (`11477`), touches blanches en grilles (`2412b`) et touches noires (`54200`) |
| 2 | `caisse_haute` | `[-4, 4]`, `[-4, -1]`, `[10, 26]` | +33 | Façade noire, rebord doré (`142`), partition blanche 2 pages + portée grise, couvercle lisse + bougeoir |

### Rendus isolés de chaque sous-agent
| Vague 1 — `caisse_basse` (+22 pièces) | Vague 1 — `tabouret` (+17 pièces) |
|---|---|
| ![Caisse basse](/research/assets/31-vague1-caisse-basse.png) | ![Tabouret](/research/assets/31-vague1-tabouret.png) |

| Vague 2 — `clavier` (+12 pièces) | Vague 2 — `caisse_haute` (+33 pièces) |
|---|---|
| ![Clavier](/research/assets/31-vague2-clavier.png) | ![Caisse haute](/research/assets/31-vague2-caisse-haute.png) |

## Résultats chiffrés : agrégation, Juge amnésique et finitions
Les deux vagues ont fusionné **sans aucun conflit** (`0` pièce volante, `0` collision sur 85 pièces et 119 liaisons).

### Avant / Après finitions
| Avant finitions — Agrégé (v5, 85 pièces) | Après finitions — Final retenu (v26, 94 pièces) |
|---|---|
| ![Avant finitions](/research/assets/31-avant-finitions.png) | ![Final](/research/assets/31-final.png) |

| Mesure | Avant finitions (Agrégé) | Après finitions (Final) | Évolution |
|---|---|---|---|
| Pièces / Liaisons (`buildcheck`) | 85 / 119 | 94 / 132 | +9 pièces, contrôle vert |
| Pièces volantes / Collisions | 0 / 0 | 0 / 0 | 100 % montable |
| Reconnaissance à l'aveugle (1re hypothèse) | *Piano droit avec tabouret et partition* (**92 %**) | *Piano droit avec banquette et bougie* (**98 %**) | **+6 pts** |
| Note beauté (Juge amnésique) | 6,5 / 10 | **8,5 / 10** | **+2,0** |
| Note proportions (Juge amnésique) | 6,5 / 10 | **7,8 / 10** | **+1,3** |
| Score global | 68 / 100 | **84 / 100** | **+16 pts** |

Le **Juge amnésique** a immédiatement prouvé son utilité sur la version agrégée : il a repéré que le modèle était orienté dos à la caméra (la façade apparaissait en vue `dos`, tandis que `face` et `3/4` montraient le mur arrière plat) et que les touches noires manquaient de contraste de face.

L'**Agent de Finitions** a appliqué 4 corrections ciblées (toutes validées en mode strict) :
1. Rotation complète de 180° autour de l'axe vertical (`face` et `3/4` exposent désormais la façade).
2. Renforcement du contraste blanc/noir derrière le clavier pour rendre le motif des touches lisible de face.
3. Affinage des 4 pieds du tabouret (cônes `59900` à la place des briques rondes `3062b`).
4. Bougeoir retravaillé sur le couvercle (coupelle dorée `6141` + bougie blanche `59900` + flamme `37775`).

## Ce qui ne marche pas / limites observées
- **Convention d'axe `avant` (`z-` vs `z+`)** : en Phase 0, l'Architecte a inversé l'avant et l'arrière du repère Atelier (`z+` au lieu de `z-`), ce qui a forcé une rotation de 180° en phase de finitions. Il faut rappeler explicitement `avant = z-` dans le prompt système de l'Architecte (`prompts.py`).
- **Jour latéral sous le clavier** : le Juge final a relevé l'ouverture rectangulaire sur le flanc des consoles (`vue droite`, `k=4..7`), voulue au départ comme ajour décoratif mais perçue comme un trou dans la caisse.
- **Échelle de la bougie** : la flamme `37775` + cône `59900` est légèrement grande par rapport à la hauteur du piano (8 tenons de large).
- **Exécution via sous-agents IDE vs CLI API** : cet essai ne mesure pas encore la consommation réelle de tokens ni le taux d'échec autonome de `python -m orchestrateur` sur un modèle API standard sans intervention humaine.

## Prochaine étape
1. Clarifier la convention `avant = z-` dans `projets/orchestrateur/prompts.py`.
2. Lancer un essai 100 % autonome via `.venv/bin/python -m orchestrateur` (API directe) sur un sujet BrickHeadz et un objet libre pour mesurer le coût en tokens, le nombre de rejets stricts et le taux de réussite sans pont IDE.
3. Ajouter l'accès direct aux rapports `data/atelier/<nom>/trace/rapport.html` depuis l'interface Brick Forge Lab.
