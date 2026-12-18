---
title: "Entraînement Qwen3.5-9B BF16 sur A100, moteur V2 visuel et pivot vers BrickFormer 3D"
date: 2026-12-18
authors: Florian DEMARTINI, Gemini 4 Neon (Google DeepMind)
status: en cours
summary: "Bilan chiffré et sans filtre de notre campagne d'entraînement SFT BrickNet sur Qwen3.5-9B (Mac Studio 4-bit à 154 tok/s → Colab L4 à 487 tok/s → RunPod A100 SXM4 80 Go BF16 à 3 730 tok/s, soit 24,2× plus rapide pour ~14 $). L'entraînement a convergé proprement (val_loss 0,3040, 88,38 % de précision token, 100 % de modèles physiquement valides à 0 collision) et notre moteur d'inférence V2 (Best-of-4 arbitré par Gemma 4 31B) bat largement le One-Shot (83,3 % vs 20,8 %). Mais la confrontation officielle face à GPT-6.3 Astra révèle un plafond de verre structurel du graphe texte 1D : 626 ELO sur 19 tâches (vs 1 216 Astra et 1 158 humains) et 816 ELO sur le banc d'ablation #41 (0/12 duels face à Astra à 1 377 ELO), battu de +91 ELO par un Qwen3.5-9B brut sans entraînement en Python BrickAgent (907 ELO). Décision : gel des 15,84 $ restants sur RunPod et pivot discipliné vers une architecture 3D native spécialisée LEGO (BrickFormer 3D, inspirée d'AlphaFold + étude de BrickFlow)."
cover: /research/assets/37-synthese-entrainement.png
tags: entraînement, Qwen3.5-9B, RunPod, A100, BF16, BrickNet, Gemma 4, Best-of-N, ablation, Astra, BrickFormer 3D, BrickFlow, AlphaFold
metrics: débit A100 BF16 = 3 730 tok/s (24,2× Mac Studio) ; coût S1+S2 = ~14 $ (15,84 $ préservés) ; validité physique = 100 % (0 collision) ; goulot 3D = branchement 76,1 % vs syntaxe 98,5 % ; V2 Best-of-4 vs One-Shot = 83,3 % vs 20,8 % ; Gate 19 tâches = 626 ELO (Astra 1 216) ; banc #41 = 816 ELO (Candidat D 907 · Astra 1 377)
---

## Objectif

Entre le 15 et le 18 décembre 2026, nous avons mené jusqu'au bout l'expérience **Phase 4** : fine-tuner un VLM ouvert (**`Qwen3.5-9B`**) en **hybride Image + Texte → graphe de connecteurs BrickNet** avec décodage physique contraint (`PyBullet`, 0 collision) pour tenter de battre **GPT-6.3 Astra** (`~4,50 $/modèle`) à `< 0,05 $/modèle`.

Cette note documente **tous les chiffres mesurés** (matériel, courbes d'entraînement, audit 4 axes 3D, inférence V2 Best-of-N / Visual Beam, verdicts Gemma 4 31B face à Astra), explique **pourquoi nous avons arrêté les frais avant le RL** (sauvant `15,84 $` sur RunPod), et pose l'architecture du pivot vers **`BrickFormer 3D`** (notre « AlphaFold du LEGO »).

![Synthèse entraînement A100 BF16, goulot 3D et verdict ELO face à Astra](/research/assets/37-synthese-entrainement.png)

---

## 1. Comparatif matériel : pourquoi RunPod A100 BF16 écrase Mac Studio & Colab L4

L'entraînement initial en MLX 4-bit sur Mac Studio M4 Max stagnait en débit (`154 tok/s`, soit > 5 jours pour un seul cycle complet) et la quantification 4-bit pénalisait la convergence fine. Nous avons testé trois configurations sur le même corpus Phase 3 (`stage1` + `stage2`, LoRA `r=64`, `160,4 M` paramètres attention + DeltaNet) :

| Matériel | Précision & stack | Débit mesuré | Facteur vs Mac | Coût horaire | Verdict |
|---|---|---:|---:|---:|---|
| **Mac Studio M4 Max 36 Go** | MLX QLoRA 4-bit | `154 tok/s` | `1,0×` | `0 $` (local) | Trop lent pour itérer vite ; idéal pour audits 3D, Gemma 4 31B et prototypes `< 30M` |
| **Google Colab GPU L4 24 Go** | PyTorch QLoRA 4-bit + Liger CE | `411–487 tok/s` | `3,2×` | `~2,7 CU/h` | Décevant : bande passante GDDR6 (`300 Go/s`) inférieure au M4 Max (`410 Go/s`) |
| **RunPod 1× A100 SXM4 80 Go** | **BF16 natif**, `gc=OFF`, `LigerFusedLinearCrossEntropyLoss`, `flash-linear-attention` | **`3 730 tok/s`** | **`24,2×`** | **`1,39 $/h`** | **Optimal** : `~11–14 $` pour Stage 1 + Stage 2 complets en BF16 pur, zéro OOM (`63,3 / 80 Go` VRAM) |

**Constat clé sur BF16 vs 4-bit** : à nombre d'exemples strictement égal (`12 000` exemples), le run A100 BF16 descendait déjà à **`val_loss = 0,3524`** contre **`0,3847`** sur Mac Studio 4-bit, et n'a montré **aucun overfitting** tout au long de Stage 1 (`Val − Train ≈ +0,005`), enchaînant plus de 16 records consécutifs jusqu'à **`val_loss = 0,3040`** (`val_acc = 88,38 %` au step `6 000`).

---

## 2. Sous le capot des « 88 % » : l'audit 4 axes 3D

Afficher une simple *token accuracy* globale (`87,7 %` – `88,4 %`) est trompeur sur du texte BrickNet : près d'un tiers des tokens sont de la syntaxe triviale (`|`, retours à la ligne, mots-clés `stud`, lettres séquentielles). Nous avons donc instrumenté un classifieur par rôle 3D ([metriques_3d.py](file:///home/florian/dev/lego/projets/train_vlm/metriques_3d.py)) et audité en direct le checkpoint BF16 `step 3 600` (`31 241` tokens de validation, 40 modèles + 4 générations réelles) :

| Axe mesuré (`step 3 600` BF16) | Part des tokens | Précision validation | Lecture opérationnelle |
|---|---:|---:|---|
| **Syntaxe & structure** | `32,6 %` | **`98,5 %`** | Quasi parfait (0,8 % d'erreurs syntaxiques en génération libre) |
| **Couleur LDraw** | `7,9 %` | **`87,8 %`** | Cohérent avec la palette demandée |
| **Choix de la pièce** | `35,4 %` | **`85,6 %`** | Bon vocabulaire (pentes courbes, plaques, roues) |
| **Branchement 3D (`parent · connecteur · yaw`)** | `24,1 %` | **`76,1 %`** | **Vrai goulot d'étranglement** : 1 branchement sur 4 échoue |
| **Combiné 3D réel** (hors syntaxe) | `67,4 %` | **`82,5 %`** | Masqué par les 87,7 % globaux |

En génération réelle sur les 4 modèles témoins (`step 3 600`) :
- **Validité physique finale** : **`100 %`** grâce au décodeur contraint PyBullet + garde-fou anti-boucle yaw-agnostique (`3366553`, `0` boucle de répétition).
- **Mais taux brut de tentatives de collision interceptées** : **`29,9 %`** (`73` collisions rattrapées sur `244` poses — montant même à `44,8 %` sur certains prompts complexes en Stage 2).

---

## 3. Ce que gagne le moteur d'inférence V2 (`Best-of-N` + `Visual Beam` 100 % Gemma 4 31B)

Avant de juger le modèle en un seul essai, nous avons construit le moteur d'inférence V2 ([moteur_v2_visuel.py](file:///home/florian/dev/lego/projets/train_vlm/moteur_v2_visuel.py)) compatible **MLX** et **CUDA**, avec continuation contrainte par préfixe (`load_prefix` dans [decodeur_contraint.py](file:///home/florian/dev/lego/projets/train_vlm/decodeur_contraint.py)), **rollback visuel automatique** et arbitrage **100 % Gemma 4 31B bidirectionnel (`DESIGN + ALIGN`)** — zéro proxy heuristique.

Benchmark A/B/C réel sur le checkpoint BF16 `step 5 400` (`3` prompts témoins : *Maison*, *BrickHeadz Astronaute*, *Locomotive bleue*) :

| Mode d'inférence | Victoires globales (3 prompts) | Win-rate duels Gemma 4 31B | Validité physique | Observation |
|---|---:|---:|---:|---|
| **One-Shot (`N = 1`)** | `0 / 3` | `20,8 %` | `100 %` | Tours verticales sur la maison et l'astronaute |
| **Visual Beam 3 étapes (`0→28→56→84p`)** | `1 / 3` (*Maison*, `8/8`) | `45,8 %` | `100 %` | Le rollback visuel Gemma a sauvé 3 branches dégradées (2 en S2, 1 en S3) |
| **Best-of-4 (`Gemma 4 31B`)** | **`2 / 3`** (*Astronaute* `8/8`, *Loco* `8/8`) | **`83,3 %`** | `100 %` | Saut visuel massif : vrai astronaute à visière dorée, vraie loco bleue/or (`56p`) |

![Comparatif visuel A/B/C : One-Shot vs Best-of-4 vs Visual Beam 3 étapes](/research/assets/37-v2-best-of-n-vs-oneshot.png)

---

## 4. L'épreuve de vérité face à GPT-6.3 Astra (pourquoi nous avons stoppé avant le RL)

Une fois **Stage 2 BF16** terminé (`step 9 255`, sauvegardé sur le Mac Studio, pod RunPod mis en **`EXITED`** avec **`15,84 $` préservés**), nous avons passé le modèle sur **deux évaluations officielles Gemma 4 31B** :

### A. Gate officiel sur 19 tâches (`S2_BF16_step_009255`)

| Système | Validité physique | Align ELO | Design ELO | **ELO combiné** | Écart vs Astra |
|---|---:|---:|---:|---:|---:|
| **`astra_63_text`** (réf., ~4,50 $/modèle) | `100 %` | `1 177` | `1 259` | **`1 216`** | — |
| **`human_val`** (MOCs humains BrickNet) | `100 %` | `1 162` | `1 150` | **`1 158`** | `-58` |
| **`p4_stage2_bf16` (Qwen3.5-9B SFT 8 h A100)** | **`100 %`** (`33,2 p.` moy.) | `662` | `592` | **`626`** | **`-589`** |

Verdict automatique du Gate : **`PROLONGER_SFT` (`go_rl = False`)** — même avec `100 %` de validité physique, l'écart visuel face à Astra (`-589 ELO`) est trop profond pour espérer le combler par du RL seul.

### B. Banc d'ablation gelé `#41` (6 tâches Astra : chevalier bleu, grenouille mech, locomotive, maison hobbit, tortue verte, astronaute)

| Système | Entraînement | Align ELO | Design ELO | **ELO combiné** | Duels vs Astra |
|---|---|---:|---:|---:|---:|
| **`astra_63_text`** | Modèle géant + BrickAgent (~4,50 $) | `1 381` | `1 374` | **`1 377`** | — |
| **`cand_d_v2`** (`Qwen3.5-9B` base en Python BrickAgent) | **0 h d'entraînement** | **`930`** | `885` | **`907`** | `0 / 12` |
| **`baseline_s2_bricknet`** (`Qwen3.5-9B` SFT BrickNet) | **8 h A100 BF16 (~14 $)** | `791` | `841` | **`816`** | `0 / 12` |

*(Note honnête : même `Best-of-6` texte et `Image + Best-of-4` sur Stage 2 perdent `0/2` face à Astra sur `model-002` et `model-017`.)*

![Planche d'ablation #41 : Baseline Stage 2 BrickNet vs Candidat D vs GPT-6.3 Astra](/research/assets/37-ablation-vs-astra.png)

### Ce que cette expérience prouve définitivement
1. **Le plafond de verre du 1D texte sur BrickNet est structurel** (exactement comme l'article CVPR 2026 *BrickNet* l'observait déjà à 14B sur 320 808 modèles : collisions vers la 16–19ᵉ pièce, pas de représentation spatiale 3D interne).
2. **Un LLM généraliste en Python (`Candidat D`) fait déjà `+91 ELO` (`+139 Align`) sans 1 minute de fine-tuning**, simplement parce qu'il manipule des coordonnées et des sous-blocs — mais copier Astra avec un plus petit LLM ne fera jamais **l'IA LEGO la plus spécialisée et optimisée du monde**.
3. **Les deux vrais enseignements techniques que nous gardons** :
   - Le décodeur physique PyBullet + anti-boucle yaw-agnostique garantit **`100 %` de validité** ;
   - **Best-of-N arbitré par Gemma 4 31B** apporte un levier massif (`+62,5 pts` de win-rate face au One-Shot).

---

## 5. Pivot discipliné : **BrickFormer 3D** (« l'AlphaFold du LEGO ») & étude de **BrickFlow**

Plutôt que de brûler les **`15,84 $` restants sur RunPod** en RL sur une base à `626–816 ELO`, nous avons pris deux décisions claires :

1. **Architecture maîtresse 100 % spécialisée LEGO — `BrickFormer 3D`** ([brickformer_3d.py](file:///home/florian/dev/lego/projets/brickformer/brickformer_3d.py)) :
   - **Séparer l'imagination 3D du monde** (`Texte/Image → Cible 3D colorée`, par sous-assemblages de 15–50 pièces comme une vraie notice LEGO) **de la sculpture LEGO native** ;
   - **Représentation 3D native inspirée d'AlphaFold** :
     - **Grille 3D 7 canaux (`24³`, voxel fixe = `16 LDU`)** : `cible_occ` (lissée façon maillage organique), `cible_RGB`, `déjà_construit`, **`résidu_manquant (Cible − Construit)`** recalculé en direct à chaque pose, et **`canal_joint`** pour les articulations ;
     - **Contexte 3D de `K = 48` repères rigides `(part, color, x, y, z, rot_24)`** + **biais d'attention 3D pairwise** ;
     - **Les 5 familles d'arêtes BrickNet natives** (`stud`, `hinge`, `ball`, `axle`, `fixed`) + masque `BriConstrain` + validation PyBullet en parallèle (`M = 20` propositions/coup scorées par vraisemblance + gain de couverture du résidu 3D).
   - **Test couperet Gate 1 en cours à `0 $` sur Mac Studio** : `17,94 M` params entraînés 25 min sur `8 895` modèles `15–50` pièces extraits de `sft.npz` (`472` val), évalués visuellement sur **8 cibles 3D fortement lissées (`sigma = 0,95`) jamais vues**.
2. **Cartouche complémentaire identifiée — `kulits/BrickFlow` (NeurIPS 2026, MIT)** :
   - DiT *Flow-Matching* sur les frames 3D `(translation + quaternion)` positionnant jusqu'à `100` pièces simultanément, avec **poids publics pré-entraînés sur 100 millions de modèles** (`pt-l.pt` & `ic-l.pt` conditionné par image DINOv3). Sa seule contrainte est d'exiger la liste des pièces en entrée — combinable en hybride (*prédicteur de sac de pièces + BrickFlow `ic-l.pt`*) selon le verdict de notre Gate 1.

---

## Prochaine étape immédiate

Attendre le verdict visuel et chiffré de **Gate 1 (`BrickFormer 3D` V1)** sur les 8 cibles 3D lissées (en cours sur le Mac Studio, `0 $`) et compléter cette note avec la planche `gate1_sheet.png` + décision Go/No-Go avant toute réouverture de RunPod.
