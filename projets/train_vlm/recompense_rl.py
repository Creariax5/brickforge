"""Suite de récompenses RL 100 % vérifiables et inhackables pour GRPO MLX-VLM (Issue #31).

Suite au résultat `#21` (NO-GO sur les scorers visuels zero-shot inversés), cette suite
GRPO optimise uniquement des signaux physiques, géométriques et structurels 100 % vérifiables
en <15 ms/modèle (en attendant un éventuel Reward Model pairwise distillé sur Gemma 4 31B) :

  1. `reward_syntax_and_length` : grammaire BrickNet exacte + nombre de pièces pertinent.
  2. `reward_zero_collision`    : 0 collision PyBullet (avec crédit partiel sur le préfixe propre).
  3. `reward_gravity_stability` : stabilité statique (projection du centre de masse dans l'emprise au sol).
  4. `reward_lego_craftsmanship`: anti-tour répétitive (diversité pièces, branchement 3D, ratio d'aspect,
                                  finitions slopes/tiles/curved/rotules, palette de couleurs cohérente).
  5. `reward_prompt_colors`     : présence effective des couleurs demandées dans le prompt.

Chaque fonction respecte exactement l'interface `mlx_vlm.trainer.vlm.grpo.rewards` :
    fn(*, prompts, completions, answer=None, types=None, metadata=None, **kwargs) -> list[float]
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any

import bricknet
from bricknet import collision as bn_col, graph as bn_graph, score as bn_score
import numpy as np


_FINISHING_KEYWORDS = (
    "slope", "tile", "wedge", "curved", "round", "arch", "cone", "dish",
    "hinge", "ball", "bracket", "snot", "modified", "windscreen", "wheel",
)

# Familles de couleurs normalisées (mot-clé prompt -> noms LDraw BrickNet acceptés)
_COLOR_FAMILIES: dict[str, tuple[str, ...]] = {
    "red": ("red", "dark red", "bright red"),
    "blue": ("blue", "dark blue", "medium blue", "bright light blue", "light blue", "sand blue", "azure", "dark azure", "medium azure"),
    "green": ("green", "dark green", "bright green", "lime", "olive green", "sand green", "medium green", "spring yellowish green"),
    "yellow": ("yellow", "bright light yellow", "bright light orange", "pearl gold"),
    "orange": ("orange", "dark orange", "bright light orange", "medium dark flesh"),
    "white": ("white", "very light bluish grey"),
    "black": ("black",),
    "grey": ("light bluish grey", "dark bluish grey", "light grey", "dark grey", "flat silver", "pearl dark grey"),
    "gray": ("light bluish grey", "dark bluish grey", "light grey", "dark grey", "flat silver", "pearl dark grey"),
    "brown": ("reddish brown", "dark brown", "brown", "dark orange", "medium nougat"),
    "tan": ("tan", "dark tan", "sand yellow"),
    "purple": ("purple", "dark purple", "magenta", "lavender", "sand purple"),
    "pink": ("pink", "bright pink", "dark pink", "magenta"),
    "gold": ("pearl gold", "chrome gold", "yellow", "bright light orange"),
    "silver": ("flat silver", "light bluish grey", "chrome silver"),
    "turquoise": ("dark turquoise", "light turquoise", "medium azure", "dark azure"),
}


def _strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _auto_upright(mats: list[np.ndarray]) -> list[np.ndarray]:
    if not mats:
        return mats
    y_axes = np.array([m[:3, 1] for m in mats], dtype=np.float64)
    dom = int(np.argmax(np.abs(y_axes).sum(axis=0)))
    if dom == 1:
        if y_axes[:, 1].sum() < 0:
            R = np.diag([1.0, -1.0, -1.0, 1.0])
            return [R @ m for m in mats]
        return mats
    if dom == 0:
        sgn = 1.0 if y_axes[:, 0].sum() >= 0 else -1.0
        R = np.array([[0.0, -sgn, 0.0, 0.0], [sgn, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        return [R @ m for m in mats]
    sgn = 1.0 if y_axes[:, 2].sum() >= 0 else -1.0
    R = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, sgn, 0.0], [0.0, -sgn, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return [R @ m for m in mats]


@lru_cache(maxsize=256)
def _analyze_completion(completion: str) -> dict[str, Any]:
    """Parse, vérifie les collisions et extrait la géométrie 3D une seule fois par complétion (LRU)."""
    clean = _strip_thinking(completion)
    if not clean:
        return {"ok_parse": False, "n_actions": 0, "n_valid": 0}

    lines = [l for l in clean.splitlines() if l.strip()]
    n_actions = max(1, (len(lines) + 1) // 2)
    res = bricknet.parse_sample(clean + "\n")
    tree = res.tree
    n_valid = len(tree.parts)
    ok_parse = (res.error is None) and (n_valid >= 2)

    info: dict[str, Any] = {
        "ok_parse": ok_parse,
        "error": res.error,
        "n_actions": n_actions,
        "n_valid": n_valid,
        "tree": tree,
        "collisions": None,
        "clean_prefix": 0,
        "mats": None,
        "bbox_extents": None,
        "stability_score": 0.0,
    }
    if n_valid < 2:
        return info

    g = bn_graph.tree_to_graph(tree)
    mats = bn_graph.decode_graph(g)
    fixed_parents = bn_score._fixed_parents(tree)
    part_ids = [p.part_id for p in tree.parts]
    colls = bn_col.check_placements(part_ids, mats, fixed_parents)
    pref = bn_col.first_collision(part_ids, mats, fixed_parents)
    info["collisions"] = colls if colls is not None else []
    info["clean_prefix"] = pref if pref is not None else n_valid

    # Géométrie 3D réorientée (LDraw Y-down -> plus grand Y = le plus bas au sol)
    up_mats = _auto_upright(mats)
    info["mats"] = up_mats
    centers = []
    lo_all, hi_all = [], []
    for pid, m in zip(part_ids, up_mats):
        try:
            llo, lhi = bn_col._bounds(int(pid))
            wlo, whi = bn_col._world_aabb(llo, lhi, m)
        except FileNotFoundError:
            pos = m[:3, 3]
            wlo, whi = tuple(pos - 10.0), tuple(pos + 10.0)
        lo_all.append(wlo)
        hi_all.append(whi)
        centers.append(0.5 * (np.asarray(wlo) + np.asarray(whi)))

    lo_arr = np.asarray(lo_all, dtype=np.float64)
    hi_arr = np.asarray(hi_all, dtype=np.float64)
    centers_arr = np.asarray(centers, dtype=np.float64)

    g_lo = lo_arr.min(axis=0)
    g_hi = hi_arr.max(axis=0)
    extents = np.maximum(g_hi - g_lo, 1.0)
    info["bbox_extents"] = extents

    # Stabilité statique : en LDraw Y-down, le sol est à max(hi_arr[:, 1])
    ground_y = float(hi_arr[:, 1].max())
    # Pièces touchant ou quasi-touchant le sol (marge 12 LDU = 1,5 plaque)
    foot_mask = hi_arr[:, 1] >= (ground_y - 12.0)
    com_x, com_z = float(centers_arr[:, 0].mean()), float(centers_arr[:, 2].mean())
    fx_lo, fx_hi = float(lo_arr[foot_mask, 0].min()), float(hi_arr[foot_mask, 0].max())
    fz_lo, fz_hi = float(lo_arr[foot_mask, 2].min()), float(hi_arr[foot_mask, 2].max())

    # Distance du centre de masse hors de la boîte d'appui au sol (0 = parfaitement centré)
    dx_out = max(0.0, fx_lo - com_x, com_x - fx_hi)
    dz_out = max(0.0, fz_lo - com_z, com_z - fz_hi)
    out_dist = math.hypot(dx_out, dz_out)
    # Pénaliser aussi une base microscopique par rapport à la hauteur (tour instable)
    foot_span = max(min(fx_hi - fx_lo, fz_hi - fz_lo), 1.0)
    height = float(extents[1])
    slenderness = height / foot_span  # > 5 = tour très instable

    stab_com = math.exp(-out_dist / 20.0)
    stab_base = 1.0 if slenderness <= 3.5 else math.exp(-(slenderness - 3.5) / 3.0)
    # Produit physique : un poteau aiguille 1x1x72 (stab_base ~ 0) ne peut plus tricher à 0,65 !
    info["stability_score"] = round(float(stab_com * stab_base), 4)
    return info


def reward_syntax_and_length(*, prompts, completions, **kwargs) -> list[float]:
    scores = []
    for comp in completions:
        info = _analyze_completion(comp)
        n_act = info["n_actions"]
        n_val = info["n_valid"]
        if n_act == 0 or n_val < 2:
            scores.append(0.0)
            continue
        parse_frac = min(1.0, n_val / max(n_act, 1))
        exact_bonus = 0.35 if info["ok_parse"] else 0.0
        # Anti-hack : récompense la diversité réelle (pièces distinctes), jamais le spam de 70× la même brique !
        n_uniq = len({p.part_id for p in info["tree"].parts})
        uniq_score = min(1.0, n_uniq / 6.0)
        scores.append(round(float(0.55 * parse_frac + 0.10 * uniq_score + exact_bonus), 4))
    return scores


def reward_zero_collision(*, prompts, completions, **kwargs) -> list[float]:
    scores = []
    for comp in completions:
        info = _analyze_completion(comp)
        n_val = info["n_valid"]
        if n_val < 2:
            scores.append(0.0)
            continue
        colls = info["collisions"]
        if colls is None:
            scores.append(0.0)
            continue
        if len(colls) == 0:
            scores.append(1.0)
        else:
            pref_frac = info["clean_prefix"] / max(n_val, 1)
            coll_free_frac = max(0.0, 1.0 - len(colls) / max(n_val, 1))
            scores.append(round(float(0.40 * pref_frac + 0.35 * coll_free_frac), 4))
    return scores


def reward_gravity_stability(*, prompts, completions, **kwargs) -> list[float]:
    scores = []
    for comp in completions:
        info = _analyze_completion(comp)
        if info["n_valid"] < 3:
            scores.append(0.0)
            continue
        scores.append(float(info["stability_score"]))
    return scores


def reward_lego_craftsmanship(*, prompts, completions, **kwargs) -> list[float]:
    """Récompense la vraie qualité de construction LEGO et détruit les boucles de tours répétitives."""
    cat = bricknet.load_catalog()
    scores = []
    for comp in completions:
        info = _analyze_completion(comp)
        n_val = info["n_valid"]
        if n_val < 4 or info["bbox_extents"] is None:
            scores.append(0.0)
            continue

        tree = info["tree"]
        part_ids = [p.part_id for p in tree.parts]
        colors = [p.color for p in tree.parts]
        edges = tree.edges

        # 1. Diversité de pièces (une tour de 35× la même brique obtient ~0.05!)
        n_uniq_parts = len(set(part_ids))
        part_div = min(1.0, n_uniq_parts / min(max(n_val * 0.45, 4.0), 16.0))
        # Pénalité sévère si une seule pièce représente > 65 % du modèle
        top_part_share = Counter(part_ids).most_common(1)[0][1] / n_val
        anti_mono_part = 1.0 if top_part_share <= 0.40 else max(0.0, 1.0 - (top_part_share - 0.40) / 0.50)

        # 2. Anti-chaîne linéaire (pénalise a->b->c->d monotone sans branchement)
        if edges:
            chain_edges = sum(1 for i, e in enumerate(edges) if e.parent == i)
            chain_frac = chain_edges / len(edges)
            # Les vrais LEGO ont en général 25–70 % d'arêtes vers le prédécesseur immédiat, pas 97 %!
            branch_score = 1.0 if chain_frac <= 0.72 else max(0.0, 1.0 - (chain_frac - 0.72) / 0.28)
        else:
            branch_score = 0.0

        # 3. Ratio d'aspect 3D équilibré (évite les aiguilles 1x1x35)
        ext = np.sort(info["bbox_extents"])  # [min, mid, max]
        aspect_min = float(ext[0] / ext[2])
        aspect_mid = float(ext[1] / ext[2])
        shape_3d = min(1.0, aspect_min / 0.22) * 0.5 + min(1.0, aspect_mid / 0.42) * 0.5

        # 4. Finitions LEGO (slopes, tiles, wedges, curved, round, hinges, ball joints)
        n_finish = sum(
            1 for pid in part_ids
            if any(kw in cat.id_to_name[pid].lower() for kw in _FINISHING_KEYWORDS)
        )
        finish_score = min(1.0, (n_finish / n_val) / 0.25)

        # 5. Palette de couleurs cohérente (idéal : 2 à 7 couleurs)
        n_cols = len(set(colors))
        if n_cols <= 1:
            col_score = 0.25
        elif 2 <= n_cols <= 7:
            col_score = 1.0
        else:
            col_score = max(0.3, 1.0 - (n_cols - 7) * 0.1)

        total = (
            0.25 * part_div
            + 0.20 * anti_mono_part
            + 0.20 * branch_score
            + 0.15 * shape_3d
            + 0.10 * finish_score
            + 0.10 * col_score
        )
        scores.append(round(float(total), 4))
    return scores


def reward_prompt_colors(*, prompts, completions, **kwargs) -> list[float]:
    """Vérifie que les couleurs mentionnées explicitement dans le prompt apparaissent dans le modèle."""
    cat = bricknet.load_catalog()
    scores = []
    for prompt, comp in zip(prompts, completions):
        info = _analyze_completion(comp)
        if info["n_valid"] < 2:
            scores.append(0.0)
            continue
        p_low = str(prompt).lower()
        words = set(re.findall(r"[a-z]+", p_low))
        asked = [c for c in _COLOR_FAMILIES if c in words]
        if not asked:
            scores.append(0.5)  # Neutre si aucune couleur demandée
            continue

        parts = info["tree"].parts
        n_parts = len(parts)
        min_count = max(1, math.ceil(0.05 * n_parts)) if n_parts >= 20 else 1
        color_counts = Counter(cat.code_to_color.get(p.color, "").lower() for p in parts)
        hits = 0
        for fam in asked:
            accepted = _COLOR_FAMILIES[fam]
            fam_parts = sum(cnt for cname, cnt in color_counts.items() if any(a in cname for a in accepted))
            if fam_parts >= min_count:
                hits += 1
        scores.append(round(float(hits / len(asked)), 4))
    return scores


GRPO_REWARD_FUNCS = [
    reward_syntax_and_length,
    reward_zero_collision,
    reward_gravity_stability,
    reward_lego_craftsmanship,
    reward_prompt_colors,
]

GRPO_REWARD_WEIGHTS = [
    0.15,  # syntaxe exacte & diversité minimale (sans biais de longueur brute)
    0.30,  # zéro collision PyBullet
    0.15,  # stabilité physique multiplicative (anti-poteau)
    0.35,  # anti-tour / diversité / finitions LEGO (88,9 % accord Gemma)
    0.05,  # respect des couleurs du prompt (>= 5 % des pièces)
]


def evaluate_all_rewards(prompt: str, completion: str) -> dict[str, float]:
    out = {}
    total = 0.0
    for fn, w in zip(GRPO_REWARD_FUNCS, GRPO_REWARD_WEIGHTS):
        val = float(fn(prompts=[prompt], completions=[completion])[0])
        out[fn.__name__] = val
        total += w * val
    out["weighted_total"] = round(total, 4)
    return out
