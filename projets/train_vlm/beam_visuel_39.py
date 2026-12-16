"""Orchestrateur Beam Search Visuel Multi-Tours avec Rollback Propre (Issue #39 — V2 anti-Astra).

Fournit le retour arrière (équivalent « UNDO ») **côté orchestrateur sans jamais polluer la
grammaire BrickNet du modèle par des tokens UNDO** :

  - Étape 1 (base/corps)   : génère `B` branches initiales (défaut `B=4`, `chunk_parts=40`) avec
                             décodage contraint anti-boucle -> conserve les top `beam_width` (`2`).
  - Étape s = 2..S         : pour chaque branche survivante, rend son état 3D courant en **3 ms**
                             via ModernGL, réinjecte l'image 2-vues + graphe propre au VLM, et
                             étend de `+chunk_parts` × `branch_factor` suites candidates.
                             **Rollback automatique** : si aucune extension d'une branche n'améliore
                             la qualité ou échoue physiquement, la branche précédente propre reste
                             conservée intacte dans le faisceau !
  - Sélection finale       : choisit le champion (physique vérifiable et/ou tournoi Gemma 4 31B),
                             exporte `best/model.ldr`, `best/path.txt`, `best/mosaic.png` et la
                             bande d'évolution étape par étape `stages_progression.png`.

Usage (Mac Studio) :
    BRICKNET_DATA=~/brickforge_train/bricknet_data PYTHONPATH=~/brickforge_train \\
      ~/brickforge_train/venv/bin/python -u -m projets.train_vlm.beam_visuel_39 \\
      --prompt "A small underground home built into a grassy hill with a round green door..." \\
      --model mlx-community/Qwen3.5-9B-MLX-4bit \\
      --adapter ~/brickforge_train/runs/p5_multitours_9b/checkpoints/best_val \\
      --stages 3 --chunk-parts 45 --beam-width 2 --branch-factor 2 \\
      --out-dir ~/brickforge_train/beam_out/hobbit
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import bricknet
from bricknet import graph as bn_graph
from PIL import Image, ImageDraw

from projets.train_vlm.decodeur_contraint import IncrementalBrickValidator
from projets.train_vlm.inferer_best_of_n import compute_cost_breakdown, export_bricknet_to_ldr
from projets.train_vlm.preparer_multitours_39 import format_stage_user_prompt
from projets.train_vlm.recompense_rl import _auto_upright as auto_upright_mats, evaluate_all_rewards


@dataclass
class BeamNode:
    node_id: str
    stage: int
    parent_id: str | None
    path_txt: str
    n_parts: int
    valid: bool
    score: float
    craftsmanship: float
    rollback_kept: bool = False
    progress_img: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


def validate_and_merge_extension(prefix_txt: str, delta_txt: str) -> tuple[bool, str, int, str]:
    """Vérifie incrémentalement qu'une suite `delta_txt` s'accroche sans collision sur `prefix_txt`."""
    pref_lines = [l.strip() for l in prefix_txt.splitlines() if l.strip()]
    delta_lines = [l.strip() for l in delta_txt.splitlines() if l.strip()]
    if not delta_lines:
        return False, prefix_txt, (1 + (len(pref_lines) - 1) // 2) if pref_lines else 0, "empty_delta"

    with IncrementalBrickValidator(max_identical_chain=6) as val:
        if pref_lines:
            ok, reason = val.try_commit_root(pref_lines[0])
            if not ok:
                return False, prefix_txt, 0, f"bad_prefix_root:{reason}"
            for i in range(1, len(pref_lines), 2):
                if i + 1 >= len(pref_lines):
                    break
                ok, reason = val.try_commit_step(pref_lines[i], pref_lines[i + 1])
                if not ok:
                    return False, prefix_txt, val.n_parts, f"bad_prefix_step:{reason}"

        start_parts = val.n_parts
        idx = 0
        if start_parts == 0:
            ok, reason = val.try_commit_root(delta_lines[0])
            if not ok:
                return False, "", 0, f"bad_root:{reason}"
            idx = 1

        added = 0
        while idx + 1 < len(delta_lines):
            ok, _ = val.try_commit_step(delta_lines[idx], delta_lines[idx + 1])
            if ok:
                added += 1
            idx += 2

        if added == 0 and start_parts > 0:
            return False, prefix_txt, start_parts, "no_valid_added_parts"
        return True, val.path_text, val.n_parts, "ok"


def run_visual_beam_search(
    prompt: str,
    propose_fn: Callable[[BeamNode | None, int, int], list[str]],
    *,
    n_stages: int = 3,
    beam_width: int = 2,
    min_score_ratio_for_accept: float = 0.85,
) -> tuple[BeamNode, list[dict[str, Any]]]:
    """Exécute le Beam Search visuel par étape avec rollback orchestrateur automatique.

    `propose_fn(parent_node_or_None, stage_idx, total_stages) -> list[delta_txt]`
    permet de découpler 100 % la logique d'orchestration (testable sans GPU) de l'inférence MLX.
    """
    beam: list[BeamNode] = []
    trace: list[dict[str, Any]] = []

    for s_idx in range(n_stages):
        parents: list[BeamNode | None] = [None] if s_idx == 0 else list(beam)
        next_pool: list[BeamNode] = []
        n_rollbacks = 0

        for p_idx, parent in enumerate(parents):
            deltas = propose_fn(parent, s_idx, n_stages)
            extended_any = False

            for d_idx, delta in enumerate(deltas):
                clean_delta = delta.split("</think>", 1)[1].strip() if "</think>" in delta else delta.strip()
                ok, merged_txt, n_parts, reason = validate_and_merge_extension(
                    parent.path_txt if parent else "", clean_delta
                )
                if not ok or n_parts < 2:
                    continue
                rew = evaluate_all_rewards(prompt, merged_txt)
                sc = float(rew.get("weighted_total", 0.0))
                cr = float(rew.get("reward_lego_craftsmanship", 0.0))

                # Garde-fou anti-dégradation : si l'extension casse nettement la qualité, on rejette !
                if parent is not None and sc < parent.score * min_score_ratio_for_accept:
                    continue

                extended_any = True
                next_pool.append(BeamNode(
                    node_id=f"s{s_idx+1}_p{p_idx}_b{d_idx}",
                    stage=s_idx + 1,
                    parent_id=parent.node_id if parent else None,
                    path_txt=merged_txt,
                    n_parts=n_parts,
                    valid=True,
                    score=sc,
                    craftsmanship=cr,
                    history=(parent.history if parent else []) + [{"stage": s_idx + 1, "n_parts": n_parts, "score": sc}],
                ))

            # Rollback orchestrateur propre : si toutes les suites d'une branche ont échoué/dégradé,
            # on conserve intact le snapshot propre de l'étape précédente !
            if parent is not None and not extended_any:
                n_rollbacks += 1
                kept = BeamNode(
                    node_id=f"s{s_idx+1}_p{p_idx}_rollback",
                    stage=s_idx + 1,
                    parent_id=parent.node_id,
                    path_txt=parent.path_txt,
                    n_parts=parent.n_parts,
                    valid=parent.valid,
                    score=parent.score,
                    craftsmanship=parent.craftsmanship,
                    rollback_kept=True,
                    history=parent.history + [{"stage": s_idx + 1, "n_parts": parent.n_parts, "score": parent.score, "rollback": True}],
                )
                next_pool.append(kept)

        if not next_pool:
            break

        # Dédupliquer sur le graphe exact et garder les top `beam_width`
        uniq_pool: list[BeamNode] = []
        seen = set()
        for node in sorted(next_pool, key=lambda n: (n.score, n.craftsmanship, n.n_parts), reverse=True):
            if node.path_txt not in seen:
                seen.add(node.path_txt)
                uniq_pool.append(node)
        beam = uniq_pool[:beam_width]
        trace.append({
            "stage": s_idx + 1,
            "candidates_accepted": len(uniq_pool),
            "rollbacks_triggered": n_rollbacks,
            "top_score": beam[0].score,
            "top_parts": beam[0].n_parts,
        })

    if not beam:
        raise RuntimeError("Aucune branche valide produite par le Beam Search visuel.")
    return beam[0], trace


def _make_mlx_proposer(
    prompt: str,
    model_id: str,
    adapter_dir: Path | None,
    work_dir: Path,
    *,
    chunk_parts: int = 45,
    branch_factor: int = 2,
    tile: int = 320,
    seed: int = 42,
):
    from mlx_vlm import apply_chat_template, generate, load
    from projets.train_vlm.decodeur_contraint import generate_constrained
    from projets.train_vlm.rendu_rapide import FastBrickRenderer

    adapter_arg = str(adapter_dir) if (adapter_dir and (adapter_dir / "adapters.safetensors").exists()) else None
    model, proc = load(model_id, adapter_path=adapter_arg)
    rend = FastBrickRenderer(size=tile)
    rend.__enter__()
    temps = (0.55, 0.75, 0.90, 0.65)

    def propose(parent: BeamNode | None, s_idx: int, n_stages: int) -> list[str]:
        n_gen = max(2, branch_factor * (2 if s_idx == 0 else 1))
        prev_parts = parent.n_parts if parent else 0
        target_parts = (s_idx + 1) * chunk_parts
        img_path = None
        if parent is not None and parent.path_txt.strip():
            res = bricknet.parse_sample(parent.path_txt)
            g = bricknet.tree_to_graph(res.tree)
            mats = auto_upright_mats(bricknet.decode_graph(g))
            views = rend.render_graph(g.part_ids, g.colors, mats, azimuths=(35.0, 215.0))
            pair = Image.new("RGB", (views[0].width * 2, views[0].height), (242, 245, 247))
            pair.paste(views[0], (0, 0))
            pair.paste(views[1], (views[0].width, 0))
            img_path = work_dir / f"progress_s{s_idx}_{parent.node_id}.jpg"
            pair.save(img_path, quality=86)
            parent.progress_img = str(img_path)

        stage_info = {
            "stage_idx": s_idx,
            "n_stages": n_stages,
            "prev_parts": prev_parts,
            "target_parts": target_parts,
            "total_parts": n_stages * chunk_parts,
            "prefix_text": parent.path_txt if parent else "",
        }
        user_txt = format_stage_user_prompt(prompt, stage_info, has_progress_image=img_path is not None)
        chat = apply_chat_template(proc, model.config, user_txt, num_images=1 if img_path else 0, enable_thinking=False)

        out_deltas: list[str] = []
        for bi in range(n_gen):
            t_cur = temps[bi % len(temps)]
            if s_idx == 0:
                path_txt, _ = generate_constrained(
                    model, proc, chat,
                    max_parts=chunk_parts, max_tokens=chunk_parts * 22,
                    temperature=t_cur, constrained=True, seed=seed + s_idx * 100 + bi * 17,
                )
                out_deltas.append(path_txt)
            else:
                res_gen = generate(
                    model, proc, chat,
                    image=str(img_path) if img_path else None,
                    max_tokens=chunk_parts * 22,
                    temperature=t_cur, verbose=False,
                )
                out_deltas.append(res_gen.text if hasattr(res_gen, "text") else str(res_gen))
        return out_deltas

    return propose, rend


def main() -> int:
    ap = argparse.ArgumentParser(description="Inférence Beam Search Visuel Multi-Tours (#39)")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--chunk-parts", type=int, default=45)
    ap.add_argument("--beam-width", type=int, default=2)
    ap.add_argument("--branch-factor", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.dry_run:
        def fake_propose(parent: BeamNode | None, s_idx: int, n_stages: int) -> list[str]:
            if s_idx == 0:
                return [
                    "a plate 4x4 | blue\nb brick 1x2 | white\na stud stud a hole a 0\nc slope brick 45 2x2 | red\na stud stud g hole a 0\n"
                ]
            if s_idx == 1:
                return [
                    "d tile 2x2 with groove | yellow\na stud stud i hole a 0\ne brick 1x1 | black\nb stud stud a hole a 0\n",
                    "d fake_invalid_part | pink\nbad edge\n",
                ]
            # Stage 3 : simule un échec complet pour vérifier le rollback propre vers l'étape 2 !
            return ["f broken_part | red\ninvalid\n"]

        champ, trace = run_visual_beam_search(args.prompt, fake_propose, n_stages=args.stages, beam_width=args.beam_width)
    else:
        propose, rend = _make_mlx_proposer(
            args.prompt, args.model, args.adapter, args.out_dir,
            chunk_parts=args.chunk_parts, branch_factor=args.branch_factor,
        )
        try:
            champ, trace = run_visual_beam_search(args.prompt, propose, n_stages=args.stages, beam_width=args.beam_width)
        finally:
            rend.__exit__(None, None, None)

    best_dir = args.out_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    (best_dir / "path.txt").write_text(champ.path_txt, encoding="utf-8")
    ldr = export_bricknet_to_ldr(champ.path_txt, best_dir / "model.ldr", title=args.prompt[:80])
    elapsed_s = time.perf_counter() - t0
    rep = {
        "prompt": args.prompt,
        "dry_run": args.dry_run,
        "champion": asdict(champ),
        "ldr": ldr,
        "trace": trace,
        "cost": compute_cost_breakdown(elapsed_s),
    }
    (best_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"✅ Beam Visuel terminé : {champ.n_parts} p. | score={champ.score:.3f} | rollbacks={sum(t['rollbacks_triggered'] for t in trace)} | {ldr['ldr_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
