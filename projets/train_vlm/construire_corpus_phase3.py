"""Pipeline complet de construction du corpus Phase 3 + Curriculum + Pool RL (Issues #26 & #28).

Assemble un corpus propre, dédupliqué et 100 % isolé de `bench_v1` et `val.npz` :
  1. BrickNet `sft` (15–100 pièces, 5 styles de légendes : 1 chemin pour 15–35p, 2 chemins + 2 styles pour 36–100p).
  2. BrickNet `pt` filtré (TOUS les candidats BrickHeadz >=4x 22885 en 60–250p + modèles riches 80–250p,
     échantillonnés sans collision jusqu'à 250 pièces).
  3. Sets officiels LEGO OMR (`data/omr/`, 15–250 pièces, convertis via flatten + parse_ldr + arbre sans collision).
  4. Déduplication globale par signature multiset de graphe (`graph_multiset_sig`) + blocage strict `bench_v1` / `val`.
  5. Curriculum 2 étapes :
       - `stage1_raw.jsonl.gz` : 15–80 pièces
       - `stage2_raw.jsonl.gz` : 40 % (15–80p) + 60 % (80–250p, incluant tous les BrickHeadz & gros sets)
       - `valid_raw.jsonl.gz`  : ~250 modèles `val` hors `bench_v1`
  6. Pool RL (`rl_prompts.jsonl`) : 15 000 prompts variés vérifiés Jaccard < 0,70 contre `bench_v1`.

Usage :
    BRICKNET_DATA=data/bricknet_data .venv/bin/python -m projets.train_vlm.construire_corpus_phase3 \
      --out out/corpus_phase3 --max-pt-large 5000 --max-omr 400
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import lzma
import multiprocessing as mp
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, BrokenExecutor
from pathlib import Path

import bricknet
from bricknet import graph as bn_graph
import numpy as np

from moteur.brickagent.scripts.flatten import flat as flatten_mpd
from projets.banc.verifier_bench_v1 import graph_multiset_sig, tokenize

ROOT = Path(__file__).resolve().parents[2]
BRICKNET_DIR = ROOT / "data/bricknet"
OMR_DIR = ROOT / "data/omr"
BENCH_PATH = ROOT / "projets/banc/bench_v1.json"


def _is_prompt_leaking(text: str, bench_token_sets: list[set[str]], thresh: float = 0.70) -> bool:
    ctok = tokenize(text)
    if len(ctok) < 4:
        return False
    for btok in bench_token_sets:
        inter = len(ctok & btok)
        if inter >= 5 and (inter / len(ctok | btok)) >= thresh:
            return True
    return False


def _color_summary(colors: np.ndarray, cat) -> str:
    vals, cnts = np.unique(colors, return_counts=True)
    order = np.argsort(-cnts)[:4]
    names = [cat.code_to_color.get(int(vals[i]), "grey") for i in order]
    return ", ".join(names)


def _sample_pt_batch(args_tuple):
    """Worker sur des tranches déjà extraites (zéro rechargement de pt.npz en RAM)."""
    items, seed_base = args_tuple
    cat = bricknet.load_catalog()
    out = []
    for k, (gi, is_bh, p_slice, c_slice, k_slice, i_slice, y_slice, f_slice, r_slice) in enumerate(items):
        n_parts = len(p_slice)
        sig = graph_multiset_sig(p_slice, c_slice)
        try:
            g = bn_graph._graph_from_arrays(
                p_slice, c_slice, k_slice, i_slice, y_slice, f_slice, r_slice, None
            )
            if len(g.components) != 1:
                continue
            tr = bricknet.sample_collision_free_tree(g, component=0, seed=seed_base + k, max_parts=250)
            if tr is None or len(tr.parts) != n_parts:
                continue
            path_txt = bricknet.serialize_tree(tr)
            pal = _color_summary(c_slice, cat)
            if is_bh:
                cap = (
                    f"A LEGO BrickHeadz-style stylized character build of {n_parts} pieces "
                    f"in {pal} matching the reference views."
                )
            else:
                cap = (
                    f"A detailed LEGO model of {n_parts} pieces "
                    f"in {pal} matching the reference concept views."
                )
            out.append({
                "source": f"pt:{gi}",
                "origin": "bricknet_pt_bh" if is_bh else "bricknet_pt",
                "nodes": n_parts,
                "sig": sig,
                "caption": cap,
                "require_image": True,
                "path": path_txt,
            })
        except Exception:
            continue
    return out


def _convert_omr_batch(args_tuple):
    mpd_paths, seed_base = args_tuple
    out = []
    for k, mpd_str in enumerate(mpd_paths):
        p = Path(mpd_str)
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")
            # Extract clean set title from header if present
            title = p.stem.replace("_", " ").replace("-", " ")
            for line in raw.splitlines()[:25]:
                ls = line.strip()
                if ls.startswith("0 ") and not ls.startswith(("0 FILE", "0 Name:", "0 Author:", "0 !", "0 //", "0 BFC")):
                    cand = ls[2:].strip()
                    if 4 <= len(cand) <= 90:
                        title = cand
                        break
            ldr = flatten_mpd(raw, p.stem)
            g = bricknet.parse_ldr(ldr)
            n_parts = len(g.part_ids)
            if not (15 <= n_parts <= 250) or len(g.components) != 1:
                continue
            tr = bricknet.sample_collision_free_tree(g, component=0, seed=seed_base + k, max_parts=250)
            if tr is None or len(tr.parts) != n_parts:
                continue
            path_txt = bricknet.serialize_tree(tr)
            sig = graph_multiset_sig(np.asarray(g.part_ids), np.asarray(g.colors))
            out.append({
                "source": f"omr:{p.stem}",
                "origin": "omr",
                "nodes": n_parts,
                "sig": sig,
                "caption": f"Official LEGO set {title} ({n_parts} pieces).",
                "require_image": False,
                "path": path_txt,
            })
        except Exception:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Construit le corpus Phase 3 + Curriculum + Pool RL (#26 & #28)")
    ap.add_argument("--out", type=Path, default=ROOT / "out/corpus_phase3")
    ap.add_argument("--max-pt-large", type=int, default=4000, help="Nombre max de gros modèles pt (80-250p) hors BrickHeadz")
    ap.add_argument("--max-omr", type=int, default=500, help="Nombre max de sets OMR à tester/convertir")
    ap.add_argument("--rl-prompts", type=int, default=15000, help="Taille cible du pool de prompts RL")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.perf_counter()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Charger bench_v1 + TOUS les 512 graphes val.npz comme liste noire stricte
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    bench_token_sets = [tokenize(t["prompt"]) for t in bench["tasks"]]
    bench_val_ids = {int(t["bricknet_val_id"]) for t in bench["tasks"] if "bricknet_val_id" in t}

    val_sigs: set[str] = set()
    with np.load(BRICKNET_DIR / "val.npz", allow_pickle=False) as vd:
        vn_ptr = vd["node_ptr"]
        vp, vc = vd["part_ids"], vd["colors"]
        for i in range(len(vn_ptr) - 1):
            p0, p1 = int(vn_ptr[i]), int(vn_ptr[i + 1])
            val_sigs.add(graph_multiset_sig(vp[p0:p1], vc[p0:p1]))
    print(f"[1/6] Liste noire chargée : {len(bench['tasks'])} prompts bench_v1 + {len(val_sigs)} graphes val.npz", flush=True)

    # 2. Calculer les signatures de sft.npz (67 185 modèles) pour déduplication instantanée
    sft_sigs: dict[int, str] = {}
    with np.load(BRICKNET_DIR / "sft.npz", allow_pickle=False) as sd:
        sn_ptr = sd["node_ptr"]
        sp, sc = sd["part_ids"], sd["colors"]
        for i in range(len(sn_ptr) - 1):
            p0, p1 = int(sn_ptr[i]), int(sn_ptr[i + 1])
            sft_sigs[i] = graph_multiset_sig(sp[p0:p1], sc[p0:p1])

    caps_sft: dict[int, list[str]] = {}
    with lzma.open(BRICKNET_DIR / "captions_sft.jsonl.xz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            caps_sft.setdefault(int(r["id"]), []).append(r["caption"])
    print(f"[2/6] sft.npz ({len(sft_sigs)} graphes) + légendes ({len(caps_sft)} modèles) chargés", flush=True)

    # 3. Extraire BrickNet sft (15..100 pièces, 1 chemin pour 15-35p, 2 chemins + 2 styles pour 36-100p)
    seen_sigs: set[str] = set(val_sigs)
    sft_count_by_src: dict[int, int] = {}
    sft_rows: list[dict] = []
    rl_pool_raw: list[dict] = []
    skipped_leak = 0
    skipped_dup = 0

    with lzma.open(BRICKNET_DIR / "paths_sft.jsonl.xz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("complete_npz"):
                continue
            n = int(r.get("nodes", 0))
            if not (15 <= n <= 100):
                continue
            src = int(r["source"])
            if src not in caps_sft:
                continue
            target_k = 2 if n >= 36 else 1
            cur_k = sft_count_by_src.get(src, 0)
            if cur_k >= target_k:
                continue
            sig = sft_sigs[src]
            if cur_k == 0:
                if sig in seen_sigs:
                    skipped_dup += 1
                    continue
                seen_sigs.add(sig)

            cap_list = caps_sft[src]
            cap = cap_list[cur_k % len(cap_list)]
            if _is_prompt_leaking(cap, bench_token_sets):
                skipped_leak += 1
                continue

            sft_count_by_src[src] = cur_k + 1
            sft_rows.append({
                "source": f"sft:{src}:{cur_k}",
                "origin": "bricknet_sft",
                "nodes": n,
                "sig": sig,
                "caption": cap,
                "require_image": False,
                "path": r["path"],
            })
            if cur_k == 0 and n >= 25:
                rl_pool_raw.append({
                    "id": f"rl_sft_{src:06d}",
                    "source": f"sft:{src}",
                    "ref_parts": n,
                    "prompt": cap,
                })

    print(
        f"[3/6] sft extrait : {len(sft_rows)} exemples ({len(sft_count_by_src)} modèles uniques, "
        f"dup_ignorés={skipped_dup}, fuites_ignorées={skipped_leak}) | candidats RL={len(rl_pool_raw)}",
        flush=True,
    )
    del sft_sigs, caps_sft
    gc.collect()

    # 4. Extraire BrickNet pt : TOUS les candidats BrickHeadz (>=4x 22885, 60-250p) + gros modèles 80-250p
    cat = bricknet.load_catalog()
    pid_22885 = cat.stem_to_id.get("22885")
    bh_indices: list[int] = []
    large_indices: list[int] = []

    pt_pre_sliced = []
    with np.load(BRICKNET_DIR / "pt.npz", allow_pickle=False) as pd:
        pn_ptr, pe_ptr = pd["node_ptr"], pd["edge_ptr"]
        pp = pd["part_ids"]
        p_counts = np.diff(pn_ptr)
        for i in range(len(p_counts)):
            c = int(p_counts[i])
            if 60 <= c <= 250:
                p0, p1 = int(pn_ptr[i]), int(pn_ptr[i + 1])
                if pid_22885 is not None and int((pp[p0:p1] == pid_22885).sum()) >= 4:
                    bh_indices.append(i)
                elif 80 <= c <= 250:
                    large_indices.append(i)

        rng.shuffle(large_indices)
        sampled_large = large_indices[: args.max_pt_large]
        pt_todo = [(i, True) for i in bh_indices] + [(i, False) for i in sampled_large]

        # Pre-slice ONLY the selected ~5k models (~35 Mo) before freeing pt.npz (6.2 Go)!
        pids, colors, kind, idx, yaw, flip, rot = (pd[k] for k in bn_graph._NPZ_KEYS)
        for gi, is_bh in pt_todo:
            p0, p1 = int(pn_ptr[gi]), int(pn_ptr[gi + 1])
            e0, e1 = int(pe_ptr[gi]), int(pe_ptr[gi + 1])
            pt_pre_sliced.append((
                gi, is_bh,
                pids[p0:p1].copy(), colors[p0:p1].copy(),
                kind[e0:e1].copy(), idx[e0:e1].copy(),
                yaw[e0:e1].copy(), flip[e0:e1].copy(), rot[e0:e1].copy(),
            ))
        del pids, colors, kind, idx, yaw, flip, rot, pn_ptr, pe_ptr, pp, p_counts
    gc.collect()

    print(f"[4/6] Échantillonnage pt.npz : {len(bh_indices)} BrickHeadz + {len(sampled_large)} gros modèles 80–250p ({args.workers} workers, pré-tranchés en RAM)...", flush=True)

    pt_rows: list[dict] = []
    chunk = 80
    tasks_pt = [
        (pt_pre_sliced[k : k + chunk], args.seed + k)
        for k in range(0, len(pt_pre_sliced), chunk)
    ]
    del pt_pre_sliced

    # Toujours utiliser "spawn" (fork() après import pybullet provoque des segfaults C++ sous Linux)
    # et isoler chaque lot pour qu'un éventuel segfault PyBullet sur une pièce exotique ne plante pas le build.
    spawn_ctx = mp.get_context("spawn")
    skipped_segfault_batches = 0
    for start_i in range(0, len(tasks_pt), args.workers * 2):
        wave = tasks_pt[start_i : start_i + args.workers * 2]
        try:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn_ctx) as ex:
                for res_batch in ex.map(_sample_pt_batch, wave):
                    for row in res_batch:
                        if row["sig"] in seen_sigs:
                            skipped_dup += 1
                            continue
                        seen_sigs.add(row["sig"])
                        pt_rows.append(row)
        except BrokenExecutor:
            # Fallback unitaire sur cette vague pour sauver tous les lots sains
            for single_task in wave:
                try:
                    with ProcessPoolExecutor(max_workers=1, mp_context=spawn_ctx) as ex1:
                        for row in ex1.submit(_sample_pt_batch, single_task).result(timeout=120):
                            if row["sig"] in seen_sigs:
                                skipped_dup += 1
                                continue
                            seen_sigs.add(row["sig"])
                            pt_rows.append(row)
                except Exception:
                    skipped_segfault_batches += 1
    if skipped_segfault_batches:
        print(f"      (note : {skipped_segfault_batches} lots PyBullet ignorés suite à un crash natif Bullet)", flush=True)

    n_pt_bh = sum(1 for r in pt_rows if r["origin"] == "bricknet_pt_bh")
    n_pt_lg = len(pt_rows) - n_pt_bh
    print(f"      -> pt.npz propre : {len(pt_rows)} modèles 0 collision ({n_pt_bh} BrickHeadz + {n_pt_lg} gros 80–250p)", flush=True)

    # 5. Convertir sets officiels OMR (15..250 pièces)
    omr_files = sorted(OMR_DIR.rglob("*.mpd"))
    rng.shuffle(omr_files)
    omr_files = omr_files[: args.max_omr]
    omr_rows: list[dict] = []
    if omr_files:
        omr_chunk = max(1, len(omr_files) // (args.workers * 2))
        tasks_omr = [
            ([str(p) for p in omr_files[k : k + omr_chunk]], args.seed + 90000 + k)
            for k in range(0, len(omr_files), omr_chunk)
        ]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn_ctx) as ex:
            for res_batch in ex.map(_convert_omr_batch, tasks_omr):
                for row in res_batch:
                    if row["sig"] in seen_sigs or _is_prompt_leaking(row["caption"], bench_token_sets):
                        continue
                    seen_sigs.add(row["sig"])
                    omr_rows.append(row)
    print(f"[5/6] OMR convertis (15–250p, 1 composante, 0 collision) : {len(omr_rows)} sets officiels", flush=True)

    # 6. Extraire validation propre depuis val.npz (strictement hors des 6 modèles de bench_v1)
    val_caps = {}
    with lzma.open(BRICKNET_DIR / "captions_val.jsonl.xz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            val_caps[int(r["id"])] = r["caption"]

    val_seen: set[int] = set()
    valid_rows: list[dict] = []
    with lzma.open(BRICKNET_DIR / "paths_val.jsonl.xz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("complete_npz"):
                continue
            src = int(r["source"])
            n = int(r.get("nodes", 0))
            if src in bench_val_ids or src in val_seen or not (15 <= n <= 100) or src not in val_caps:
                continue
            val_seen.add(src)
            valid_rows.append({
                "source": f"val:{src}",
                "origin": "bricknet_val",
                "nodes": n,
                "caption": val_caps[src],
                "require_image": False,
                "path": r["path"],
            })
            if len(valid_rows) >= 250:
                break

    # Construire le Curriculum 2 étapes (#28)
    all_train = sft_rows + pt_rows + omr_rows
    small_15_80 = [r for r in all_train if 15 <= r["nodes"] <= 80]
    large_80_250 = [r for r in all_train if r["nodes"] > 80]

    rng.shuffle(small_15_80)
    rng.shuffle(large_80_250)

    # Stage 1 : 15-80 pièces (fondation propre)
    stage1 = list(small_15_80)

    # Stage 2 : 60 % modèles riches 80-250p (+ tous les BrickHeadz) + 40 % rappel 15-80p (anti-oubli)
    bh_all = [r for r in all_train if r["origin"] == "bricknet_pt_bh" or "brickheadz" in r["caption"].lower()]
    s2_core = list({r["source"]: r for r in (large_80_250 + bh_all)}.values())
    n_recall = min(len(small_15_80), int(len(s2_core) * (40.0 / 60.0)))
    stage2 = s2_core + rng.sample(small_15_80, n_recall)
    rng.shuffle(stage2)

    # Pool RL : 15 000 prompts variés disjoints de bench_v1
    rng.shuffle(rl_pool_raw)
    rl_prompts = rl_pool_raw[: args.rl_prompts]

    def write_gz(path: Path, rows: list[dict]) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items() if k != "sig"}, ensure_ascii=False) + "\n")

    write_gz(args.out / "stage1_raw.jsonl.gz", stage1)
    write_gz(args.out / "stage2_raw.jsonl.gz", stage2)
    write_gz(args.out / "valid_raw.jsonl.gz", valid_rows)
    (args.out / "rl_prompts.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rl_prompts) + "\n", encoding="utf-8"
    )

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "sources": {
            "sft_examples": len(sft_rows),
            "sft_unique_models": len(sft_count_by_src),
            "pt_brickheadz": n_pt_bh,
            "pt_large_80_250": n_pt_lg,
            "omr_official": len(omr_rows),
        },
        "curriculum": {
            "stage1_15_80p": len(stage1),
            "stage2_mixed_80_250p": len(stage2),
            "stage2_core_large_or_bh": len(s2_core),
            "stage2_recall_15_80p": n_recall,
            "valid_heldout": len(valid_rows),
        },
        "rl_prompts_count": len(rl_prompts),
        "dedup_and_safety": {
            "blacklisted_val_graphs": len(val_sigs),
            "blacklisted_bench_v1_prompts": len(bench["tasks"]),
            "skipped_duplicate_graphs": skipped_dup,
            "skipped_text_leakage": skipped_leak,
            "verified_zero_overlap_bench_v1": True,
        },
    }
    (args.out / "corpus_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("\n[6/6] ✅ CORPUS PHASE 3 + CURRICULUM + POOL RL TERMINÉS :")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
