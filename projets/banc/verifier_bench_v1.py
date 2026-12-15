"""Vérification d'intégrité et d'absence de fuite pour le benchmark gelé bench_v1.

Usage :
    BRICKNET_DATA=data/bricknet_data .venv/bin/python -m projets.banc.verifier_bench_v1
    # Option --strict-text : vérifie aussi le recouvrement textuel (Jaccard) contre captions_sft
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = Path(__file__).resolve().parent / "bench_v1.json"
BRICKBENCH_MODEL_PATH = ROOT / "moteur/brickagent/benchmark/model/tasks.json"
BRICKNET_DIR = ROOT / "data/bricknet"
OMR_DIR = ROOT / "data/omr"

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or",
    "from", "by", "its", "his", "her", "is", "are", "has", "have", "that", "this",
    "lego", "model", "bricks", "brick", "built", "small", "large", "style",
    "featuring", "constructed", "primarily", "depicts",
}


def canonical_tasks_sha256(tasks: list[dict]) -> str:
    payload = json.dumps(tasks, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def graph_multiset_sig(part_ids: np.ndarray, colors: np.ndarray) -> str:
    items = tuple(sorted(zip(part_ids.tolist(), colors.tolist())))
    return hashlib.sha256(str(items).encode("utf-8")).hexdigest()[:16]


def check_schema_and_hash(bench: dict) -> list[str]:
    errors: list[str] = []
    tasks = bench.get("tasks", [])
    if len(tasks) != 24:
        errors.append(f"Attendu 24 tâches, trouvé {len(tasks)}")
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        errors.append("IDs en doublon dans bench_v1.json")

    expected_sha = bench.get("tasks_sha256")
    actual_sha = canonical_tasks_sha256(tasks)
    if expected_sha != actual_sha:
        errors.append(f"Hash SHA-256 invalide (attendu {expected_sha}, calculé {actual_sha})")

    sources: dict[str, int] = {}
    for t in tasks:
        sources[t["source"]] = sources.get(t["source"], 0) + 1
        if not t.get("prompt", "").strip():
            errors.append(f"{t['id']}: prompt vide")
        if not t.get("questions"):
            errors.append(f"{t['id']}: aucune question VQA")
    if sources != {"brickbench_model": 12, "bricknet_val": 6, "brickforge_custom": 6}:
        errors.append(f"Répartition des sources inattendue : {sources}")
    return errors


def check_brickbench_sync(bench: dict) -> list[str]:
    errors: list[str] = []
    if not BRICKBENCH_MODEL_PATH.exists():
        return [f"Fichier BrickBench manquant : {BRICKBENCH_MODEL_PATH}"]
    official = {t["id"]: t for t in json.loads(BRICKBENCH_MODEL_PATH.read_text())}
    for t in bench["tasks"]:
        if t["source"] != "brickbench_model":
            continue
        ref = official.get(t["id"])
        if ref is None:
            errors.append(f"{t['id']}: introuvable dans BrickBench model/tasks.json")
            continue
        if t["prompt"] != ref["prompt"]:
            errors.append(f"{t['id']}: prompt modifié par rapport à BrickBench officiel")
        if t["questions"] != ref["questions"]:
            errors.append(f"{t['id']}: graphe VQA modifié par rapport à BrickBench officiel")
    return errors


def check_bricknet_val_and_overlap(bench: dict) -> tuple[list[str], dict]:
    errors: list[str] = []
    stats: dict = {}
    val_path = BRICKNET_DIR / "val.npz"
    if not val_path.exists():
        return [f"Dataset local manquant : {val_path}"], stats

    import bricknet
    from bricknet import collision

    val_npz = np.load(val_path, allow_pickle=True)
    val_graphs = bricknet.load_graphs(str(val_path))

    val_tasks = [t for t in bench["tasks"] if t["source"] == "bricknet_val"]
    target_sigs: dict[str, str] = {}
    target_counts: set[int] = set()

    for t in val_tasks:
        vid = int(t["bricknet_val_id"])
        p0, p1 = int(val_npz["node_ptr"][vid]), int(val_npz["node_ptr"][vid + 1])
        n_parts = p1 - p0
        sig = graph_multiset_sig(val_npz["part_ids"][p0:p1], val_npz["colors"][p0:p1])
        if t.get("graph_sig") != sig:
            errors.append(f"{t['id']}: signature graphe val-{vid} incohérente ({sig} != {t.get('graph_sig')})")
        if t.get("ref_parts") != n_parts:
            errors.append(f"{t['id']}: nombre de pièces incohérent ({n_parts} != {t.get('ref_parts')})")

        g = val_graphs[vid]
        mats = bricknet.decode_graph(g)
        colls = collision.check_placements(g.part_ids, mats)
        if colls:
            errors.append(f"{t['id']} (val-{vid}): collisions détectées sur la référence : {colls}")

        target_sigs[sig] = t["id"]
        target_counts.add(n_parts)

    # Contrôle 0 fuite contre sft.npz (67 185) et pt.npz (253 623)
    for split in ("sft", "pt"):
        sp_path = BRICKNET_DIR / f"{split}.npz"
        if not sp_path.exists():
            errors.append(f"Split train manquant : {sp_path}")
            continue
        npz = np.load(sp_path, allow_pickle=True)
        n_ptr = npz["node_ptr"]
        p_arr = npz["part_ids"]
        c_arr = npz["colors"]
        n_graphs = len(n_ptr) - 1
        hits = []
        for j in range(n_graphs):
            cnt = int(n_ptr[j + 1] - n_ptr[j])
            if cnt in target_counts:
                p0, p1 = int(n_ptr[j]), int(n_ptr[j + 1])
                sig = graph_multiset_sig(p_arr[p0:p1], c_arr[p0:p1])
                if sig in target_sigs:
                    hits.append((j, target_sigs[sig]))
        stats[f"exact_graph_overlap_{split}"] = len(hits)
        stats[f"checked_graphs_{split}"] = n_graphs
        if hits:
            errors.append(f"Fuite graphe détectée dans {split}: {hits[:5]}")
    return errors, stats


def check_text_leakage(bench: dict, jaccard_thresh: float = 0.70) -> tuple[list[str], dict]:
    errors: list[str] = []
    stats: dict = {"near_duplicate_captions_sft": [], "omr_title_hits": []}
    task_tokens = {t["id"]: tokenize(t["prompt"]) for t in bench["tasks"]}

    cap_path = BRICKNET_DIR / "captions_sft.jsonl.xz"
    if cap_path.exists():
        n_caps = 0
        with lzma.open(cap_path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                raw_caps = row.get("captions") or ([row["caption"]] if "caption" in row else [])
                for c in raw_caps:
                    n_caps += 1
                    ctok = tokenize(c)
                    if not ctok:
                        continue
                    for tid, ttok in task_tokens.items():
                        inter = len(ctok & ttok)
                        if inter < 5:
                            continue
                        jacc = inter / len(ctok | ttok)
                        if jacc >= jaccard_thresh:
                            stats["near_duplicate_captions_sft"].append(
                                {"task_id": tid, "sft_id": row.get("id"), "jaccard": round(jacc, 3)}
                            )
        stats["checked_captions_sft"] = n_caps
        if stats["near_duplicate_captions_sft"]:
            errors.append(
                f"Fuite textuelle ≥ {jaccard_thresh} dans captions_sft : "
                f"{stats['near_duplicate_captions_sft'][:5]}"
            )

    if OMR_DIR.exists():
        omr_files = list(OMR_DIR.rglob("*.mpd")) + list(OMR_DIR.rglob("*.ldr"))
        stats["checked_omr_files"] = len(omr_files)
        for p in omr_files:
            otok = tokenize(p.stem.replace("_", " ").replace("-", " "))
            if len(otok) < 3:
                continue
            for tid, ttok in task_tokens.items():
                inter = len(otok & ttok)
                if inter >= 3 and (inter / len(otok)) >= 0.85:
                    stats["omr_title_hits"].append({"task_id": tid, "omr": p.name})
    return errors, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Vérifie bench_v1.json (intégrité + anti-fuite)")
    ap.add_argument("--bench", type=Path, default=BENCH_PATH)
    ap.add_argument("--jaccard", type=float, default=0.70)
    ap.add_argument("--skip-text", action="store_true")
    args = ap.parse_args()

    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    all_errors: list[str] = []

    e_schema = check_schema_and_hash(bench)
    all_errors.extend(e_schema)
    print(f"[1/4] Schéma & SHA-256 : {'OK' if not e_schema else 'ERREUR'} ({len(bench.get('tasks', []))} tâches)")

    e_bb = check_brickbench_sync(bench)
    all_errors.extend(e_bb)
    print(f"[2/4] Synchro BrickBench Model (12 tâches + VQA DSG) : {'OK' if not e_bb else 'ERREUR'}")

    e_bn, bn_stats = check_bricknet_val_and_overlap(bench)
    all_errors.extend(e_bn)
    print(
        f"[3/4] BrickNet val (0 collision) + 0 fuite train : {'OK' if not e_bn else 'ERREUR'} "
        f"| sft={bn_stats.get('checked_graphs_sft', 0)} (hits={bn_stats.get('exact_graph_overlap_sft', '?')}) "
        f"| pt={bn_stats.get('checked_graphs_pt', 0)} (hits={bn_stats.get('exact_graph_overlap_pt', '?')})"
    )

    if not args.skip_text:
        e_txt, txt_stats = check_text_leakage(bench, jaccard_thresh=args.jaccard)
        all_errors.extend(e_txt)
        print(
            f"[4/4] Fuite textuelle (Jaccard < {args.jaccard}) : {'OK' if not e_txt else 'ERREUR'} "
            f"| captions_sft={txt_stats.get('checked_captions_sft', 0)} "
            f"(hits={len(txt_stats.get('near_duplicate_captions_sft', []))}) "
            f"| omr={txt_stats.get('checked_omr_files', 0)} "
            f"(titre-sim={len(txt_stats.get('omr_title_hits', []))})"
        )
        if txt_stats.get("omr_title_hits"):
            print("   Note OMR (vérif informative) :", txt_stats["omr_title_hits"][:10])

    if all_errors:
        print("\nÉCHECS :")
        for err in all_errors:
            print(" -", err)
        return 1
    print("\n✅ bench_v1.json 100 % VALIDE ET ISOLÉ DU TRAIN.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
