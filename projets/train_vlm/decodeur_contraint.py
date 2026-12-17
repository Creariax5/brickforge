"""Décodeur contraint physique incrémental pour graphes BrickNet sous MLX-VLM (Issue #19).

Deux briques composables :
  1. IncrementalBrickValidator : valide chaque pièce et arête en <0,5 ms via
     la grammaire BrickNet (parse_node / parse_edge) + CollisionScene (PyBullet).
     Inclut une réparation légère de yaw / connecteur sur la même porteuse.
  2. generate_constrained : pilote un VLM MLX (ex. Qwen3.5-4B-MLX-4bit) avec
     snapshot/rollback O(1) du cache hybride (ArraysCache + KVCache, ~0,03 ms)
     pour rejeter et ré-échantillonner à la volée toute pose invalide ou en collision.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import bricknet
from bricknet import collision, graph as bn_graph, tree as bn_tree
from bricknet.core import (
    AxleEdge,
    BallEdge,
    Edge,
    FixedEdge,
    HingeEdge,
    Part,
    StudEdge,
    Tree,
)


@dataclass
class StepStats:
    n_parts: int = 0
    accepted_first_try: int = 0
    first_try_collisions: int = 0
    rejected_node_syntax: int = 0
    rejected_edge_syntax: int = 0
    rejected_collision: int = 0
    rejected_duplicate: int = 0
    rejected_loop: int = 0
    repaired_edges: int = 0
    backtrack_aborts: int = 0
    physics_ms: float = 0.0
    rollback_ms: float = 0.0
    prefill_ms: float = 0.0
    total_ms: float = 0.0
    accepted_tokens: int = 0
    generated_tokens: int = 0
    stop_reason: str = "eos"


class IncrementalBrickValidator:
    """Validateur physique et grammatical incrémental pour séquences texte BrickNet."""

    def __init__(self, tau: float | None = None, max_identical_chain: int | None = 6):
        self.catalog = bn_tree.load_catalog()
        self.scene = collision.CollisionScene(tau=tau)
        self.max_identical_chain = max_identical_chain
        self.parts: list[Part] = []
        self.edges: list[Edge] = []
        self.mats: list[np.ndarray] = []
        self.lines: list[str] = []
        self._placed_keys: set[tuple[int, bytes]] = set()
        self._step_sigs: list[tuple[int, int, int, str]] = []
        self.physics_ms: float = 0.0

    def close(self) -> None:
        self.scene.close()

    def __enter__(self) -> "IncrementalBrickValidator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def n_parts(self) -> int:
        return len(self.parts)

    @property
    def next_id(self) -> str:
        return bn_tree.i2id(len(self.parts))

    @property
    def path_text(self) -> str:
        return "\n".join(self.lines) + ("\n" if self.lines else "")

    def to_tree(self) -> Tree:
        return Tree(parts=list(self.parts), edges=list(self.edges))

    def _compute_child_mat(self, edge: Edge, child_part_id: int) -> np.ndarray:
        parent_idx = edge.parent
        child_idx = len(self.parts)
        parent_pid = self.parts[parent_idx].part_id
        raw = bn_graph._tree_edge_row(edge, parent_idx, child_idx, parent_pid, child_part_id)
        row = np.array([raw], dtype=bn_graph._EDGE_DT)[0]
        a_idx = int(row["a"])
        a_pid = parent_pid if a_idx == parent_idx else child_part_id
        b_pid = child_part_id if a_idx == parent_idx else parent_pid
        M = bn_graph._edge_matrix(row, a_pid, b_pid)
        fwd = a_idx == parent_idx
        return self.mats[parent_idx] @ (M if fwd else np.linalg.inv(M))

    def _check_pose(self, part_id: int, mat: np.ndarray, edge: Edge | None) -> tuple[bool, str]:
        t0 = time.perf_counter()
        mat = np.asarray(mat, dtype=np.float64)
        # Quantize pose key slightly (1e-3 LDU) to catch duplicate placements cleanly
        key = (part_id, np.round(mat, 3).tobytes())
        if key in self._placed_keys:
            self.physics_ms += (time.perf_counter() - t0) * 1000.0
            return False, "duplicate"
        exclude = edge.parent if isinstance(edge, FixedEdge) else -1
        hits = self.scene.check(part_id, mat, exclude=exclude, first_only=True)
        self.physics_ms += (time.perf_counter() - t0) * 1000.0
        if hits:
            return False, "collision"
        return True, "ok"

    def parse_node_line(self, line: str) -> tuple[Part | None, str]:
        t0 = time.perf_counter()
        try:
            part = bn_tree.parse_node(line.strip(), self.catalog)
            self.physics_ms += (time.perf_counter() - t0) * 1000.0
            return part, "ok"
        except bn_tree.ParseError as exc:
            self.physics_ms += (time.perf_counter() - t0) * 1000.0
            return None, f"node_syntax:{exc}"

    def try_commit_root(self, node_line: str) -> tuple[bool, str]:
        if self.parts:
            return False, "root_already_set"
        part, reason = self.parse_node_line(node_line)
        if part is None:
            return False, reason
        mat = np.eye(4, dtype=np.float64)
        ok, p_reason = self._check_pose(part.part_id, mat, None)
        if not ok:
            return False, p_reason
        self.parts.append(part)
        self.mats.append(mat)
        self.scene.add(part.part_id, mat)
        self._placed_keys.add((part.part_id, np.round(mat, 3).tobytes()))
        self.lines.append(f"{bn_tree.i2id(0)} {self.catalog.id_to_name[part.part_id]} | {self.catalog.code_to_color[part.color]}")
        return True, "ok"

    def try_commit_step(self, node_line: str, edge_line: str, part: Part | None = None) -> tuple[bool, str]:
        if not self.parts:
            return False, "missing_root"
        if part is None:
            part, reason = self.parse_node_line(node_line)
            if part is None:
                return False, reason
        t0 = time.perf_counter()
        try:
            edge = bn_tree.parse_edge(edge_line.strip(), self.parts, part.part_id, self.catalog)
        except bn_tree.ParseError as exc:
            self.physics_ms += (time.perf_counter() - t0) * 1000.0
            return False, f"edge_syntax:{exc}"
        try:
            child_mat = self._compute_child_mat(edge, part.part_id)
        except Exception as exc:
            self.physics_ms += (time.perf_counter() - t0) * 1000.0
            return False, f"edge_math:{exc}"
        self.physics_ms += (time.perf_counter() - t0) * 1000.0

        ok, p_reason = self._check_pose(part.part_id, child_mat, edge)
        if not ok:
            return False, p_reason

        # Garde-fou anti-boucle dégénérée (période 1 : tours X->X->X même si yaw/couleur varie,
        # période 2 : échelles X->Y->X->Y, période 3 : spirales répétitives)
        parts_tokens = edge_line.strip().split()
        # Retire l'ID du parent (tok 0) et le yaw/angle terminal numérique qui contournait le filtre
        # sur les briques 1x1 / rondes (0/90/180/270° aléatoires -> 0 % faux positifs sur 100 MOCs réels)
        if len(parts_tokens) >= 3 and parts_tokens[-1].lstrip("-").isdigit():
            edge_body_noyaw = " ".join(parts_tokens[1:-1])
        else:
            edge_body_noyaw = " ".join(parts_tokens[1:]) if len(parts_tokens) > 1 else edge_line.strip()
        parent_lag = len(self.parts) - edge.parent
        sig = (part.part_id, parent_lag, edge_body_noyaw)
        if self.max_identical_chain is not None and parent_lag <= 3:
            tail = self._step_sigs[-18:] + [sig]
            n_t = len(tail)
            # Période 1a : > max_identical_chain répétitions consécutives (yaw/couleur ignorés)
            p1_len = self.max_identical_chain + 1
            if n_t >= p1_len and all(x == sig for x in tail[-p1_len:]):
                return False, "repeat_loop"
            # Période 1b : chaîne linéaire (parent_lag == 1) de la même pièce > max_identical_chain
            # même si le connecteur varie (empêche les mâts/tubes 1x1 de 40 briques ; 1 % FP sur 100 MOCs)
            if parent_lag == 1 and n_t >= p1_len and all(
                x[0] == part.part_id and x[1] == 1 for x in tail[-p1_len:]
            ):
                return False, "repeat_loop"
            # Période 2 : 4 cycles complets identiques (8 pièces alternées en échelle)
            if n_t >= 8 and tail[-8:-6] == tail[-6:-4] == tail[-4:-2] == tail[-2:]:
                return False, "repeat_loop"
            # Période 3 : 3 cycles complets identiques (9 pièces en spirale répétitive)
            if n_t >= 9 and tail[-9:-6] == tail[-6:-3] == tail[-3:]:
                return False, "repeat_loop"

        nid = bn_tree.i2id(len(self.parts))
        self.parts.append(part)
        self.edges.append(edge)
        self.mats.append(child_mat)
        self.scene.add(part.part_id, child_mat)
        self._placed_keys.add((part.part_id, np.round(child_mat, 3).tobytes()))
        self._step_sigs.append(sig)
        self.lines.append(f"{nid} {self.catalog.id_to_name[part.part_id]} | {self.catalog.code_to_color[part.color]}")
        self.lines.append(edge_line.strip())
        return True, "ok"

    def try_repair_edge(self, node_line: str, edge_line: str, part: Part) -> tuple[bool, str]:
        """Réparation physique rapide (<0,5 ms) sur l'intention #1 du modèle en cas de collision :
        1) 3 autres rotations 90° sur la même paire de connecteurs,
        2) connecteurs alternatifs sur la pièce enfant (ex. décaler une plate 2×4 d'1 tenon),
        3) connecteurs voisins libres sur la même pièce porteuse."""
        t0 = time.perf_counter()
        try:
            edge = bn_tree.parse_edge(edge_line.strip(), self.parts, part.part_id, self.catalog)
        except bn_tree.ParseError:
            self.physics_ms += (time.perf_counter() - t0) * 1000.0
            return False, ""
        self.physics_ms += (time.perf_counter() - t0) * 1000.0

        if not isinstance(edge, StudEdge):
            return False, ""

        tokens = edge_line.strip().split(" ")
        if len(tokens) < 7:
            return False, ""

        parent_pid = self.parts[edge.parent].part_id
        psub_name = bn_tree.StudSub(edge.parent_sub).name
        p_count = self.catalog.conn_counts[parent_pid].get((psub_name, None), 0)
        csub_name = bn_tree.StudSub(edge.child_sub).name
        c_count = self.catalog.conn_counts[part.part_id].get((csub_name, None), 0)

        candidates: list[str] = []
        seen_cands: set[str] = {edge_line.strip()}

        def _add(cand: str) -> None:
            if cand not in seen_cands:
                seen_cands.add(cand)
                candidates.append(cand)

        # 1. Même paire de connecteurs, autres rotations 90°
        for delta in (90, 180, 270):
            new_yaw = (edge.yaw + delta) % 360
            _add(" ".join(tokens[:6] + [str(new_yaw)]))

        # 2. Même tenon parent, autres connecteurs sur la pièce enfant (jusqu'à 8)
        for c_off in range(1, min(c_count, 9)):
            for c_idx in ((edge.child_conn + c_off) % c_count, (edge.child_conn - c_off) % c_count):
                if c_idx == edge.child_conn:
                    continue
                for yaw in (edge.yaw, (edge.yaw + 90) % 360, (edge.yaw + 180) % 360, (edge.yaw + 270) % 360):
                    _add(" ".join([tokens[0], tokens[1], tokens[2], tokens[3], tokens[4], bn_tree.i2id(c_idx), str(yaw)]))
                if len(candidates) >= 28:
                    break
            if len(candidates) >= 28:
                break

        # 3. Connecteurs voisins libres sur la même porteuse (jusqu'à 12 voisins)
        for offset in range(1, min(p_count, 13)):
            for cand_idx in ((edge.parent_conn + offset) % p_count, (edge.parent_conn - offset) % p_count):
                if cand_idx == edge.parent_conn:
                    continue
                for yaw in (edge.yaw, (edge.yaw + 90) % 360, (edge.yaw + 180) % 360, (edge.yaw + 270) % 360):
                    _add(" ".join([tokens[0], tokens[1], tokens[2], bn_tree.i2id(cand_idx), tokens[4], tokens[5], str(yaw)]))
                if len(candidates) >= 64:
                    break
            if len(candidates) >= 64:
                break

        for cand_edge in candidates:
            ok, _ = self.try_commit_step(node_line, cand_edge, part=part)
            if ok:
                return True, cand_edge
        return False, ""

    def load_prefix(self, prefix_text: str) -> tuple[bool, str]:
        """Recharge un graphe partiel BrickNet dans la scène PyBullet pour continuation contrainte."""
        raw_lines = [ln.strip() for ln in (prefix_text or "").splitlines() if ln.strip()]
        if not raw_lines:
            return True, "empty"
        if self.parts:
            return False, "prefix_requires_empty_validator"
        ok, reason = self.try_commit_root(raw_lines[0])
        if not ok:
            return False, f"prefix_root:{reason}"
        for i in range(1, len(raw_lines), 2):
            if i + 1 >= len(raw_lines):
                break
            nl, el = raw_lines[i], raw_lines[i + 1]
            part, p_reason = self.parse_node_line(nl)
            if part is None:
                return False, f"prefix_step_{i}:{p_reason}"
            ok, s_reason = self.try_commit_step(nl, el, part=part)
            if not ok:
                return False, f"prefix_step_{i}:{s_reason}"
        return True, "ok"


def _snapshot_cache(cache: list[Any]) -> list[tuple]:
    snap = []
    for c in cache:
        if type(c).__name__ == "KVCache":
            snap.append(("kv", c.offset))
        else:
            snap.append(("arr", [a for a in c.state], c.meta_state))
    return snap


def _restore_cache(cache: list[Any], snap: list[tuple]) -> None:
    for c, s in zip(cache, snap):
        if s[0] == "kv":
            c.offset = s[1]
        else:
            c.state = [a for a in s[1]]
            c.meta_state = s[2]


def _sample_next_token(
    logits: Any,
    temperature: float,
    top_p: float,
    banned_tokens: set[int] | None = None,
) -> int:
    import mlx.core as mx

    row = logits[0, -1, :].astype(mx.float32)
    if banned_tokens:
        idx = mx.array(list(banned_tokens), dtype=mx.int32)
        row = row.at[idx].add(-1e9)

    if temperature <= 1e-5:
        tok = mx.argmax(row, axis=-1)
        mx.eval(tok)
        return int(tok.item())

    scaled = row / float(temperature)
    if 0.0 < top_p < 1.0:
        # Pure MLX GPU top-p sampling (no CPU numpy transfer!)
        probs = mx.softmax(scaled, axis=-1)
        sorted_idx = mx.argsort(probs)
        sorted_probs = probs[sorted_idx]
        cum_probs = mx.cumsum(sorted_probs, axis=-1)
        # Keep tokens where cumulative probability from the bottom is >= (1 - top_p)
        keep = cum_probs >= (1.0 - float(top_p))
        # Always keep the top-1 token
        masked = mx.where(keep, sorted_probs, 0.0)
        masked = masked.at[-1].add(1e-12)
        choice_pos = mx.random.categorical(mx.log(masked + 1e-20))
        tok = sorted_idx[choice_pos]
        mx.eval(tok)
        return int(tok.item())

    tok = mx.random.categorical(scaled)
    mx.eval(tok)
    return int(tok.item())


def _generate_one_line(
    lm: Any,
    tokenizer: Any,
    cache: list[Any],
    first_logits: Any,
    eos_ids: set[int],
    newline_ids: set[int],
    temperature: float,
    top_p: float,
    max_line_tokens: int = 48,
    banned_first_tokens: set[int] | None = None,
) -> tuple[str, list[int], Any, bool]:
    """Génère exactement une ligne jusqu'à '\\n' ou EOS et retourne (texte, tokens, logits_après, hit_eos)."""
    import mlx.core as mx

    logits = first_logits
    toks: list[int] = []
    text_acc = ""
    hit_eos = False

    for step in range(max_line_tokens):
        banned = banned_first_tokens if step == 0 else None
        tid = _sample_next_token(logits, temperature=temperature, top_p=top_p, banned_tokens=banned)
        if tid in eos_ids:
            hit_eos = True
            break
        toks.append(tid)
        # Advance cache by this token to get next logits
        next_in = mx.array([[tid]])
        logits = lm(next_in, cache=cache).logits
        mx.eval(logits)

        piece = tokenizer.decode([tid])
        text_acc += piece
        if tid in newline_ids or "\n" in piece:
            break

    # Trim anything after first newline (in case a merged token contained '\n' + next char)
    line = text_acc.split("\n", 1)[0]
    return line, toks, logits, hit_eos


def generate_constrained(
    model: Any,
    processor: Any,
    prompt: str,
    image: str | list[str] | None = None,
    *,
    max_parts: int = 120,
    max_tokens: int = 2200,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_retries: int = 6,
    enable_repair: bool = True,
    constrained: bool = True,
    max_identical_chain: int | None = 6,
    prefix_text: str | None = None,
    append_prefix_to_prompt: bool = True,
    seed: int | None = None,
) -> tuple[str, StepStats]:
    """Génère une séquence BrickNet avec décodage contraint physique en temps réel.

    Si `constrained=False`, exécute le même chemin de génération sans filtrage/rollback
    (témoin exact pour mesurer l'overhead et le gain de validité à modèle identique).
    Si `prefix_text` est fourni, recharge d'abord le graphe partiel dans la scène PyBullet
    (et l'ajoute en préfixe assistant si `append_prefix_to_prompt=True`) pour continuer
    un modèle existant sans aucune collision.
    """
    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.utils import prepare_inputs

    if seed is not None:
        np.random.seed(seed)
        mx.random.seed(seed)

    t_start = time.perf_counter()
    stats = StepStats()
    tokenizer = processor.tokenizer
    raw_eos = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(raw_eos, int):
        eos_ids = {raw_eos}
    elif raw_eos is not None:
        eos_ids = {int(x) for x in raw_eos}
    else:
        eos_ids = {int(tokenizer.eos_token_id)}
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    newline_ids = set(tokenizer.encode("\n", add_special_tokens=False))

    clean_prefix = ""
    if prefix_text and prefix_text.strip():
        clean_prefix = "\n".join(ln.strip() for ln in prefix_text.splitlines() if ln.strip()) + "\n"
    prompt_to_prefill = (prompt + clean_prefix) if (clean_prefix and append_prefix_to_prompt) else prompt

    # 1. Prefill VLM once (text + optional image + optional forced assistant prefix)
    t_pre = time.perf_counter()
    images = [image] if isinstance(image, str) else image
    inputs = prepare_inputs(
        processor=processor,
        images=images,
        prompts=prompt_to_prefill,
        image_token_index=getattr(model.config, "image_token_index", None) or getattr(model.config, "image_token_id", None),
    )
    input_ids = inputs["input_ids"]
    pixel_values = inputs.get("pixel_values")
    mask = inputs.get("attention_mask")
    extra_kwargs = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}

    lm = model.language_model
    cache = make_prompt_cache(lm)
    out = model(input_ids, pixel_values=pixel_values, mask=mask, cache=cache, **extra_kwargs)
    logits = out.logits
    mx.eval(logits)
    stats.prefill_ms = (time.perf_counter() - t_pre) * 1000.0

    # Unconstrained baseline path (same sampling loop, no validator/rollback)
    if not constrained:
        toks_all: list[int] = []
        for _ in range(max_tokens):
            tid = _sample_next_token(logits, temperature=temperature, top_p=top_p)
            if tid in eos_ids:
                stats.stop_reason = "eos"
                break
            toks_all.append(tid)
            logits = lm(mx.array([[tid]]), cache=cache).logits
            mx.eval(logits)
        else:
            stats.stop_reason = "max_tokens"
        stats.generated_tokens = len(toks_all)
        stats.total_ms = (time.perf_counter() - t_start) * 1000.0
        text = clean_prefix + tokenizer.decode(toks_all) if clean_prefix else tokenizer.decode(toks_all)
        stats.n_parts = (text.strip().count("\n") + 2) // 2 if text.strip() else 0
        return text, stats

    # 2. Constrained incremental generation with O(1) cache snapshot & rollback
    with IncrementalBrickValidator(max_identical_chain=max_identical_chain) as validator:
        if clean_prefix:
            ok_pref, pref_reason = validator.load_prefix(clean_prefix)
            if not ok_pref:
                stats.stop_reason = f"bad_prefix:{pref_reason}"
                stats.physics_ms = round(validator.physics_ms, 2)
                stats.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return validator.path_text, stats

        # Step 0: root node (never ban token 0 because it is the letter ID 'a'!)
        if validator.n_parts == 0:
            root_snap = _snapshot_cache(cache)
            root_logits = logits
            root_ok = False
            for attempt in range(max_retries):
                t_temp = max(temperature, 0.3) + 0.14 * attempt
                line, toks, next_logits, hit_eos = _generate_one_line(
                    lm, tokenizer, cache, root_logits, eos_ids, newline_ids,
                    temperature=t_temp, top_p=top_p,
                )
                stats.generated_tokens += len(toks)
                if hit_eos and not line.strip():
                    stats.stop_reason = "eos_empty"
                    break
                ok, reason = validator.try_commit_root(line)
                if ok:
                    logits = next_logits
                    stats.accepted_tokens += len(toks)
                    if attempt == 0:
                        stats.accepted_first_try += 1
                    root_ok = True
                    break
                stats.rejected_node_syntax += 1
                t_rb = time.perf_counter()
                _restore_cache(cache, root_snap)
                stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0

            if not root_ok:
                stats.stop_reason = "root_failed"
                stats.physics_ms = validator.physics_ms
                stats.total_ms = (time.perf_counter() - t_start) * 1000.0
                return validator.path_text, stats

        # Steps 1..max_parts-1: pairs of (node_line, edge_line)
        # Budget séparé : accepted_tokens borne la taille réelle du modèle, max_total_tokens évite toute boucle infinie.
        max_total_tokens = max(max_tokens * 3, max_tokens + 1200)
        outer_retries = min(max_retries, 4)
        inner_edge_retries = min(2, max_retries)
        validator_done = False
        while (
            validator.n_parts < max_parts
            and stats.accepted_tokens < max_tokens
            and stats.generated_tokens < max_total_tokens
        ):
            t_rb = time.perf_counter()
            step_snap = _snapshot_cache(cache)
            stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0
            step_logits = logits
            accepted = False
            validator_done = False
            first_valid_part: tuple[str, Part, str] | None = None

            for attempt in range(outer_retries):
                t_temp = min(max(temperature, 0.3) + 0.12 * attempt, 1.15)
                node_line, n_toks, after_node_logits, hit_eos = _generate_one_line(
                    lm, tokenizer, cache, step_logits, eos_ids, newline_ids,
                    temperature=t_temp, top_p=top_p,
                )
                stats.generated_tokens += len(n_toks)
                if hit_eos and not node_line.strip():
                    stats.stop_reason = "eos"
                    accepted = True
                    validator_done = True
                    break

                part, n_reason = validator.parse_node_line(node_line)
                if part is None:
                    stats.rejected_node_syntax += 1
                    t_rb = time.perf_counter()
                    _restore_cache(cache, step_snap)
                    stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0
                    continue

                # Node line valid! Now generate edge line (max 2 tries + réparation rapide sur cette pièce)
                edge_snap = _snapshot_cache(cache)
                edge_logits = after_node_logits
                edge_ok = False
                part_first_collision_edge: str | None = None
                tried_edges: set[str] = set()
                for e_att in range(inner_edge_retries):
                    e_temp = min(max(temperature, 0.3) + 0.12 * (attempt + e_att), 1.15)
                    edge_line, e_toks, after_edge_logits, e_eos = _generate_one_line(
                        lm, tokenizer, cache, edge_logits, eos_ids, newline_ids,
                        temperature=e_temp, top_p=top_p,
                    )
                    stats.generated_tokens += len(e_toks)
                    clean_e = edge_line.strip()
                    if not clean_e:
                        stats.rejected_edge_syntax += 1
                        t_rb = time.perf_counter()
                        _restore_cache(cache, edge_snap)
                        stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0
                        continue

                    if clean_e in tried_edges:
                        t_rb = time.perf_counter()
                        _restore_cache(cache, edge_snap)
                        stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0
                        continue
                    tried_edges.add(clean_e)

                    ok, reason = validator.try_commit_step(node_line, edge_line, part=part)
                    if ok:
                        logits = after_edge_logits
                        stats.accepted_tokens += len(n_toks) + len(e_toks)
                        if attempt == 0 and e_att == 0:
                            stats.accepted_first_try += 1
                        edge_ok = True
                        break

                    if reason == "collision":
                        stats.rejected_collision += 1
                        if attempt == 0 and e_att == 0:
                            stats.first_try_collisions += 1
                        if part_first_collision_edge is None:
                            part_first_collision_edge = clean_e
                        if first_valid_part is None:
                            first_valid_part = (node_line, part, clean_e)
                    elif reason == "duplicate":
                        stats.rejected_duplicate += 1
                        if attempt == 0 and e_att == 0:
                            stats.first_try_collisions += 1
                        if part_first_collision_edge is None:
                            part_first_collision_edge = clean_e
                        if first_valid_part is None:
                            first_valid_part = (node_line, part, clean_e)
                    elif reason == "repeat_loop":
                        stats.rejected_loop += 1
                    else:
                        stats.rejected_edge_syntax += 1

                    t_rb = time.perf_counter()
                    _restore_cache(cache, edge_snap)
                    stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0

                if edge_ok:
                    accepted = True
                    break

                # Réparation physique immédiate (<0,5 ms, 0 token gaspillé) sur l'intention de cette pièce
                # (le cache est déjà positionné sur edge_snap juste après node_line + '\n')
                if enable_repair and part_first_collision_edge is not None:
                    rep_ok, rep_edge = validator.try_repair_edge(node_line, part_first_collision_edge, part)
                    if rep_ok:
                        stats.repaired_edges += 1
                        rep_ids = tokenizer.encode(f"{rep_edge}\n", add_special_tokens=False)
                        stats.accepted_tokens += len(n_toks) + len(rep_ids)
                        logits = lm(mx.array([rep_ids]), cache=cache).logits
                        mx.eval(logits)
                        accepted = True
                        break

                # Edge retries + repair failed for this part; rewind to start of step to try another part
                t_rb = time.perf_counter()
                _restore_cache(cache, step_snap)
                stats.rollback_ms += (time.perf_counter() - t_rb) * 1000.0

            if accepted and validator_done:
                break
            if accepted:
                continue

            # Fallback ultime sur l'intention #1 du modèle si une réparation n'avait pas encore été tentée
            if enable_repair and first_valid_part is not None:
                n_line, part_obj, bad_edge = first_valid_part
                rep_ok, rep_edge = validator.try_repair_edge(n_line, bad_edge, part_obj)
                if rep_ok:
                    stats.repaired_edges += 1
                    rep_text = f"{validator.lines[-2]}\n{rep_edge}\n"
                    rep_ids = tokenizer.encode(rep_text, add_special_tokens=False)
                    stats.accepted_tokens += len(rep_ids)
                    logits = lm(mx.array([rep_ids]), cache=cache).logits
                    mx.eval(logits)
                    continue

            stats.backtrack_aborts += 1
            stats.stop_reason = "backtrack_stop"
            break

        if validator.n_parts >= max_parts and not validator_done:
            stats.stop_reason = "max_parts"
        elif (stats.accepted_tokens >= max_tokens or stats.generated_tokens >= max_total_tokens) and not validator_done:
            stats.stop_reason = "max_tokens"

        stats.n_parts = validator.n_parts
        stats.physics_ms = round(validator.physics_ms, 2)
        stats.rollback_ms = round(stats.rollback_ms, 2)
        stats.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return validator.path_text, stats
