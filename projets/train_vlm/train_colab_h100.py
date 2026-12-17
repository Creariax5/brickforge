"""Entraînement Turbo BF16 LoRA r64 sur Google Colab H100 80 Go — Qwen3.5-9B VLM (Phase 4 #29).

Conçu pour exploiter à 100 % un GPU NVIDIA H100 80 Go (ou A100) via Colab CLI :
  - Charge `Qwen/Qwen3.5-9B` en **BF16 natif** (SDPA FlashAttention H100, zéro erreur de quantification)
  - LoRA `rank=64, alpha=128` sur toutes les projections attention + MLP du LLM (vision gelée)
  - **ModalityBucketBatchSampler** : regroupe proprement les micro-batchs `texte seul` et `image+texte`
    pour permettre `batch_size=4..8` sans aucun crash de processeur VLM et avec padding minimal
  - Masquage exact de la loss sur les tokens assistant uniquement (`train_on_completions`) avec
    `enable_thinking=False` (100 % aligné sur notre `decodeur_contraint.py` MLX)
  - Sauvegardes atomiques `checkpoints/latest` et `checkpoints/best_val` (adapter PEFT ~650 Mo)
    + journal `progress.jsonl` compatible avec nos outils de suivi.

Usage (sur VM Colab H100) :
    python -u train_colab_h100.py \\
      --data-dir /content/phase3_vlm/stage1 \\
      --img-root /content/phase3_vlm \\
      --out-dir /content/runs/p4_stage1_h100 \\
      --epochs 1.5 --batch-size 4 --grad-accum 4 --max-seq-length 1536 \\
      --lr 1e-4 --lora-rank 64
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


class BrickNetVLMDataset(Dataset):
    """Dataset hybride texte-seul / image+texte pour Qwen3.5-9B VLM."""

    def __init__(self, jsonl_path: Path, img_root: Path):
        self.img_root = img_root
        self.rows: list[dict[str, Any]] = []
        self.has_image: list[bool] = []
        self.approx_lens: list[int] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                imgs = r.get("images") or []
                self.rows.append(r)
                self.has_image.append(len(imgs) > 0)
                msgs = r["messages"]
                self.approx_lens.append(len(msgs[0]["content"]) + len(msgs[1]["content"]))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        msgs = r["messages"]
        imgs = r.get("images") or []
        pil_imgs = []
        for rel in imgs:
            p = self.img_root / rel
            pil_imgs.append(Image.open(p).convert("RGB"))
        return {
            "user": msgs[0]["content"],
            "assistant": msgs[1]["content"],
            "images": pil_imgs,
        }


class ModalityBucketBatchSampler(Sampler[list[int]]):
    """Regroupe les micro-batchs par modalité ET longueur similaire (<3 % padding) tout en mélangeant les batchs.

    Compatible multi-GPU DDP (rank / world_size) avec longueur strictement égale sur tous les rangs.
    """

    def __init__(
        self,
        has_image: list[bool],
        batch_size: int,
        seed: int = 42,
        approx_lens: list[int] | None = None,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.txt_ids = [i for i, h in enumerate(has_image) if not h]
        self.img_ids = [i for i, h in enumerate(has_image) if h]
        self.approx_lens = approx_lens
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        batches: list[list[int]] = []
        for src_pool in (self.txt_ids, self.img_ids):
            pool = list(src_pool)
            if self.approx_lens is not None and self.batch_size > 1:
                rng.shuffle(pool)
                mega = self.batch_size * 64
                ordered: list[int] = []
                for m in range(0, len(pool), mega):
                    sub = pool[m : m + mega]
                    sub.sort(key=lambda idx: self.approx_lens[idx])
                    ordered.extend(sub)
                pool = ordered
            else:
                rng.shuffle(pool)
            for k in range(0, len(pool), self.batch_size):
                chunk = pool[k : k + self.batch_size]
                if chunk:
                    batches.append(chunk)
        rng.shuffle(batches)
        if self.world_size > 1:
            n_even = (len(batches) // self.world_size) * self.world_size
            batches = batches[:n_even]
            yield from batches[self.rank :: self.world_size]
        else:
            yield from batches

    def __len__(self) -> int:
        tot = math.ceil(len(self.txt_ids) / self.batch_size) + math.ceil(len(self.img_ids) / self.batch_size)
        return tot // self.world_size if self.world_size > 1 else tot


def make_collate_fn(processor: Any, max_seq_length: int):
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    def _build_messages(user_txt: str, asst_txt: str | None, n_imgs: int) -> list[dict]:
        if n_imgs > 0:
            user_content: Any = [{"type": "image"} for _ in range(n_imgs)] + [{"type": "text", "text": user_txt}]
        else:
            user_content = user_txt
        msgs = [{"role": "user", "content": user_content}]
        if asst_txt is not None:
            msgs.append({"role": "assistant", "content": asst_txt})
        return msgs

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        has_img = any(len(b["images"]) > 0 for b in batch)
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        flat_images: list[Image.Image] = []

        for b in batch:
            n_im = len(b["images"])
            full_msgs = _build_messages(b["user"], b["assistant"], n_im)
            prompt_msgs = _build_messages(b["user"], None, n_im)
            full_texts.append(
                processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            )
            prompt_texts.append(
                processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            )
            if has_img:
                flat_images.extend(b["images"])

        if has_img:
            enc = processor(
                text=full_texts,
                images=flat_images,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt",
            )
            p_enc = processor(
                text=prompt_texts,
                images=flat_images,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt",
            )
        else:
            enc = processor(
                text=full_texts,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt",
            )
            p_enc = processor(
                text=prompt_texts,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt",
            )

        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]
        labels = input_ids.clone()
        labels[attn_mask == 0] = -100

        # Masque exactement les tokens du prompt (loss 100 % sur la complétion BrickNet)
        # Compatible padding gauche ou droite : on compte le nombre de tokens non-pad du prompt
        p_lens = p_enc["attention_mask"].sum(dim=1).tolist()
        for row_i, plen in enumerate(p_lens):
            non_pad_pos = torch.nonzero(attn_mask[row_i] == 1, as_tuple=False).squeeze(-1)
            mask_cnt = min(int(plen), int(non_pad_pos.numel()))
            if mask_cnt > 0:
                labels[row_i, non_pad_pos[:mask_cnt]] = -100

        enc["labels"] = labels
        return enc

    return collate


def _fused_lm_loss_and_acc(
    model: Any,
    batch: dict[str, torch.Tensor],
    liger_ce: Any | None = None,
    chunk_size: int = 256,
    compute_acc: bool = False,
    return_per_seq: bool = False,
):
    """Calcule la cross-entropy + accuracy SANS matérialiser les logits complets [B, T, 248320].

    Économise ~3 à 6 Go de VRAM sur Qwen3.5-9B (vocab=248 320), permettant batch_size=2..4 sur L4 22 Go.
    Si `return_per_seq=True`, renvoie aussi les `(target_ids, correct_flags)` par séquence pour le
    découpage 3D (`part`, `color`, `conn`, `syntax`).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model
    lm_head = base.lm_head

    labels = batch["labels"]
    fwd_kwargs = {k: v for k, v in batch.items() if k != "labels"}
    out = inner(**fwd_kwargs, use_cache=False, return_dict=True)
    hidden = out.last_hidden_state  # [B, T, H]

    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels != -100
    n_tok = int(mask.sum().item())
    if n_tok == 0:
        zero = (hidden.sum() * 0.0)
        return (zero, 0, 0, []) if return_per_seq else (zero, 0, 0)

    flat_h = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_y = shift_labels.view(-1)
    valid_idx = torch.nonzero(flat_y != -100, as_tuple=False).squeeze(-1)
    valid_h = flat_h.index_select(0, valid_idx)
    valid_y = flat_y.index_select(0, valid_idx)

    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)

    def _pack_per_seq(corr_flat: torch.Tensor) -> list[tuple[list[int], list[bool]]]:
        per_seq: list[tuple[list[int], list[bool]]] = []
        bsz = shift_labels.size(0)
        off = 0
        for b in range(bsz):
            row_mask = mask[b]
            nb = int(row_mask.sum().item())
            if nb > 0:
                y_list = shift_labels[b][row_mask].detach().cpu().tolist()
                c_list = corr_flat[off : off + nb].detach().cpu().tolist()
                per_seq.append((y_list, [bool(x) for x in c_list]))
                off += nb
        return per_seq

    if liger_ce is not None:
        loss = liger_ce(weight, valid_h.to(weight.dtype), valid_y, bias)
        correct = 0
        corr_parts = []
        if compute_acc or return_per_seq:
            with torch.no_grad():
                for s in range(0, n_tok, chunk_size):
                    logits_c = torch.nn.functional.linear(valid_h[s : s + chunk_size].to(weight.dtype), weight, bias)
                    eq = logits_c.argmax(dim=-1) == valid_y[s : s + chunk_size]
                    correct += int(eq.sum().item())
                    if return_per_seq:
                        corr_parts.append(eq)
        if return_per_seq:
            return loss, n_tok, correct, _pack_per_seq(torch.cat(corr_parts, dim=0))
        return loss, n_tok, correct

    # Fallback PyTorch chunké (zéro matériel logits complet)
    total_loss = valid_h.new_zeros((), dtype=torch.float32)
    correct = 0
    corr_parts = []
    for s in range(0, n_tok, chunk_size):
        hc = valid_h[s : s + chunk_size].to(weight.dtype)
        yc = valid_y[s : s + chunk_size]
        logits_c = torch.nn.functional.linear(hc, weight, bias)
        total_loss = total_loss + torch.nn.functional.cross_entropy(logits_c.float(), yc, reduction="sum")
        with torch.no_grad():
            eq = logits_c.argmax(dim=-1) == yc
            correct += int(eq.sum().item())
            if return_per_seq:
                corr_parts.append(eq)
    if return_per_seq:
        return total_loss / float(n_tok), n_tok, correct, _pack_per_seq(torch.cat(corr_parts, dim=0))
    return total_loss / float(n_tok), n_tok, correct


@torch.no_grad()
def evaluate_val(
    model: Any,
    val_loader: Any,
    device: torch.device,
    max_batches: int = 40,
    liger_ce: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, float]:
    model.eval()
    tot_loss = 0.0
    tot_correct = 0
    tot_tokens = 0
    all_cats: list[str] = []
    all_corr: list[bool] = []
    classify_fn = None
    agg_fn = None
    if tokenizer is not None:
        try:
            from metriques_3d import aggregate_3d_token_metrics, classify_token_ids
            classify_fn, agg_fn = classify_token_ids, aggregate_3d_token_metrics
        except ImportError:
            try:
                from projets.train_vlm.metriques_3d import aggregate_3d_token_metrics, classify_token_ids
                classify_fn, agg_fn = classify_token_ids, aggregate_3d_token_metrics
            except ImportError:
                pass

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if classify_fn is not None:
                loss, n_tok, n_corr, per_seq = _fused_lm_loss_and_acc(
                    model, batch, liger_ce=liger_ce, compute_acc=True, return_per_seq=True
                )
            else:
                loss, n_tok, n_corr = _fused_lm_loss_and_acc(model, batch, liger_ce=liger_ce, compute_acc=True)
                per_seq = []
        if n_tok > 0:
            tot_correct += n_corr
            tot_tokens += n_tok
            tot_loss += float(loss.item()) * n_tok
            if classify_fn is not None:
                for y_ids, c_flags in per_seq:
                    cats = classify_fn(tokenizer, y_ids)
                    all_cats.extend(cats)
                    all_corr.extend(c_flags)
    model.train()
    if tot_tokens == 0:
        return {"val_loss": 99.0, "val_acc": 0.0}
    res: dict[str, float] = {
        "val_loss": round(tot_loss / tot_tokens, 4),
        "val_acc": round(tot_correct / tot_tokens, 4),
    }
    if agg_fn is not None and all_cats:
        res.update(agg_fn(all_cats, all_corr))
        res["val_loss"] = round(tot_loss / tot_tokens, 4)
    return res


def _save_adapter(model: Any, processor: Any, dst_dir: Path) -> None:
    tmp_dir = dst_dir.parent / f".{dst_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(tmp_dir)
    processor.save_pretrained(tmp_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    os.replace(tmp_dir, dst_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description="SFT BF16 LoRA r64 Qwen3.5-9B sur H100 80 Go (#29)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--init-adapter", type=Path, default=None, help="Adapter PEFT de départ (ex. Stage 1 -> Stage 2)")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1.45)
    ap.add_argument("--max-opt-steps", type=int, default=0, help="Si >0, plafonne le nombre de pas d'optimiseur (ex. smoke test)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=5e-6)
    ap.add_argument("--warmup-ratio", type=float, default=0.04)
    ap.add_argument("--max-seq-length", type=int, default=1536)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--report-every", type=int, default=10)
    ap.add_argument("--grad-checkpoint", action="store_true", default=False)
    ap.add_argument("--load-in-4bit", action="store_true", default=False, help="Active QLoRA NF4 4-bit (requis pour GPU 24 Go comme L4)")
    ap.add_argument("--mirror-dir", type=Path, default=None, help="Dossier miroir persistant (ex. Google Drive) pour copier checkpoints/best_val et latest")
    ap.add_argument("--resume-examples", type=int, default=0, help="Nombre d'exemples déjà entraînés sur un run précédent (saute ces exemples et poursuit la courbe cosinus)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Initialisation DDP automatique si lancé via torchrun
    import torch.distributed as dist
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")

    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    from torch.utils.data import DataLoader

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    prog_file = args.out_dir / "progress.jsonl"

    device = torch.device(f"cuda:{local_rank}")
    gpu_name = torch.cuda.get_device_name(local_rank)
    gpu_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024 ** 3)
    if is_main:
        print(f"🚀 GPU: {world_size}x {gpu_name} ({gpu_gb:.1f} Go VRAM/GPU) | PyTorch {torch.__version__}", flush=True)

    t0_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "right"

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "device_map": {"": local_rank},
    }
    if args.load_in_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=args.grad_checkpoint,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # Garde lm_head en bf16 (évite 2x de VRAM sur vocab=248 320 sans perte de stabilité)
        if hasattr(model, "lm_head"):
            model.lm_head.to(torch.bfloat16)
    elif args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Gèle l'encodeur vision (cohérent avec MLX-VLM) et applique LoRA r64 sur le backbone texte
    # (attention classique + Gated DeltaNet in_proj_qkv/in_proj_z/out_proj + MLP, parité 100 % MLX-VLM)
    for name, p in model.named_parameters():
        p.requires_grad = False

    if args.init_adapter and (args.init_adapter / "adapter_config.json").exists():
        print(f"♻️ Chargement de l'adapter initial : {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)

    liger_ce = None
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        liger_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
        print("⚡ LigerFusedLinearCrossEntropyLoss activé (zéro matérialisation logits 248k)", flush=True)
    except Exception:
        print("ℹ️ Chunked CE PyTorch activé (fallback sans liger-kernel)", flush=True)

    if is_main:
        model.print_trainable_parameters()
        print(f"✅ Modèle prêt en {time.perf_counter() - t0_load:.1f} s", flush=True)

    train_ds = BrickNetVLMDataset(args.data_dir / "train.jsonl", args.img_root)
    val_ds = BrickNetVLMDataset(args.data_dir / "valid.jsonl", args.img_root)
    if is_main:
        print(f"📦 Dataset : train={len(train_ds)} ({sum(train_ds.has_image)} img) | valid={len(val_ds)}", flush=True)

    collate = make_collate_fn(processor, args.max_seq_length)
    tr_sampler = ModalityBucketBatchSampler(
        train_ds.has_image, args.batch_size, seed=args.seed, approx_lens=train_ds.approx_lens,
        rank=rank, world_size=world_size,
    )
    va_sampler = ModalityBucketBatchSampler(
        val_ds.has_image, min(args.batch_size, 4), seed=args.seed, approx_lens=val_ds.approx_lens,
    )

    train_loader = DataLoader(train_ds, batch_sampler=tr_sampler, collate_fn=collate, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_sampler=va_sampler, collate_fn=collate, num_workers=2, pin_memory=True)

    eff_batch = args.batch_size * args.grad_accum * world_size
    total_examples_target = int(round(len(train_ds) * args.epochs))
    total_opt_steps = max(1, total_examples_target // eff_batch)
    start_opt_step = min(total_opt_steps - 1, max(0, args.resume_examples // eff_batch))
    skip_micro_first_epoch = (args.resume_examples // (args.batch_size * world_size)) if args.resume_examples > 0 else 0
    if args.max_opt_steps > 0:
        total_opt_steps = min(total_opt_steps, start_opt_step + args.max_opt_steps)
    warmup_steps = max(5, int(round(total_opt_steps * args.warmup_ratio)))

    if is_main:
        print(
            f"⚙️ Plan : {world_size}x GPU | eff_batch={eff_batch} (bs={args.batch_size}×ga={args.grad_accum}×{world_size}) "
            f"| step {start_opt_step} -> {total_opt_steps} (resume_ex={args.resume_examples}) "
            f"| warmup={warmup_steps} | lr={args.lr} -> {args.min_lr} | seq={args.max_seq_length} | gc={args.grad_checkpoint}",
            flush=True,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.load_in_4bit:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    def lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * (step + 1) / max(warmup_steps, 1)
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = start_opt_step
    steps_done_this_run = 0
    micro_in_accum = 0
    accum_loss = 0.0
    accum_tok = 0
    accum_corr = 0
    best_val_loss = float("inf")
    t_start = time.perf_counter()
    t_win = t_start
    win_tok = 0
    win_proc_tok = 0
    epoch = 0

    while opt_step < total_opt_steps:
        tr_sampler.set_epoch(epoch)
        epoch += 1
        skipped = 0
        for batch in train_loader:
            if epoch == 1 and skipped < skip_micro_first_epoch:
                skipped += 1
                continue
            if opt_step >= total_opt_steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            n_proc = int(batch["attention_mask"].sum().item())
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, n_tok, n_corr = _fused_lm_loss_and_acc(
                        model, batch, liger_ce=liger_ce, compute_acc=(liger_ce is None)
                    )
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"⚠️ NaN/Inf détecté à opt_step={opt_step}, batch ignoré.", flush=True)
                        optimizer.zero_grad(set_to_none=True)
                        micro_in_accum = 0
                        continue
                    (loss / args.grad_accum).backward()
                loss_val = float(loss.item())
            except torch.OutOfMemoryError:
                # Repli anti-OOM : divise le micro-batch en 2 sous-batchs (mathématiquement équivalent)
                torch.cuda.empty_cache()
                bs_cur = batch["input_ids"].size(0)
                if bs_cur <= 1 or "pixel_values" in batch:
                    print(f"⚠️ OOM irrécupérable à opt_step={opt_step} (bs={bs_cur}), batch ignoré.", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    micro_in_accum = 0
                    continue
                mid = bs_cur // 2
                n_tok, n_corr, loss_sum = 0, 0, 0.0
                for sl in (slice(0, mid), slice(mid, bs_cur)):
                    sub = {k: v[sl] for k, v in batch.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s_loss, s_tok, s_corr = _fused_lm_loss_and_acc(
                            model, sub, liger_ce=liger_ce, compute_acc=(liger_ce is None)
                        )
                        if s_tok > 0 and not (torch.isnan(s_loss) or torch.isinf(s_loss)):
                            (s_loss * (s_tok / max(1, int((batch["labels"][:, 1:] != -100).sum().item()))) / args.grad_accum).backward()
                            loss_sum += float(s_loss.item()) * s_tok
                            n_tok += s_tok
                            n_corr += s_corr
                loss_val = loss_sum / max(n_tok, 1)
                print(f"ℹ️ Pic VRAM géré par split anti-OOM à opt_step={opt_step} (bs={bs_cur} -> 2x{mid})", flush=True)

            if n_tok > 0:
                accum_corr += n_corr
                accum_tok += n_tok
                accum_loss += loss_val * n_tok
            win_tok += n_tok
            win_proc_tok += n_proc
            micro_in_accum += 1

            if micro_in_accum == args.grad_accum:
                if is_ddp:
                    # Synchronisation rapide NVLink des seuls gradients LoRA (160 M params = 320 Mo)
                    grads = [p.grad for p in trainable_params if p.grad is not None]
                    if grads:
                        flat = torch.cat([g.view(-1) for g in grads])
                        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                        offset = 0
                        for g in grads:
                            n_el = g.numel()
                            g.copy_(flat[offset : offset + n_el].view_as(g))
                            offset += n_el
                cur_lr = lr_for_step(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                steps_done_this_run += 1
                micro_in_accum = 0

                if opt_step % args.report_every == 0 or steps_done_this_run == 1 or opt_step == total_opt_steps:
                    if is_ddp:
                        stats_t = torch.tensor(
                            [float(win_proc_tok), float(accum_loss), float(accum_tok), float(accum_corr)],
                            device=device, dtype=torch.float64,
                        )
                        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                        g_proc_tok, g_loss_sum, g_tok, g_corr = stats_t.tolist()
                    else:
                        g_proc_tok, g_loss_sum, g_tok, g_corr = float(win_proc_tok), accum_loss, float(accum_tok), float(accum_corr)
                    now = time.perf_counter()
                    dt = max(now - t_win, 1e-6)
                    tps = g_proc_tok / dt
                    el = now - t_start
                    eta_s = (el / max(steps_done_this_run, 1)) * (total_opt_steps - opt_step)
                    tr_loss = g_loss_sum / max(g_tok, 1.0)
                    tr_acc = g_corr / max(g_tok, 1.0)
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    if is_main:
                        ev = {
                            "event": "train",
                            "time": time.time(),
                            "iteration": opt_step,
                            "target_iters": total_opt_steps,
                            "eff_batch": eff_batch,
                            "train_loss": round(tr_loss, 4),
                            "train_token_accuracy": round(tr_acc, 4),
                            "processed_tokens_per_second": round(tps, 1),
                            "learning_rate": cur_lr,
                            "peak_memory": round(peak_gb, 2),
                            "elapsed_time": round(el, 1),
                            "remaining_time": round(eta_s, 1),
                        }
                        with prog_file.open("a", encoding="utf-8") as pf:
                            pf.write(json.dumps(ev) + "\n")
                        print(
                            f"step {opt_step:5d}/{total_opt_steps} ({100*opt_step/total_opt_steps:5.1f}%) | "
                            f"loss={tr_loss:.4f} acc={tr_acc*100:5.1f}% | {tps:6.0f} tok/s | "
                            f"lr={cur_lr:.2e} | VRAM={peak_gb:.1f}/{gpu_gb:.0f}Go | ETA={eta_s/60:.1f}m",
                            flush=True,
                        )
                    t_win = now
                    win_tok = 0
                    win_proc_tok = 0
                    accum_loss = 0.0
                    accum_tok = 0
                    accum_corr = 0

                if opt_step % args.eval_every == 0 or opt_step == total_opt_steps:
                    if is_main:
                        val_res = evaluate_val(
                            model, val_loader, device, liger_ce=liger_ce, tokenizer=processor.tokenizer
                        )
                        v_ev = {"event": "validation", "time": time.time(), "iteration": opt_step, **val_res}
                        with prog_file.open("a", encoding="utf-8") as pf:
                            pf.write(json.dumps(v_ev) + "\n")
                        d3_str = ""
                        if "val_acc_3d" in val_res:
                            d3_str = (
                                f" | 3D={val_res['val_acc_3d']*100:.1f}% "
                                f"(piece={val_res.get('val_acc_part',0)*100:.1f}%, "
                                f"coul={val_res.get('val_acc_color',0)*100:.1f}%, "
                                f"conn={val_res.get('val_acc_conn',0)*100:.1f}%, "
                                f"syn={val_res.get('val_acc_syntax',0)*100:.1f}%)"
                            )
                        print(
                            f"  🧪 VAL @ step {opt_step:5d} | val_loss={val_res['val_loss']:.4f} | val_acc={val_res['val_acc']*100:.2f}%{d3_str}",
                            flush=True,
                        )
                        _save_adapter(model, processor, ckpt_dir / "latest")
                        if args.mirror_dir is not None:
                            try:
                                args.mirror_dir.mkdir(parents=True, exist_ok=True)
                                _save_adapter(model, processor, args.mirror_dir / "latest")
                                shutil.copy2(prog_file, args.mirror_dir / "progress.jsonl")
                            except Exception as exc:
                                print(f"  ⚠️ Miroir Drive (latest) ignoré : {exc}", flush=True)
                        if val_res["val_loss"] < best_val_loss:
                            best_val_loss = val_res["val_loss"]
                            _save_adapter(model, processor, ckpt_dir / "best_val")
                            if args.mirror_dir is not None:
                                try:
                                    _save_adapter(model, processor, args.mirror_dir / "best_val")
                                except Exception as exc:
                                    print(f"  ⚠️ Miroir Drive (best_val) ignoré : {exc}", flush=True)
                            print(f"  🏆 Nouveau best_val sauvegardé ({best_val_loss:.4f}) !", flush=True)
                    if is_ddp:
                        dist.barrier()

    if is_main:
        print(f"\n✅ ENTRAÎNEMENT TERMINÉ ! best_val_loss={best_val_loss:.4f} | durée={(time.perf_counter()-t_start)/60:.1f} min", flush=True)
    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
