"""Convertit un adapter LoRA PyTorch PEFT (RunPod BF16) en adapter MLX-VLM natif en ~2 s.

Mapping exact Qwen3.5-9B :
  - `base_model.model.model.language_model.layers.X...lora_A.weight` (r, in)
      -> `language_model.model.layers.X...lora_a` (in, r) [transposé]
  - `base_model.model.model.language_model.layers.X...lora_B.weight` (out, r)
      -> `language_model.model.layers.X...lora_b` (r, out) [transposé]

Usage :
    python -m projets.train_vlm.convert_peft_to_mlx \\
      --peft-dir /chemin/vers/checkpoints/best_val \\
      --mlx-dir /chemin/vers/mlx_adapter
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def convert_peft_to_mlx(peft_dir: Path, mlx_dir: Path) -> dict:
    src_weights = peft_dir / "adapter_model.safetensors"
    src_cfg = peft_dir / "adapter_config.json"
    if not src_weights.exists():
        raise FileNotFoundError(f"Introuvable : {src_weights}")

    peft_cfg = json.loads(src_cfg.read_text(encoding="utf-8")) if src_cfg.exists() else {}
    rank = int(peft_cfg.get("r", 64))
    alpha = float(peft_cfg.get("lora_alpha", 128))
    scale = alpha / max(rank, 1)

    mlx_tensors: dict[str, np.ndarray] = {}
    adapted_modules: set[str] = set()

    # Charge via mlx (Mac Studio sans torch) ou PyTorch (RunPod/Linux) pour lire bfloat16 proprement
    use_mlx = False
    try:
        import mlx.core as mx
        raw_weights = mx.load(str(src_weights))
        use_mlx = True
    except Exception:
        raw_weights = None

    if use_mlx:
        items = [(k, np.array(v.astype(mx.float16)).T) for k, v in raw_weights.items()]
    else:
        items = []
        with safe_open(str(src_weights), framework="pt") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                items.append((k, t.detach().float().cpu().numpy().T.astype(np.float16, copy=False)))

    for k, arr in items:
        nk = k
        for pref in (
            "base_model.model.model.language_model.",
            "base_model.model.language_model.",
        ):
            if nk.startswith(pref):
                nk = "language_model.model." + nk[len(pref):]
                break
        if nk.endswith(".lora_A.weight"):
            mod_name = nk[: -len(".lora_A.weight")]
            nk = mod_name + ".lora_a"
            adapted_modules.add(mod_name)
        elif nk.endswith(".lora_B.weight"):
            mod_name = nk[: -len(".lora_B.weight")]
            nk = mod_name + ".lora_b"
            adapted_modules.add(mod_name)
        mlx_tensors[nk] = np.ascontiguousarray(arr)

    mlx_dir.mkdir(parents=True, exist_ok=True)
    save_file(mlx_tensors, str(mlx_dir / "adapters.safetensors"))

    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(adapted_modules),
        },
    }
    (mlx_dir / "adapter_config.json").write_text(
        json.dumps(mlx_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "tensors": len(mlx_tensors),
        "modules": len(adapted_modules),
        "rank": rank,
        "scale": scale,
        "out": str(mlx_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Convertit un adapter LoRA PEFT (RunPod) vers MLX-VLM")
    ap.add_argument("--peft-dir", type=Path, required=True)
    ap.add_argument("--mlx-dir", type=Path, required=True)
    args = ap.parse_args()
    info = convert_peft_to_mlx(args.peft_dir, args.mlx_dir)
    print(f"✅ PEFT -> MLX OK : {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
