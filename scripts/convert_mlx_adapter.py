"""Convert an askgate MLX LoRA adapter (mlx_lm format) into a PEFT adapter for transformers.

MLX LoRALinear computes   y = W x + scale * (x @ lora_a) @ lora_b
                          lora_a: (in, r)   lora_b: (r, out)
PEFT LoRA computes        y = W x + (alpha / r) * B(A(x))
                          A.weight: (r, in) B.weight: (out, r)
so A = lora_a.T, B = lora_b.T and alpha = scale * r. Dropout only matters in training.

Usage: python scripts/convert_mlx_adapter.py MLX_ADAPTER_DIR OUT_DIR [--base Qwen/Qwen3-0.6B]
The output loads with: PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), OUT_DIR)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from safetensors.torch import load_file, save_file

KEY = re.compile(r"^(model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+))\.lora_([ab])$")


def convert(src: Path, dst: Path, base: str) -> dict:
    cfg = json.loads((src / "adapter_config.json").read_text())
    if cfg.get("fine_tune_type", "lora") != "lora":
        raise SystemExit(f"only plain LoRA is supported, got {cfg.get('fine_tune_type')}")
    lp = cfg["lora_parameters"]
    rank, scale = int(lp["rank"]), float(lp["scale"])
    w = load_file(str(src / "adapters.safetensors"))
    out, layers, modules = {}, set(), set()
    for k, v in w.items():
        m = KEY.match(k)
        if not m:
            raise SystemExit(f"unexpected tensor name {k}")
        prefix, layer, _, module, ab = m.groups()
        layers.add(int(layer))
        modules.add(module)
        name = f"base_model.model.{prefix}.lora_{ab.upper()}.weight"
        out[name] = v.T.contiguous().float()
        assert out[name].shape[0 if ab == "a" else 1] == rank, (k, tuple(v.shape))
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, str(dst / "adapter_model.safetensors"), metadata={"format": "pt"})
    peft_cfg = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base,
        "r": rank, "lora_alpha": scale * rank, "lora_dropout": 0.0, "bias": "none",
        "target_modules": sorted(modules), "layers_to_transform": sorted(layers), "layers_pattern": "layers",
        "fan_in_fan_out": False, "inference_mode": True, "use_rslora": False, "use_dora": False,
        "init_lora_weights": True, "modules_to_save": None,
    }
    (dst / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2))
    (dst / "CONVERTED_FROM.json").write_text(json.dumps({"mlx_config": cfg, "tensors": len(w)}, indent=2))
    return {"tensors": len(out), "layers": sorted(layers), "modules": sorted(modules), "r": rank, "alpha": scale * rank}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    a = ap.parse_args()
    print(json.dumps(convert(Path(a.src), Path(a.dst), a.base)))


if __name__ == "__main__":
    main()
