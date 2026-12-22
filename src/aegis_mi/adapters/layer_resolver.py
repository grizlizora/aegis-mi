"""Universal transformer block resolver supporting layer_path='auto' & dotted paths."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from aegis_mi.adapters.sheaf_io import is_causal_sheaf_layer

_AUTO_CONTAINERS: tuple[tuple[str, ...], ...] = (
    ("model", "layers"),                   # Qwen2/2.5, Llama-2/3, Mistral, Gemma, DeepSeek
    ("transformer", "h"),                  # GPT-2, Qwen1, Falcon
    ("gpt_neox", "layers"),                # Pythia, GPT-NeoX
    ("model", "decoder", "layers"),        # OPT, BART
    ("thinker", "model", "layers"),        # Qwen2.5-Omni / multimodal thinker
    ("language_model", "model", "layers"), # VLM / LLaVA / Gemma-3 wrappers
    ("layers",),                           # Generic bare transformer / stack
)


def _walk(root: nn.Module, parts: tuple[str, ...]) -> Any | None:
    cur: Any = root
    for attr in parts:
        if not hasattr(cur, attr):
            return None
        cur = getattr(cur, attr)
    return cur


def resolve_target_module(model: nn.Module, layer_path: str | None) -> nn.Module:
    """Resolve None, 'auto' (last transformer block), or explicit dotted module path."""
    if layer_path is None:
        return model
    if layer_path.strip().lower() == "auto":
        for chain in _AUTO_CONTAINERS:
            seq = _walk(model, chain)
            if isinstance(seq, (nn.ModuleList, nn.Sequential)) and len(seq) > 0:
                return seq[-1]
        sheaves = [m for m in model.modules() if is_causal_sheaf_layer(m)]
        if sheaves:
            return sheaves[-1]
        return model
    cur: Any = model
    for attr in layer_path.split("."):
        if isinstance(cur, (nn.ModuleList, nn.Sequential)) and attr.isdigit():
            idx = int(attr)
            if idx >= len(cur):
                raise AttributeError(f"Index {idx} out of range in {layer_path!r}")
            cur = cur[idx]
        elif hasattr(cur, attr):
            cur = getattr(cur, attr)
        else:
            raise AttributeError(f"Model has no submodule path {layer_path!r} (missing {attr!r})")
    if not isinstance(cur, nn.Module):
        raise TypeError(f"Resolved attribute {layer_path!r} is not an nn.Module")
    return cur
