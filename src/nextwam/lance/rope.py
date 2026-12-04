import torch


def _compute_default_rope_parameters(config=None, device=None, seq_len=None, layer_type=None):
    if config is None:
        raise ValueError("Lance default RoPE compatibility requires a model config.")
    base = getattr(config, "rope_theta", None)
    if base is None:
        base = getattr(config, "default_theta", 10000.0)
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def register_lance_rope() -> None:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    ROPE_INIT_FUNCTIONS.setdefault("default", _compute_default_rope_parameters)
    ROPE_INIT_FUNCTIONS.setdefault("mrope", ROPE_INIT_FUNCTIONS["default"])
