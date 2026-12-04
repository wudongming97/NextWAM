from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

from fastwam.utils.logging_config import get_logger

from .rope import register_lance_rope


register_lance_rope()

from nextwam.lance.common.val.utils import make_padded_latent  # noqa: E402
from nextwam.lance.data.data_utils import (  # noqa: E402
    add_special_tokens,
    get_flattened_position_ids_extrapolate_video,
    patchify_video_with_merge,
)
from nextwam.lance.modeling.lance import Lance, LanceConfig, Qwen2ForCausalLM  # noqa: E402
from nextwam.lance.modeling.qwen2 import Qwen2Tokenizer  # noqa: E402
from nextwam.lance.modeling.qwen2.modeling_qwen2 import Qwen2Config  # noqa: E402
from nextwam.lance.modeling.vae.wan.model import WanVideoVAE  # noqa: E402
from nextwam.lance.modeling.vit.qwen2_5_vl_vit import Qwen2_5_VisionTransformerPretrainedModel  # noqa: E402
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig  # noqa: E402


logger = get_logger(__name__)

SAMPLE_TASK_MAP = {
    "t2v": 0,
    "idip": 1,
    "edit": 2,
    "refedit": 3,
    "maze": 3,
}
MODALITY_MAP = {
    "system_prompt": -1,
    "text": 0,
    "noise": 1,
    "ref_source": 2,
    "ref_image": 3,
    "ref_vit": 4,
}


class LanceImageEditModel(torch.nn.Module):
    """FastWAM adapter for official Lance image editing.

    The adapter converts FastWAM samples into Lance's packed multimodal format:
    text + one or more VIT condition frames + a clean VAE current-frame
    condition + one or more noisy VAE future-frame targets.
    """

    REQUIRED_MODEL_FILES = (
        "llm_config.json",
        "generation_config.json",
        "merges.txt",
        "tokenizer.json",
        "vocab.json",
        "model.safetensors",
    )
    REQUIRED_VIT_FILES = ("config.json", "vit.safetensors")

    def __init__(
        self,
        lance: Lance,
        vae: WanVideoVAE,
        tokenizer: Qwen2Tokenizer,
        new_token_ids: dict[str, int],
        *,
        model_path: str,
        vit_path: str,
        vae_path: str,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        max_latent_size: int = 64,
        max_num_frames: int = 1,
        latent_patch_size: Sequence[int] = (1, 1, 1),
        timestep_shift: float = 4.0,
        validation_timestep_shift: float = 3.0,
        validation_num_timesteps: int = 10,
        mse_weight: float = 1.0,
        ce_weight: float = 0.25,
        freeze_llm: bool = False,
        freeze_llm_embed_tokens: bool = True,
        freeze_und_params: bool = False,
        freeze_und: bool = False,
        freeze_vit: bool = True,
        freeze_vae: bool = True,
        use_ema: bool = True,
        ema_decay: float = 0.9999,
        ema_start_steps: int = 0,
    ):
        super().__init__()
        self.lance = lance
        self.dit = lance
        self.vae = vae
        self.tokenizer = tokenizer
        self.new_token_ids = dict(new_token_ids)
        self.image_token_id = int(self.lance.language_model.config.video_token_id)
        self.new_token_ids["image_token_id"] = self.image_token_id

        self.model_path = str(model_path)
        self.vit_path = str(vit_path)
        self.vae_path = str(vae_path)
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.max_latent_size = int(max_latent_size)
        self.max_num_frames = int(max_num_frames)
        self.latent_patch_size = tuple(int(x) for x in latent_patch_size)
        self.timestep_shift = float(timestep_shift)
        self.validation_timestep_shift = float(validation_timestep_shift)
        self.validation_num_timesteps = int(validation_num_timesteps)
        self.mse_weight = float(mse_weight)
        self.ce_weight = float(ce_weight)

        self.freeze_llm = bool(freeze_llm)
        self.freeze_llm_embed_tokens = bool(freeze_llm_embed_tokens)
        self.freeze_und_params = bool(freeze_und_params)
        self.freeze_und = bool(freeze_und)
        self.freeze_vit = bool(freeze_vit)
        self.freeze_vae = bool(freeze_vae)
        self.use_ema = bool(use_ema)
        self.ema_decay = float(ema_decay)
        self.ema_start_steps = int(ema_start_steps)
        self.ema_state: dict[str, torch.Tensor] | None = None

        self.to(self.device)
        self.apply_trainable_policy()

    @classmethod
    def from_lance_pretrained(
        cls,
        *,
        model_path: str = "checkpoints/Lance/Lance_3B",
        vit_path: str = "checkpoints/Lance/Qwen2.5-VL-ViT",
        vae_path: str = "checkpoints/Lance/Wan2.2_VAE.pth",
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        visual_und: bool = True,
        visual_gen: bool = True,
        latent_patch_size: Sequence[int] = (1, 1, 1),
        max_latent_size: int = 64,
        max_num_frames: int = 1,
        timestep_shift: float = 4.0,
        validation_timestep_shift: float = 3.0,
        validation_num_timesteps: int = 10,
        vit_max_num_patch_per_side: int = 70,
        vit_attn_implementation: str = "sdpa",
        connector_act: str = "gelu_pytorch_tanh",
        interpolate_pos: bool = False,
        vit_type: str = "qwen_2_5_vl_original",
        layer_module: str = "Qwen2MoTDecoderLayer",
        llm_qk_norm: bool = True,
        llm_qk_norm_und: bool = True,
        llm_qk_norm_gen: bool = True,
        tie_word_embeddings: bool = False,
        copy_init_moe: bool = True,
        load_from_lance_checkpoint: bool = True,
        init_from_vlm_checkpoint: bool = False,
        freeze_llm: bool = False,
        freeze_llm_embed_tokens: bool = True,
        freeze_und_params: bool = False,
        freeze_und: bool = False,
        freeze_vit: bool = True,
        freeze_vae: bool = True,
        mse_weight: float = 1.0,
        ce_weight: float = 0.25,
        use_ema: bool = True,
        ema_decay: float = 0.9999,
        ema_start_steps: int = 0,
    ) -> "LanceImageEditModel":
        cls._validate_checkpoint_paths(model_path=model_path, vit_path=vit_path, vae_path=vae_path)
        cls._validate_checkpoint_shapes(
            model_path=model_path,
            max_latent_size=int(max_latent_size),
            max_num_frames=int(max_num_frames),
            latent_patch_size=tuple(int(x) for x in latent_patch_size),
        )

        if not load_from_lance_checkpoint:
            raise ValueError("Lance image edit requires `load_from_lance_checkpoint=True`.")
        if init_from_vlm_checkpoint:
            raise ValueError("`init_from_vlm_checkpoint=True` is not supported in the FastWAM Lance adapter.")

        llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
        cls._fill_missing_token_ids(llm_config, model_path=model_path)
        llm_config.layer_module = str(layer_module)
        llm_config.qk_norm = bool(llm_qk_norm)
        llm_config.qk_norm_und = bool(llm_qk_norm_und)
        llm_config.qk_norm_gen = bool(llm_qk_norm_gen)
        llm_config.tie_word_embeddings = bool(tie_word_embeddings)
        llm_config.freeze_und = bool(freeze_und)
        llm_config.apply_qwen_2_5_vl_pos_emb = True

        language_model = Qwen2ForCausalLM(llm_config)
        if copy_init_moe:
            language_model.init_moe()

        vit_config = None
        vit_model = None
        if visual_und:
            vit_config = Qwen2_5_VLVisionConfig.from_pretrained(vit_path)
            cls._force_attention_implementation(vit_config, str(vit_attn_implementation))
            vit_model = Qwen2_5_VisionTransformerPretrainedModel(vit_config)
            vit_weights = load_file(os.path.join(vit_path, "vit.safetensors"), device="cpu")
            vit_model.load_state_dict(vit_weights, strict=True)
            del vit_weights

        vae = None
        vae_config = None
        if visual_gen:
            vae = WanVideoVAE(vae_path=vae_path, device=device, dtype=torch_dtype)
            vae_config = copy.deepcopy(vae.vae_config)

        config = LanceConfig(
            visual_gen=bool(visual_gen),
            visual_und=bool(visual_und),
            llm_config=llm_config,
            vit_config=vit_config if visual_und else None,
            vae_config=vae_config if visual_gen else None,
            latent_patch_size=tuple(int(x) for x in latent_patch_size),
            max_num_frames=int(max_num_frames),
            max_latent_size=int(max_latent_size),
            vit_max_num_patch_per_side=int(vit_max_num_patch_per_side),
            connector_act=str(connector_act),
            interpolate_pos=bool(interpolate_pos),
            timestep_shift=float(timestep_shift),
        )
        training_args = SimpleNamespace(
            apply_qwen_2_5_vl_pos_emb=True,
            incre_time_pro=0,
            freeze_und=bool(freeze_und),
        )
        lance = Lance(
            language_model=language_model,
            vit_model=vit_model if visual_und else None,
            vit_type=str(vit_type),
            config=config,
            training_args=training_args,
        )

        tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
        tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)

        state = load_file(os.path.join(model_path, "model.safetensors"), device="cpu")
        msg = lance.load_state_dict(state, strict=False)
        del state
        if msg.unexpected_keys:
            raise ValueError(f"Unexpected Lance checkpoint keys: {msg.unexpected_keys[:20]}")
        if msg.missing_keys:
            cls._validate_lance_missing_keys(msg.missing_keys)
            logger.info(
                "Lance checkpoint loaded with %d missing keys, all under `vit_model.*`. "
                "This is expected for Lance_3B because `model.safetensors` contains the Lance/LLM/visual-gen "
                "weights while Qwen2.5-VL ViT weights are loaded separately from `%s/vit.safetensors` with strict=True.",
                len(msg.missing_keys),
                vit_path,
            )

        if num_new_tokens > 0:
            lance.language_model.resize_token_embeddings(len(tokenizer))
            lance.config.llm_config.vocab_size = len(tokenizer)
            lance.language_model.config.vocab_size = len(tokenizer)

        if tie_word_embeddings:
            lance.language_model.untie_lm_head()
            lance.language_model.copy_new_token_rows_to_lm_head(num_new_tokens)
            raise ValueError("`tie_word_embeddings=True` is not supported for Lance_3B image edit.")

        lance.update_tokenizer(tokenizer=tokenizer)
        lance = lance.to(device=device, dtype=torch_dtype)
        if vae is not None:
            vae.to(device)

        return cls(
            lance=lance,
            vae=vae,
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
            model_path=model_path,
            vit_path=vit_path,
            vae_path=vae_path,
            device=device,
            torch_dtype=torch_dtype,
            max_latent_size=max_latent_size,
            max_num_frames=max_num_frames,
            latent_patch_size=latent_patch_size,
            timestep_shift=timestep_shift,
            validation_timestep_shift=validation_timestep_shift,
            validation_num_timesteps=validation_num_timesteps,
            mse_weight=mse_weight,
            ce_weight=ce_weight,
            freeze_llm=freeze_llm,
            freeze_llm_embed_tokens=freeze_llm_embed_tokens,
            freeze_und_params=freeze_und_params,
            freeze_und=freeze_und,
            freeze_vit=freeze_vit,
            freeze_vae=freeze_vae,
            use_ema=use_ema,
            ema_decay=ema_decay,
            ema_start_steps=ema_start_steps,
        )

    @staticmethod
    def _validate_checkpoint_paths(*, model_path: str, vit_path: str, vae_path: str) -> None:
        model_dir = Path(model_path)
        vit_dir = Path(vit_path)
        missing = [str(model_dir / name) for name in LanceImageEditModel.REQUIRED_MODEL_FILES if not (model_dir / name).exists()]
        missing.extend(str(vit_dir / name) for name in LanceImageEditModel.REQUIRED_VIT_FILES if not (vit_dir / name).exists())
        if not Path(vae_path).exists():
            missing.append(str(vae_path))
        if missing:
            raise FileNotFoundError("Missing required Lance checkpoint files: " + ", ".join(missing))

    @staticmethod
    def _fill_missing_token_ids(llm_config: Qwen2Config, *, model_path: str) -> None:
        generation_config_path = os.path.join(model_path, "generation_config.json")
        generation_config = {}
        if os.path.exists(generation_config_path):
            with open(generation_config_path, "r", encoding="utf-8") as f:
                generation_config = json.load(f)

        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if hasattr(llm_config, key):
                continue
            value = generation_config.get(key)
            if isinstance(value, list):
                value = value[0]
            if value is not None:
                setattr(llm_config, key, int(value))

        if not hasattr(llm_config, "pad_token_id"):
            eos_token_id = getattr(llm_config, "eos_token_id", None)
            if isinstance(eos_token_id, list):
                eos_token_id = eos_token_id[0]
            if eos_token_id is None:
                raise ValueError("Lance llm_config is missing `pad_token_id` and no fallback token id was found.")
            llm_config.pad_token_id = int(eos_token_id)

    @staticmethod
    def _force_attention_implementation(config: Any, attn_implementation: str) -> None:
        supported = {"eager", "sdpa", "flash_attention_2"}
        if attn_implementation not in supported:
            raise ValueError(
                f"`vit_attn_implementation` must be one of {sorted(supported)}, got {attn_implementation!r}."
            )
        config._attn_implementation = attn_implementation
        config._attn_implementation_internal = attn_implementation

    @staticmethod
    def _validate_lance_missing_keys(missing_keys: Sequence[str]) -> None:
        unexpected_missing = [key for key in missing_keys if not key.startswith("vit_model.")]
        if unexpected_missing:
            raise ValueError(
                "Lance checkpoint is missing non-VIT keys. VIT keys may be absent because they are loaded "
                f"from `vit_path`, but these missing keys are not expected: {unexpected_missing[:20]}"
            )

    @staticmethod
    def _validate_checkpoint_shapes(
        *,
        model_path: str,
        max_latent_size: int,
        max_num_frames: int,
        latent_patch_size: tuple[int, int, int],
    ) -> None:
        with safe_open(os.path.join(model_path, "model.safetensors"), framework="pt", device="cpu") as state:
            vae2llm_shape = tuple(state.get_tensor("vae2llm.weight").shape)
            llm2vae_shape = tuple(state.get_tensor("llm2vae.weight").shape)
            pos_shape = tuple(state.get_tensor("latent_pos_embed.pos_embed").shape)
        if vae2llm_shape != (2048, 48):
            raise ValueError(f"Lance checkpoint `vae2llm.weight` must be [2048,48], got {vae2llm_shape}")
        if llm2vae_shape != (48, 2048):
            raise ValueError(f"Lance checkpoint `llm2vae.weight` must be [48,2048], got {llm2vae_shape}")
        pt, ph, pw = latent_patch_size
        if (pt, ph, pw) != (1, 1, 1):
            raise ValueError(f"Lance_3B image edit requires `latent_patch_size=[1,1,1]`, got {latent_patch_size}")
        expected_latent_frames = int(max_num_frames) // 4 + 1
        expected_positions = expected_latent_frames * int(max_latent_size) * int(max_latent_size)
        if pos_shape != (expected_positions, 2048):
            raise ValueError(
                "`latent_pos_embed.pos_embed` shape mismatch for Lance config: "
                f"expected ({expected_positions}, 2048), got {pos_shape}"
            )

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.lance.to(*args, **kwargs)
        device = None
        if args:
            first = args[0]
            if isinstance(first, (str, torch.device)):
                device = first
        if "device" in kwargs:
            device = kwargs["device"]
        if device is not None and self.vae is not None:
            self.vae.to(device)
            self.device = torch.device(device)
        return self

    def apply_trainable_policy(self) -> None:
        self.eval()
        self.requires_grad_(False)
        self.lance.train()
        self.lance.requires_grad_(True)

        if self.freeze_llm:
            self.lance.language_model.eval()
            self.lance.language_model.requires_grad_(False)
        else:
            self.lance.language_model.train()
            self.lance.language_model.requires_grad_(True)

        if self.freeze_llm_embed_tokens:
            self.lance.language_model.freeze_embed_tokens()
            self.lance.language_model.freeze_lm_head()
        latent_pos_embed = getattr(self.lance, "latent_pos_embed", None)
        if latent_pos_embed is not None:
            latent_pos_embed.requires_grad_(False)
        if self.freeze_und_params:
            self.lance.language_model.freeze_und_params()
        if self.freeze_vit and getattr(self.lance, "vit_model", None) is not None:
            self.lance.vit_model.eval()
            self.lance.vit_model.requires_grad_(False)
        if self.freeze_vae and self.vae is not None and hasattr(self.vae, "vae"):
            self.vae.vae.model.eval()
            self.vae.vae.model.requires_grad_(False)

    def get_trainable_parameters(self) -> list[torch.nn.Parameter]:
        self.apply_trainable_policy()
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def init_ema(self) -> None:
        self.ema_state = {
            name: param.detach().cpu().clone()
            for name, param in self.lance.state_dict().items()
            if torch.is_floating_point(param)
        }

    @torch.no_grad()
    def update_ema(self, step: int) -> None:
        if not self.use_ema:
            return
        if step < self.ema_start_steps:
            return
        if self.ema_state is None:
            self.init_ema()
            return
        decay = 0.0 if step == self.ema_start_steps else self.ema_decay
        for name, param in self.lance.state_dict().items():
            if name in self.ema_state and torch.is_floating_point(param):
                self.ema_state[name].mul_(decay).add_(param.detach().cpu(), alpha=1.0 - decay)

    def _validate_sample(self, sample: dict[str, Any]) -> tuple[torch.Tensor, list[str], Optional[torch.Tensor]]:
        if "video" not in sample:
            raise ValueError("Lance image edit requires `sample['video']`.")
        video = sample["video"]
        if not isinstance(video, torch.Tensor):
            raise TypeError(f"`sample['video']` must be a torch.Tensor, got {type(video)}")
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B,3,T,H,W], got shape {tuple(video.shape)}")
        b, c, t, h, w = video.shape
        if c != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")
        if b < 1 or t < 2 or h <= 0 or w <= 0:
            raise ValueError(f"`sample['video']` must satisfy B>=1,T>=2,H>0,W>0, got {tuple(video.shape)}")
        if not torch.is_floating_point(video):
            raise TypeError(f"`sample['video']` must be floating point in [-1,1], got dtype {video.dtype}")
        if h % 16 != 0 or w % 16 != 0:
            raise ValueError(f"Lance VAE requires H/W divisible by 16, got H={h}, W={w}")

        prompt = sample.get("prompt", "")
        if isinstance(prompt, str):
            prompts = [prompt] * b
        elif isinstance(prompt, Sequence):
            prompts = list(prompt)
            if len(prompts) != b or not all(isinstance(x, str) for x in prompts):
                raise ValueError(f"`sample['prompt']` must be str or list[str] length B={b}, got {type(prompt)}")
        else:
            raise TypeError(f"`sample['prompt']` must be str or list[str], got {type(prompt)}")

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if not isinstance(image_is_pad, torch.Tensor):
                raise TypeError(f"`sample['image_is_pad']` must be tensor, got {type(image_is_pad)}")
            if image_is_pad.shape != (b, t):
                raise ValueError(f"`sample['image_is_pad']` must be [B,T]={b,t}, got {tuple(image_is_pad.shape)}")
        return video, prompts, image_is_pad

    @staticmethod
    def _resolve_num_condition_frames(
        sample: dict[str, Any],
        *,
        batch_size: int,
        num_video_frames: int,
    ) -> int:
        value = sample.get("num_condition_frames", 1)
        if isinstance(value, torch.Tensor):
            flat = value.detach().to(device="cpu", dtype=torch.long).reshape(-1)
            if flat.numel() not in (1, batch_size):
                raise ValueError(
                    "`sample['num_condition_frames']` must be scalar or [B], "
                    f"got shape {tuple(value.shape)} for B={batch_size}."
                )
            unique = torch.unique(flat)
            if unique.numel() != 1:
                raise ValueError(
                    "All samples in a batch must use the same number of condition frames, "
                    f"got {flat.tolist()}."
                )
            count = int(unique.item())
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            values = [int(item) for item in value]
            if len(values) not in (1, batch_size) or len(set(values)) != 1:
                raise ValueError(
                    "`sample['num_condition_frames']` must be uniform scalar or [B], "
                    f"got {values} for B={batch_size}."
                )
            count = values[0]
        else:
            count = int(value)
        if not (1 <= count < num_video_frames):
            raise ValueError(
                "`num_condition_frames` must include the current frame and leave at least one target, "
                f"got {count} for T={num_video_frames}."
            )
        return count

    @staticmethod
    def _validate_image_edit_padding(
        image_is_pad: Optional[torch.Tensor],
        *,
        sample_index: int,
        current_condition_index: int = 0,
    ) -> None:
        if image_is_pad is not None and bool(image_is_pad[sample_index, current_condition_index]):
            raise ValueError(
                f"Lance image edit sample {sample_index} has a padded first frame/current "
                f"condition at index {current_condition_index}."
            )

    def _sample_cached_vae_posteriors(
        self,
        sample: dict[str, Any],
        *,
        batch_size: int,
        latent_h: int,
        latent_w: int,
        num_video_frames: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        mu = sample.get("vae_posterior_mu")
        log_var = sample.get("vae_posterior_log_var")
        if mu is None and log_var is None:
            return None
        if not isinstance(mu, torch.Tensor) or not isinstance(log_var, torch.Tensor):
            raise TypeError(
                "Cached VAE posterior requires tensor fields "
                "`vae_posterior_mu` and `vae_posterior_log_var`."
            )
        z_channels = int(self.vae.vae_config.z_channels)
        if num_video_frames is None:
            if mu.ndim < 2:
                raise ValueError(
                    "Cached VAE posterior must include a frame dimension, "
                    f"got shape {tuple(mu.shape)}."
                )
            num_video_frames = int(mu.shape[1])
        expected = (batch_size, int(num_video_frames), z_channels, 1, latent_h, latent_w)
        if tuple(mu.shape) != expected or tuple(log_var.shape) != expected:
            raise ValueError(
                "Cached VAE posterior shape mismatch: "
                f"expected mu/log_var {expected}, got {tuple(mu.shape)}/{tuple(log_var.shape)}"
            )
        if not torch.is_floating_point(mu) or not torch.is_floating_point(log_var):
            raise TypeError(
                "Cached VAE posterior must be floating point, "
                f"got {mu.dtype}/{log_var.dtype}."
            )

        # The online WanVideoVAE path reparameterizes in FP32 and only casts to
        # the Lance latent dtype afterwards. Keep that order so caching does not
        # silently change the sampling distribution.
        mu = mu.to(device=self.device, dtype=torch.float32, non_blocking=True)
        log_var = log_var.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if bool(getattr(self.vae, "use_sample", True)):
            latent = mu + torch.exp(0.5 * log_var) * torch.randn_like(log_var)
        else:
            latent = mu
        return latent.permute(0, 1, 3, 4, 5, 2).contiguous()

    def _build_packed_inputs(self, sample: dict[str, Any], *, encode_latents: bool = True) -> dict[str, Any]:
        video, prompts, image_is_pad = self._validate_sample(sample)
        video = video.to(device=self.device, dtype=torch.float32)
        b, _, num_video_frames, h, w = video.shape
        num_condition_frames = self._resolve_num_condition_frames(
            sample,
            batch_size=b,
            num_video_frames=num_video_frames,
        )
        current_condition_index = num_condition_frames - 1
        num_target_frames = num_video_frames - num_condition_frames
        latent_t, latent_h, latent_w = 1, h // 16, w // 16
        if latent_h > self.max_latent_size or latent_w > self.max_latent_size:
            raise ValueError(
                f"Lance_3B target latent H/W must be <= {self.max_latent_size}, "
                f"got latent_h={latent_h}, latent_w={latent_w} from HxW=({h},{w})."
            )
        latent_tokens_per_image = latent_t * latent_h * latent_w
        if latent_tokens_per_image > self.max_latent_size * self.max_latent_size:
            raise ValueError(f"Target latent tokens exceed Lance_3B capacity: {latent_tokens_per_image}")
        cached_vae_latents = self._sample_cached_vae_posteriors(
            sample,
            batch_size=b,
            latent_h=latent_h,
            latent_w=latent_w,
            num_video_frames=num_video_frames,
        )

        data: dict[str, Any] = {
            "sample_lens": [],
            "sample_type": [],
            "sample_N_target": [],
            "split_lens": [],
            "attn_modes": [],
            "packed_text_ids": [],
            "packed_text_indexes": [],
            "packed_position_ids": [],
            "padded_videos": [],
            "vae_data_mode": [],
            "patchified_vae_latent_shapes": [],
            "packed_latent_position_ids": [],
            "packed_vae_token_indexes": [],
            "packed_timesteps": [],
            "mse_loss_indexes": [],
            "packed_vit_tokens": [],
            "vit_data_mode": [],
            "vit_token_seqlens": [],
            "packed_vit_position_ids": [],
            "packed_vit_token_indexes": [],
            "vit_video_grid_thw": [],
            "vae_video_grid_thw": [],
            "video_grid_thw": [],
            "video_sizes": [],
            "sample_task": [],
            "sample_modality": [],
        }

        curr = 0
        start_id = int(self.new_token_ids["start_of_image"])
        end_id = int(self.new_token_ids["end_of_image"])
        bos_id = int(self.new_token_ids["bos_token_id"])
        eos_id = int(self.new_token_ids["eos_token_id"])
        for i in range(b):
            self._validate_image_edit_padding(
                image_is_pad,
                sample_index=i,
                current_condition_index=current_condition_index,
            )

            sample_start = curr
            curr_rope_id = 0
            split_lens: list[int] = []
            attn_modes: list[str] = []
            sample_modality: list[int] = []
            curr_video_grid_thw: list[torch.Tensor] = []

            text_ids = [bos_id] + self.tokenizer.encode(prompts[i]) + [eos_id]
            text_len = len(text_ids)
            data["packed_text_ids"].extend(text_ids)
            data["packed_text_indexes"].extend(range(curr, curr + text_len))
            data["packed_position_ids"].extend(range(curr_rope_id, curr_rope_id + text_len))
            sample_modality.extend([MODALITY_MAP["text"]] * text_len)
            curr += text_len
            curr_rope_id += text_len
            split_lens.append(text_len)
            attn_modes.append("causal")

            # Encode every history/current condition through the ViT in
            # chronological order. Only the current condition also receives a
            # clean VAE segment, preserving the pretrained image-edit layout
            # while keeping history-token cost modest.
            for condition_idx in range(num_condition_frames):
                condition = video[i, :, condition_idx : condition_idx + 1].contiguous()
                curr, curr_rope_id = self._append_vit_condition(
                    data=data,
                    video_cthw=condition,
                    curr=curr,
                    curr_rope_id=curr_rope_id,
                    split_lens=split_lens,
                    attn_modes=attn_modes,
                    sample_modality=sample_modality,
                    curr_video_grid_thw=curr_video_grid_thw,
                )

            current = video[
                i, :, current_condition_index : current_condition_index + 1
            ].contiguous()
            curr, curr_rope_id = self._append_vae_segment(
                data=data,
                video_cthw=current,
                curr=curr,
                curr_rope_id=curr_rope_id,
                split_lens=split_lens,
                attn_modes=attn_modes,
                sample_modality=sample_modality,
                curr_video_grid_thw=curr_video_grid_thw,
                loss=False,
                timestep=float("-inf"),
                offline_latent=(
                    None
                    if cached_vae_latents is None
                    else cached_vae_latents[i, current_condition_index]
                ),
            )
            for target_idx in range(num_condition_frames, num_video_frames):
                target = video[i, :, target_idx : target_idx + 1].contiguous()
                timestep = torch.randn((), device="cpu").item()
                curr, curr_rope_id = self._append_vae_segment(
                    data=data,
                    video_cthw=target,
                    curr=curr,
                    curr_rope_id=curr_rope_id,
                    split_lens=split_lens,
                    attn_modes=attn_modes,
                    sample_modality=sample_modality,
                    curr_video_grid_thw=curr_video_grid_thw,
                    loss=True,
                    timestep=timestep,
                    offline_latent=(
                        None
                        if cached_vae_latents is None
                        else cached_vae_latents[i, target_idx]
                    ),
                )

            sample_len = curr - sample_start
            data["sample_lens"].append(sample_len)
            data["sample_type"].append("gen")
            data["sample_N_target"].append(num_target_frames)
            data["split_lens"].extend(split_lens)
            data["attn_modes"].extend(attn_modes)
            data["video_grid_thw"].append(torch.stack(curr_video_grid_thw))
            data["sample_task"].extend([SAMPLE_TASK_MAP["edit"]] * sample_len)
            data["sample_modality"].extend(sample_modality)

        packed_position_ids = torch.tensor(data["packed_position_ids"], dtype=torch.long, device=self.device)
        packed: dict[str, Any] = {
            "sequence_length": int(sum(data["sample_lens"])),
            "sample_lens": data["sample_lens"],
            "sample_type": data["sample_type"],
            "sample_N_target": data["sample_N_target"],
            "split_lens": data["split_lens"],
            "attn_modes": data["attn_modes"],
            "packed_text_ids": torch.tensor(data["packed_text_ids"], dtype=torch.long, device=self.device),
            "packed_text_indexes": torch.tensor(data["packed_text_indexes"], dtype=torch.long, device=self.device),
            "packed_position_ids": self._format_packed_position_ids(packed_position_ids),
            "patchified_vae_latent_shapes": data["patchified_vae_latent_shapes"],
            "packed_latent_position_ids": torch.cat(data["packed_latent_position_ids"], dim=0).to(device=self.device, dtype=torch.long),
            "packed_vae_token_indexes": torch.tensor(data["packed_vae_token_indexes"], dtype=torch.long, device=self.device),
            "packed_timesteps": torch.tensor(data["packed_timesteps"], dtype=torch.float32, device=self.device),
            "mse_loss_indexes": torch.tensor(data["mse_loss_indexes"], dtype=torch.long, device=self.device),
            "packed_vit_tokens": data["packed_vit_tokens"],
            "vit_data_mode": data["vit_data_mode"],
            "packed_vit_position_ids": torch.cat(data["packed_vit_position_ids"], dim=0).to(device=self.device, dtype=torch.long),
            "packed_vit_token_indexes": torch.tensor(data["packed_vit_token_indexes"], dtype=torch.long, device=self.device),
            "vit_token_seqlens": torch.tensor(data["vit_token_seqlens"], dtype=torch.int32, device=self.device),
            "vit_video_grid_thw": torch.tensor(data["vit_video_grid_thw"], dtype=torch.int32, device=self.device),
            "vae_video_grid_thw": torch.tensor(data["vae_video_grid_thw"], dtype=torch.int32, device=self.device),
            "video_grid_thw": torch.stack(data["video_grid_thw"]).to(device=self.device, dtype=torch.int32),
            "video_sizes": data["video_sizes"],
            "sample_task": torch.tensor(data["sample_task"], dtype=torch.long, device=self.device),
            "sample_modality": torch.tensor(data["sample_modality"], dtype=torch.long, device=self.device),
            # Build this from CPU-side packing metadata. Reconstructing the key
            # from the CUDA tensors in `_compute_lance_position_ids` would add a
            # device synchronization on every training step.
            "position_layout_key": self._make_position_layout_key(data),
        }
        if encode_latents:
            latent_dtype = self.lance.vae2llm.weight.dtype
            packed["padded_latent"] = [
                latent.to(device=self.device, dtype=latent_dtype)
                for latent in make_padded_latent(data["padded_videos"], data["vae_data_mode"], self.vae)
            ]
        else:
            packed["padded_videos"] = data["padded_videos"]
            packed["vae_data_mode"] = data["vae_data_mode"]

        self._validate_packed_inputs(packed)
        return packed

    @staticmethod
    def _make_position_layout_key(data: dict[str, Any]) -> tuple[Any, ...]:
        """Return an exact, hashable description of the packed mRoPE layout."""
        video_grids = tuple(
            (
                tuple(int(dim) for dim in grid.shape),
                tuple(int(value) for value in grid.reshape(-1).tolist()),
            )
            for grid in data["video_grid_thw"]
        )
        return (
            "lance_mrope_layout_v1",
            tuple(int(value) for value in data["sample_lens"]),
            tuple(int(value) for value in data["split_lens"]),
            tuple(str(value) for value in data["attn_modes"]),
            tuple(int(value) for value in data["packed_text_ids"]),
            video_grids,
            tuple(int(value) for value in data["sample_task"]),
            tuple(int(value) for value in data["sample_modality"]),
        )

    def _format_packed_position_ids(self, position_ids: torch.Tensor) -> torch.Tensor:
        if getattr(self.lance.language_model.model, "apply_qwen_2_5_vl_pos_emb", False):
            return position_ids.view(1, 1, -1).expand(3, 1, -1).contiguous()
        return position_ids

    def _is_on_model_device(self, tensor: torch.Tensor) -> bool:
        expected = torch.device(self.device)
        actual = tensor.device
        if actual.type != expected.type:
            return False
        return expected.index is None or actual.index == expected.index

    def _append_vit_condition(
        self,
        *,
        data: dict[str, Any],
        video_cthw: torch.Tensor,
        curr: int,
        curr_rope_id: int,
        split_lens: list[int],
        attn_modes: list[str],
        sample_modality: list[int],
        curr_video_grid_thw: list[torch.Tensor],
    ) -> tuple[int, int]:
        vit_video = self._prepare_vit_video(video_cthw)
        vit_tokens = patchify_video_with_merge(
            vit_video,
            self.lance.vit_patch_size,
            2,
        )
        num_vit_tokens = int(vit_tokens.shape[0] // 4)
        t, h, w = vit_video.shape[1:]
        vit_grid = [t // 2, h // self.lance.vit_patch_size, w // self.lance.vit_patch_size]

        split_len = num_vit_tokens + 2
        data["packed_text_ids"].append(int(self.new_token_ids["start_of_image"]))
        data["packed_text_indexes"].append(curr)
        curr += 1
        data["packed_vit_token_indexes"].extend(range(curr, curr + num_vit_tokens))
        data["packed_text_ids"].extend([self.image_token_id] * num_vit_tokens)
        curr += num_vit_tokens
        data["packed_text_ids"].append(int(self.new_token_ids["end_of_image"]))
        data["packed_text_indexes"].append(curr)
        curr += 1
        data["packed_position_ids"].extend([curr_rope_id] * split_len)
        curr_rope_id += 1
        data["packed_vit_tokens"].append(vit_tokens.to(device=self.device, dtype=self.torch_dtype))
        data["vit_data_mode"].append("online")
        data["vit_token_seqlens"].append(num_vit_tokens)
        data["packed_vit_position_ids"].append(torch.zeros(num_vit_tokens, dtype=torch.long, device=self.device))
        data["vit_video_grid_thw"].append(vit_grid)
        curr_video_grid_thw.append(torch.tensor(vit_grid, dtype=torch.int32))
        split_lens.append(split_len)
        attn_modes.append("full")
        sample_modality.extend([MODALITY_MAP["ref_vit"]] * split_len)
        return curr, curr_rope_id

    def _append_vae_segment(
        self,
        *,
        data: dict[str, Any],
        video_cthw: torch.Tensor,
        curr: int,
        curr_rope_id: int,
        split_lens: list[int],
        attn_modes: list[str],
        sample_modality: list[int],
        curr_video_grid_thw: list[torch.Tensor],
        loss: bool,
        timestep: float,
        offline_latent: Optional[torch.Tensor] = None,
    ) -> tuple[int, int]:
        _, frames, h_px, w_px = video_cthw.shape
        latent_t = (frames - 1) // 4 + 1
        latent_h = h_px // 16
        latent_w = w_px // 16
        num_tokens = latent_t * latent_h * latent_w
        split_len = num_tokens + 2

        if offline_latent is None:
            data["padded_videos"].append(video_cthw.to(dtype=torch.float32))
            data["vae_data_mode"].append("online")
        else:
            expected = (latent_t, latent_h, latent_w, int(self.vae.vae_config.z_channels))
            if tuple(offline_latent.shape) != expected:
                raise ValueError(
                    f"Offline VAE latent must have shape {expected}, got {tuple(offline_latent.shape)}"
                )
            data["padded_videos"].append(offline_latent)
            data["vae_data_mode"].append("offline")
        data["patchified_vae_latent_shapes"].append((latent_t, latent_h, latent_w))
        data["packed_latent_position_ids"].append(
            get_flattened_position_ids_extrapolate_video(
                latent_t,
                latent_h,
                latent_w,
                max_latent_size=self.max_latent_size,
            )
        )
        data["vae_video_grid_thw"].append([latent_t, latent_h * 2, latent_w * 2])
        data["video_sizes"].append([frames, h_px, w_px])
        curr_video_grid_thw.append(torch.tensor([latent_t, latent_h * 2, latent_w * 2], dtype=torch.int32))

        data["packed_text_ids"].append(int(self.new_token_ids["start_of_image"]))
        data["packed_text_indexes"].append(curr)
        curr += 1
        token_start = curr
        data["packed_vae_token_indexes"].extend(range(token_start, token_start + num_tokens))
        data["packed_text_ids"].extend([self.image_token_id] * num_tokens)
        if loss:
            data["mse_loss_indexes"].extend(range(token_start, token_start + num_tokens))
        curr += num_tokens
        data["packed_text_ids"].append(int(self.new_token_ids["end_of_image"]))
        data["packed_text_indexes"].append(curr)
        curr += 1
        data["packed_position_ids"].extend([curr_rope_id] * split_len)
        if not loss:
            curr_rope_id += 1
        data["packed_timesteps"].extend([float(timestep)] * num_tokens)
        split_lens.append(split_len)
        attn_modes.append("noise" if loss else "full_noise")
        modality = MODALITY_MAP["noise"] if loss else MODALITY_MAP["ref_source"]
        sample_modality.extend([modality] * split_len)
        return curr, curr_rope_id

    def _prepare_vit_video(self, image_cthw: torch.Tensor) -> torch.Tensor:
        if image_cthw.shape[1] != 1:
            raise ValueError(f"VIT condition must be a single frame [3,1,H,W], got {tuple(image_cthw.shape)}")
        image = image_cthw.repeat(1, 2, 1, 1)
        _, _, h, w = image.shape
        patch = int(self.lance.vit_patch_size)
        multiple = patch * 2
        new_h = int(math.ceil(h / multiple) * multiple)
        new_w = int(math.ceil(w / multiple) * multiple)
        if (new_h, new_w) != (h, w):
            # F.interpolate expects [N, C, H, W]. Treat temporal frames as
            # the batch dimension and then restore [C, T, H, W].
            image = F.interpolate(
                image.permute(1, 0, 2, 3),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            ).permute(1, 0, 2, 3).contiguous()
        return image

    def _validate_packed_inputs(self, packed: dict[str, Any]) -> None:
        seq_len = int(packed["sequence_length"])
        if seq_len != int(sum(packed["sample_lens"])):
            raise ValueError(f"`sequence_length` must equal sum(sample_lens), got {seq_len} vs {sum(packed['sample_lens'])}")
        for key in ("packed_text_ids", "packed_text_indexes", "packed_vae_token_indexes",
                    "packed_latent_position_ids", "packed_timesteps", "mse_loss_indexes",
                    "packed_vit_token_indexes", "packed_vit_position_ids", "sample_task", "sample_modality"):
            value = packed[key]
            if not isinstance(value, torch.Tensor) or value.ndim != 1:
                raise ValueError(f"`{key}` must be a 1D tensor, got {type(value)} shape={getattr(value, 'shape', None)}")
        position_ids = packed["packed_position_ids"]
        if not isinstance(position_ids, torch.Tensor) or position_ids.ndim not in (1, 3):
            raise ValueError(
                "`packed_position_ids` must be 1D [L] or 3D [3,B,L] for Qwen2.5-VL mRoPE, "
                f"got {type(position_ids)} shape={getattr(position_ids, 'shape', None)}"
            )
        if int(position_ids.shape[-1]) != seq_len:
            raise ValueError(
                f"`packed_position_ids` last dimension must equal sequence_length: got {tuple(position_ids.shape)} vs {seq_len}"
            )
        for key in ("packed_text_ids", "sample_task", "sample_modality"):
            if int(packed[key].numel()) != seq_len:
                raise ValueError(
                    f"`{key}` must have one entry per packed sequence token: got {packed[key].numel()} vs {seq_len}"
                )
        if int(packed["packed_text_indexes"].numel()) > int(packed["packed_text_ids"].numel()):
            raise ValueError(
                "`packed_text_indexes` should only contain indexes of textual/special tokens and therefore cannot "
                f"be longer than `packed_text_ids`: {packed['packed_text_indexes'].numel()} vs "
                f"{packed['packed_text_ids'].numel()}"
            )
        for key in ("packed_text_indexes", "packed_vae_token_indexes", "mse_loss_indexes", "packed_vit_token_indexes"):
            idx = packed[key]
            if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= seq_len):
                raise ValueError(f"`{key}` contains indexes outside [0,{seq_len}): min={int(idx.min())}, max={int(idx.max())}")
        for i, tensor in enumerate(packed["packed_vit_tokens"]):
            if not self._is_on_model_device(tensor):
                raise ValueError(
                    f"`packed_vit_tokens[{i}]` must be on {self.device}, got {tensor.device}."
                )
        if "padded_latent" in packed:
            latent_dtype = self.lance.vae2llm.weight.dtype
            for i, tensor in enumerate(packed["padded_latent"]):
                if not self._is_on_model_device(tensor) or tensor.dtype != latent_dtype:
                    raise ValueError(
                        f"`padded_latent[{i}]` must be on {self.device} with dtype {latent_dtype}, "
                        f"got device={tensor.device}, dtype={tensor.dtype}."
                    )
        n_vae = int(packed["packed_vae_token_indexes"].numel())
        if n_vae != int(packed["packed_latent_position_ids"].numel()) or n_vae != int(packed["packed_timesteps"].numel()):
            raise ValueError(
                "VAE packed token count mismatch: "
                f"indexes={n_vae}, pos={packed['packed_latent_position_ids'].numel()}, "
                f"timesteps={packed['packed_timesteps'].numel()}"
            )
        shape_tokens = sum(int(t) * int(h) * int(w) for t, h, w in packed["patchified_vae_latent_shapes"])
        if shape_tokens != n_vae:
            raise ValueError(f"`patchified_vae_latent_shapes` imply {shape_tokens} tokens, but packed VAE indexes={n_vae}")
        for t, h, w in packed["patchified_vae_latent_shapes"]:
            if int(t) * int(h) * int(w) > self.max_latent_size * self.max_latent_size:
                raise ValueError(f"Lance_3B latent segment exceeds capacity: {(t, h, w)}")
        if len(packed["attn_modes"]) != len(packed["split_lens"]):
            raise ValueError(f"`attn_modes`/`split_lens` length mismatch: {len(packed['attn_modes'])} vs {len(packed['split_lens'])}")

    def training_loss(self, sample: dict[str, Any], tiled: bool = False):
        if tiled:
            raise ValueError("Lance image edit does not support `tiled=True`.")
        inputs = self._build_packed_inputs(sample, encode_latents=True)
        out = self.lance(
            sequence_length=inputs["sequence_length"],
            packed_text_ids=inputs["packed_text_ids"],
            packed_text_indexes=inputs["packed_text_indexes"],
            sample_lens=inputs["sample_lens"],
            sample_type=inputs["sample_type"],
            sample_N_target=inputs["sample_N_target"],
            packed_position_ids=inputs["packed_position_ids"],
            split_lens=inputs["split_lens"],
            attn_modes=inputs["attn_modes"],
            packed_vit_tokens=inputs["packed_vit_tokens"],
            packed_vit_token_indexes=inputs["packed_vit_token_indexes"],
            packed_vit_position_ids=inputs["packed_vit_position_ids"],
            vit_token_seqlens=inputs["vit_token_seqlens"],
            vit_video_grid_thw=inputs["vit_video_grid_thw"],
            vae_video_grid_thw=inputs["vae_video_grid_thw"],
            video_grid_thw=inputs["video_grid_thw"],
            padded_latent=inputs["padded_latent"],
            patchified_vae_latent_shapes=inputs["patchified_vae_latent_shapes"],
            packed_latent_position_ids=inputs["packed_latent_position_ids"],
            packed_vae_token_indexes=inputs["packed_vae_token_indexes"],
            packed_timesteps=inputs["packed_timesteps"],
            mse_loss_indexes=inputs["mse_loss_indexes"],
            vit_data_mode=inputs["vit_data_mode"],
            sample_task=inputs["sample_task"],
            sample_modality=inputs["sample_modality"],
        )
        mse = out["mse"]
        if mse is None or mse.numel() == 0:
            raise ValueError("Lance returned empty MSE loss for image edit batch.")
        loss_mse = mse.float().mean(dim=-1).mean()
        loss = loss_mse * self.mse_weight
        return loss, {"loss_image_edit": float(loss.detach().item()), "loss_lance_mse": float(loss_mse.detach().item())}

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int = 2,
        num_inference_steps: Optional[int] = None,
        seed: Optional[int] = None,
        tiled: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        if tiled:
            raise ValueError("Lance image edit does not support `tiled=True`.")
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        num_frames = int(num_frames)
        if num_frames < 2:
            raise ValueError(f"`num_frames` must include one condition and at least one target frame, got {num_frames}.")
        if seed is not None:
            torch.manual_seed(int(seed))
        input_image = input_image.to(device=self.device, dtype=torch.float32)
        # Validation generation derives its number and layout of noisy targets
        # from the packed input. Repeat the condition image as a placeholder for
        # every requested target; `validation_gen` replaces all target latents
        # with noise before denoising, so their pixel values are not leaked.
        dummy_video = input_image.unsqueeze(2).repeat(1, 1, num_frames, 1, 1)
        inputs = self._build_packed_inputs(
            {"video": dummy_video, "prompt": "" if prompt is None else prompt},
            encode_latents=True,
        )
        steps = int(num_inference_steps or self.validation_num_timesteps)
        denoise_latents = self.lance.validation_gen(
            val_packed_text_ids=inputs["packed_text_ids"],
            val_packed_text_indexes=inputs["packed_text_indexes"],
            val_packed_vit_tokens=inputs["packed_vit_tokens"],
            val_packed_vit_token_indexes=inputs["packed_vit_token_indexes"],
            val_sample_lens=inputs["sample_lens"],
            val_packed_position_ids=inputs["packed_position_ids"],
            val_split_lens=inputs["split_lens"],
            val_attn_modes=inputs["attn_modes"],
            val_sample_N_target=inputs["sample_N_target"],
            vit_video_grid_thw=inputs["vit_video_grid_thw"],
            vae_video_grid_thw=inputs["vae_video_grid_thw"],
            video_grid_thw=inputs["video_grid_thw"],
            val_mse_loss_indexes=inputs["mse_loss_indexes"],
            val_packed_vae_token_indexes=inputs["packed_vae_token_indexes"],
            val_padded_latent=inputs["padded_latent"],
            video_sizes=inputs["video_sizes"],
            timestep_shift=self.validation_timestep_shift,
            num_timesteps=steps,
            cfg_text_scale=float(kwargs.get("text_cfg_scale", 1.0)),
            cfg_interval=kwargs.get("cfg_interval", [0, 1]),
            cfg_renorm_min=float(kwargs.get("cfg_renorm_min", 0.0)),
            cfg_renorm_type=str(kwargs.get("cfg_renorm_type", "global")),
            device=self.device,
            dtype=self.torch_dtype,
            new_token_ids=self.new_token_ids,
            max_samples=1,
            validation_noise_seed=-1 if seed is None else int(seed),
            apply_chat_template=False,
            apply_qwen_2_5_vl_pos_emb=True,
            image_token_id=self.image_token_id,
            vit_data_mode=inputs["vit_data_mode"],
            sample_task=inputs["sample_task"],
            sample_modality=inputs["sample_modality"],
        )
        if not denoise_latents or not denoise_latents[0]:
            raise RuntimeError("Lance validation_gen returned no latents.")
        generated_latents = list(denoise_latents[0])
        expected_targets = num_frames - 1
        if len(generated_latents) != num_frames:
            raise RuntimeError(
                "Lance validation_gen segment count mismatch: "
                f"expected {num_frames} (condition + {expected_targets} targets), "
                f"got {len(generated_latents)}."
            )
        # `validation_gen` returns every VAE segment, including the clean
        # condition segment. Only the final N target segments are predictions.
        target_latents = generated_latents[-expected_targets:]
        decoded_targets = self.vae.vae_decode(target_latents)
        if len(decoded_targets) != expected_targets:
            raise RuntimeError(
                "Lance VAE decode target count mismatch: "
                f"expected {expected_targets}, got {len(decoded_targets)}."
            )
        first_frame = self._tensor_image_to_pil(input_image[0])
        predicted_frames = []
        for target_idx, decoded in enumerate(decoded_targets):
            if decoded.ndim != 4 or decoded.shape[0] != 3 or decoded.shape[1] < 1:
                raise RuntimeError(
                    "Lance VAE decoded target must be [3,T,H,W] with T>=1, "
                    f"got target {target_idx} shape {tuple(decoded.shape)}."
                )
            predicted_frames.append(self._tensor_image_to_pil(decoded[:, 0]))
        return {"video": [first_frame, *predicted_frames]}

    @staticmethod
    def _tensor_image_to_pil(image: torch.Tensor) -> Image.Image:
        arr = ((image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8)
        return Image.fromarray(arr.permute(1, 2, 0).numpy())

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "dit": self.lance.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "ema": self.ema_state,
            "model_paths": {
                "model_path": self.model_path,
                "vit_path": self.vit_path,
                "vae_path": self.vae_path,
            },
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        self.lance.load_state_dict(payload["dit"], strict=False)
        self.ema_state = payload.get("ema", None)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
