from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from einops import rearrange

from fastwam.utils.logging_config import get_logger

from .lance.image_edit import LanceImageEditModel
from .lance.common.val.utils import make_packed_vit_token_embed, map_splits_to_samples
from .lance.data.common import shift_position_ids
from .lance.data.data_utils import prepare_attention_mask_per_sample
from .lance.modeling.lance import Lance
from .lance.modeling.lance.qwen2_navit import apply_multimodal_rotary_pos_emb, apply_rotary_pos_emb
from .lance.modeling.qwen2 import Qwen2Tokenizer
from .lance.modeling.vae.wan.model import WanVideoVAE
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.models.wan22.wan_video_dit import modulate, rope_apply


logger = get_logger(__name__)


class NextWAMModel(LanceImageEditModel):
    """Lance image-edit VAM adapter with an action expert.

    The image-edit branch is kept on the existing Lance packed-sequence path.
    Action tokens are trained with flow matching and cross-attend to Lance hidden
    states from the same packed sample.
    """

    POSITION_IDS_CACHE_SIZE = 16

    def __init__(
        self,
        *,
        lance: Lance,
        vae: WanVideoVAE,
        tokenizer: Qwen2Tokenizer,
        new_token_ids: dict[str, int],
        action_expert: ActionDiT,
        model_path: str,
        vit_path: str,
        vae_path: str,
        proprio_dim: Optional[int] = None,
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
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_flow_mode: str = "wan_shifted",
        loss_lambda_image: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_action_attends: str = "condition",
        detach_lance_context: bool = False,
    ):
        super().__init__(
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
        self.action_expert = action_expert.to(device=self.device, dtype=self.torch_dtype)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            if self.proprio_dim <= 0:
                raise ValueError(f"`proprio_dim` must be positive, got {self.proprio_dim}.")
            self.proprio_encoder = torch.nn.Linear(
                self.proprio_dim,
                self.action_expert.text_dim,
                device=self.device,
                dtype=self.torch_dtype,
            )
        else:
            self.proprio_encoder = None
        self.action_flow_mode = str(action_flow_mode).strip().lower()
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(action_num_train_timesteps),
            shift=float(action_train_shift),
            flow_mode=self.action_flow_mode,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(action_num_train_timesteps),
            shift=float(action_infer_shift),
            flow_mode=self.action_flow_mode,
        )
        logger.info("Configured NextWAM action flow mode: %s", self.action_flow_mode)
        self.loss_lambda_image = float(loss_lambda_image)
        self.loss_lambda_action = float(loss_lambda_action)
        self.mot_action_attends = str(mot_action_attends)
        self.detach_lance_context = bool(detach_lance_context)
        self._position_ids_cache: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()

        self._validate_action_expert_alignment()
        self.action_expert_param_count = sum(p.numel() for p in self.action_expert.parameters())
        self.action_expert_trainable_param_count = sum(
            p.numel() for p in self.action_expert.parameters() if p.requires_grad
        )
        logger.info(
            "Initialized Lance action expert: params=%s (%s), trainable=%s (%s)",
            f"{self.action_expert_param_count:,}",
            self._format_param_count(self.action_expert_param_count),
            f"{self.action_expert_trainable_param_count:,}",
            self._format_param_count(self.action_expert_trainable_param_count),
        )
        if self.proprio_encoder is not None:
            logger.info(
                "Enabled NextWAM proprio conditioning: proprio_dim=%d, context_dim=%d, params=%s",
                self.proprio_dim,
                self.action_expert.text_dim,
                f"{sum(p.numel() for p in self.proprio_encoder.parameters()):,}",
            )
        self.apply_trainable_policy()

    @classmethod
    def from_lance_pretrained(
        cls,
        *,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_action_dit_load_from_pretrain: bool = False,
        zero_init_action_head: bool = False,
        proprio_dim: Optional[int] = None,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        action_flow_mode: str = "wan_shifted",
        loss_lambda_image: float = 1.0,
        loss_lambda_action: float = 1.0,
        mot_action_attends: str = "condition",
        detach_lance_context: bool = False,
        **kwargs,
    ) -> "NextWAMModel":
        image_model = LanceImageEditModel.from_lance_pretrained(**kwargs)
        resolved_action_config = cls._resolve_action_config(image_model, action_dit_config)
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=resolved_action_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=bool(skip_action_dit_load_from_pretrain),
            device=str(image_model.device),
            torch_dtype=image_model.torch_dtype,
        )
        if zero_init_action_head:
            torch.nn.init.zeros_(action_expert.head.weight)
            if action_expert.head.bias is not None:
                torch.nn.init.zeros_(action_expert.head.bias)
            logger.info("Zero-initialized NextWAM ActionDiT output head.")
        return cls(
            lance=image_model.lance,
            vae=image_model.vae,
            tokenizer=image_model.tokenizer,
            new_token_ids=image_model.new_token_ids,
            action_expert=action_expert,
            proprio_dim=proprio_dim,
            model_path=image_model.model_path,
            vit_path=image_model.vit_path,
            vae_path=image_model.vae_path,
            device=str(image_model.device),
            torch_dtype=image_model.torch_dtype,
            max_latent_size=image_model.max_latent_size,
            max_num_frames=image_model.max_num_frames,
            latent_patch_size=image_model.latent_patch_size,
            timestep_shift=image_model.timestep_shift,
            validation_timestep_shift=image_model.validation_timestep_shift,
            validation_num_timesteps=image_model.validation_num_timesteps,
            mse_weight=image_model.mse_weight,
            ce_weight=image_model.ce_weight,
            freeze_llm=image_model.freeze_llm,
            freeze_llm_embed_tokens=image_model.freeze_llm_embed_tokens,
            freeze_und_params=image_model.freeze_und_params,
            freeze_und=image_model.freeze_und,
            freeze_vit=image_model.freeze_vit,
            freeze_vae=image_model.freeze_vae,
            use_ema=image_model.use_ema,
            ema_decay=image_model.ema_decay,
            ema_start_steps=image_model.ema_start_steps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            action_flow_mode=action_flow_mode,
            loss_lambda_image=loss_lambda_image,
            loss_lambda_action=loss_lambda_action,
            mot_action_attends=mot_action_attends,
            detach_lance_context=detach_lance_context,
        )

    @staticmethod
    def _resolve_action_config(
        image_model: LanceImageEditModel,
        action_dit_config: dict[str, Any],
    ) -> dict[str, Any]:
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required for NextWAMModel.")
        cfg = dict(action_dit_config)
        if "action_dim" not in cfg:
            raise ValueError("`action_dit_config['action_dim']` is required for NextWAMModel.")

        llm_cfg = image_model.lance.language_model.config
        hidden_size = int(llm_cfg.hidden_size)
        num_heads = int(llm_cfg.num_attention_heads)
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"Lance hidden_size must be divisible by num_attention_heads, got {hidden_size}/{num_heads}."
            )
        # Match FastEditWAM's action expert pattern: the action expert can be
        # narrower than the image model; only the mixed-attention projection
        # geometry must align.
        cfg.setdefault("hidden_dim", 512)
        cfg.setdefault("ffn_dim", int(cfg["hidden_dim"]) * 4)
        cfg.setdefault("text_dim", hidden_size)
        cfg.setdefault("freq_dim", 256)
        cfg.setdefault("eps", float(getattr(llm_cfg, "rms_norm_eps", 1e-6)))
        cfg.setdefault("num_heads", num_heads)
        cfg.setdefault("attn_head_dim", hidden_size // num_heads)
        cfg.setdefault("num_layers", int(llm_cfg.num_hidden_layers))
        cfg.setdefault("use_gradient_checkpointing", False)
        return cfg

    @staticmethod
    def _format_param_count(num_params: int) -> str:
        if num_params >= 1_000_000_000:
            return f"{num_params / 1_000_000_000:.2f}B"
        if num_params >= 1_000_000:
            return f"{num_params / 1_000_000:.2f}M"
        if num_params >= 1_000:
            return f"{num_params / 1_000:.2f}K"
        return str(num_params)

    def _validate_action_expert_alignment(self) -> None:
        llm_cfg = self.lance.language_model.config
        hidden_size = int(llm_cfg.hidden_size)
        num_heads = int(llm_cfg.num_attention_heads)
        attn_head_dim = hidden_size // num_heads
        num_layers = int(llm_cfg.num_hidden_layers)
        checks = {
            "num_heads": (int(self.action_expert.num_heads), num_heads),
            "attn_head_dim": (int(self.action_expert.attn_head_dim), attn_head_dim),
            "num_layers": (len(self.action_expert.blocks), num_layers),
            "text_dim": (int(self.action_expert.text_dim), hidden_size),
        }
        mismatches = [f"{name}: got {got}, expected {expected}" for name, (got, expected) in checks.items() if got != expected]
        if mismatches:
            raise ValueError("Lance action expert config must align with Lance LLM: " + "; ".join(mismatches))

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if hasattr(self, "action_expert"):
            self.action_expert.to(*args, **kwargs)
        if getattr(self, "proprio_encoder", None) is not None:
            self.proprio_encoder.to(*args, **kwargs)
        return self

    def apply_trainable_policy(self) -> None:
        super().apply_trainable_policy()
        if hasattr(self, "action_expert"):
            self.action_expert.train()
            self.action_expert.requires_grad_(True)
        if getattr(self, "proprio_encoder", None) is not None:
            self.proprio_encoder.train()
            self.proprio_encoder.requires_grad_(True)

    def get_trainable_parameters(self) -> list[torch.nn.Parameter]:
        self.apply_trainable_policy()
        return [p for p in self.parameters() if p.requires_grad]

    def _validate_action_sample(
        self,
        sample: dict[str, Any],
        *,
        batch_size: int,
        num_target_frames: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if "action" not in sample:
            raise ValueError("`sample['action']` is required for NextWAM training.")
        action = sample["action"]
        if not isinstance(action, torch.Tensor):
            raise TypeError(f"`sample['action']` must be a torch.Tensor, got {type(action)}")
        if action.ndim == 2 and batch_size == 1:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B,T,A], got shape {tuple(action.shape)}")
        if action.shape[0] != batch_size:
            raise ValueError(f"Action batch mismatch: action B={action.shape[0]} vs video B={batch_size}")
        if action.shape[2] != self.action_expert.action_dim:
            raise ValueError(
                f"Action dim mismatch: action A={action.shape[2]} vs expert action_dim={self.action_expert.action_dim}"
            )
        if action.shape[1] <= 0:
            raise ValueError(f"Action horizon must be positive, got {action.shape[1]}")
        if num_target_frames <= 0 or action.shape[1] % num_target_frames != 0:
            raise ValueError(
                "`sample['action']` temporal dimension must be divisible by future image targets "
                f"({num_target_frames}), got {action.shape[1]}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if not isinstance(action_is_pad, torch.Tensor):
                raise TypeError(f"`sample['action_is_pad']` must be a torch.Tensor, got {type(action_is_pad)}")
            if action_is_pad.ndim == 1 and batch_size == 1:
                action_is_pad = action_is_pad.unsqueeze(0)
            if action_is_pad.shape != action.shape[:2]:
                raise ValueError(
                    f"`sample['action_is_pad']` must have shape {tuple(action.shape[:2])}, "
                    f"got {tuple(action_is_pad.shape)}"
                )
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True), action_is_pad

    def _build_proprio_context(
        self,
        proprio: Optional[torch.Tensor],
        *,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None:
            if proprio is not None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` disables proprio conditioning.")
            return (
                torch.zeros(
                    (batch_size, 1, self.action_expert.text_dim),
                    device=self.device,
                    dtype=self.torch_dtype,
                ),
                torch.zeros((batch_size, 1), device=self.device, dtype=torch.bool),
            )
        if proprio is None:
            raise ValueError("`proprio` is required when `proprio_dim` is enabled.")
        if not isinstance(proprio, torch.Tensor):
            raise TypeError(f"`proprio` must be a torch.Tensor, got {type(proprio)}")
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B,D], got shape {tuple(proprio.shape)}")
        if proprio.shape[0] != batch_size:
            raise ValueError(f"Proprio batch mismatch: proprio B={proprio.shape[0]} vs expected B={batch_size}")
        if proprio.shape[1] != self.proprio_dim:
            raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
        proprio = proprio.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context = self.proprio_encoder(proprio).unsqueeze(1)
        context_mask = torch.ones((batch_size, 1), device=self.device, dtype=torch.bool)
        return context, context_mask

    def _proprio_context_from_sample(
        self,
        sample: dict[str, Any],
        *,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proprio = sample.get("proprio")
        if self.proprio_encoder is None:
            return self._build_proprio_context(None, batch_size=batch_size)
        if proprio is None:
            raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
        if not isinstance(proprio, torch.Tensor):
            raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
        if proprio.ndim != 3:
            raise ValueError(f"`sample['proprio']` must be 3D [B,T,D], got shape {tuple(proprio.shape)}")
        if proprio.shape[1] <= 0:
            raise ValueError("`sample['proprio']` must contain at least one observation timestep.")
        return self._build_proprio_context(proprio[:, 0, :], batch_size=batch_size)

    def _build_action_context(
        self,
        hidden_state: torch.Tensor,
        inputs: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_state.ndim != 2:
            raise ValueError(f"`hidden_state` must be [L,D], got shape {tuple(hidden_state.shape)}")
        if self.detach_lance_context:
            hidden_state = hidden_state.detach()

        sample_lens = [int(x) for x in inputs["sample_lens"]]
        starts = torch.tensor([0] + sample_lens[:-1], device=hidden_state.device, dtype=torch.long).cumsum(0)
        selected: list[torch.Tensor] = []
        mode = self.mot_action_attends
        for sample_idx, start in enumerate(starts.tolist()):
            end = start + sample_lens[sample_idx]
            if mode == "all":
                idx = torch.arange(start, end, device=hidden_state.device, dtype=torch.long)
            elif mode == "target_vae":
                packed = inputs["mse_loss_indexes"]
                mask = (packed >= start) & (packed < end)
                idx = packed[mask]
            elif mode == "vae":
                packed = inputs["packed_vae_token_indexes"]
                mask = (packed >= start) & (packed < end)
                idx = packed[mask]
            else:
                raise ValueError(
                    "`mot_action_attends` must be one of ['all', 'vae', 'target_vae'], "
                    f"got {mode!r}."
                )
            if idx.numel() == 0:
                raise ValueError(f"No Lance context tokens selected for sample {sample_idx} with mode={mode!r}.")
            selected.append(hidden_state[idx])

        max_len = max(int(x.shape[0]) for x in selected)
        context = hidden_state.new_zeros((len(selected), max_len, hidden_state.shape[-1]))
        mask = torch.zeros((len(selected), max_len), dtype=torch.bool, device=hidden_state.device)
        for i, seq in enumerate(selected):
            context[i, : seq.shape[0]] = seq
            mask[i, : seq.shape[0]] = True
        return context.to(dtype=self.torch_dtype), mask

    def _compute_lance_position_ids(self, inputs: dict[str, Any]) -> torch.Tensor:
        if not getattr(self.lance.language_model.model, "apply_qwen_2_5_vl_pos_emb", False):
            return inputs["packed_position_ids"]

        layout_key = inputs.get("position_layout_key")
        cache_key = (
            (layout_key, self._rope_config_signature())
            if layout_key is not None
            else None
        )
        cache = getattr(self, "_position_ids_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._position_ids_cache = cache
        if cache_key is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                if self._position_ids_are_compatible(cached, inputs):
                    cache.move_to_end(cache_key)
                    return cached
                # Never reuse a stale tensor after a device move or a malformed
                # entry. The normal compute path below repairs the cache.
                del cache[cache_key]

        packed_position_ids = []
        sample_lens = inputs["sample_lens"]
        split_lens = inputs["split_lens"]
        attn_modes = inputs["attn_modes"]
        sample_splits = map_splits_to_samples(sample_lens, split_lens)
        sample_starts = [0]
        for sample_len in sample_lens:
            sample_starts.append(sample_starts[-1] + int(sample_len))
        for i_sample in range(len(sample_lens)):
            sample_start = sample_starts[i_sample]
            sample_end = sample_starts[i_sample + 1]
            text_ids = inputs["packed_text_ids"][sample_start:sample_end]
            left, right = sample_splits[i_sample][0], sample_splits[i_sample][-1] + 1
            grid_thw_rope = inputs["video_grid_thw"][i_sample]
            i_sample_task = inputs["sample_task"][sample_start:sample_end]
            i_sample_modality = inputs["sample_modality"][sample_start:sample_end]

            current_packed_position_ids, _ = self.lance.language_model.get_rope_index(
                input_ids=text_ids.unsqueeze(0),
                image_grid_thw=grid_thw_rope,
                video_grid_thw=grid_thw_rope,
                second_per_grid_ts=[1.0] * len(grid_thw_rope),
                attention_mask=torch.ones([1, len(text_ids)], dtype=torch.long, device=self.device),
            )
            current_packed_position_ids = shift_position_ids(
                current_packed_position_ids,
                pos_shift=1000,
                attn_modes=attn_modes[left:right],
                split_lens=split_lens[left:right],
                shift_attn_mode=["full_noise", "full"],
                pro_type=10,
                i_sample_task=i_sample_task,
                i_sample_modality=i_sample_modality,
            )
            packed_position_ids.append(current_packed_position_ids)
        packed_position_ids = torch.cat(packed_position_ids, dim=-1)
        if not self._position_ids_are_compatible(packed_position_ids, inputs):
            raise ValueError(
                "NextWAM mRoPE position ids must be int64 [3,1,L] on the packed-text device: "
                f"position_ids={tuple(packed_position_ids.shape)}, dtype={packed_position_ids.dtype}, "
                f"device={packed_position_ids.device}; expected L={inputs['sequence_length']}, "
                f"device={inputs['packed_text_ids'].device}."
            )
        if cache_key is not None:
            cache[cache_key] = packed_position_ids.detach()
            cache.move_to_end(cache_key)
            while len(cache) > self.POSITION_IDS_CACHE_SIZE:
                cache.popitem(last=False)
        return packed_position_ids

    def _rope_config_signature(self) -> tuple[Any, ...]:
        """Cover model configuration values read by Qwen2.5-VL get_rope_index."""
        config = getattr(self.lance.language_model, "config", None)
        if config is None:
            return ("missing_config",)
        vision_config = getattr(config, "vision_config", {})

        def vision_value(name: str) -> Any:
            if isinstance(vision_config, dict):
                return vision_config.get(name)
            return getattr(vision_config, name, None)

        return (
            getattr(config, "image_token_id", None),
            getattr(config, "video_token_id", None),
            getattr(config, "vision_start_token_id", None),
            vision_value("spatial_merge_size"),
            vision_value("tokens_per_second"),
        )

    @staticmethod
    def _position_ids_are_compatible(
        position_ids: torch.Tensor,
        inputs: dict[str, Any],
    ) -> bool:
        return (
            isinstance(position_ids, torch.Tensor)
            and position_ids.ndim == 3
            and tuple(position_ids.shape[:2]) == (3, 1)
            and int(position_ids.shape[-1]) == int(inputs["sequence_length"])
            and position_ids.device == inputs["packed_text_ids"].device
            and position_ids.dtype == torch.long
        )

    def _prepare_lance_train_state(self, inputs: dict[str, Any]) -> dict[str, Any]:
        sequence_length = int(inputs["sequence_length"])
        packed_text_ids = inputs["packed_text_ids"]
        packed_text_indexes = inputs["packed_text_indexes"]
        packed_vit_token_indexes = inputs["packed_vit_token_indexes"]
        packed_vae_token_indexes = inputs["packed_vae_token_indexes"]

        text_embedding = self.lance.language_model.model.embed_tokens(packed_text_ids)
        packed_sequence = text_embedding.new_zeros((sequence_length, self.lance.hidden_size))
        packed_sequence[packed_text_indexes] = text_embedding[packed_text_indexes]

        if inputs["attn_modes"].count("full") > 0:
            with torch.no_grad():
                packed_vit_token_embed = make_packed_vit_token_embed(
                    inputs["packed_vit_tokens"],
                    inputs["vit_data_mode"],
                    inputs["vit_video_grid_thw"],
                    self.lance.vit_model,
                )
            if self.lance.vit_type == "qwen2_5_vl":
                packed_vit_token_embed = self.lance.connector(packed_vit_token_embed)
            packed_sequence[packed_vit_token_indexes] = packed_vit_token_embed.to(dtype=packed_sequence.dtype)

        pt, ph, pw = self.lance.latent_patch_size
        packed_latent = []
        for latent, (t, h, w) in zip(inputs["padded_latent"], inputs["patchified_vae_latent_shapes"]):
            patches = rearrange(
                latent,
                "(t pt) (h ph) (w pw) c -> (t h w) (pt ph pw c)",
                t=t,
                pt=pt,
                h=h,
                ph=ph,
                w=w,
                pw=pw,
            )
            packed_latent.append(patches)
        packed_latent_clean = torch.cat(packed_latent, dim=0)
        noise = torch.randn_like(packed_latent_clean)
        packed_timesteps = inputs["packed_timesteps"]
        if getattr(self.lance.training_args, "incre_time_pro", 0) <= 0:
            packed_timesteps = torch.sigmoid(packed_timesteps)
        packed_timesteps = self.lance.timestep_shift * packed_timesteps / (
            1 + (self.lance.timestep_shift - 1) * packed_timesteps
        )
        noisy_latent = (1 - packed_timesteps[:, None]) * packed_latent_clean + packed_timesteps[:, None] * noise
        timestep_embeds = self.lance.time_embedder(packed_timesteps)
        latent_pos_embed = self.lance.latent_pos_embed(inputs["packed_latent_position_ids"])
        vae_embed = self.lance._vae2llm(noisy_latent) + timestep_embeds + latent_pos_embed
        packed_sequence[packed_vae_token_indexes] = vae_embed.to(dtype=packed_sequence.dtype)

        packed_und_token_indexes = packed_text_indexes
        if packed_vit_token_indexes is not None and packed_vit_token_indexes.numel() > 0:
            packed_und_token_indexes = torch.cat([packed_text_indexes, packed_vit_token_indexes], dim=0)

        packed_position_ids = self._compute_lance_position_ids(inputs)
        model = self.lance.language_model.model
        if getattr(model, "apply_qwen_2_5_vl_pos_emb", False):
            packed_position_embeddings = model.rotary_emb(packed_sequence.unsqueeze(0), packed_position_ids)
            apply_qwen_2_5_vl_pos_emb = True
        else:
            cos, sin = model.rotary_emb(packed_sequence, packed_position_ids.unsqueeze(0))
            packed_position_embeddings = (cos.squeeze(0), sin.squeeze(0))
            apply_qwen_2_5_vl_pos_emb = False

        return {
            "packed_sequence": packed_sequence,
            "packed_position_embeddings": packed_position_embeddings,
            "apply_qwen_2_5_vl_pos_emb": apply_qwen_2_5_vl_pos_emb,
            "packed_und_token_indexes": packed_und_token_indexes,
            "packed_gen_token_indexes": packed_vae_token_indexes,
            "target": noise - packed_latent_clean,
            "has_mse": packed_timesteps > 0,
        }

    def _prepare_action_train_state(
        self,
        action: torch.Tensor,
        batch_size: int,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> dict[str, Any]:
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        return {
            "pre": action_pre,
            "target": target_action,
            "timestep": timestep_action,
        }

    def _lance_layer_attention_io(
        self,
        layer,
        packed_sequence: torch.Tensor,
        packed_position_embeddings,
        packed_und_token_indexes: torch.Tensor,
        packed_gen_token_indexes: torch.Tensor,
        apply_qwen_2_5_vl_pos_emb: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attn = layer.self_attn
        normed = packed_sequence.new_zeros(packed_sequence.shape)
        normed[packed_und_token_indexes] = layer.input_layernorm(packed_sequence[packed_und_token_indexes])
        normed[packed_gen_token_indexes] = layer.input_layernorm_moe_gen(packed_sequence[packed_gen_token_indexes])

        q = normed.new_zeros((normed.shape[0], attn.num_heads * attn.head_dim))
        k = normed.new_zeros((normed.shape[0], attn.num_key_value_heads * attn.head_dim))
        v = normed.new_zeros((normed.shape[0], attn.num_key_value_heads * attn.head_dim))
        und = normed[packed_und_token_indexes]
        gen = normed[packed_gen_token_indexes]
        q[packed_und_token_indexes] = attn.q_proj(und)
        q[packed_gen_token_indexes] = attn.q_proj_moe_gen(gen)
        k[packed_und_token_indexes] = attn.k_proj(und)
        k[packed_gen_token_indexes] = attn.k_proj_moe_gen(gen)
        v[packed_und_token_indexes] = attn.v_proj(und)
        v[packed_gen_token_indexes] = attn.v_proj_moe_gen(gen)

        q = q.view(-1, attn.num_heads, attn.head_dim)
        k = k.view(-1, attn.num_key_value_heads, attn.head_dim)
        v = v.view(-1, attn.num_key_value_heads, attn.head_dim)
        if self.lance.language_model.config.freeze_und:
            v[packed_und_token_indexes] = v[packed_und_token_indexes].detach()

        q_norm = q.new_zeros(q.shape)
        k_norm = k.new_zeros(k.shape)
        q_norm[packed_und_token_indexes] = attn.q_norm(q[packed_und_token_indexes])
        k_norm[packed_und_token_indexes] = attn.k_norm(k[packed_und_token_indexes])
        if self.lance.language_model.config.freeze_und:
            q_norm[packed_und_token_indexes] = q_norm[packed_und_token_indexes].detach()
            k_norm[packed_und_token_indexes] = k_norm[packed_und_token_indexes].detach()
        q_norm[packed_gen_token_indexes] = attn.q_norm_moe_gen(q[packed_gen_token_indexes])
        k_norm[packed_gen_token_indexes] = attn.k_norm_moe_gen(k[packed_gen_token_indexes])

        packed_cos, packed_sin = packed_position_embeddings
        if apply_qwen_2_5_vl_pos_emb:
            q_mrope = rearrange(q_norm, "l (b h) d -> b h l d", h=attn.num_heads)
            k_mrope = rearrange(k_norm, "l (b h) d -> b h l d", h=attn.num_key_value_heads)
            q_mrope, k_mrope = apply_multimodal_rotary_pos_emb(
                q_mrope,
                k_mrope,
                packed_cos,
                packed_sin,
                attn.config.rope_scaling["mrope_section"],
            )
            q_norm = rearrange(q_mrope, "b h l d -> l (b h) d")
            k_norm = rearrange(k_mrope, "b h l d -> l (b h) d")
        else:
            q_norm, k_norm = apply_rotary_pos_emb(q_norm, k_norm, packed_cos, packed_sin, unsqueeze_dim=1)

        if attn.num_key_value_groups > 1:
            k_norm = k_norm[:, :, None, :].repeat(1, 1, attn.num_key_value_groups, 1)
            k_norm = k_norm.reshape(-1, attn.num_heads, attn.head_dim)
            v = v[:, :, None, :].repeat(1, 1, attn.num_key_value_groups, 1)
            v = v.reshape(-1, attn.num_heads, attn.head_dim)
        return normed, q_norm, k_norm, v

    def _action_layer_attention_io(
        self,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=1)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)
        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        q = rope_apply(q, freqs, block.num_heads).view(x.shape[0], x.shape[1], block.num_heads, block.attn_head_dim)
        k = rope_apply(k, freqs, block.num_heads).view(x.shape[0], x.shape[1], block.num_heads, block.attn_head_dim)
        v = v.view(x.shape[0], x.shape[1], block.num_heads, block.attn_head_dim)
        return q, k, v, {
            "residual_x": x,
            "gate_msa": gate_msa,
            "shift_mlp": shift_mlp,
            "scale_mlp": scale_mlp,
            "gate_mlp": gate_mlp,
        }

    def _lance_attention_mask_per_sample(
        self,
        inputs: dict[str, Any],
        sample_idx: int,
    ) -> torch.Tensor:
        sample_splits = map_splits_to_samples(inputs["sample_lens"], inputs["split_lens"])
        left, right = sample_splits[sample_idx][0], sample_splits[sample_idx][-1] + 1
        attn_modes = [
            "full" if mode in ("full_noise", "full_noise_target") else mode
            for mode in inputs["attn_modes"][left:right]
        ]
        return prepare_attention_mask_per_sample(
            inputs["split_lens"][left:right],
            attn_modes,
            device=self.device,
        )

    def _action_to_lance_mask(
        self,
        inputs: dict[str, Any],
        sample_start: int,
        sample_end: int,
    ) -> torch.Tensor:
        mode = self.mot_action_attends
        modality = inputs["sample_modality"][sample_start:sample_end]
        if mode == "condition":
            allow = modality != -999
            allow &= modality != 1  # noise
        elif mode == "all":
            allow = torch.ones_like(modality, dtype=torch.bool)
        elif mode == "vae_condition":
            allow = modality == 2  # ref_source
        elif mode == "target_vae":
            local = torch.arange(sample_start, sample_end, device=self.device)
            allow = torch.isin(local, inputs["mse_loss_indexes"])
        else:
            raise ValueError(
                "`mot_action_attends` must be one of ['condition', 'all', 'vae_condition', 'target_vae'], "
                f"got {mode!r}."
            )
        if not bool(allow.any().item()):
            raise ValueError(f"No Lance tokens selected for action attention with mode={mode!r}.")
        return allow

    def _joint_attention_mask(
        self,
        lance_mask: torch.Tensor,
        action_to_lance: torch.Tensor,
        action_seq_len: int,
    ) -> torch.Tensor:
        lance_seq_len = int(lance_mask.shape[0])
        total = lance_seq_len + int(action_seq_len)
        mask = torch.full((total, total), float("-inf"), device=self.device, dtype=torch.float32)
        mask[:lance_seq_len, :lance_seq_len] = lance_mask.to(device=self.device, dtype=torch.float32)
        mask[lance_seq_len:, lance_seq_len:] = 0.0
        mask[lance_seq_len:, :lance_seq_len] = torch.where(
            action_to_lance.view(1, lance_seq_len),
            torch.zeros((action_seq_len, lance_seq_len), device=self.device),
            torch.full((action_seq_len, lance_seq_len), float("-inf"), device=self.device),
        )
        return mask

    @staticmethod
    def _batched_joint_attention_equal_length(
        q_lance: torch.Tensor,
        k_lance: torch.Tensor,
        v_lance: torch.Tensor,
        q_action: torch.Tensor,
        k_action: torch.Tensor,
        v_action: torch.Tensor,
        joint_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the per-sample joint attention as one batch when Lance lengths match."""
        if q_action.ndim != 4:
            raise ValueError(f"`q_action` must be [B,A,H,D], got {tuple(q_action.shape)}")
        batch_size, action_len, num_heads, head_dim = q_action.shape
        expected_action_shape = (batch_size, action_len, num_heads, head_dim)
        for name, tensor in (("k_action", k_action), ("v_action", v_action)):
            if tensor.shape != expected_action_shape:
                raise ValueError(f"`{name}` must be {expected_action_shape}, got {tuple(tensor.shape)}")

        if q_lance.ndim != 3 or q_lance.shape[1:] != (num_heads, head_dim):
            raise ValueError(
                f"`q_lance` must be [B*L,H,D] with H,D={(num_heads, head_dim)}, "
                f"got {tuple(q_lance.shape)}"
            )
        expected_lance_shape = q_lance.shape
        for name, tensor in (("k_lance", k_lance), ("v_lance", v_lance)):
            if tensor.shape != expected_lance_shape:
                raise ValueError(f"`{name}` must be {tuple(expected_lance_shape)}, got {tuple(tensor.shape)}")
        if batch_size <= 0 or q_lance.shape[0] % batch_size != 0:
            raise ValueError(
                f"Packed Lance length {q_lance.shape[0]} must be divisible by batch size {batch_size}."
            )

        lance_len = q_lance.shape[0] // batch_size
        joint_len = lance_len + action_len
        if joint_masks.shape != (batch_size, joint_len, joint_len):
            raise ValueError(
                f"`joint_masks` must be [B,L+A,L+A]={(batch_size, joint_len, joint_len)}, "
                f"got {tuple(joint_masks.shape)}"
            )

        def pack(lance: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
            lance = lance.reshape(batch_size, lance_len, num_heads, head_dim)
            return torch.cat([lance, action], dim=1).permute(0, 2, 1, 3)

        output = F.scaled_dot_product_attention(
            pack(q_lance, q_action),
            pack(k_lance, k_action),
            pack(v_lance, v_action),
            attn_mask=joint_masks.unsqueeze(1),
        ).permute(0, 2, 1, 3)
        lance_output = output[:, :lance_len].reshape(batch_size * lance_len, num_heads * head_dim)
        action_output = output[:, lance_len:].reshape(batch_size, action_len, num_heads * head_dim)
        return lance_output, action_output

    def _apply_action_cross_attention(
        self,
        action_block,
        action_tokens: torch.Tensor,
        action_pre: dict[str, Any],
    ) -> torch.Tensor:
        if self.proprio_encoder is None:
            return action_tokens
        context_mask = action_pre["context_mask"]
        if context_mask.ndim == 3:
            context_mask = context_mask.unsqueeze(1)
        return action_tokens + action_block.cross_attn(
            action_block.norm3(action_tokens),
            action_pre["context"],
            ctx_mask=context_mask,
        )

    def _forward_lance_action_mot_layers(
        self,
        inputs: dict[str, Any],
        lance_state: dict[str, Any],
        action_state: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed_sequence = lance_state["packed_sequence"]
        action_tokens = action_state["pre"]["tokens"]
        packed_und_token_indexes = lance_state["packed_und_token_indexes"]
        packed_gen_token_indexes = lance_state["packed_gen_token_indexes"]
        sample_lens = [int(x) for x in inputs["sample_lens"]]
        if len(sample_lens) != action_tokens.shape[0]:
            raise ValueError(
                f"`sample_lens` batch {len(sample_lens)} must match action batch {action_tokens.shape[0]}."
            )
        sample_starts = [0]
        for sample_len in sample_lens:
            if sample_len <= 0:
                raise ValueError(f"Every packed sample length must be positive, got {sample_lens}.")
            sample_starts.append(sample_starts[-1] + sample_len)
        if sample_starts[-1] != packed_sequence.shape[0]:
            raise ValueError(
                f"sum(sample_lens)={sample_starts[-1]} must match packed sequence length "
                f"{packed_sequence.shape[0]}."
            )

        action_seq_len = int(action_tokens.shape[1])
        joint_masks = []
        for sample_idx, (start, end) in enumerate(zip(sample_starts[:-1], sample_starts[1:])):
            mask = self._joint_attention_mask(
                lance_mask=self._lance_attention_mask_per_sample(inputs, sample_idx),
                action_to_lance=self._action_to_lance_mask(inputs, start, end),
                action_seq_len=action_seq_len,
            ).to(dtype=action_tokens.dtype)
            expected_mask_shape = (sample_lens[sample_idx] + action_seq_len,) * 2
            if mask.shape != expected_mask_shape:
                raise ValueError(
                    f"Joint mask for sample {sample_idx} must be {expected_mask_shape}, "
                    f"got {tuple(mask.shape)}."
                )
            joint_masks.append(mask)
        equal_lance_lengths = len(set(sample_lens)) == 1
        batched_joint_masks = torch.stack(joint_masks, dim=0) if equal_lance_lengths else None

        for layer_idx, layer in enumerate(self.lance.language_model.model.layers):
            action_block = self.action_expert.blocks[layer_idx]
            _, q_lance, k_lance, v_lance = self._lance_layer_attention_io(
                layer=layer,
                packed_sequence=packed_sequence,
                packed_position_embeddings=lance_state["packed_position_embeddings"],
                packed_und_token_indexes=packed_und_token_indexes,
                packed_gen_token_indexes=packed_gen_token_indexes,
                apply_qwen_2_5_vl_pos_emb=lance_state["apply_qwen_2_5_vl_pos_emb"],
            )
            q_action, k_action, v_action, action_post = self._action_layer_attention_io(
                block=action_block,
                x=action_tokens,
                freqs=action_state["pre"]["freqs"],
                t_mod=action_state["pre"]["t_mod"],
            )
            if q_lance.ndim != 3 or q_lance.shape[0] != sample_starts[-1]:
                raise ValueError(
                    f"Layer {layer_idx} Lance Q must be [sum(sample_lens),H,D] with "
                    f"sum(sample_lens)={sample_starts[-1]}, got {tuple(q_lance.shape)}."
                )
            for name, tensor in (("k_lance", k_lance), ("v_lance", v_lance)):
                if tensor.shape != q_lance.shape:
                    raise ValueError(
                        f"Layer {layer_idx} `{name}` must match q_lance {tuple(q_lance.shape)}, "
                        f"got {tuple(tensor.shape)}."
                    )
            expected_action_prefix = (len(sample_lens), action_seq_len)
            if q_action.ndim != 4 or q_action.shape[:2] != expected_action_prefix:
                raise ValueError(
                    f"Layer {layer_idx} action Q must be [B,A,H,D] with B,A={expected_action_prefix}, "
                    f"got {tuple(q_action.shape)}."
                )
            for name, tensor in (("k_action", k_action), ("v_action", v_action)):
                if tensor.shape != q_action.shape:
                    raise ValueError(
                        f"Layer {layer_idx} `{name}` must match q_action {tuple(q_action.shape)}, "
                        f"got {tuple(tensor.shape)}."
                    )
            if q_lance.shape[1:] != q_action.shape[2:] or q_lance.dtype != q_action.dtype:
                raise ValueError(
                    f"Layer {layer_idx} Lance/action attention H,D,dtype must match, got "
                    f"{tuple(q_lance.shape[1:])}/{q_lance.dtype} vs "
                    f"{tuple(q_action.shape[2:])}/{q_action.dtype}."
                )

            if equal_lance_lengths:
                lance_attn_raw, action_attn_raw = self._batched_joint_attention_equal_length(
                    q_lance=q_lance,
                    k_lance=k_lance,
                    v_lance=v_lance,
                    q_action=q_action,
                    k_action=k_action,
                    v_action=v_action,
                    joint_masks=batched_joint_masks,
                )
            else:
                lance_attn_raw = packed_sequence.new_zeros(
                    (packed_sequence.shape[0], q_lance.shape[1] * q_lance.shape[2])
                )
                action_attn_raw = action_tokens.new_zeros(
                    (action_tokens.shape[0], action_seq_len, q_action.shape[2] * q_action.shape[3])
                )
                for sample_idx, (start, end) in enumerate(zip(sample_starts[:-1], sample_starts[1:])):
                    q_cat = torch.cat([q_lance[start:end], q_action[sample_idx]], dim=0)
                    k_cat = torch.cat([k_lance[start:end], k_action[sample_idx]], dim=0)
                    v_cat = torch.cat([v_lance[start:end], v_action[sample_idx]], dim=0)
                    attn_out = F.scaled_dot_product_attention(
                        q_cat.transpose(0, 1).unsqueeze(0),
                        k_cat.transpose(0, 1).unsqueeze(0),
                        v_cat.transpose(0, 1).unsqueeze(0),
                        attn_mask=joint_masks[sample_idx].unsqueeze(0).unsqueeze(0),
                    )[0].transpose(0, 1)
                    lance_attn_raw[start:end] = attn_out[: end - start].reshape(end - start, -1)
                    action_attn_raw[sample_idx] = attn_out[end - start:].reshape(action_seq_len, -1)

            lance_attn = packed_sequence.new_zeros(packed_sequence.shape)
            attn = layer.self_attn
            lance_attn[packed_und_token_indexes] = attn.o_proj(lance_attn_raw[packed_und_token_indexes])
            lance_attn[packed_gen_token_indexes] = attn.o_proj_moe_gen(lance_attn_raw[packed_gen_token_indexes])
            if self.lance.language_model.config.freeze_und:
                lance_attn[packed_und_token_indexes] = lance_attn[packed_und_token_indexes].detach()
            packed_sequence = packed_sequence + lance_attn

            lance_mlp = packed_sequence.new_zeros(packed_sequence.shape)
            lance_mlp[packed_und_token_indexes] = layer.mlp(
                layer.post_attention_layernorm(packed_sequence[packed_und_token_indexes])
            )
            if self.lance.language_model.config.freeze_und:
                lance_mlp[packed_und_token_indexes] = lance_mlp[packed_und_token_indexes].detach()
            lance_mlp[packed_gen_token_indexes] = layer.mlp_moe_gen(
                layer.post_attention_layernorm_moe_gen(packed_sequence[packed_gen_token_indexes])
            )
            packed_sequence = packed_sequence + lance_mlp

            action_tokens = action_block.gate(
                action_post["residual_x"],
                action_post["gate_msa"],
                action_block.self_attn.o(action_attn_raw),
            )
            action_tokens = self._apply_action_cross_attention(
                action_block,
                action_tokens,
                action_state["pre"],
            )
            action_mlp_input = modulate(action_block.norm2(action_tokens), action_post["shift_mlp"], action_post["scale_mlp"])
            action_tokens = action_block.gate(action_tokens, action_post["gate_mlp"], action_block.ffn(action_mlp_input))

        packed_sequence_norm = torch.zeros_like(packed_sequence)
        packed_sequence_norm[packed_und_token_indexes] = self.lance.language_model.model.norm(
            packed_sequence[packed_und_token_indexes]
        ).to(dtype=packed_sequence.dtype)
        if self.lance.language_model.config.freeze_und:
            packed_sequence_norm[packed_und_token_indexes] = packed_sequence_norm[packed_und_token_indexes].detach()
        packed_sequence_norm[packed_gen_token_indexes] = self.lance.language_model.model.norm_moe_gen(
            packed_sequence[packed_gen_token_indexes]
        ).to(dtype=packed_sequence.dtype)
        return packed_sequence_norm, action_tokens

    def training_loss(self, sample: dict[str, Any], tiled: bool = False):
        if tiled:
            raise ValueError("NextWAM does not support `tiled=True`.")
        video, _, _ = self._validate_sample(sample)
        batch_size = int(video.shape[0])
        num_frames = int(video.shape[2])
        num_condition_frames = self._resolve_num_condition_frames(
            sample,
            batch_size=batch_size,
            num_video_frames=num_frames,
        )
        action, action_is_pad = self._validate_action_sample(
            sample,
            batch_size=batch_size,
            num_target_frames=num_frames - num_condition_frames,
        )
        action_context, action_context_mask = self._proprio_context_from_sample(
            sample,
            batch_size=batch_size,
        )

        inputs = self._build_packed_inputs(sample, encode_latents=True)
        lance_state = self._prepare_lance_train_state(inputs)
        action_state = self._prepare_action_train_state(
            action,
            batch_size=batch_size,
            context=action_context,
            context_mask=action_context_mask,
        )
        last_hidden_state, action_hidden_state = self._forward_lance_action_mot_layers(
            inputs=inputs,
            lance_state=lance_state,
            action_state=action_state,
        )

        packed_mse_preds = self.lance._llm2vae(last_hidden_state[inputs["mse_loss_indexes"]])
        target = lance_state["target"][lance_state["has_mse"]]
        if packed_mse_preds.numel() == 0 or target.numel() == 0:
            raise ValueError("NextWAM produced empty MSE tensors for image branch.")
        mse = (packed_mse_preds - target) ** 2
        loss_lance_mse = mse.float().mean(dim=-1).mean()
        loss_image = loss_lance_mse * self.mse_weight

        pred_action = self.action_expert.post_dit(action_hidden_state, action_state["pre"])
        action_loss_token = F.mse_loss(pred_action.float(), action_state["target"].float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)
        loss_action = self._reduce_action_flow_loss(
            action_loss_per_sample,
            action_state["timestep"],
        )

        loss_total = self.loss_lambda_image * loss_image + self.loss_lambda_action * loss_action
        return loss_total, {
            "loss_image_edit": self.loss_lambda_image * float(loss_image.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "loss_lance_mse": float(loss_lance_mse.detach().item()),
        }

    def _reduce_action_flow_loss(
        self,
        action_loss_per_sample: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        if self.action_flow_mode == "beta_uniform":
            return action_loss_per_sample.mean()
        action_weight = self.train_action_scheduler.training_weight(timestep).to(
            action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        return (action_loss_per_sample * action_weight).mean()

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        history_images: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        del context, context_mask, negative_prompt, text_cfg_scale
        self.eval()
        if tiled:
            raise ValueError("NextWAM does not support `tiled=True`.")
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if history_images is not None:
            if not isinstance(history_images, torch.Tensor):
                raise TypeError(f"`history_images` must be a torch.Tensor, got {type(history_images)}")
            if history_images.ndim == 4 and history_images.shape[0] == 3:
                history_images = history_images.unsqueeze(0)
            expected_prefix = (1, 3)
            if history_images.ndim != 5 or tuple(history_images.shape[:2]) != expected_prefix:
                raise ValueError(
                    "`history_images` must be [1,3,K,H,W] or [3,K,H,W], "
                    f"got {tuple(history_images.shape)}."
                )
            if history_images.shape[2] <= 0 or tuple(history_images.shape[-2:]) != (height, width):
                raise ValueError(
                    "`history_images` must contain K>=1 frames matching the current image size, "
                    f"got {tuple(history_images.shape)} vs HxW=({height},{width})."
                )
        action_horizon = int(action_horizon)
        if action_horizon <= 0:
            raise ValueError(f"`action_horizon` must be positive, got {action_horizon}.")
        if proprio is not None:
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`proprio` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
        action_context, action_context_mask = self._build_proprio_context(proprio, batch_size=1)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(int(seed))
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=torch.float32)
        current_video = input_image.unsqueeze(2)
        if history_images is None:
            condition_video = current_video
        else:
            history_images = history_images.to(device=self.device, dtype=torch.float32)
            condition_video = torch.cat([history_images, current_video], dim=2)
        num_condition_frames = int(condition_video.shape[2])
        # The final duplicate is a placeholder noisy image target. Action
        # tokens cannot attend to it under mot_action_attends=condition.
        dummy_video = torch.cat([condition_video, current_video], dim=2)
        inputs = self._build_packed_inputs(
            {
                "video": dummy_video,
                "prompt": "" if prompt is None else str(prompt),
                "num_condition_frames": num_condition_frames,
            },
            encode_latents=True,
        )
        lance_state = self._prepare_lance_train_state(inputs)

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=int(num_inference_steps),
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
                context=action_context,
                context_mask=action_context_mask,
            )
            action_state = {"pre": action_pre}
            _, action_hidden_state = self._forward_lance_action_mot_layers(
                inputs=inputs,
                lance_state=lance_state,
                action_state=action_state,
            )
            pred_action = self.action_expert.post_dit(action_hidden_state, action_pre)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        return {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "dit": self.lance.state_dict(),
            "action_expert": self.action_expert.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "ema": self.ema_state,
            "model_paths": {
                "model_path": self.model_path,
                "vit_path": self.vit_path,
                "vae_path": self.vae_path,
            },
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
            payload["proprio_dim"] = self.proprio_dim
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        self.lance.load_state_dict(payload["dit"], strict=False)
        if "action_expert" in payload:
            self.action_expert.load_state_dict(payload["action_expert"], strict=False)
        else:
            logger.warning("Checkpoint has no `action_expert` weights; keeping current action expert params.")
        if self.proprio_encoder is not None:
            if "proprio_encoder" not in payload:
                raise ValueError(
                    "Checkpoint has no `proprio_encoder` weights, but this model enables proprio conditioning. "
                    "Use `proprio_dim=None` for a legacy checkpoint or train a new proprio-enabled model."
                )
            checkpoint_proprio_dim = payload.get("proprio_dim")
            if checkpoint_proprio_dim is not None and int(checkpoint_proprio_dim) != self.proprio_dim:
                raise ValueError(
                    f"Checkpoint proprio_dim={checkpoint_proprio_dim} does not match model proprio_dim={self.proprio_dim}."
                )
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        elif "proprio_encoder" in payload:
            logger.warning("Ignoring checkpoint `proprio_encoder` because this model has `proprio_dim=None`.")
        self.ema_state = payload.get("ema", None)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
