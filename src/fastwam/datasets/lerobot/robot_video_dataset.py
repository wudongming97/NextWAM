import hashlib
import os
from typing import Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .vae_posterior_cache import VAEPosteriorCache
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        image_sample_indices: Optional[list[int]] = None,
        history_image_offsets: Optional[list[int]] = None,
        future_image_offsets: Optional[list[int]] = None,
        return_action_state: bool = True,
        return_text_context: bool = True,
        skip_padding_as_possible: bool = False,
        skip_padded_video_endpoints: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        segment_filter: Optional[dict] = None,
        vae_posterior_cache_dir: Optional[str] = None,
        vae_posterior_cache_vae_path: Optional[str] = None,
    ):
        resolved_image_sample_indices = self._resolve_frame_indices(image_sample_indices, num_frames)
        history_offsets, future_offsets = self._resolve_history_future_offsets(
            history_image_offsets=history_image_offsets,
            future_image_offsets=future_image_offsets,
        )
        if history_offsets is not None and resolved_image_sample_indices is not None:
            raise ValueError(
                "History-frame sampling cannot be combined with `image_sample_indices`; "
                "set `image_sample_indices=null`."
            )
        explicit_image_offsets = (
            None if history_offsets is None else [*history_offsets, *future_offsets]
        )
        if future_offsets is not None and future_offsets[-1] > num_frames - 1:
            raise ValueError(
                "The furthest future image offset cannot exceed the action horizon "
                f"{num_frames - 1}, got {future_offsets[-1]}."
            )
        resolved_shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        self.expected_action_dim = sum(int(meta["shape"]) for meta in resolved_shape_meta["action"])
        self.expected_proprio_dim = sum(int(meta["shape"]) for meta in resolved_shape_meta["state"])
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=resolved_shape_meta,
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            image_sample_indices=resolved_image_sample_indices,
            image_sample_offsets=explicit_image_offsets,
            return_action_state=return_action_state,
            segment_filter=segment_filter,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        self.num_condition_frames = 1 if history_offsets is None else len(history_offsets)
        self.num_target_frames = (
            ((num_frames - 1) // self.action_video_freq_ratio)
            if history_offsets is None and resolved_image_sample_indices is None
            else (
                len(resolved_image_sample_indices) - 1
                if history_offsets is None
                else len(future_offsets)
            )
        )
        if self.num_target_frames <= 0 or (num_frames - 1) % self.num_target_frames != 0:
            raise ValueError(
                f"Action horizon {num_frames - 1} must be divisible by future image target "
                f"count {self.num_target_frames}."
            )
        self.raw_image_sample_indices = (
            resolved_image_sample_indices if explicit_image_offsets is None else explicit_image_offsets
        )
        if resolved_image_sample_indices is None and explicit_image_offsets is None:
            assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
                f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
            self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))
        else:
            selected_offsets = self.raw_image_sample_indices
            if len(selected_offsets) < 2:
                raise ValueError(
                    "Image sampling must contain at least one condition and one target frame, "
                    f"got {selected_offsets}."
                )
            self.video_sample_indices = list(range(len(selected_offsets)))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self._text_context_cache = {}
        self.return_action_state = bool(return_action_state)
        self.return_text_context = bool(return_text_context)
        self.skip_padding_as_possible = skip_padding_as_possible
        self.skip_padded_video_endpoints = skip_padded_video_endpoints
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.vae_posterior_cache_dir = vae_posterior_cache_dir
        self._vae_posterior_cache = None
        if vae_posterior_cache_dir is not None:
            if len(self.raw_image_sample_indices) != 2:
                raise ValueError(
                    "VAE posterior cache currently requires exactly two endpoint frame offsets, "
                    f"got {self.raw_image_sample_indices}."
                )
            self._vae_posterior_cache = VAEPosteriorCache(
                vae_posterior_cache_dir,
                dataset_dirs=self.lerobot_dataset.dataset_dirs,
                num_raw_frames=self.lerobot_dataset.multi_dataset.num_frames,
                frame_offsets=self.raw_image_sample_indices,
                video_size=self.video_size,
                vae_checkpoint_path=vae_posterior_cache_vae_path,
            )

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not self.return_action_state:
                self.lerobot_dataset.set_processor(processor)
                return
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

    @staticmethod
    def _resolve_frame_indices(indices: Optional[list[int]], num_frames: int) -> Optional[list[int]]:
        if indices is None:
            return None
        resolved = [idx if idx >= 0 else num_frames + idx for idx in indices]
        invalid = [idx for idx in resolved if idx < 0 or idx >= num_frames]
        if invalid:
            raise ValueError(f"`image_sample_indices` must be within [0, {num_frames - 1}], got {indices}.")
        return resolved

    @staticmethod
    def _resolve_history_future_offsets(
        *,
        history_image_offsets: Optional[list[int]],
        future_image_offsets: Optional[list[int]],
    ) -> tuple[Optional[list[int]], Optional[list[int]]]:
        if history_image_offsets is None and future_image_offsets is None:
            return None, None
        if history_image_offsets is None or future_image_offsets is None:
            raise ValueError(
                "`history_image_offsets` and `future_image_offsets` must be provided together."
            )
        history = [int(offset) for offset in history_image_offsets]
        future = [int(offset) for offset in future_image_offsets]
        if not history or history[-1] != 0:
            raise ValueError(
                "`history_image_offsets` must be chronological and end at the current frame 0, "
                f"got {history}."
            )
        if history != sorted(set(history)) or any(offset > 0 for offset in history):
            raise ValueError(
                "`history_image_offsets` must be unique, chronological, and non-positive, "
                f"got {history}."
            )
        if not future or future != sorted(set(future)) or any(offset <= 0 for offset in future):
            raise ValueError(
                "`future_image_offsets` must be unique, chronological, and positive, "
                f"got {future}."
            )
        return history, future
        
    def __len__(self):
        return len(self.lerobot_dataset)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self._should_resample_for_padding(sample):
                break

            if attempt >= self.max_padding_retry:
                raise ValueError(
                    "Failed to find a sample satisfying padding constraints after "
                    f"{self.max_padding_retry + 1} attempts."
                )

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        
        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal or vertical."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        action = None
        proprio = None
        if self.return_action_state:
            action = sample["action"] # [T-1, action_dim]
            proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
            action_is_pad = sample["action_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"][:-1]
            if action.shape[0] % self.num_target_frames != 0:
                raise ValueError(
                    "`action` horizon must be divisible by the number of future image targets, "
                    f"got {action.shape[0]} and {self.num_target_frames}."
                )

        task = sample["instruction"]
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        data = {
            "video": video,
            "prompt": instruction,
            "image_is_pad": image_is_pad,
            "num_condition_frames": self.num_condition_frames,
            # Keep the split-global starting frame index so offline feature
            # builders can address physical frames without relying on loader
            # iteration order (which may change after retry/resampling).
            "idx": int(sample["idx"]),
        }
        if self._vae_posterior_cache is not None:
            frame_indices = [
                int(sample["idx"]) + int(offset)
                for offset in self.raw_image_sample_indices
            ]
            posterior_mu, posterior_log_var = self._vae_posterior_cache.get(frame_indices)
            data["vae_posterior_mu"] = posterior_mu
            data["vae_posterior_log_var"] = posterior_log_var
        if self.return_action_state:
            data.update(
                {
                    "action": action,
                    "proprio": proprio,
                    "action_is_pad": action_is_pad,
                    "proprio_is_pad": proprio_is_pad,
                }
            )
        self._validate_feature_shapes(data)
        if self.return_text_context:
            context, context_mask = self._get_cached_text_context(instruction)
            # NOTE: to keep consistent with wan2.2's behavior
            context[~context_mask] = 0.0
            context_mask = torch.ones_like(context_mask)
            data["context"] = context
            data["context_mask"] = context_mask
        return data

    def _validate_feature_shapes(self, data: dict) -> None:
        """Fail at the dataset boundary instead of propagating a silent axis mismatch."""
        video = data["video"]
        image_is_pad = data["image_is_pad"]
        if video.ndim != 4 or video.shape[0] != 3:
            raise ValueError(f"`video` must be [3,T,H,W], got {tuple(video.shape)}")
        if image_is_pad.ndim != 1 or image_is_pad.shape[0] != video.shape[1]:
            raise ValueError(
                f"`image_is_pad` must be [T_video]={video.shape[1]}, got {tuple(image_is_pad.shape)}"
            )
        if not (1 <= self.num_condition_frames < video.shape[1]):
            raise ValueError(
                "`num_condition_frames` must leave at least one target frame, "
                f"got {self.num_condition_frames} for T={video.shape[1]}."
            )
        if tuple(video.shape[-2:]) != tuple(self.video_size):
            raise ValueError(
                f"`video` spatial shape must be {tuple(self.video_size)}, got {tuple(video.shape[-2:])}"
            )
        if not self.return_action_state:
            return

        action = data["action"]
        proprio = data["proprio"]
        action_is_pad = data["action_is_pad"]
        proprio_is_pad = data["proprio_is_pad"]
        expected_t = self.num_frames - 1
        if action.shape != (expected_t, self.expected_action_dim):
            raise ValueError(
                f"`action` must be [{expected_t},{self.expected_action_dim}], got {tuple(action.shape)}"
            )
        if proprio.shape != (expected_t, self.expected_proprio_dim):
            raise ValueError(
                f"`proprio` must be [{expected_t},{self.expected_proprio_dim}], got {tuple(proprio.shape)}"
            )
        if action_is_pad.shape != (expected_t,):
            raise ValueError(f"`action_is_pad` must be [{expected_t}], got {tuple(action_is_pad.shape)}")
        if proprio_is_pad.shape != (expected_t,):
            raise ValueError(f"`proprio_is_pad` must be [{expected_t}], got {tuple(proprio_is_pad.shape)}")

    def _should_resample_for_padding(self, sample) -> bool:
        if self.skip_padding_as_possible:
            image_is_pad = sample["image_is_pad"]
            if self.return_action_state:
                action_is_pad = sample["action_is_pad"]
                proprio_is_pad = sample["proprio_is_pad"]
                if bool(action_is_pad.any().item()):
                    return True
                if bool(proprio_is_pad.any().item()):
                    return True
            if bool(image_is_pad.any().item()):
                return True

        if self.skip_padded_video_endpoints:
            image_is_pad = sample["image_is_pad"]
            if image_is_pad.ndim != 1 or image_is_pad.shape[0] < 2:
                raise ValueError(
                    "`skip_padded_video_endpoints=True` requires `image_is_pad` to be 1D with at least 2 frames, "
                    f"got shape {tuple(image_is_pad.shape)}."
                )
            current_idx = self.num_condition_frames - 1
            return bool(image_is_pad[current_idx].item()) or bool(image_is_pad[-1].item())

        return False

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        cached = self._text_context_cache.get(cache_path)
        if cached is not None:
            context, context_mask = cached
            return context.clone(), context_mask.clone()
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        context = context.clone()
        context_mask = context_mask.clone()
        context[~context_mask] = 0.0
        self._text_context_cache[cache_path] = (context, context_mask)
        return context.clone(), context_mask.clone()

    def __getitem__(self, idx):
        sample_idx = idx
        last_error = None
        for attempt in range(self.max_padding_retry + 1):
            try:
                return self._get(sample_idx)
            except Exception as e:
                last_error = e
                print(f"Error processing sample idx {sample_idx}: {e}. Returning a random sample instead.")
                print(traceback.format_exc())
                sample_idx = np.random.randint(len(self))
        raise RuntimeError(
            f"Failed to process a valid sample after {self.max_padding_retry + 1} attempts."
        ) from last_error
