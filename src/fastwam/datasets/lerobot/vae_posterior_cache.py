from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import torch


CACHE_VERSION = 1
MANIFEST_NAME = "manifest.json"
FRAME_TO_ROW_NAME = "frame_to_row.pt"
MU_NAME = "mu.f16.bin"
LOG_VAR_NAME = "log_var.f16.bin"


def rank_sample_indices(
    starts: torch.Tensor,
    offsets: torch.Tensor,
    frame_to_row: torch.Tensor,
    completed: torch.Tensor,
    *,
    rank: int,
    world_size: int,
) -> torch.Tensor:
    """Return dataset sample indices needed to build one rank's cache rows."""
    sample_rows = frame_to_row[starts[:, None] + offsets[None, :]]
    if bool((sample_rows < 0).any()):
        raise KeyError("A required endpoint frame is missing from frame_to_row.")
    needed = (~completed[sample_rows]) & (sample_rows.remainder(world_size) == rank)
    return torch.nonzero(needed.any(dim=1), as_tuple=False).flatten()


class VAEPosteriorCache:
    """Read a compact, frame-indexed VAE posterior cache.

    The binary tensors are memory mapped lazily in each dataloader worker. A
    compact frame-to-row table avoids allocating records for frames that the
    configured segment filter can never sample.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        dataset_dirs: Sequence[str],
        num_raw_frames: int,
        frame_offsets: Sequence[int],
        video_size: Sequence[int],
        vae_checkpoint_path: str | Path | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / MANIFEST_NAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing VAE posterior cache manifest: {manifest_path}. "
                "Run scripts/cache_vae_posteriors.py first."
            )
        with manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest: dict[str, Any] = json.load(handle)

        self._require_equal("version", CACHE_VERSION)
        self._require_equal("status", "complete")
        self._require_equal("dataset_dirs", [str(Path(path).resolve()) for path in dataset_dirs])
        self._require_equal("num_raw_frames", int(num_raw_frames))
        self._require_equal("frame_offsets", [int(value) for value in frame_offsets])
        self._require_equal("video_size", [int(value) for value in video_size])
        self._require_equal("storage_dtype", "float16")
        if vae_checkpoint_path is not None:
            checkpoint_path = Path(vae_checkpoint_path)
            expected_checkpoint = {
                "path": str(checkpoint_path.resolve()),
                "size": checkpoint_path.stat().st_size if checkpoint_path.exists() else None,
            }
            self._require_equal("vae_checkpoint", expected_checkpoint)

        latent_shape = self.manifest.get("latent_shape")
        if (
            not isinstance(latent_shape, list)
            or len(latent_shape) != 4
            or any(int(value) <= 0 for value in latent_shape)
        ):
            raise ValueError(
                f"Invalid `latent_shape` in {manifest_path}: expected [C,T,H,W], got {latent_shape}"
            )
        self.latent_shape = tuple(int(value) for value in latent_shape)
        self.num_rows = int(self.manifest["num_rows"])
        self._elements_per_row = int(torch.tensor(self.latent_shape).prod().item())

        frame_to_row_path = self.cache_dir / FRAME_TO_ROW_NAME
        self.frame_to_row = torch.load(frame_to_row_path, map_location="cpu", weights_only=True)
        if self.frame_to_row.shape != (int(num_raw_frames),) or self.frame_to_row.dtype != torch.int64:
            raise ValueError(
                f"Invalid frame-to-row table in {frame_to_row_path}: "
                f"expected int64 [{num_raw_frames}], got {self.frame_to_row.dtype} "
                f"{tuple(self.frame_to_row.shape)}"
            )
        mapped_rows = self.frame_to_row[self.frame_to_row >= 0]
        if mapped_rows.numel() != self.num_rows:
            raise ValueError(
                f"Cache row count mismatch: manifest={self.num_rows}, "
                f"frame_to_row={mapped_rows.numel()}"
            )
        if self.num_rows and (
            int(mapped_rows.min()) != 0
            or int(mapped_rows.max()) != self.num_rows - 1
            or int(torch.unique(mapped_rows).numel()) != self.num_rows
        ):
            raise ValueError("VAE cache frame-to-row mapping is not a dense one-to-one row mapping.")

        self._mu: torch.Tensor | None = None
        self._log_var: torch.Tensor | None = None

    def _require_equal(self, key: str, expected: Any) -> None:
        actual = self.manifest.get(key)
        if actual != expected:
            raise ValueError(
                f"VAE cache `{key}` mismatch in {self.cache_dir}: "
                f"expected {expected!r}, got {actual!r}"
            )

    def _ensure_mapped(self) -> None:
        if self._mu is not None:
            return
        size = self.num_rows * self._elements_per_row
        self._mu = torch.from_file(
            str(self.cache_dir / MU_NAME),
            shared=False,
            size=size,
            dtype=torch.float16,
        ).view(self.num_rows, *self.latent_shape)
        self._log_var = torch.from_file(
            str(self.cache_dir / LOG_VAR_NAME),
            shared=False,
            size=size,
            dtype=torch.float16,
        ).view(self.num_rows, *self.latent_shape)

    def get(self, frame_indices: Sequence[int] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frame_indices = torch.as_tensor(frame_indices, dtype=torch.int64)
        if frame_indices.ndim != 1:
            raise ValueError(f"`frame_indices` must be 1D, got {tuple(frame_indices.shape)}")
        if frame_indices.numel() == 0:
            raise ValueError("`frame_indices` must not be empty.")
        if int(frame_indices.min()) < 0 or int(frame_indices.max()) >= self.frame_to_row.numel():
            raise IndexError(
                f"Frame index outside cache range [0,{self.frame_to_row.numel() - 1}]: "
                f"{frame_indices.tolist()}"
            )
        rows = self.frame_to_row[frame_indices]
        missing = frame_indices[rows < 0]
        if missing.numel():
            raise KeyError(
                f"VAE posterior cache is missing frame indices {missing.tolist()} in {self.cache_dir}"
            )
        self._ensure_mapped()
        assert self._mu is not None and self._log_var is not None
        # Advanced indexing materializes only the requested endpoint records.
        return self._mu[rows], self._log_var[rows]
