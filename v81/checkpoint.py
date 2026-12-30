"""Checkpoint management for V8.1.

Stores model weights, optimizer state, iteration number, accumulated stats
and RNG states (torch, CUDA, numpy, random). Saves are atomic: the file is
written to a temporary name and then renamed over the target.
"""
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


CHECKPOINT_NAME = "checkpoint.pt"


class CheckpointManager:
    """Manage training checkpoints inside an output directory."""

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.checkpoint_path = self.output_dir / CHECKPOINT_NAME
        self.latest_path = self.output_dir / "latest.pth"

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        iteration: int,
        stats: Dict[str, Any],
        **extra,
    ) -> Path:
        """Save a complete checkpoint atomically and return its path."""
        checkpoint = {
            "format": "v81-checkpoint",
            "version": 1,
            "iteration": iteration,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "stats": stats,
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "random": random.getstate(),
            },
            **extra,
        }
        temp_path = self.checkpoint_path.with_suffix(".tmp")
        torch.save(checkpoint, temp_path)
        temp_path.replace(self.checkpoint_path)
        # Plain weights file for easy inference/compat loads.
        torch.save(model.state_dict(), self.latest_path)
        return self.checkpoint_path

    def load(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = "cuda",
    ) -> Dict[str, Any]:
        """Load checkpoint into model/optimizer, restore RNG, return the state dict."""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        rng_state = checkpoint.get("rng_state")
        if rng_state:
            # RNG tensors must live on the CPU regardless of map_location.
            torch_state = rng_state.get("torch")
            if isinstance(torch_state, torch.Tensor):
                torch.set_rng_state(torch_state.cpu())
            cuda_state = rng_state.get("cuda")
            if cuda_state is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(cuda_state.cpu())
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            if rng_state.get("random") is not None:
                random.setstate(rng_state["random"])
        return checkpoint

    def load_stats(self) -> Optional[Dict[str, Any]]:
        if not self.checkpoint_path.exists():
            return None
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        return checkpoint.get("stats")

    def exists(self) -> bool:
        return self.checkpoint_path.exists()

    def get_iteration(self) -> int:
        if not self.exists():
            return 0
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        return checkpoint.get("iteration", 0)


def save_checkpoint(output_dir, model, optimizer, iteration: int, stats: Dict[str, Any], **extra) -> Path:
    """Module-level convenience wrapper around CheckpointManager.save."""
    return CheckpointManager(output_dir).save(model, optimizer, iteration, stats, **extra)


def load_checkpoint(output_dir, model, optimizer=None, device: str = "cuda") -> Dict[str, Any]:
    """Module-level convenience wrapper around CheckpointManager.load."""
    return CheckpointManager(output_dir).load(model, optimizer, device)


def write_run_meta(output_dir, meta: Dict[str, Any]):
    """Persist small JSON metadata next to the checkpoint (iteration markers etc.)."""
    path = Path(output_dir) / "checkpoint_meta.json"
    path.write_text(json.dumps(meta, default=str, indent=2), encoding="utf-8")