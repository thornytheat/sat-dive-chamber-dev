"""Data contracts for micro-batch ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_WEIGHTS: tuple[float, float, float, float] = (0.30, 0.25, 0.20, 0.25)


@dataclass(frozen=True)
class AccumPolicy:
    """Hyperparameters for clipped micro-batch gradient accumulation."""

    base_learning_rate: float = 0.08
    l2_norm_cap: float = 1.5
    tour_decay_rate: float = 0.05
    min_lr_floor: float = 0.005
    weight_decay: float = 1e-4


@dataclass(frozen=True)
class RankingModelState:
    """Immutable snapshot of ranking weights and pending scaled gradient buffers."""

    table_version: int
    step_index: int
    weights: tuple[float, float, float, float] = DEFAULT_WEIGHTS
    pending_scaled_grads: tuple[int, int, int, int] = (0, 0, 0, 0)
    pending_sample_count: int = 0
    pending_micro_batches: int = 0
    last_clipped_norm: float = 0.0
    last_decayed_lr: float = 0.08


@dataclass(frozen=True)
class AccumStepResult:
    """Outcome of a micro-batch accumulate or flush operation."""

    applied: bool
    table_version: int
    step_index: int
    raw_grad_norm: float
    clipped_grad_norm: float
    decayed_lr: float
    weights: tuple[float, float, float, float]
    rejection_reason: str = ""
