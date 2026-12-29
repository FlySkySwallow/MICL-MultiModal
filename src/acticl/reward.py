"""ActICL Eq. 1 and the leave-one-out advantages used in Eq. 2."""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.acticl.actions import Acquisition


def reward_components(state: Acquisition, scores: Sequence[float], *, rl_step: int | None = None) -> dict:
    if state.finish_reason is None:
        raise ValueError("Finish acquisition before computing its reward")
    if rl_step is not None and rl_step < 0:
        raise ValueError("RL step must be nonnegative")
    # Standalone rollouts use full costs; the local training plan ramps costs at steps 100–200.
    scale = 1.0 if rl_step is None else min(1.0, max(0.0, (rl_step - 100) / 100))
    if not state.committed:
        if scores:
            raise ValueError("Failed acquisitions have no answering scores")
        return {"mean_task_score": None, "context_cost": 0.0, "acquisition_cost": 0.0,
                "cost_scale": scale, "reward": -1.0}
    _check_scores(scores)
    mean_score = math.fsum(scores) / len(scores)
    context_cost = scale * 0.05 * state.tokens_ctx / state.budgets.context
    acquisition_cost = scale * 0.02 * state.tokens_acq / state.budgets.acquisition
    return {"mean_task_score": mean_score, "context_cost": context_cost,
            "acquisition_cost": acquisition_cost, "cost_scale": scale,
            "reward": mean_score - context_cost - acquisition_cost}


def _check_scores(scores: Sequence[float]) -> None:
    if not scores or any(not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("Expected one or more task scores in [0, 1]")


def group_advantages(rewards: Sequence[float], scores: Sequence[Sequence[float]]) -> tuple:
    if len(rewards) < 2 or len(rewards) != len(scores):
        raise ValueError("Expected K >= 2 returns and matching answer groups")
    counts = {len(group) for group in scores if group}
    if counts and (len(counts) != 1 or min(counts) < 2):
        raise ValueError("Committed trajectories must share an answer count M >= 2")
    total = math.fsum(rewards)
    acquisition = [r - (total - r) / (len(rewards) - 1) for r in rewards]
    answering = []
    for group in scores:
        if not group:
            answering.append([])
            continue
        _check_scores(group)
        total = math.fsum(group)
        answering.append([r - (0.9 * (total - r) / (len(group) - 1) + 0.1 * 0.5) for r in group])
    return acquisition, answering
