"""Helpers shared by the dashboard and the scenario experiments (pure Python, no Streamlit).

Nothing here implements inference: Forward and Viterbi live in ``traffic_core.py``. This module
prepares model configs, generates scenario data, and measures how an estimate behaves.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple

from starter.traffic_core import accuracy_against_ground_truth

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_generator_module = None


def _generator():
    """Load scripts/generate_sequence.py once (it is a script, not part of a package)."""
    global _generator_module
    if _generator_module is None:
        path = PROJECT_ROOT / "scripts" / "generate_sequence.py"
        spec = importlib.util.spec_from_file_location("p06_generate_sequence", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _generator_module = module
    return _generator_module


def generate_run(length: int, seed: int, noise_level: float) -> Tuple[List[str], List[str]]:
    """Return (observations, ground_truth) for a synthetic run."""
    rows = _generator().generate_sequence(length, seed, noise_level)
    return [r["observation"] for r in rows], [r["hidden_state"] for r in rows]


def matched_config(config: dict, noise_level: float) -> dict:
    """Config whose emission matrix matches the data noise (same blend as the data generator)."""
    base = config["base_emission_matrix"]
    symbols = config["observation_symbols"]
    emission = {
        s: {o: (1 - noise_level) * base[s][o] + noise_level / len(symbols) for o in symbols}
        for s in config["hidden_states"]
    }
    return {**config, "emission_matrix": emission}


def model_config(config: dict, noise_level: float, matched: bool = True) -> dict:
    """Config handed to Forward/Viterbi: noise-matched emission matrix, or the base one."""
    return matched_config(config, noise_level) if matched else config


def timed_ms(fn, repeats: int = 5):
    """Run ``fn()`` several times; return (its last result, the fastest run in milliseconds)."""
    best, result = float("inf"), None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return result, best * 1000.0


def argmax_labels(beliefs: Sequence[Dict[str, float]]) -> List[str]:
    """Most probable state at each step of a Forward result."""
    return [max(belief, key=belief.get) for belief in beliefs]


def transition_lags(estimate: Sequence[str], truth: Sequence[str]) -> List[dict]:
    """For every true state change, how many steps until the estimate shows the new state.

    lag 0 means the estimate already shows the new state at the step of the change; None means
    the estimate never showed it before the next true change (a missed transition).
    """
    n = len(truth)
    changes = [t for t in range(1, n) if truth[t] != truth[t - 1]]
    results = []
    for k, t in enumerate(changes):
        end = changes[k + 1] if k + 1 < len(changes) else n
        lag: Optional[int] = next((d for d in range(end - t) if estimate[t + d] == truth[t]), None)
        results.append({"step": t, "from": truth[t - 1], "to": truth[t], "lag": lag})
    return results


def rescue_counts(obs: Sequence[str], estimate: Sequence[str], truth: Sequence[str]) -> Tuple[int, int, int]:
    """(sensor_wrong, fixed, broken).

    sensor_wrong: steps where the raw sensor reading is wrong.
    fixed: of those, steps where the estimate is right.
    broken: steps where the sensor is right but the estimate is wrong.
    """
    sensor_wrong = [i for i in range(len(truth)) if obs[i] != truth[i]]
    fixed = sum(1 for i in sensor_wrong if estimate[i] == truth[i])
    broken = sum(1 for i in range(len(truth)) if obs[i] == truth[i] and estimate[i] != truth[i])
    return len(sensor_wrong), fixed, broken


def method_summary(obs: Sequence[str], truth: Sequence[str], estimates: Dict[str, Sequence[str]]) -> List[dict]:
    """One row per method with the measures used in the report and the dashboard."""
    rows = []
    for name, estimate in estimates.items():
        sensor_wrong, fixed, broken = rescue_counts(obs, estimate, truth)
        lags = transition_lags(estimate, truth)
        detected = [x["lag"] for x in lags if x["lag"] is not None]
        rows.append(
            {
                "method": name,
                "accuracy": round(accuracy_against_ground_truth(estimate, truth), 4),
                "wrong steps": sum(e != t for e, t in zip(estimate, truth)),
                "sensor errors fixed": f"{fixed} / {sensor_wrong}",
                "correct readings broken": broken,
                "mean transition lag": round(mean(detected), 2) if detected else None,
                "missed transitions": f"{len(lags) - len(detected)} / {len(lags)}",
            }
        )
    return rows


def error_runs(obs: Sequence[str], truth: Sequence[str]) -> List[Tuple[int, int]]:
    """Maximal stretches of consecutive wrong sensor readings, as (start_step, length)."""
    runs: List[Tuple[int, int]] = []
    start = None
    for i, (o, t) in enumerate(zip(obs, truth)):
        if o != t and start is None:
            start = i
        elif o == t and start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(truth) - start))
    return runs


def fix_rate_by_run_length(
    obs: Sequence[str], estimate: Sequence[str], truth: Sequence[str], max_bucket: int = 3
) -> Dict[int, Tuple[int, int]]:
    """For wrong sensor readings, how many the estimate gets right, by length of the error run.

    Returns {run_length: (fixed_steps, total_steps)}; runs of max_bucket or longer share one key.
    Steps are counted, so a run of length 2 contributes 2 steps to the key 2.
    """
    result = {k: (0, 0) for k in range(1, max_bucket + 1)}
    for start, length in error_runs(obs, truth):
        key = min(length, max_bucket)
        fixed = sum(1 for i in range(start, start + length) if estimate[i] == truth[i])
        done, total = result[key]
        result[key] = (done + fixed, total + length)
    return result


def _is_boundary(truth: Sequence[str], i: int) -> bool:
    """True if the true state changes between step i-1 and i, or between i and i+1."""
    return (i > 0 and truth[i] != truth[i - 1]) or (i < len(truth) - 1 and truth[i] != truth[i + 1])


def broken_at_boundaries(
    obs: Sequence[str], estimate: Sequence[str], truth: Sequence[str]
) -> Tuple[int, int, int, int]:
    """Where do estimates break correct sensor readings?

    Returns (broken_at_boundary, broken_total, correct_at_boundary, correct_total), where
    "boundary" steps are those next to a true state change and "correct" means the raw sensor
    reading is right. The last two numbers are the baseline share of boundary steps among all
    steps the sensor gets right.
    """
    broken_b = broken_t = correct_b = correct_t = 0
    for i in range(len(truth)):
        if obs[i] != truth[i]:
            continue
        boundary = _is_boundary(truth, i)
        correct_t += 1
        correct_b += boundary
        if estimate[i] != truth[i]:
            broken_t += 1
            broken_b += boundary
    return broken_b, broken_t, correct_b, correct_t
