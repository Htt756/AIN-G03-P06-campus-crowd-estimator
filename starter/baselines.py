"""Comparison methods that do NOT use the HMM: trust-the-sensor baseline and sliding-window majority vote."""

from collections import Counter
from typing import List, Sequence


def baseline_trust_sensor(observations: Sequence[str]) -> List[str]:
    """Reference method: the estimate at each step is simply the sensor reading."""
    return list(observations)


def majority_vote(observations: Sequence[str], k: int = 3, centered: bool = False) -> List[str]:
    """Sliding-window majority vote over the observation stream.

    centered=False (causal): window = the k most recent readings (t-k+1 .. t). Online, comparable to Forward.
    centered=True: window = k readings around t (needs odd k). Offline, comparable to Viterbi.
    Ties are broken by the reading closest to step t (the past one if two are equally close).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if centered and k % 2 == 0:
        raise ValueError("centered window needs an odd k")

    n = len(observations)
    result: List[str] = []
    for t in range(n):
        if centered:
            half = k // 2
            lo, hi = max(0, t - half), min(n, t + half + 1)
        else:
            lo, hi = max(0, t - k + 1), t + 1

        indices = range(lo, hi)
        counts = Counter(observations[i] for i in indices)
        best = max(counts.values())
        tied = {label for label, c in counts.items() if c == best}

        for i in sorted(indices, key=lambda i: (abs(i - t), i)):
            if observations[i] in tied:
                result.append(observations[i])
                break
    return result