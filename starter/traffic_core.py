"""Core inference for Project 06: Forward filtering, Viterbi decoding, and accuracy.

Emission matrix: the functions read ``hmm_config["emission_matrix"]`` if it is present (for
example a noise-adjusted matrix), otherwise ``hmm_config["base_emission_matrix"]``.
Viterbi runs in log space internally (``viterbi_log``); ``viterbi`` returns the joint probability.
No third-party HMM library is used.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def _get_model(hmm_config: dict):
    """Extract (states, pi, A, B) from the config.

    B is read from the key "emission_matrix" if the caller provided one (e.g. a
    noise-adjusted matrix); otherwise it falls back to "base_emission_matrix".
    """
    states = hmm_config["hidden_states"]
    pi = hmm_config["initial_distribution"]
    A = hmm_config["transition_matrix"]
    if "emission_matrix" in hmm_config:
        B = hmm_config["emission_matrix"]
    else:
        B = hmm_config["base_emission_matrix"]
    return states, pi, A, B


def forward(observations: Sequence[str], hmm_config: dict) -> List[Dict[str, float]]:
    """Run the forward algorithm to compute per-step state-occupancy probabilities.

    Args:
        observations: the observed sensor readings in order, e.g. ``["LOW", "LOW", "MEDIUM"]``.
        hmm_config: the parsed contents of ``data/hmm_config.json`` (hidden states,
            initial distribution, transition matrix) plus the emission matrix to use for this
            run (key ``emission_matrix``; the base matrix is used if it is absent).

    Returns:
        A list with one dict per time step, each mapping hidden state -> probability
        of being in that state at that step given all observations up to and
        including it. Each dict's values sum to 1.0.

    Raises:
        ValueError: if the observation sequence has zero probability under the model.
    """
    states, pi, A, B = _get_model(hmm_config)

    result: List[Dict[str, float]] = []
    belief: Dict[str, float] = {}

    for t, obs in enumerate(observations):
        if t == 0:
            unnormalized = {s: pi[s] * B[s][obs] for s in states}
        else:
            unnormalized = {}
            for j in states:
                predicted = sum(belief[i] * A[i][j] for i in states)
                unnormalized[j] = predicted * B[j][obs]

        total = sum(unnormalized.values())
        if total == 0:
            raise ValueError(f"Observation sequence has zero probability at step {t}")

        belief = {s: value / total for s, value in unnormalized.items()}
        result.append(belief)

    return result


def _log(x: float) -> float:
    """Log that maps 0 to -infinity instead of raising an error."""
    return math.log(x) if x > 0 else float("-inf")


def viterbi_log(observations: Sequence[str], hmm_config: dict) -> Tuple[List[str], float]:
    """Viterbi in log space. Returns (best_path, log_probability_of_that_path)."""
    states, pi, A, B = _get_model(hmm_config)

    if len(observations) == 0:
        return [], 0.0

    # delta[s] = log-prob of the best path ending in state s at the current step
    delta = {s: _log(pi[s]) + _log(B[s][observations[0]]) for s in states}
    backpointers: List[Dict[str, str]] = []

    for obs in observations[1:]:
        new_delta: Dict[str, float] = {}
        pointers: Dict[str, str] = {}
        for j in states:
            best_prev = max(states, key=lambda i: delta[i] + _log(A[i][j]))
            new_delta[j] = delta[best_prev] + _log(A[best_prev][j]) + _log(B[j][obs])
            pointers[j] = best_prev
        delta = new_delta
        backpointers.append(pointers)

    last = max(states, key=lambda s: delta[s])
    best_log_prob = delta[last]

    path = [last]
    for pointers in reversed(backpointers):
        path.append(pointers[path[-1]])
    path.reverse()

    return path, best_log_prob


def viterbi(observations: Sequence[str], hmm_config: dict) -> Tuple[List[str], float]:
    """Run the Viterbi algorithm to find the single most likely hidden-state path.

    Args:
        observations: the observed sensor readings in order.
        hmm_config: same as in ``forward``.

    Returns:
        A tuple ``(path, probability)`` where ``path`` is the most likely sequence of
        hidden states (same length as ``observations``) and ``probability`` is that
        path's joint probability. Use ``viterbi_log`` for the log-probability, which does not
        underflow on very long sequences.
    """
    path, log_prob = viterbi_log(observations, hmm_config)
    return path, math.exp(log_prob)


def accuracy_against_ground_truth(estimated_states: Sequence[str], true_states: Sequence[str]) -> float:
    """Fraction of steps where the estimated hidden state equals the synthetic ground truth.

    Used by the noise-level experiments; the ground truth is never an input to the estimators.

    Raises:
        ValueError: if the two sequences differ in length or are empty.
    """
    if len(estimated_states) != len(true_states):
        raise ValueError(
            f"Length mismatch: {len(estimated_states)} estimated vs {len(true_states)} true"
        )
    if len(true_states) == 0:
        raise ValueError("Cannot compute accuracy of empty sequences")

    correct = sum(1 for est, true in zip(estimated_states, true_states) if est == true)
    return correct / len(true_states)
