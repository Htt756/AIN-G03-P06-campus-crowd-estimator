import itertools
import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from starter import loader  # noqa: E402
from starter.traffic_core import (  # noqa: E402
    accuracy_against_ground_truth,
    forward,
    viterbi,
    viterbi_log,
)

CONFIG = loader.load_hmm_config()
STATES = CONFIG["hidden_states"]
SYMBOLS = CONFIG["observation_symbols"]


def noisy_config(noise_level: float) -> dict:
    """Copy of the config with a noise-adjusted emission matrix attached."""
    base = CONFIG["base_emission_matrix"]
    blended = {
        s: {o: (1 - noise_level) * base[s][o] + noise_level / len(SYMBOLS) for o in SYMBOLS}
        for s in STATES
    }
    return {**CONFIG, "emission_matrix": blended}


def joint_probability(path, obs, config) -> float:
    """P(path, obs) computed directly from the definition."""
    pi = config["initial_distribution"]
    A = config["transition_matrix"]
    B = config.get("emission_matrix", config["base_emission_matrix"])
    p = pi[path[0]] * B[path[0]][obs[0]]
    for t in range(1, len(obs)):
        p *= A[path[t - 1]][path[t]] * B[path[t]][obs[t]]
    return p


# ---------------- accuracy ----------------

def test_accuracy_basic():
    assert accuracy_against_ground_truth(["LOW", "HIGH", "LOW", "MEDIUM"],
                                        ["LOW", "HIGH", "HIGH", "MEDIUM"]) == pytest.approx(0.75)


def test_accuracy_length_mismatch_raises():
    with pytest.raises(ValueError):
        accuracy_against_ground_truth(["LOW"], ["LOW", "HIGH"])


def test_accuracy_empty_raises():
    with pytest.raises(ValueError):
        accuracy_against_ground_truth([], [])


# ---------------- forward ----------------

def test_forward_hand_computed_example():
    result = forward(["LOW", "LOW", "MEDIUM"], CONFIG)
    assert len(result) == 3
    assert result[0]["LOW"] == pytest.approx(0.922, abs=2e-3)
    assert result[1]["LOW"] == pytest.approx(0.963, abs=2e-3)
    assert result[2]["LOW"] == pytest.approx(0.249, abs=2e-3)
    assert result[2]["MEDIUM"] == pytest.approx(0.731, abs=2e-3)
    assert result[2]["HIGH"] == pytest.approx(0.019, abs=2e-3)


def test_forward_each_step_sums_to_one():
    rows = loader.load_sequence(0.30)
    obs = [r["observation"] for r in rows]
    for belief in forward(obs, CONFIG):
        assert sum(belief.values()) == pytest.approx(1.0, abs=1e-9)


def test_forward_empty_sequence():
    assert forward([], CONFIG) == []


def test_forward_uses_custom_emission_matrix():
    obs = ["LOW", "HIGH", "HIGH", "LOW"]
    base = forward(obs, CONFIG)
    noisy = forward(obs, noisy_config(0.30))
    assert base[-1] != noisy[-1]


# ---------------- viterbi ----------------

def test_viterbi_hand_computed_example():
    path, prob = viterbi(["LOW", "LOW", "MEDIUM"], CONFIG)
    assert path == ["LOW", "LOW", "MEDIUM"]
    assert prob == pytest.approx(0.0486, rel=1e-6)
    assert viterbi_log(["LOW", "LOW", "MEDIUM"], CONFIG)[1] == pytest.approx(math.log(0.0486), abs=1e-6)


def test_viterbi_single_observation():
    path, prob = viterbi(["HIGH"], CONFIG)
    assert path == ["HIGH"]
    assert prob == pytest.approx(0.15 * 0.90)


def test_viterbi_empty_sequence():
    assert viterbi([], CONFIG) == ([], 1.0)


@pytest.mark.parametrize("config", [CONFIG, noisy_config(0.15), noisy_config(0.30)])
def test_viterbi_matches_brute_force(config):
    rng = random.Random(0)
    for _ in range(30):
        length = rng.randint(1, 6)
        obs = [rng.choice(SYMBOLS) for _ in range(length)]

        best = max(joint_probability(p, obs, config) for p in itertools.product(STATES, repeat=length))
        path, prob = viterbi(obs, config)

        assert len(path) == length
        assert prob == pytest.approx(best, rel=1e-9)
        assert joint_probability(path, obs, config) == pytest.approx(best, rel=1e-9)


def test_viterbi_handles_long_sequence():
    rows = loader.load_sequence(0.15)
    obs = [r["observation"] for r in rows]
    path, log_prob = viterbi_log(obs, CONFIG)
    assert len(path) == 200
    assert math.isfinite(log_prob)