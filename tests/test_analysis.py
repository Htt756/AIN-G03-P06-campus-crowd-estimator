import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from starter import analysis, loader  # noqa: E402

CONFIG = loader.load_hmm_config()


def test_matched_config_rows_sum_to_one_and_keep_base_matrix():
    for noise in (0.05, 0.10, 0.30):
        cfg = analysis.matched_config(CONFIG, noise)
        for state in CONFIG["hidden_states"]:
            assert sum(cfg["emission_matrix"][state].values()) == pytest.approx(1.0)
    # The original config must not be modified.
    assert "emission_matrix" not in CONFIG


def test_matched_config_known_value():
    # base P(LOW | LOW) = 0.90, noise 0.30 -> 0.7 * 0.90 + 0.30 / 3 = 0.73
    cfg = analysis.matched_config(CONFIG, 0.30)
    assert cfg["emission_matrix"]["LOW"]["LOW"] == pytest.approx(0.73)


def test_model_config_base_mode_returns_unadjusted_config():
    assert "emission_matrix" not in analysis.model_config(CONFIG, 0.15, matched=False)
    assert "emission_matrix" in analysis.model_config(CONFIG, 0.15, matched=True)


def test_argmax_labels():
    beliefs = [{"LOW": 0.2, "MEDIUM": 0.5, "HIGH": 0.3}, {"LOW": 0.7, "MEDIUM": 0.2, "HIGH": 0.1}]
    assert analysis.argmax_labels(beliefs) == ["MEDIUM", "LOW"]


def test_transition_lags_toy_case():
    truth = ["LOW", "LOW", "HIGH", "HIGH", "HIGH", "LOW", "LOW"]
    estimate = ["LOW", "LOW", "LOW", "HIGH", "HIGH", "HIGH", "HIGH"]
    lags = analysis.transition_lags(estimate, truth)
    assert lags == [
        {"step": 2, "from": "LOW", "to": "HIGH", "lag": 1},   # estimate shows HIGH one step late
        {"step": 5, "from": "HIGH", "to": "LOW", "lag": None},  # estimate never shows LOW
    ]


def test_rescue_counts_toy_case():
    truth = ["LOW", "LOW", "HIGH", "HIGH"]
    obs = ["LOW", "HIGH", "HIGH", "LOW"]        # wrong at steps 1 and 3
    estimate = ["LOW", "LOW", "LOW", "LOW"]     # fixes step 1, breaks step 2
    assert analysis.rescue_counts(obs, estimate, truth) == (2, 1, 1)


def test_method_summary_has_expected_columns():
    truth = ["LOW", "LOW", "HIGH", "HIGH"]
    rows = analysis.method_summary(truth, truth, {"Perfect": truth})
    assert rows[0]["accuracy"] == 1.0
    assert rows[0]["wrong steps"] == 0
    assert rows[0]["sensor errors fixed"] == "0 / 0"


def test_generate_run_is_deterministic_and_has_requested_length():
    obs1, truth1 = analysis.generate_run(40, 412, 0.05)
    obs2, truth2 = analysis.generate_run(40, 412, 0.05)
    assert len(obs1) == len(truth1) == 40
    assert (obs1, truth1) == (obs2, truth2)


def test_timed_ms_returns_result_and_non_negative_time():
    result, ms = analysis.timed_ms(lambda: 21 * 2, repeats=3)
    assert result == 42
    assert ms >= 0.0


def test_error_runs_toy_case():
    truth = ["LOW"] * 8
    obs = ["HIGH", "LOW", "HIGH", "HIGH", "LOW", "LOW", "LOW", "HIGH"]
    assert analysis.error_runs(obs, truth) == [(0, 1), (2, 2), (7, 1)]


def test_fix_rate_by_run_length_toy_case():
    truth = ["LOW"] * 8
    obs = ["HIGH", "LOW", "HIGH", "HIGH", "LOW", "HIGH", "HIGH", "HIGH"]
    # runs: length 1 at step 0, length 2 at steps 2-3, length 3 at steps 5-7
    estimate = ["LOW", "LOW", "LOW", "HIGH", "LOW", "HIGH", "LOW", "HIGH"]
    result = analysis.fix_rate_by_run_length(obs, estimate, truth)
    assert result == {1: (1, 1), 2: (1, 2), 3: (1, 3)}


def test_broken_at_boundaries_toy_case():
    truth = ["LOW", "LOW", "HIGH", "HIGH", "HIGH", "HIGH"]
    obs = list(truth)                                   # the sensor is always right
    estimate = ["LOW", "LOW", "LOW", "HIGH", "HIGH", "LOW"]
    # boundary steps are 1 and 2; broken steps are 2 (boundary) and 5 (not boundary)
    assert analysis.broken_at_boundaries(obs, estimate, truth) == (1, 2, 2, 6)
