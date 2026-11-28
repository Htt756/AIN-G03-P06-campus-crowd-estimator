"""Stress-test scenarios from data/scenarios.json.

Tier 1 runs each scenario exactly as configured (one seed) and checks the "expected direction".
Tier 2 repeats each scenario's length and noise level over many other seeds, so conclusions do
not rest on a single random sequence.

Usage (from the project root):  python scripts/run_scenarios.py
Writes: scripts/scenario_single_seed.csv and scripts/scenario_multiseed.csv
"""

import csv
import sys
import warnings
from pathlib import Path
from statistics import mean, stdev

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from starter import analysis, loader, traffic_core  # noqa: E402
from starter.baselines import majority_vote  # noqa: E402

try:
    from scipy import stats
except ImportError:
    stats = None

EXTRA_SEEDS = list(range(5000, 5030))  # separate from tuning (1000s), report (100s) and scenario seeds
VOTE_K = 3
REFERENCE_NOISE = 0.05  # HIGH-NOISE is compared with the same run at this noise level

CONFIG = loader.load_hmm_config()
VOTE_NAME = f"Vote-causal(k={VOTE_K})"
METHOD_ORDER = ["Sensor", VOTE_NAME, "Forward", "Viterbi", "Forward-baseB", "Viterbi-baseB"]
ERROR_METHODS = [VOTE_NAME, "Forward", "Viterbi"]  # methods in the error analysis


def estimators(obs, noise):
    """All estimates for one run. Forward/Viterbi get the emission matrix matched to the noise."""
    matched = analysis.model_config(CONFIG, noise, matched=True)
    return {
        "Sensor": list(obs),
        VOTE_NAME: majority_vote(obs, VOTE_K),
        "Forward": analysis.argmax_labels(traffic_core.forward(obs, matched)),
        "Viterbi": traffic_core.viterbi(obs, matched)[0],  # decodes the whole run at once
        "Forward-baseB": analysis.argmax_labels(traffic_core.forward(obs, CONFIG)),
        "Viterbi-baseB": traffic_core.viterbi(obs, CONFIG)[0],
    }


def metrics(obs, truth, estimate):
    sensor_wrong, fixed, broken = analysis.rescue_counts(obs, estimate, truth)
    lags = analysis.transition_lags(estimate, truth)
    detected = [x["lag"] for x in lags if x["lag"] is not None]
    return {
        "accuracy": traffic_core.accuracy_against_ground_truth(estimate, truth),
        "wrong": sum(e != t for e, t in zip(estimate, truth)),
        "sensor_wrong": sensor_wrong,
        "fixed": fixed,
        "broken": broken,
        "transitions": len(lags),
        "missed": len(lags) - len(detected),
        "mean_lag": mean(detected) if detected else None,
        "share_low": estimate.count("LOW") / len(estimate),
    }


def longest_error_run(obs, truth):
    """Longest stretch of consecutive steps where the sensor reading is wrong."""
    best = run = 0
    for o, t in zip(obs, truth):
        run = run + 1 if o != t else 0
        best = max(best, run)
    return best


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def paired(x, y):
    """Mean difference and p-values (t-test, Wilcoxon) for paired per-seed accuracies."""
    diffs = [a - b for a, b in zip(x, y)]
    if all(d == 0 for d in diffs):
        return 0.0, "identical", "identical"
    if stats is None:
        return mean(diffs), "n/a", "n/a"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_t = stats.ttest_rel(x, y).pvalue
        try:
            p_w = stats.wilcoxon(x, y).pvalue
        except ValueError:
            p_w = float("nan")
    return mean(diffs), f"{p_t:.4g}", f"{p_w:.4g}"


# ---------------------------------------------------------------- tier 1
def run_single_seed(scenarios):
    csv_rows = []
    print("=" * 78)
    print("TIER 1: scenarios exactly as configured in data/scenarios.json (one seed each)")
    print("=" * 78)
    for sc in scenarios:
        gen = sc["generator"]
        obs, truth = analysis.generate_run(gen["length"], gen["seed"], gen["noise_level"])
        ests = estimators(obs, gen["noise_level"])
        changes = [t for t in range(1, len(truth)) if truth[t] != truth[t - 1]]

        print(f"\n--- {sc['id']} ({sc['class']}) ---")
        print(f"length {gen['length']}, seed {gen['seed']}, noise {gen['noise_level']}")
        print("Expected:", sc["expected_direction"])
        counts = {s: truth.count(s) for s in CONFIG["hidden_states"]}
        print(f"True states: {counts}; true changes: {len(changes)}")
        print(
            f"Sensor wrong at {sum(o != t for o, t in zip(obs, truth))} of {len(obs)} steps; "
            f"longest run of consecutive sensor errors: {longest_error_run(obs, truth)}"
        )

        print(f"{'Method':<18}{'Acc':>7}{'Wrong':>7}{'Fixed':>10}{'Broken':>8}{'Missed':>8}{'MeanLag':>9}")
        per_method = {}
        for name in METHOD_ORDER:
            m = metrics(obs, truth, ests[name])
            per_method[name] = m
            print(
                f"{name:<18}{m['accuracy']:>7.3f}{m['wrong']:>7}"
                f"{str(m['fixed']) + '/' + str(m['sensor_wrong']):>10}{m['broken']:>8}"
                f"{str(m['missed']) + '/' + str(m['transitions']):>8}{fmt(m['mean_lag'], 2):>9}"
            )
            csv_rows.append({"scenario": sc["id"], "seed": gen["seed"], "method": name, **m})

        # ---- scenario-specific reading of the result
        if sc["class"] == "stable_low":
            print(f"Share of steps labelled LOW (true share {counts['LOW'] / len(truth):.3f}):")
            for name in METHOD_ORDER:
                print(f"  {name:<18}{per_method[name]['share_low']:.3f}")
        elif sc["class"] == "rapid_transition":
            for name in ("Forward", "Viterbi", VOTE_NAME):
                lags = [(x["step"], f"{x['from']}->{x['to']}", x["lag"]) for x in analysis.transition_lags(ests[name], truth)]
                print(f"  lags of {name} (step, change, lag): {lags}")
        elif sc["class"] == "high_noise":
            ref_obs, ref_truth = analysis.generate_run(gen["length"], gen["seed"], REFERENCE_NOISE)
            ref = estimators(ref_obs, REFERENCE_NOISE)
            print(f"Same seed and length at noise {REFERENCE_NOISE} (accuracy, then change from reference):")
            for name in METHOD_ORDER:
                acc_ref = traffic_core.accuracy_against_ground_truth(ref[name], ref_truth)
                print(f"  {name:<18}{acc_ref:.3f}   {per_method[name]['accuracy'] - acc_ref:+.3f}")
        elif sc["class"] == "misleading_observations":
            all_wrong = [
                i for i in range(len(truth))
                if obs[i] != truth[i] and all(ests[n][i] != truth[i] for n in ("Forward", "Viterbi", VOTE_NAME))
            ]
            print(f"Steps where the sensor and all three estimators (Forward, Viterbi, vote) are wrong: {len(all_wrong)}")

    out = PROJECT_ROOT / "scripts" / "scenario_single_seed.csv"
    write_csv(out, csv_rows)
    print(f"\nSaved {out}")


# ---------------------------------------------------------------- tier 2
def run_multi_seed(scenarios):
    csv_rows = []
    error_rows = []
    print("\n" + "=" * 78)
    print(f"TIER 2: same length and noise as each scenario, {len(EXTRA_SEEDS)} other seeds")
    print("=" * 78)
    for sc in scenarios:
        gen = sc["generator"]
        per_method = {name: [] for name in METHOD_ORDER}
        pool = {name: {"fix": {k: [0, 0] for k in (1, 2, 3)}, "brk": [0, 0, 0, 0]} for name in ERROR_METHODS}
        for seed in EXTRA_SEEDS:
            obs, truth = analysis.generate_run(gen["length"], seed, gen["noise_level"])
            ests = estimators(obs, gen["noise_level"])
            for name in METHOD_ORDER:
                m = metrics(obs, truth, ests[name])
                per_method[name].append(m)
                csv_rows.append({"scenario": sc["id"], "seed": seed, "method": name, **m})
            for name in ERROR_METHODS:
                for k, (fixed, total) in analysis.fix_rate_by_run_length(obs, ests[name], truth).items():
                    pool[name]["fix"][k][0] += fixed
                    pool[name]["fix"][k][1] += total
                for j, value in enumerate(analysis.broken_at_boundaries(obs, ests[name], truth)):
                    pool[name]["brk"][j] += value

        print(f"\n--- {sc['id']} (length {gen['length']}, noise {gen['noise_level']}) ---")
        print(f"{'Method':<18}{'Accuracy mean ± std':<24}{'Fixed %':>9}{'Broken':>8}{'Missed %':>10}{'MeanLag':>9}")
        for name in METHOD_ORDER:
            runs = per_method[name]
            acc = [r["accuracy"] for r in runs]
            fixed_pct = [r["fixed"] / r["sensor_wrong"] for r in runs if r["sensor_wrong"]]
            missed_pct = [r["missed"] / r["transitions"] for r in runs if r["transitions"]]
            lags = [r["mean_lag"] for r in runs if r["mean_lag"] is not None]
            print(
                f"{name:<18}{mean(acc):.4f} ± {stdev(acc):.4f}      "
                f"{fmt(100 * mean(fixed_pct) if fixed_pct else None, 1):>9}"
                f"{mean(r['broken'] for r in runs):>8.1f}"
                f"{fmt(100 * mean(missed_pct) if missed_pct else None, 1):>10}"
                f"{fmt(mean(lags) if lags else None, 2):>9}"
            )

        print("Paired differences in accuracy (first - second):")
        print(f"  {'Pair':<30}{'mean diff':>10}{'t-test p':>12}{'Wilcoxon p':>12}")
        for first, second in (("Viterbi", "Sensor"), ("Forward", "Sensor"), ("Viterbi", VOTE_NAME), ("Forward", VOTE_NAME)):
            x = [r["accuracy"] for r in per_method[first]]
            y = [r["accuracy"] for r in per_method[second]]
            diff, p_t, p_w = paired(x, y)
            print(f"  {first + ' vs ' + second:<30}{diff:>+10.4f}{p_t:>12}{p_w:>12}")

        print("Error analysis, pooled over the seeds.")
        print("  Wrong sensor steps that the estimate gets right, by length of the error run:")
        print(f"  {'Method':<18}{'run = 1':>16}{'run = 2':>16}{'run >= 3':>16}")
        for name in ERROR_METHODS:
            cells = []
            for k in (1, 2, 3):
                fixed, total = pool[name]["fix"][k]
                cells.append(f"{100 * fixed / total:5.1f}% ({fixed}/{total})" if total else "-")
            print(f"  {name:<18}{cells[0]:>16}{cells[1]:>16}{cells[2]:>16}")
        print("  Correct sensor readings that the estimate breaks (boundary = next to a true change):")
        for name in ERROR_METHODS:
            b_b, b_t, c_b, c_t = pool[name]["brk"]
            share_broken = f"{100 * b_b / b_t:.1f}%" if b_t else "-"
            print(
                f"  {name:<18}{b_t:>5} broken, {share_broken:>6} of them at boundaries "
                f"(boundaries are {100 * c_b / c_t:.1f}% of all correct readings)"
            )
            error_rows.append(
                {
                    "scenario": sc["id"], "method": name,
                    **{f"fixed_run{k if k < 3 else '3plus'}": pool[name]["fix"][k][0] for k in (1, 2, 3)},
                    **{f"total_run{k if k < 3 else '3plus'}": pool[name]["fix"][k][1] for k in (1, 2, 3)},
                    "broken_at_boundary": b_b, "broken_total": b_t,
                    "correct_at_boundary": c_b, "correct_total": c_t,
                }
            )

    out = PROJECT_ROOT / "scripts" / "scenario_multiseed.csv"
    write_csv(out, csv_rows)
    out_errors = PROJECT_ROOT / "scripts" / "scenario_error_analysis.csv"
    write_csv(out_errors, error_rows)
    print(f"Saved {out_errors}")
    print(f"\nSaved {out}")
    print("Note: 16 paired tests are reported; treat p-values near 0.05 with caution.")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    scenarios = loader.load_scenarios()
    run_single_seed(scenarios)
    run_multi_seed(scenarios)


if __name__ == "__main__":
    main()
