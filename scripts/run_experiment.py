"""Multi-seed experiment: accuracy, runtime, and paired statistical tests."""
"""(chuoi 30)"""
import csv
import importlib.util
import sys
import time
from pathlib import Path
from statistics import mean, stdev

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from starter import loader  # noqa: E402
from starter.traffic_core import accuracy_against_ground_truth as acc  # noqa: E402
from starter.traffic_core import forward, viterbi  # noqa: E402
from starter.baselines import baseline_trust_sensor, majority_vote  # noqa: E402  # noqa: E402

try:
    from scipy import stats
except ImportError:
    stats = None

# ---------------- settings ----------------
LENGTH = 200
NOISE_LEVELS = [0.05, 0.15, 0.30]
TUNE_SEEDS = list(range(1000, 1020))    # only for choosing k
REPORT_SEEDS = list(range(100, 130))    # only for reporting results
K_CANDIDATES = [3, 5, 7]
REPEATS = 5

CONFIG = loader.load_hmm_config()


def _load_generator():
    path = PROJECT_ROOT / "scripts" / "generate_sequence.py"
    spec = importlib.util.spec_from_file_location("p06_generate_sequence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_generator()


def matched_config(noise):
    """Config whose emission matrix matches the data noise level (same formula as the generator)."""
    base = CONFIG["base_emission_matrix"]
    symbols = CONFIG["observation_symbols"]
    emission = {
        s: {o: (1 - noise) * base[s][o] + noise / len(symbols) for o in symbols}
        for s in CONFIG["hidden_states"]
    }
    return {**CONFIG, "emission_matrix": emission}


MATCHED = {noise: matched_config(noise) for noise in NOISE_LEVELS}


def make_data(seeds, noise):
    data = []
    for seed in seeds:
        rows = GEN.generate_sequence(LENGTH, seed, noise)
        data.append(([r["observation"] for r in rows], [r["hidden_state"] for r in rows]))
    return data


def forward_argmax(obs, config):
    return [max(belief, key=belief.get) for belief in forward(obs, config)]


def viterbi_path(obs, config):
    return viterbi(obs, config)[0]


def choose_k(centered, tune_data):
    best_k, best_score = None, -1.0
    for k in K_CANDIDATES:
        scores = []
        for noise in NOISE_LEVELS:
            for obs, truth in tune_data[noise]:
                scores.append(acc(majority_vote(obs, k, centered=centered), truth))
        score = mean(scores)
        print(f"  tune k={k} ({'centered' if centered else 'causal'}): mean accuracy {score:.4f}")
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def timed(fn, obs, noise):
    best, out = float("inf"), None
    for _ in range(REPEATS):
        start = time.perf_counter()
        out = fn(obs, noise)
        best = min(best, time.perf_counter() - start)
    return out, best * 1000.0  # milliseconds


def main():
    print("== Choosing k on tuning seeds ==")
    tune_data = {noise: make_data(TUNE_SEEDS, noise) for noise in NOISE_LEVELS}
    k_causal = choose_k(False, tune_data)
    k_centered = choose_k(True, tune_data)
    print(f"Chosen: causal k={k_causal}, centered k={k_centered}\n")

    name_vc = f"Vote-causal(k={k_causal})"
    name_vd = f"Vote-centered(k={k_centered})"
    methods = {
        "Baseline": lambda o, n: baseline_trust_sensor(o),
        name_vc: lambda o, n: majority_vote(o, k_causal),
        name_vd: lambda o, n: majority_vote(o, k_centered, centered=True),
        "Forward": lambda o, n: forward_argmax(o, MATCHED[n]),
        "Viterbi": lambda o, n: viterbi_path(o, MATCHED[n]),
        "Forward-baseB": lambda o, n: forward_argmax(o, CONFIG),
        "Viterbi-baseB": lambda o, n: viterbi_path(o, CONFIG),
    }

    accs = {n: {m: [] for m in methods} for n in NOISE_LEVELS}
    times = {n: {m: [] for m in methods} for n in NOISE_LEVELS}
    csv_rows = []

    for noise in NOISE_LEVELS:
        for seed, (obs, truth) in zip(REPORT_SEEDS, make_data(REPORT_SEEDS, noise)):
            for name, fn in methods.items():
                estimate, ms = timed(fn, obs, noise)
                a = acc(estimate, truth)
                accs[noise][name].append(a)
                times[noise][name].append(ms)
                csv_rows.append([noise, seed, name, a, ms])

    out_path = PROJECT_ROOT / "scripts" / "results.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["noise", "seed", "method", "accuracy", "time_ms"])
        writer.writerows(csv_rows)
    print(f"Saved per-sequence results to {out_path}\n")

    # ---------------- summary tables ----------------
    for noise in NOISE_LEVELS:
        print(f"== Noise {int(noise * 100)}% ({len(REPORT_SEEDS)} sequences, length {LENGTH}) ==")
        print(f"{'Method':<24}{'Accuracy (mean ± std)':<26}{'Time (ms)':<10}")
        for name in methods:
            a = accs[noise][name]
            print(f"{name:<24}{mean(a):.4f} ± {stdev(a):.4f}        {mean(times[noise][name]):.3f}")
        print()

    # ---------------- paired tests ----------------
    pairs = [
        ("Forward", "Baseline"),
        ("Viterbi", "Baseline"),
        (name_vc, "Baseline"),
        (name_vd, "Baseline"),
        ("Forward", name_vc),
        ("Viterbi", name_vd),
        ("Viterbi", "Forward"),
        ("Forward", "Forward-baseB"),
        ("Viterbi", "Viterbi-baseB"),
    ]
    if stats is None:
        print("scipy not installed: run `pip install scipy` to get paired tests.")
        return

    for noise in NOISE_LEVELS:
        print(f"== Paired tests, noise {int(noise * 100)}% (difference = first - second) ==")
        print(f"{'Pair':<44}{'mean diff':<12}{'t-test p':<12}{'Wilcoxon p':<12}")
        for first, second in pairs:
            x, y = accs[noise][first], accs[noise][second]
            diff = mean(a - b for a, b in zip(x, y))
            p_t = stats.ttest_rel(x, y).pvalue
            try:
                p_w = stats.wilcoxon(x, y).pvalue
            except ValueError:  # all differences are zero
                p_w = float("nan")
            print(f"{first + ' vs ' + second:<44}{diff:+.4f}      {p_t:<12.4g}{p_w:<12.4g}")
        print()


if __name__ == "__main__":
    main()