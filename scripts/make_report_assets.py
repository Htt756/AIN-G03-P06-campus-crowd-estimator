"""Turn the experiment CSV files into the tables and figures used in the report.

Run these first (from the project root):
    python scripts/run_experiment.py
    python scripts/run_scenarios.py
Then:
    python scripts/make_report_assets.py

Writes to scripts/report_assets/figures (PNG) and scripts/report_assets/tables (CSV).
The report is black and white, so every figure uses greys, markers, line styles and hatching only.
The tables and figures are computed only from the CSV files that these scripts write.
"""

import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scipy import stats
except ImportError:
    stats = None

SCRIPTS = Path(__file__).resolve().parent
OUT = SCRIPTS / "report_assets"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

# ---------------------------------------------------------------- naming and style
DISPLAY_ORDER = [
    "Sensor (baseline)",
    "Majority vote (causal)",
    "Majority vote (centered)",
    "Forward",
    "Viterbi",
]
STYLE = {  # black-and-white styling: line colour, marker, line style, bar fill, bar hatch
    "Sensor (baseline)": dict(color="black", marker="o", linestyle="--", facecolor="#d0d0d0", hatch=""),
    "Majority vote (causal)": dict(color="#444444", marker="s", linestyle=":", facecolor="white", hatch="////"),
    "Majority vote (centered)": dict(color="#777777", marker="D", linestyle="-.", facecolor="white", hatch="\\\\\\\\"),
    "Forward": dict(color="black", marker="^", linestyle="-", facecolor="#808080", hatch=""),
    "Viterbi": dict(color="#555555", marker="v", linestyle="-", facecolor="black", hatch=""),
}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "hatch.linewidth": 0.8,
    }
)


def bar_kwargs(method):
    """Keyword arguments that draw a bar for this method in black and white."""
    st = STYLE[method]
    return dict(color=st["facecolor"], edgecolor="black", hatch=st["hatch"], linewidth=0.8)


def label(method):
    """Name used in the report for a method name found in the CSV files."""
    if method in ("Baseline", "Sensor"):
        return "Sensor (baseline)"
    if method.startswith("Vote-causal"):
        return "Majority vote (causal)"
    if method.startswith("Vote-centered"):
        return "Majority vote (centered)"
    if method == "Forward-baseB":
        return "Forward (base B)"
    if method == "Viterbi-baseB":
        return "Viterbi (base B)"
    return method


def short(scenario):
    return scenario.replace("P06-", "")


def read_csv(path):
    if not path.exists():
        sys.exit(f"Missing {path.name}. Run scripts/run_experiment.py and scripts/run_scenarios.py first.")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  table  {path.relative_to(SCRIPTS.parent)}")


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  figure {path.relative_to(SCRIPTS.parent)}")


def num(text):
    return None if text in ("", None) else float(text)


def pct(part, whole):
    return round(100 * part / whole, 2) if whole else None


def ordered(methods):
    """Report methods first in DISPLAY_ORDER, then any others alphabetically."""
    return sorted(methods, key=lambda m: (DISPLAY_ORDER.index(m) if m in DISPLAY_ORDER else 99, m))


# ---------------------------------------------------------------- part A: results.csv (midterm experiment)
def part_a():
    rows = read_csv(SCRIPTS / "results.csv")
    acc = defaultdict(lambda: defaultdict(dict))   # noise -> method -> seed -> accuracy
    ms = defaultdict(lambda: defaultdict(list))    # noise -> method -> times
    for r in rows:
        noise, name = float(r["noise"]), label(r["method"])
        acc[noise][name][int(r["seed"])] = float(r["accuracy"])
        ms[noise][name].append(float(r["time_ms"]))
    noises = sorted(acc)
    methods = ordered(acc[noises[0]])
    seeds = sorted(next(iter(acc[noises[0]].values())))

    # table: accuracy and time by noise
    table = []
    for noise in noises:
        for m in methods:
            values = list(acc[noise][m].values())
            table.append(
                {
                    "noise": noise, "method": m,
                    "accuracy_mean": round(mean(values), 4), "accuracy_std": round(stdev(values), 4),
                    "time_ms_mean": round(mean(ms[noise][m]), 4), "sequences": len(values),
                }
            )
    write_csv(TABLES / "table_accuracy_by_noise.csv", table)

    # table: degradation with noise
    lo, hi = noises[0], noises[-1]
    degradation = []
    for m in methods:
        means = {n: mean(acc[n][m].values()) for n in noises}
        drop = (means[lo] - means[hi]) * 100
        row = {"method": m}
        row.update({f"accuracy_at_{int(n * 100)}pct": round(means[n], 4) for n in noises})
        row["drop_pp"] = round(drop, 2)
        row["drop_pp_per_noise_point"] = round(drop / ((hi - lo) * 100), 3)
        degradation.append(row)
    write_csv(TABLES / "table_degradation.csv", degradation)

    # table: paired tests (difference = first - second)
    pairs = [
        ("Forward", "Sensor (baseline)"), ("Viterbi", "Sensor (baseline)"),
        ("Majority vote (causal)", "Sensor (baseline)"), ("Majority vote (centered)", "Sensor (baseline)"),
        ("Forward", "Majority vote (causal)"), ("Viterbi", "Majority vote (centered)"),
        ("Viterbi", "Forward"), ("Forward", "Forward (base B)"), ("Viterbi", "Viterbi (base B)"),
    ]
    tests = []
    for noise in noises:
        for first, second in pairs:
            if first not in acc[noise] or second not in acc[noise]:
                continue
            x = [acc[noise][first][s] for s in seeds]
            y = [acc[noise][second][s] for s in seeds]
            diffs = [a - b for a, b in zip(x, y)]
            if all(d == 0 for d in diffs) or stats is None:
                p_t = p_w = "identical" if all(d == 0 for d in diffs) else "n/a"
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p_t = f"{stats.ttest_rel(x, y).pvalue:.4g}"
                    try:
                        p_w = f"{stats.wilcoxon(x, y).pvalue:.4g}"
                    except ValueError:
                        p_w = "n/a"
            tests.append(
                {"noise": noise, "pair": f"{first} vs {second}", "mean_diff": round(mean(diffs), 4),
                 "p_ttest": p_t, "p_wilcoxon": p_w}
            )
    write_csv(TABLES / "table_paired_tests_by_noise.csv", tests)

    plotted = [m for m in methods if m in STYLE]
    x_pct = [int(n * 100) for n in noises]

    # figure: accuracy versus noise
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    shifts = [(i - (len(plotted) - 1) / 2) * 0.55 for i in range(len(plotted))]  # keep overlapping bars visible
    for m, shift in zip(plotted, shifts):
        st = STYLE[m]
        means = [mean(acc[n][m].values()) for n in noises]
        stds = [stdev(acc[n][m].values()) for n in noises]
        ax.errorbar([x + shift for x in x_pct], means, yerr=stds, label=m, color=st["color"], marker=st["marker"],
                    linestyle=st["linestyle"], markersize=5, capsize=3, linewidth=1.3)
    ax.set_xticks(x_pct)
    ax.set_xticklabels([f"{x}%" for x in x_pct])
    ax.set_xlabel("Sensor noise level")
    ax.set_ylabel("Accuracy against ground truth")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    save_figure(fig, "fig_accuracy_vs_noise.png")

    # figure: degradation from the lowest to the highest noise
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    drops = [next(r["drop_pp"] for r in degradation if r["method"] == m) for m in plotted]
    for y, (m, value) in enumerate(zip(plotted[::-1], drops[::-1])):
        ax.barh(y, value, **bar_kwargs(m))
    ax.set_yticks(range(len(plotted)))
    ax.set_yticklabels(plotted[::-1])
    for i, value in enumerate(drops[::-1]):
        ax.text(value + 0.1, i, f"{value:.1f}", va="center", fontsize=8)
    ax.set_xlabel(f"Accuracy lost from {x_pct[0]}% to {x_pct[-1]}% noise (percentage points)")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, "fig_degradation.png")

    # figure: run time (log scale because the sensor baseline is almost free)
    mid = noises[len(noises) // 2]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    times = [mean(ms[mid][m]) for m in plotted]
    for y, (m, value) in enumerate(zip(plotted[::-1], times[::-1])):
        ax.barh(y, value, **bar_kwargs(m))
    ax.set_yticks(range(len(plotted)))
    ax.set_yticklabels(plotted[::-1])
    ax.set_xscale("log")
    for i, value in enumerate(times[::-1]):
        ax.text(value * 1.1, i, f"{value:.3f} ms", va="center", fontsize=8)
    ax.set_xlabel("Run time for one 200-step sequence (ms, log scale)")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, "fig_runtime.png")


# ---------------------------------------------------------------- part B: scenario CSVs
def part_b():
    rows = read_csv(SCRIPTS / "scenario_multiseed.csv")
    grouped = defaultdict(lambda: defaultdict(list))  # scenario -> method -> rows
    for r in rows:
        grouped[r["scenario"]][label(r["method"])].append(r)
    scenarios = list(grouped)

    table = []
    for sc in scenarios:
        for m in ordered(grouped[sc]):
            runs = grouped[sc][m]
            acc = [float(r["accuracy"]) for r in runs]
            fixed = [int(r["fixed"]) / int(r["sensor_wrong"]) for r in runs if int(r["sensor_wrong"])]
            missed = [int(r["missed"]) / int(r["transitions"]) for r in runs if int(r["transitions"])]
            lags = [num(r["mean_lag"]) for r in runs if num(r["mean_lag"]) is not None]
            table.append(
                {
                    "scenario": sc, "method": m, "seeds": len(runs),
                    "accuracy_mean": round(mean(acc), 4), "accuracy_std": round(stdev(acc), 4),
                    "sensor_errors_fixed_pct": round(100 * mean(fixed), 1) if fixed else None,
                    "correct_readings_broken_mean": round(mean(int(r["broken"]) for r in runs), 2),
                    "missed_transitions_pct": round(100 * mean(missed), 1) if missed else None,
                    "mean_transition_lag": round(mean(lags), 3) if lags else None,
                }
            )
    write_csv(TABLES / "table_scenarios_multiseed.csv", table)

    single = read_csv(SCRIPTS / "scenario_single_seed.csv")
    write_csv(
        TABLES / "table_scenarios_single_seed.csv",
        [
            {
                "scenario": r["scenario"], "seed": r["seed"], "method": label(r["method"]),
                "accuracy": round(float(r["accuracy"]), 4), "wrong_steps": r["wrong"],
                "sensor_wrong_steps": r["sensor_wrong"], "sensor_errors_fixed": r["fixed"],
                "correct_readings_broken": r["broken"], "transitions": r["transitions"],
                "missed_transitions": r["missed"],
                "mean_transition_lag": None if num(r["mean_lag"]) is None else round(float(r["mean_lag"]), 3),
            }
            for r in single
        ],
    )

    # figure: accuracy per scenario (30 other seeds)
    plotted = [m for m in ("Sensor (baseline)", "Majority vote (causal)", "Forward", "Viterbi")]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    width = 0.2
    for i, m in enumerate(plotted):
        means = [mean(float(r["accuracy"]) for r in grouped[sc][m]) for sc in scenarios]
        stds = [stdev(float(r["accuracy"]) for r in grouped[sc][m]) for sc in scenarios]
        positions = [k + (i - (len(plotted) - 1) / 2) * width for k in range(len(scenarios))]
        ax.bar(positions, means, width, yerr=stds, capsize=2, label=m, ecolor="black", **bar_kwargs(m))
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels([short(s) for s in scenarios], fontsize=8)
    ax.set_ylabel("Accuracy (mean ± std over seeds)")
    ax.set_ylim(0.5, 0.95)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    save_figure(fig, "fig_scenarios_accuracy.png")

    # error analysis
    errors = read_csv(SCRIPTS / "scenario_error_analysis.csv")
    analysis_rows = []
    for r in errors:
        row = {"scenario": r["scenario"], "method": label(r["method"])}
        for key, tag in (("run1", "1"), ("run2", "2"), ("run3plus", "3plus")):
            fixed, total = int(r[f"fixed_{key}"]), int(r[f"total_{key}"])
            row[f"fixed_pct_error_run_{tag}"] = pct(fixed, total)
            row[f"steps_error_run_{tag}"] = total
        row["broken_total"] = int(r["broken_total"])
        row["broken_at_boundary_pct"] = pct(int(r["broken_at_boundary"]), int(r["broken_total"]))
        row["boundary_share_of_correct_readings_pct"] = pct(int(r["correct_at_boundary"]), int(r["correct_total"]))
        analysis_rows.append(row)
    write_csv(TABLES / "table_error_analysis.csv", analysis_rows)

    # figure: share of wrong sensor steps fixed, by length of the error run
    methods = [m for m in ("Majority vote (causal)", "Forward", "Viterbi")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharey=True)
    for ax, sc in zip(axes.flat, scenarios):
        width = 0.25
        for i, m in enumerate(methods):
            r = next(x for x in analysis_rows if x["scenario"] == sc and x["method"] == m)
            values = [r["fixed_pct_error_run_1"], r["fixed_pct_error_run_2"], r["fixed_pct_error_run_3plus"]]
            positions = [k + (i - 1) * width for k in range(3)]
            ax.bar(positions, [v or 0 for v in values], width, label=m, **bar_kwargs(m))
        ax.set_xticks(range(3))
        ax.set_xticklabels(["1 step", "2 steps", "3+ steps"], fontsize=8)
        ax.set_title(short(sc), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].set_ylabel("Wrong sensor steps fixed (%)")
    axes[1][0].set_ylabel("Wrong sensor steps fixed (%)")
    for ax in axes[1]:
        ax.set_xlabel("Length of the run of wrong readings", fontsize=8)
    axes[0][0].legend(fontsize=7)
    save_figure(fig, "fig_fix_by_error_run.png")


# ---------------------------------------------------------------- part C: architecture diagram
def part_c():
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    ax.set_xlim(0, 10.3)
    ax.set_ylim(0.25, 3.85)
    ax.axis("off")

    boxes = [
        (0.15, "Streamlit dashboard\nstarter/app.py\n\nsettings, playback\ncontrols"),
        (2.90, "Data and model\npreparation\n\nloader.py, analysis.py,\ngenerate_sequence.py,\nhmm_config.json"),
        (5.65, "AI core\ntraffic_core.py\n\nForward, Viterbi\n(+ baselines.py)"),
        (8.40, "Result view\nstarter/app.py\n\ncharts, metrics,\ntables"),
    ]
    y0, w, h = 1.55, 1.75, 1.95
    for x, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="white", edgecolor="black", linewidth=1.2))
        ax.text(x + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7.5, linespacing=1.25)

    mid = y0 + h / 2
    arrow = dict(arrowstyle="-|>", color="black", linewidth=1.2, shrinkA=0, shrinkB=0)
    labels = ["user\nchoices", "readings,\nHMM\nparameters", "beliefs,\nstate path"]
    for i, text in enumerate(labels):
        x_start = boxes[i][0] + w + 0.03
        x_end = boxes[i + 1][0] - 0.03
        ax.annotate("", xy=(x_end, mid), xytext=(x_start, mid), arrowprops=arrow)
        ax.text((x_start + x_end) / 2, mid + 0.18, text, ha="center", va="bottom", fontsize=6.5, linespacing=1.15)

    # ground truth goes straight to the evaluation view and never to the AI core
    x_data = boxes[1][0] + w / 2
    x_view = boxes[3][0] + w / 2
    y_low = 0.85
    ax.plot([x_data, x_data], [y0 - 0.03, y_low], color="black", linewidth=1.2, linestyle="--")
    ax.plot([x_data, x_view], [y_low, y_low], color="black", linewidth=1.2, linestyle="--")
    ax.annotate("", xy=(x_view, y0 - 0.03), xytext=(x_view, y_low),
                arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.2, linestyle="--",
                                shrinkA=0, shrinkB=0))
    ax.text((x_data + x_view) / 2, y_low - 0.12, "synthetic ground truth: used only for evaluation, never as input to the AI core",
            ha="center", va="top", fontsize=7)
    save_figure(fig, "fig_architecture.png")


def main():
    print("Writing report assets...")
    part_a()
    part_b()
    part_c()
    print("Done. Tables and figures are in scripts/report_assets/.")


if __name__ == "__main__":
    main()