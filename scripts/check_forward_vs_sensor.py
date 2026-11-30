"""How often does the Forward label (most probable state) differ from the raw sensor reading?

Uses the same 30 reporting sequences per noise level as run_experiment.py (seeds 100 to 129,
length 200), once with the emission matrix matched to the noise level and once with the base
(unadjusted) matrix.

Usage (from the project root):  python scripts/check_forward_vs_sensor.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from starter import analysis, loader, traffic_core  # noqa: E402

NOISE_LEVELS = [0.05, 0.15, 0.30]
SEEDS = list(range(100, 130))
LENGTH = 200

CONFIG = loader.load_hmm_config()


def main():
    print(f"Forward label vs sensor reading, {len(SEEDS)} sequences of {LENGTH} steps per noise level")
    for matched in (True, False):
        print(f"\nEmission matrix: {'matched to the noise level' if matched else 'base (unadjusted)'}")
        print(f"{'Noise':<8}{'Steps differing':>17}{'Steps total':>14}{'Share':>10}{'Sequences with a difference':>30}")
        for noise in NOISE_LEVELS:
            cfg = analysis.model_config(CONFIG, noise, matched=matched)
            differing = total = sequences_with_difference = 0
            for seed in SEEDS:
                obs, _truth = analysis.generate_run(LENGTH, seed, noise)
                labels = analysis.argmax_labels(traffic_core.forward(obs, cfg))
                count = sum(label != reading for label, reading in zip(labels, obs))
                differing += count
                total += len(obs)
                sequences_with_difference += count > 0
            print(
                f"{int(noise * 100):>3}%    {differing:>17}{total:>14}{100 * differing / total:>9.2f}%"
                f"{sequences_with_difference:>24} of {len(SEEDS)}"
            )

if __name__ == "__main__":
    main()
