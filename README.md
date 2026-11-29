# Project 06: Campus Crowd State Estimator (Hidden Markov Model)

Estimates the hidden crowd level (LOW / MEDIUM / HIGH) of a hallway from a noisy sensor stream,
using a Hidden Markov Model implemented from scratch (Forward filtering and Viterbi decoding).

**All data are synthetic educational data. This is not a real occupancy system.**
The code runs fully offline (internet is needed only once, to install the dependencies) and does not
call any LLM API or third-party HMM library.

- GitHub repository: `https://github.com/Htt756/AIN-G03-P06-campus-crowd-estimator`

## 1. Requirements

Python 3.11.

## 2. Install

Windows (Command Prompt), from the project root:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

(In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.)

## 3. Run the application (one command)

```
python -m streamlit run starter/app.py
```

Streamlit opens the dashboard in a browser (default address `http://localhost:8501`). On the very
first run it may ask for an email address; just press Enter to skip. Stop the app with `Ctrl+C` in
the terminal.

In the dashboard you can:

- play, pause, reset and scrub through the sensor stream, and choose the playback speed;
- pick the committed sequence (seed 42, noise 5% / 15% / 30%) or one of the four stress-test
  scenarios from `data/scenarios.json`;
- watch the Forward posterior (confidence bars), the belief over time, and sensor / Forward /
  Viterbi estimates side by side;
- switch on **Evaluation mode** to see the synthetic ground truth, running accuracy and a
  whole-run evaluation table;
- optionally show the majority-vote baseline, and see run time per method.

## 4. Reproduce the numbers, tables and figures

Run the three scripts in this order, from the project root. They are deterministic (fixed seeds);
run times are machine dependent. Each takes from a few seconds to a few minutes.

```
python scripts/run_experiment.py
python scripts/run_scenarios.py
python scripts/make_report_assets.py
python scripts/check_forward_vs_sensor.py
```

| Script | What it does | Writes |
|---|---|---|
| `scripts/run_experiment.py` | Accuracy, run time and paired tests for sensor baseline, majority vote, Forward, Viterbi at noise 5% / 15% / 30%, over 30 sequences each | `scripts/results.csv` (tables are printed) |
| `scripts/run_scenarios.py` | The four scenarios exactly as configured, plus 30 other seeds per scenario; error analysis by length of runs of wrong readings | `scripts/scenario_single_seed.csv`, `scripts/scenario_multiseed.csv`, `scripts/scenario_error_analysis.csv` |
| `scripts/make_report_assets.py` | Turns the CSV files above into the report tables and black-and-white figures, and draws the architecture diagram | `scripts/report_assets/tables/*.csv`, `scripts/report_assets/figures/*.png` |
| `scripts/check_forward_vs_sensor.py` | Counts the steps where the Forward label differs from the raw sensor reading (30 sequences per noise level) | printed to the terminal |

Seeds and settings:

- committed sequences: length 200, seed 42, noise 0.05 / 0.15 / 0.30 (`data/`);
- `run_experiment.py`: reporting seeds 100 to 129; seeds 1000 to 1019 are used only to choose the
  majority-vote window k from {3, 5, 7};
- `run_scenarios.py`: extra seeds 5000 to 5029 (each scenario keeps its own length and noise level);
- "matched" emission matrix = (1 - noise) x base + noise / 3, the same blend the data generator
  uses; "base" is the unadjusted matrix from `data/hmm_config.json`.

Optional: regenerate the committed sequences (they are byte-identical to the files in `data/`):

```
python scripts/generate_sequence.py --length 200 --seed 42 --noise 0.05
python scripts/generate_sequence.py --length 200 --seed 42 --noise 0.15
python scripts/generate_sequence.py --length 200 --seed 42 --noise 0.30
```
## 5. Tests

```
python -m pytest tests/test_my_core.py tests/test_analysis.py
```

`tests/test_my_core.py` checks `accuracy_against_ground_truth`, `forward` (against a hand-computed
example) and `viterbi` (against brute force over all paths). `tests/test_analysis.py` checks the
analysis helpers.

`tests/test_project_06_sanity.py` is the unmodified starter test file. Three of its tests
(`test_forward_is_not_implemented`, `test_viterbi_is_not_implemented` and
`test_starter_does_not_ship_a_working_solver`) assert that the original stubs are still
unimplemented, so they fail now that `forward` and `viterbi` are implemented. Running
`python -m pytest tests/` gives 44 passed and 3 failed; the three failures are exactly these tests.

## 6. Project layout

```
starter/
  traffic_core.py   forward, viterbi (log space), accuracy_against_ground_truth
  analysis.py       helpers: matched emission matrix, scenario data, error analysis
  baselines.py      sensor baseline and sliding-window majority vote
  loader.py         data loading (provided with the starter)
  app.py            Streamlit dashboard
scripts/
  generate_sequence.py, run_experiment.py, run_scenarios.py, make_report_assets.py,
  check_forward_vs_sensor.py
tests/              unit tests
data/               hmm_config.json, scenarios.json, three committed sequences, checksums
requirements.txt
```

## 7. Notes

- The ground-truth column is used only to evaluate estimates, never as input to `forward` or
  `viterbi`.
- `viterbi` returns the joint probability of the best path; `viterbi_log` returns its logarithm.
  The probability of a very long sequence (several hundred steps) underflows to 0.0, so use
  `viterbi_log` for those.
- In the dashboard, the Viterbi estimate during playback is computed on the readings seen so far, so
  earlier labels can change when new readings arrive; the whole-run table decodes the full sequence.