"""Campus Crowd State Estimator: interactive dashboard for Project 06 (synthetic data only).

Plays back a noisy sensor stream and shows, step by step, what the HMM inference in
``traffic_core.py`` believes about the hidden crowd level. This file only displays results:
Forward and Viterbi are implemented in ``traffic_core.py``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starter import analysis, loader, traffic_core  # noqa: E402
from starter.baselines import majority_vote  # noqa: E402

st.set_page_config(page_title="Campus Crowd State Estimator", layout="wide")

CONFIG = loader.load_hmm_config()
STATES = CONFIG["hidden_states"]
COLORS = ["#4c9f70", "#f2b134", "#d1495b"]  # same order as STATES: LOW, MEDIUM, HIGH
COMMITTED = "Committed sequence (seed 42)"
SCENARIOS = loader.load_scenarios()
ss = st.session_state

st.title("Campus Crowd State Estimator")
st.warning("⚠️ " + loader.SYNTHETIC_DATA_NOTICE)


@st.cache_data(show_spinner=False)
def load_data(source: str, noise: float):
    """Observations and ground truth for the chosen source (cached; inference is not cached)."""
    if source == COMMITTED:
        rows = loader.load_sequence(noise)
        return [r["observation"] for r in rows], [r["hidden_state"] for r in rows]
    gen = next(s for s in loader.load_scenarios() if s["id"] == source)["generator"]
    return analysis.generate_run(gen["length"], gen["seed"], gen["noise_level"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Data")
    source = st.selectbox("Sequence", [COMMITTED] + [s["id"] for s in SCENARIOS])
    if source == COMMITTED:
        scenario = None
        noise = st.selectbox(
            "Sensor noise", [0.05, 0.15, 0.30], index=1, format_func=lambda v: f"{int(v * 100)}%"
        )
    else:
        scenario = next(s for s in SCENARIOS if s["id"] == source)
        noise = scenario["generator"]["noise_level"]
        st.caption(scenario["description"])
        st.json(scenario["generator"])

    st.header("Model")
    matched = st.radio(
        "Emission matrix given to the HMM", ["Matched to noise level", "Base (unadjusted)"]
    ).startswith("Matched")

    st.header("Display")
    speed = st.select_slider("Playback speed (steps per second)", options=[1, 2, 4, 8], value=4)
    window = st.select_slider("Chart window (steps)", options=[30, 60, 100, 200], value=60)
    evaluation_mode = st.checkbox("Evaluation mode (show synthetic ground truth)", value=False)
    show_vote = st.checkbox("Also show majority vote (midterm baseline)", value=False)
    vote_k = st.select_slider("Majority vote window k", options=[3, 5, 7], value=3)

# ---------------------------------------------------------------- data and model
obs, truth = load_data(source, noise)
max_step = len(obs) - 1
cfg = analysis.model_config(CONFIG, noise, matched)
beliefs = traffic_core.forward(obs, cfg)
fwd = analysis.argmax_labels(beliefs)
vote = majority_vote(obs, vote_k)  # causal window: uses only readings up to each step

# ---------------------------------------------------------------- playback state
data_key = f"{source}|{noise}"
if ss.get("data_key") != data_key:  # a different sequence was chosen: start again
    ss.data_key = data_key
    ss.pos = 0
    ss.playing = False
ss.setdefault("pos", 0)
ss.setdefault("playing", False)
ss.max_step = max_step
ss.pos = min(ss.pos, max_step)
ss.step_slider = ss.pos  # keep the slider in sync (must happen before the slider is created)


def _play():
    if ss.pos >= ss.max_step:
        ss.pos = 0
    ss.playing = True


def _pause():
    ss.playing = False


def _reset():
    ss.pos = 0
    ss.playing = False


def _scrub():
    ss.pos = ss.step_slider
    ss.playing = False


c_play, c_pause, c_reset, c_slider = st.columns([1, 1, 1, 5])
c_play.button("▶ Play", on_click=_play, disabled=ss.playing, use_container_width=True)
c_pause.button("⏸ Pause", on_click=_pause, disabled=not ss.playing, use_container_width=True)
c_reset.button("⏮ Reset", on_click=_reset, use_container_width=True)
with c_slider:
    st.slider("Playback step", 0, max_step, key="step_slider", on_change=_scrub)


# ---------------------------------------------------------------- one frame of the dashboard
def render(t: int) -> None:
    lo = max(0, t - window + 1)
    vit_path = traffic_core.viterbi(obs[: t + 1], cfg)[0]  # Viterbi on the readings seen so far

    st.progress(t / max_step, text=f"Step {t} of {max_step}")

    cols = st.columns(3 + int(show_vote) + int(evaluation_mode))
    cols[0].metric("Sensor reading", obs[t])
    cols[1].metric("Forward estimate", fwd[t])
    cols[1].caption(f"confidence {beliefs[t][fwd[t]]:.0%}")
    cols[2].metric("Viterbi (path so far)", vit_path[-1])
    nxt = 3
    if show_vote:
        cols[nxt].metric(f"Majority vote (k={vote_k})", vote[t])
        nxt += 1
    if evaluation_mode:
        cols[nxt].metric("Ground truth", truth[t])

    left, right = st.columns(2)
    with left:
        st.subheader("Posterior confidence now")
        now = pd.DataFrame({"state": STATES, "probability": [beliefs[t][s] for s in STATES]})
        bars = (
            alt.Chart(now)
            .mark_bar()
            .encode(
                x=alt.X("state:N", sort=STATES, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("state:N", scale=alt.Scale(domain=STATES, range=COLORS), legend=None),
                tooltip=["state", alt.Tooltip("probability:Q", format=".2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(bars, use_container_width=True)
        st.caption("Forward: P(state | sensor readings up to this step)")
    with right:
        st.subheader("Belief over time")
        steps = list(range(lo, t + 1))
        history = pd.DataFrame(
            [{"step": i, "state": s, "probability": beliefs[i][s]} for i in steps for s in STATES]
        )
        lines = (
            alt.Chart(history)
            .mark_line()
            .encode(
                x=alt.X("step:Q", title="step"),
                y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "state:N",
                    scale=alt.Scale(domain=STATES, range=COLORS),
                    legend=alt.Legend(title="state"),
                ),
                tooltip=["step", "state", alt.Tooltip("probability:Q", format=".2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(lines, use_container_width=True)
        st.caption("How the three probabilities move as new readings arrive")

    order = (
        ["Sensor"]
        + (["Majority vote"] if show_vote else [])
        + ["Forward", "Viterbi"]
        + (["Ground truth"] if evaluation_mode else [])
    )
    st.subheader("Sensor vs estimates" + (" vs ground truth" if evaluation_mode else ""))
    rows = []
    for i in range(lo, t + 1):
        rows.append({"step": i, "row": "Sensor", "state": obs[i]})
        if show_vote:
            rows.append({"step": i, "row": "Majority vote", "state": vote[i]})
        rows.append({"step": i, "row": "Forward", "state": fwd[i]})
        rows.append({"step": i, "row": "Viterbi", "state": vit_path[i]})
        if evaluation_mode:
            rows.append({"step": i, "row": "Ground truth", "state": truth[i]})
    strip = (
        alt.Chart(pd.DataFrame(rows))
        .mark_rect()
        .encode(
            x=alt.X("step:O", title="step", axis=alt.Axis(labelOverlap=True)),
            y=alt.Y("row:N", sort=order, title=None),
            color=alt.Color(
                "state:N",
                scale=alt.Scale(domain=STATES, range=COLORS),
                legend=alt.Legend(title="state"),
            ),
            tooltip=["step", "row", "state"],
        )
        .properties(height=40 * len(order) + 40)
    )
    st.altair_chart(strip, use_container_width=True)

    if evaluation_mode:
        n_t = t + 1
        accuracy = traffic_core.accuracy_against_ground_truth
        a = st.columns(3 + int(show_vote))
        a[0].metric("Sensor accuracy so far", f"{accuracy(obs[:n_t], truth[:n_t]):.1%}")
        a[1].metric("Forward accuracy so far", f"{accuracy(fwd[:n_t], truth[:n_t]):.1%}")
        a[2].metric("Viterbi accuracy so far", f"{accuracy(vit_path, truth[:n_t]):.1%}")
        if show_vote:
            a[3].metric(f"Majority vote (k={vote_k}) so far", f"{accuracy(vote[:n_t], truth[:n_t]):.1%}")


# ---------------------------------------------------------------- play loop
frame = st.empty()
if ss.playing:
    delay = 1.0 / speed
    for t in range(ss.pos, max_step + 1):
        ss.pos = t
        with frame.container():
            render(t)
        if t < max_step:
            time.sleep(delay)
    ss.playing = False
    st.rerun()  # redraw the buttons and slider in the paused state
else:
    with frame.container():
        render(ss.pos)

# ---------------------------------------------------------------- extra panels
if evaluation_mode:
    with st.expander("Whole-run evaluation (uses ground truth)"):
        vit_full = traffic_core.viterbi(obs, cfg)[0]
        st.dataframe(
            analysis.method_summary(
                obs,
                truth,
                {
                    "Sensor": obs,
                    f"Majority vote causal (k={vote_k})": vote,
                    f"Majority vote centered (k={vote_k})": majority_vote(obs, vote_k, centered=True),
                    "Forward": fwd,
                    "Viterbi (whole run)": vit_full,
                },
            )
        )
        if scenario:
            st.write("**Expected direction:**", scenario["expected_direction"])
        st.caption(
            "Viterbi and the centered vote use later readings too, so they are offline methods; "
            "Forward and the causal vote use only past readings. "
            "Transition lag: steps between a true change and the first step the estimate shows it."
        )

with st.expander("Run time per method (this machine)"):
    timing = [
        ("Sensor (trust reading)", "O(T)", lambda: list(obs)),
        (f"Majority vote (k={vote_k})", "O(T·k)", lambda: majority_vote(obs, vote_k)),
        ("Forward", "O(T·N²)", lambda: traffic_core.forward(obs, cfg)),
        ("Viterbi", "O(T·N²)", lambda: traffic_core.viterbi(obs, cfg)),
    ]
    st.dataframe(
        [
            {"method": name, "complexity": cx, "time (ms)": round(analysis.timed_ms(fn)[1], 3)}
            for name, cx, fn in timing
        ]
    )
    st.caption(
        f"One run over {len(obs)} steps, best of 5, with N = {len(STATES)} states. "
        "Absolute times depend on the computer; compare methods with each other."
    )

with st.expander("Raw synthetic data"):
    st.dataframe(
        [
            {"step": i, "observation": obs[i], **({"hidden_state": truth[i]} if evaluation_mode else {})}
            for i in range(len(obs))
        ]
    )

st.caption("All data shown here are synthetic and for education only; this is not a real occupancy system.")
