"""Web dashboard for the Agentic Classroom Digital Twin.

    python -m pip install streamlit
    streamlit run app.py

Pick a class and a teaching strategy, run a lesson, then replay it step by step:
the dialogue between teacher, TAs and students, why each action was chosen,
what the student model believes against what the students really know, and the
evaluator's report. The last tab compares teaching strategies.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from main import run_episode
from module3_student_model.profiles import SCENARIOS
from module6_genai.classroom import GenAIClassroom, LessonResult

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- vocabulary
SCENARIO_INFO = {
    "mixed": ("Mixed class", "A normal spread of strong, average and struggling students."),
    "widespread_misconception": ("Widespread misconception", "About 70% of the class confuses path cost g(n) with the remaining cost."),
    "small_group_behind": ("Small group falling behind", "Roughly one student in six is struggling."),
    "dominant_talkers": ("Dominant talkers", "A few very talkative students dominate discussions."),
    "confident_wrong": ("Confident but wrong", "Some students are confident yet hold misconceptions."),
    "quiet_knowers": ("Quiet knowers", "A quarter of the class understands the material but rarely speaks."),
}
POLICY_INFO = {
    "plan": ("Planner", "Searches for the cheapest lecture-quiz-discussion-revision plan and replans every step."),
    "rl": ("Q-learning", "A teaching policy learned by reinforcement learning on the simulator."),
    "heuristic": ("Rules", "A transparent set of if-then teaching rules."),
    "fixed": ("Fixed lecture plan", "The same lecture, example, exercise, discussion, quiz routine for every concept."),
    "threshold": ("Repeat if below 0.6", "Lecture and quiz; repeat the lecture while the class average is below 0.6."),
}
# Categorical slots 1-5 of the validated reference palette, fixed per policy (never by rank).
POLICY_COLORS = {"plan": "#257de0", "heuristic": "#f47230", "rl": "#00b894", "fixed": "#f2a600", "threshold": "#ee7fac"}
ACTION_GROUP = {
    "lecture": "Explain", "example": "Explain", "revision": "Explain",
    "diagnostic_quiz": "Check", "assessment": "Check", "exercise": "Check",
    "peer_discussion": "Group work", "peer_learning": "Group work",
    "ta_intervention": "TA support", "next_concept": "Move on",
}
ACTION_GROUP_COLORS = {"Explain": "#257de0", "Check": "#f47230", "Group work": "#00b894", "TA support": "#f2a600", "Move on": "#9c9c9c"}
ACTION_LABEL = {
    "lecture": "Lecture", "example": "Worked example", "revision": "Revision", "diagnostic_quiz": "Diagnostic quiz",
    "assessment": "Assessment", "exercise": "Exercise", "peer_discussion": "Peer discussion",
    "peer_learning": "Peer learning", "ta_intervention": "TA intervention", "next_concept": "Next concept", "start": "Start",
}
SEQ_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential blue 100..700
ROLE_STYLE = {
    "teacher": ("Teacher", "#e8f1fc", "#257de0"),
    "ta": ("TA", "#e3f7f2", "#00a888"),
    "student": ("Student", "#f4f4f4", "#9c9c9c"),
    "evaluator": ("Evaluator", "#efebfc", "#6a4ce2"),
    "system": ("Scheduler", "#fff6e0", "#d28e05"),
}

st.set_page_config(page_title="Classroom Digital Twin", page_icon="🎓", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero h1 {font-size: 2.0rem; margin: 0 0 .1rem 0; letter-spacing: -0.01em;}
.hero p {color: #666; margin: 0 0 .6rem 0; font-size: 1.0rem;}
.chip {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600;
       margin-right: 6px; border: 1px solid rgba(0,0,0,.08); background:#fff; color:#191919;}
.card {border: 1px solid #e6e8ee; border-radius: 12px; padding: 14px 16px; background: #fff; margin-bottom: 10px;}
.card h4 {margin: 0 0 6px 0; font-size: 1.05rem;}
.why {color:#444; font-size: .9rem; line-height: 1.45;}
.bubble {border-radius: 12px; padding: 8px 12px; margin: 6px 0; border-left: 4px solid; font-size: .92rem; line-height: 1.45;}
.bubble .who {font-weight: 700; font-size: .8rem; color: #191919; margin-bottom: 2px;}
.bubble .who span {font-weight: 500; color: #666;}
.flag {background:#fff4e5; border:1px solid #f2c27a; border-radius: 10px; padding: 6px 10px; margin: 4px 0; font-size: .86rem;}
.small {color:#666; font-size:.82rem;}
div[data-testid="stMetric"] {background:#f4f6fa; border-radius:12px; padding:10px 14px;}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------- running
@st.cache_data(show_spinner=False, max_entries=24)
def run_lesson(scenario, policy, students, seed, budget, refine, cold, llm) -> LessonResult:
    return GenAIClassroom(scenario=scenario, n_students=students, seed=seed, policy_name=policy, time_budget=budget,
                          backend=llm, teacher_refines=refine, cold_calls=cold).run()


@st.cache_data(show_spinner=False, max_entries=64)
def run_base(scenario, policy, students, seed, budget) -> dict:
    return run_episode(scenario, students, seed, policy, budget, verbose=False)


def anthropic_available() -> bool:
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🎓 Classroom Digital Twin")
    st.caption("Test teaching strategies on a simulated class before using them on real students.")
    scenario = st.selectbox("Class", SCENARIOS, format_func=lambda s: SCENARIO_INFO[s][0], index=1)
    st.caption(SCENARIO_INFO[scenario][1])
    policy = st.selectbox("Teaching strategy", list(POLICY_INFO), format_func=lambda p: POLICY_INFO[p][0])
    st.caption(POLICY_INFO[policy][1])
    students = st.slider("Students", 8, 36, 24, step=2)
    budget = st.slider("Class time", 10, 120, 80, step=5, help="A lecture or example costs 1, a quiz 0.5, group work 1.5.")
    seed = st.number_input("Random seed", 0, 999, 0, help="Same seed, same class, same lesson.")
    with st.expander("Agent settings"):
        refine = st.toggle("Teacher acts on TA reports", True,
                           help="When TAs report a recurring misconception, the teacher aims the next action at it.")
        cold = st.toggle("Call on quiet students", True)
        llm_options = ["template", "claude"] if anthropic_available() else ["template"]
        llm = st.radio("Who writes the dialogue", llm_options,
                       format_func=lambda x: {"template": "Templates (offline)", "claude": "Claude (API key needed)"}[x])
        if len(llm_options) == 1:
            st.caption("Install `anthropic` to let Claude write the dialogue.")
    st.button("Run lesson", type="primary", width="stretch")

with st.spinner("Running the lesson: teacher, TAs, students and evaluator at work..."):
    lesson = run_lesson(scenario, policy, students, int(seed), float(budget), refine, cold, llm)
    base = run_base(scenario, policy, students, int(seed), float(budget))

hist = lesson.history
student_ids = [s["student_id"] for s in lesson.students]
archetype = {s["student_id"]: s["archetype"] for s in lesson.students}
concept_ids = [c["id"] for c in lesson.concepts]
concept_name = {c["id"]: c["name"] for c in lesson.concepts}
m, report = lesson.metrics, lesson.report

# ---------------------------------------------------------------------- hero
st.markdown(
    f"""<div class="hero"><h1>Agentic Classroom Digital Twin</h1>
<p>{SCENARIO_INFO[scenario][0]} · {students} students · {POLICY_INFO[policy][0]} strategy ·
teacher, 3 TAs, {students} student agents and an evaluator · {len(hist) - 1} steps</p></div>""",
    unsafe_allow_html=True,
)

k = st.columns(5)
k[0].metric("Truly known", f"{m['known']:.0%}", f"{(m['known'] - base['known']) * 100:+.1f} pts vs no agents",
            help="Share of (student, concept) pairs the students really know at the end (simulator truth).")
k[1].metric("Left behind", f"{m['left_behind']:.0%}", f"{(m['left_behind'] - base['left_behind']) * 100:+.1f} pts",
            delta_color="inverse", help="Students who know less than 40% of the course.")
k[2].metric("Syllabus covered", f"{m['coverage']:.0%}", f"{(m['coverage'] - base['coverage']) * 100:+.1f} pts")
k[3].metric("Misconceptions left", f"{m['misconceptions_left']:.2f}",
            f"{m['misconceptions_left'] - base['misconceptions_left']:+.2f}", delta_color="inverse",
            help="Mean number of misconceptions a student still holds at the end.")
k[4].metric("Teaching quality", f"{report['teaching_quality']:.2f}",
            help="Evaluator's mean step score: grounded talk, actions that fit the class state, balanced participation.")
st.caption("Changes are against the same class and strategy without the agent layer (`python main.py`). "
           "This is one lesson with one seed; averages over many runs are in the Compare strategies tab.")

tabs = st.tabs(["🎬 Lesson replay", "📈 Learning progress", "🧑‍🎓 Students", "🕸️ Knowledge graph",
                "🤝 Agents & evaluator", "⚖️ Compare strategies"])


# =================================================================== helpers
def bubble(turn) -> str:
    label, bg, edge = ROLE_STYLE.get(turn.role, ROLE_STYLE["system"])
    who = html.escape(turn.speaker)
    to = html.escape(turn.audience)
    extra = ""
    if turn.role == "student":
        arche = archetype.get(turn.speaker, "")
        verdict = turn.meta.get("correct")
        mark = " ✓" if verdict is True else " ✗" if verdict is False else ""
        extra = f" · {arche}{mark}"
        if turn.meta.get("cold_call"):
            extra += " · called on"
    if turn.kind == "explain" and turn.meta.get("style"):
        extra = f" · {turn.meta['style'].replace('_', ' ')}"
    return (f'<div class="bubble" style="background:{bg};border-left-color:{edge}">'
            f'<div class="who">{who} <span>→ {to}{html.escape(extra)}</span></div>{html.escape(turn.text)}</div>')


def heatmap(matrix: np.ndarray, title: str, height: int = 420) -> alt.Chart:
    df = pd.DataFrame(matrix, index=student_ids, columns=concept_ids).reset_index(names="student")
    df = df.melt("student", var_name="concept", value_name="value")
    df["type"] = df["student"].map(archetype)
    df["concept name"] = df["concept"].map(concept_name)
    return (
        alt.Chart(df, title=title)
        .mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=2)
        .encode(
            x=alt.X("concept:N", sort=concept_ids, title=None,
                    axis=alt.Axis(labelAngle=-45, labelColor="#666", labelOverlap=False, labelFontSize=10, orient="top")),
            y=alt.Y("student:N", sort=student_ids, title=None, axis=alt.Axis(labelColor="#666", labelFontSize=10)),
            color=alt.Color("value:Q", scale=alt.Scale(domain=[0, 1], range=SEQ_RAMP), title=None,
                            legend=alt.Legend(format=".0%", orient="bottom", gradientLength=220)),
            tooltip=["student", "type", "concept name", alt.Tooltip("value:Q", format=".0%", title="value")],
        )
        .properties(height={"step": 15})
    )


def line_chart(df: pd.DataFrame, y: str, title: str, fmt: str, color: str, domain=None) -> alt.Chart:
    enc_y = alt.Y(f"{y}:Q", title=None, axis=alt.Axis(format=fmt, grid=True, gridColor="#eeeeee", labelColor="#666"),
                  scale=alt.Scale(domain=domain) if domain else alt.Undefined)
    base_ch = alt.Chart(df, title=title).encode(x=alt.X("step:Q", title="step", axis=alt.Axis(grid=False, labelColor="#666")))
    line = base_ch.mark_line(strokeWidth=2, color=color).encode(y=enc_y)
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["step"], empty=False)
    points = base_ch.mark_point(size=70, filled=True, color=color, stroke="white", strokeWidth=2).encode(
        y=enc_y, opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("step:Q"), alt.Tooltip("action:N"), alt.Tooltip("concept:N"), alt.Tooltip(f"{y}:Q", format=fmt)],
    ).add_params(nearest)
    rule = base_ch.mark_rule(color="#bbbbbb").encode(opacity=alt.condition(nearest, alt.value(0.8), alt.value(0))).transform_filter(nearest)
    return (line + points + rule).properties(height=230)


# ============================================================= 1. replay
with tabs[0]:
    steps = [h["step"] for h in hist[1:]]
    if not steps:
        st.info("The lesson ended before the first step.")
    else:
        step = st.select_slider("Step", options=steps, value=steps[min(len(steps) - 1, 3)],
                                format_func=lambda s: f"{s} · {ACTION_LABEL[hist[s]['action']]} ({hist[s]['concept']})")
        h = hist[step]
        turns = [t for t in lesson.transcript if t.step == step and t.role != "evaluator"]
        rec = next((r for r in report.get("step_records", []) if r["step"] == step), None)
        left, right = st.columns([3, 2], gap="large")
        with left:
            first = next((t for t in turns if t.role == "teacher" and t.meta.get("rationale")), None)
            why = first.meta["rationale"] if first else ""
            group = ACTION_GROUP[h["action"]]
            target = f"{h['n_targets']} students" if h["n_targets"] else "whole class"
            st.markdown(
                f"""<div class="card"><h4>{ACTION_LABEL[h['action']]} · {html.escape(concept_name[h['concept']])}</h4>
<span class="chip" style="border-color:{ACTION_GROUP_COLORS[group]}">{group}</span>
<span class="chip">{target}</span><span class="chip">time left {h['time_left']:.1f}</span>
{f'<span class="chip">step quality {h["quality"]:.2f}</span>' if h['quality'] is not None else ''}
<div class="why" style="margin-top:8px"><b>Why this action:</b> {html.escape(why)}</div></div>""",
                unsafe_allow_html=True,
            )
            show_all = st.toggle("Show every student answer", False)
            n_answers, shown, hidden_ok, hidden_n = 0, [], 0, 0
            for t in turns:
                if t.role == "student" and t.kind == "answer" and not t.meta.get("cold_call"):
                    n_answers += 1
                    if not show_all and n_answers > 6:
                        hidden_n += 1
                        hidden_ok += bool(t.meta.get("correct"))
                        continue
                shown.append(bubble(t))
            st.markdown("".join(shown), unsafe_allow_html=True)
            if hidden_n:
                st.caption(f"… {hidden_n} more answers hidden ({hidden_ok} correct). Turn on 'Show every student answer'.")
            for f in (rec or {}).get("flags", []):
                st.markdown(f'<div class="flag">⚠️ <b>Evaluator:</b> {html.escape(f)}</div>', unsafe_allow_html=True)
        with right:
            view = st.segmented_control("Class view", ["Model's estimate", "True knowledge"], default="Model's estimate")
            mat = h["est"] if view != "True knowledge" else h["known"]
            st.altair_chart(heatmap(mat, f"{view} after step {step}", height=max(300, 15 * len(student_ids))), width="stretch")
            prev = hist[step - 1]
            c1, c2 = st.columns(2)
            c1.metric("Truly known (class)", f"{h['known'].mean():.0%}", f"{(h['known'].mean() - prev['known'].mean()) * 100:+.1f} pts")
            c2.metric("Misconceptions held", int(h["misc_true"].sum()), int(h["misc_true"].sum() - prev["misc_true"].sum()),
                      delta_color="inverse")

# ===================================================== 2. learning progress
with tabs[1]:
    prog = pd.DataFrame({
        "step": [h["step"] for h in hist],
        "action": [ACTION_LABEL[h["action"]] for h in hist],
        "concept": [h["concept"] or "" for h in hist],
        "known": [h["known"].mean() for h in hist],
        "estimate": [h["est"].mean() for h in hist],
        "misconceptions": [h["misc_true"].mean() for h in hist],
        "engagement": [h["engagement"].mean() for h in hist],
        "group": [ACTION_GROUP.get(h["action"], "Move on") for h in hist],
        "completed": [len(h["completed"]) for h in hist],
    })
    a, b = st.columns(2, gap="large")
    a.altair_chart(line_chart(prog, "known", "Truly known (share of student-concept pairs)", ".0%", "#257de0"), width="stretch")
    b.altair_chart(line_chart(prog, "estimate", "Student model's mean mastery estimate", ".0%", "#6a4ce2"), width="stretch")
    a.altair_chart(line_chart(prog, "misconceptions", "Misconceptions held per student (truth)", ".2f", "#ec4647"), width="stretch")
    b.altair_chart(line_chart(prog, "engagement", "Mean engagement (truth)", ".0%", "#00b894", [0, 1]), width="stretch")

    timeline = prog[prog.step > 0].assign(end=lambda d: d.step + 1)
    st.markdown("**What the teacher did, step by step**")
    strip = (
        alt.Chart(timeline)
        .mark_bar(stroke="#ffffff", strokeWidth=1, cornerRadius=2)
        .encode(
            x=alt.X("step:Q", title=None, scale=alt.Scale(domain=[1, int(timeline.end.max())], nice=False),
                    axis=alt.Axis(grid=False, labelColor="#666")),
            x2="end:Q",
            y=alt.value(0),
            y2=alt.value(34),
            color=alt.Color("group:N", scale=alt.Scale(domain=list(ACTION_GROUP_COLORS), range=list(ACTION_GROUP_COLORS.values())),
                            legend=None),
            tooltip=["step", "action", "concept"],
        )
    )
    st.altair_chart(strip.properties(height=34), width="stretch")
    counts = prog[prog.step > 0].groupby("group").size().reindex(list(ACTION_GROUP_COLORS)).fillna(0)
    st.markdown(
        "<div style='font-size:0.85rem;color:#555'>" + " &nbsp; ".join(
            f"<span style='display:inline-block;width:10px;height:10px;border-radius:2px;background:{ACTION_GROUP_COLORS[g]};margin-right:4px'></span>{g}: {int(n)} steps"
            for g, n in counts.items()) + "</div>",
        unsafe_allow_html=True,
    )

# ============================================================= 3. students
with tabs[2]:
    final, first = hist[-1], hist[0]
    unsupported = {u["student_id"]: "; ".join(u["reasons"]) for u in report["unsupported_students"]}
    contributions = {}
    for t in lesson.transcript:
        if t.role == "student" and t.kind == "question":
            contributions[t.speaker] = contributions.get(t.speaker, 0) + 1
    table = pd.DataFrame({
        "student": student_ids,
        "type": [archetype[s] for s in student_ids],
        "known now": final["known"].mean(axis=1),
        "model's estimate": final["est"].mean(axis=1),
        "gain": final["known"].mean(axis=1) - first["known"].mean(axis=1),
        "misconceptions": final["misc_true"],
        "spoke up": [contributions.get(s, 0) for s in student_ids],
        "engagement": final["engagement"],
        "evaluator": [("⚠️ " + unsupported[s]) if s in unsupported else "✓ supported" for s in student_ids],
    })
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "known now": st.column_config.ProgressColumn("known now", format="percent", min_value=0, max_value=1),
            "model's estimate": st.column_config.ProgressColumn("model's estimate", format="percent", min_value=0, max_value=1),
            "gain": st.column_config.NumberColumn("gain", format="percent"),
            "engagement": st.column_config.ProgressColumn("engagement", format="percent", min_value=0, max_value=1),
            "evaluator": st.column_config.TextColumn("evaluator", width="large"),
        },
    )
    a, b = st.columns(2, gap="large")
    a.altair_chart(heatmap(final["est"], "What the student model believes (end of lesson)", max(300, 15 * len(student_ids))), width="stretch")
    b.altair_chart(heatmap(final["known"], "What the students really know (simulator truth)", max(300, 15 * len(student_ids))), width="stretch")

    st.markdown("#### One student")
    sid = st.selectbox("Student", student_ids, format_func=lambda s: f"{s} · {archetype[s]}")
    prof = next(p for p in lesson.students if p["student_id"] == sid)
    c = st.columns(4)
    c[0].metric("Confidence", f"{prof['confidence']:.0%}")
    c[1].metric("Speaks up", f"{prof['participation_tendency']:.0%}")
    c[2].metric("Learning speed", f"{prof['learning_speed']:.1f}×")
    c[3].metric("Misconceptions at start", len(prof["misconceptions_at_start"]))
    lines = [t for t in lesson.transcript if t.speaker == sid or sid in t.audience.split(", ")]
    st.markdown("".join(bubble(t) for t in lines[-14:]) or "<span class='small'>This student never spoke.</span>",
                unsafe_allow_html=True)

# ======================================================= 4. knowledge graph
with tabs[3]:
    final = hist[-1]
    who = st.radio("Colour by", ["Whole class", "One student"], horizontal=True)
    if who == "One student":
        sid_g = st.selectbox("Student ", student_ids, format_func=lambda s: f"{s} · {archetype[s]}")
        idx = student_ids.index(sid_g)
        values = dict(zip(concept_ids, final["est"][idx]))
        truth = dict(zip(concept_ids, final["known"][idx]))
    else:
        values = dict(zip(concept_ids, final["est"].mean(axis=0)))
        truth = dict(zip(concept_ids, final["known"].mean(axis=0)))
    completed = set(final["completed"])

    def ramp(v: float) -> str:
        return SEQ_RAMP[min(len(SEQ_RAMP) - 1, int(v * len(SEQ_RAMP)))]

    lines = ['digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.6;',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, penwidth=1.5, margin="0.18,0.08"];',
             'edge [color="#9c9c9c", arrowsize=0.7];']
    for c in lesson.concepts:
        v = values[c["id"]]
        font = "white" if v >= 0.5 else "#191919"
        border = "#191919" if c["id"] in completed else "#ffffff"
        label = f"{c['name']}\\nmodel {v:.0%} · true {truth[c['id']]:.0%}"
        lines.append(f'"{c["id"]}" [label="{label}", fillcolor="{ramp(v)}", fontcolor="{font}", color="{border}"];')
        for p in c["prerequisites"]:
            lines.append(f'"{p}" -> "{c["id"]}";')
    lines.append("}")
    st.graphviz_chart("\n".join(lines), width="stretch")
    st.caption("Arrows point from a prerequisite to the concept that needs it. Darker blue means higher estimated "
               "mastery. A black border marks a concept the class has completed.")

# =================================================== 5. agents & evaluator
with tabs[4]:
    st.markdown(f'<div class="card"><h4>🧭 Evaluator report</h4><div class="why">{html.escape(report["narrative"])}</div></div>',
                unsafe_allow_html=True)
    a, b, c = st.columns(3, gap="large")
    with a:
        st.markdown("##### Teacher")
        t = report["teacher"]
        st.metric("Actions re-aimed after TA reports", t["refinements"],
                  help="Teaching actions the teacher pointed at a misconception the TAs reported.")
        st.metric("Quiet students called on", t["cold_calls"])
        styles = pd.DataFrame({"style": list(t["personalised_explanations"]), "students": list(t["personalised_explanations"].values())})
        if len(styles):
            st.altair_chart(
                alt.Chart(styles, title="Personalised explanations")
                .mark_bar(color="#257de0", cornerRadiusEnd=4)
                .encode(x=alt.X("students:Q", title=None), y=alt.Y("style:N", sort="-x", title=None), tooltip=["style", "students"])
                .properties(height={"step": 30}),
                width="stretch",
            )
    with b:
        st.markdown("##### Teaching assistants")
        st.dataframe(pd.DataFrame([{"TA": n, **v} for n, v in report["tas"].items()]), hide_index=True, width="stretch")
        reports = [tt for tt in lesson.transcript if tt.role == "ta" and tt.kind == "report"]
        st.markdown("".join(bubble(tt) for tt in reports[-6:]), unsafe_allow_html=True)
    with c:
        st.markdown("##### Gain by type of student")
        gains = pd.DataFrame({"type": list(report["gain_by_archetype"]), "gain": list(report["gain_by_archetype"].values())})
        st.altair_chart(
            alt.Chart(gains).mark_bar(color="#00b894", cornerRadiusEnd=4)
            .encode(x=alt.X("gain:Q", axis=alt.Axis(format=".0%"), title=None), y=alt.Y("type:N", sort="-x", title=None),
                    tooltip=["type", alt.Tooltip("gain:Q", format=".1%")])
            .properties(height={"step": 30}),
            width="stretch",
        )
        st.metric("Model calibration (Brier, lower is better)", f"{report['model_calibration_brier']:.3f}")
    st.markdown("##### Students not getting appropriate support")
    if report["unsupported_students"]:
        st.dataframe(pd.DataFrame([{"student": u["student_id"], "type": u["archetype"], "why": "; ".join(u["reasons"])}
                                   for u in report["unsupported_students"]]), hide_index=True, width="stretch")
    else:
        st.success("Every student received appropriate support in this lesson.")
    if report["top_flags"]:
        st.markdown("##### Most frequent evaluator flags")
        for f, n in report["top_flags"]:
            st.markdown(f'<div class="flag">⚠️ {html.escape(f)} <span class="small">({n} steps)</span></div>', unsafe_allow_html=True)
    b_stats = report.get("backend")
    if b_stats:
        st.caption(f"Dialogue backend: {lesson.backend} · {b_stats['calls']} lines · {b_stats['generated']} written by the model · "
                   f"{b_stats['rejected']} rejected by the grounding check · {b_stats['errors']} errors")
    st.download_button("Download transcript (Markdown)", lesson.transcript_markdown(), file_name=f"transcript_{scenario}.md")

# ================================================== 6. compare strategies
with tabs[5]:
    st.markdown("Run every teaching strategy on this class (without the agent layer, so each strategy is judged on its own).")
    n_seeds = st.slider("Seeds per strategy", 1, 5, 2)
    if st.button("Compare all strategies", type="primary"):
        rows = []
        prog_bar = st.progress(0.0)
        for i, p in enumerate(POLICY_INFO):
            for s in range(n_seeds):
                r = run_base(scenario, p, students, s, float(budget))
                rows.append({"strategy": p, "seed": s, **r})
            prog_bar.progress((i + 1) / len(POLICY_INFO))
        prog_bar.empty()
        st.session_state["compare"] = (scenario, students, budget, n_seeds, pd.DataFrame(rows))
    saved = st.session_state.get("compare")
    if saved and saved[:4] == (scenario, students, budget, n_seeds):
        df = saved[4]
        agg = df.groupby("strategy")[["known", "left_behind", "coverage", "misconceptions_left"]].mean().reset_index()
        agg["name"] = agg["strategy"].map(lambda p: POLICY_INFO[p][0])
        order = list(POLICY_INFO)
        cols = st.columns(4, gap="medium")
        for col, (key, title, fmt) in zip(cols, [("known", "Truly known ↑", ".0%"), ("left_behind", "Left behind ↓", ".0%"),
                                                 ("coverage", "Syllabus covered ↑", ".0%"), ("misconceptions_left", "Misconceptions ↓", ".2f")]):
            chart = (
                alt.Chart(agg, title=title)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("name:N", sort=[POLICY_INFO[p][0] for p in order], title=None),
                    x=alt.X(f"{key}:Q", title=None, axis=alt.Axis(format=fmt, grid=True, gridColor="#eeeeee")),
                    color=alt.Color("strategy:N", scale=alt.Scale(domain=order, range=[POLICY_COLORS[p] for p in order]), legend=None),
                    tooltip=["name", alt.Tooltip(f"{key}:Q", format=fmt)],
                )
                .properties(height={"step": 34})
            )
            text = chart.mark_text(align="left", dx=4, fontSize=11).encode(
                text=alt.Text(f"{key}:Q", format=fmt), color=alt.value("#191919"))
            col.altair_chart(chart + text, width="stretch")
        st.caption(f"Mean over {n_seeds} seed(s), {students} students, class time {budget}. Outcomes are measured on the simulator's true state.")
        st.dataframe(agg.drop(columns="strategy").set_index("name"), width="stretch", column_config={
            "known": st.column_config.NumberColumn(format="percent"),
            "left_behind": st.column_config.NumberColumn("left behind", format="percent"),
            "coverage": st.column_config.NumberColumn(format="percent"),
            "misconceptions_left": st.column_config.NumberColumn("misconceptions per student", format="%.2f"),
        })

    st.markdown("#### Does the agent layer help? (saved evaluation, all scenarios × 3 seeds)")
    rows = []
    for pol in ("plan", "rl"):
        path = ROOT / "module6_genai" / "results" / f"evaluation_{pol}.json"
        if path.exists():
            data = json.loads(path.read_text())["results"]
            for variant in ("base", "genai", "no_refine", "no_cold"):
                vals = [data[sc][variant] for sc in data]
                rows.append({"strategy": POLICY_INFO[pol][0], "variant": variant,
                             **{k_: float(np.mean([v[k_] for v in vals])) for k_ in ("known", "left_behind", "coverage", "misconceptions_left")}})
    if rows:
        ev = pd.DataFrame(rows)
        ev["variant"] = ev["variant"].map({"base": "No agents", "genai": "Full agent classroom",
                                           "no_refine": "Agents, no TA-report targeting", "no_cold": "Agents, no cold calls"})
        st.dataframe(ev, hide_index=True, width="stretch", column_config={
            "known": st.column_config.NumberColumn(format="percent"),
            "left_behind": st.column_config.NumberColumn(format="percent"),
            "coverage": st.column_config.NumberColumn(format="percent"),
            "misconceptions_left": st.column_config.NumberColumn("misconceptions per student", format="%.2f"),
        })
        st.caption("Produced by `python -m module6_genai.evaluate --policy plan` and `--policy rl`.")
