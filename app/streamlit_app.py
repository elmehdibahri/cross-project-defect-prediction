"""Interactive demo for the MSc project "Cross-Project Software Defect Prediction".

Run from the project root:   streamlit run app/streamlit_app.py
Assets are built by:          python scripts/build_app_assets.py
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
RESULTS = ROOT / "results"

LABELS = {
    "la": "Lines added", "ld": "Lines deleted", "nf": "Files changed", "nd": "Directories changed",
    "ns": "Subsystems changed", "ent": "Spread of the change (entropy)", "ndev": "Developers who touched these files",
    "age": "Days since these files last changed", "nuc": "Unique past changes to these files",
    "aexp": "Author's past commits", "arexp": "Author's recent experience", "asexp": "Author's experience in this subsystem",
    "fix": "Commit is a bug fix",
}
INT_FEATURES = {"la", "ld", "nf", "nd", "ns", "ndev", "nuc", "aexp", "asexp"}

st.set_page_config(page_title="Cross-Project Defect Prediction", page_icon="🐞", layout="wide")


@st.cache_resource
def load_models():
    return joblib.load(APP / "assets" / "models.joblib")


@st.cache_data
def load_commits():
    return pd.read_csv(APP / "assets" / "sample_commits.csv")


@st.cache_resource
def explainer(project):
    return shap.TreeExplainer(load_models()["projects"][project]["model"])


def scale(p, values):
    x = np.log1p(np.clip(np.asarray(values, dtype=float), 0, None))
    return ((x - p["mu"]) / p["sd"]).reshape(1, -1)


def predict(project, values):
    p = load_models()["projects"][project]
    xs = scale(p, values)
    risk = float(p["model"].predict_proba(xs)[0, 1])
    sv = explainer(project).shap_values(xs, check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
    pct = float(np.searchsorted(p["test_risk"], risk) / len(p["test_risk"]) * 100)
    return risk, sv[0], pct


def shap_chart(features, values, contrib):
    d = pd.DataFrame({"factor": [LABELS[f] for f in features], "value": values, "contribution": contrib})
    d["direction"] = np.where(d.contribution >= 0, "raises risk", "lowers risk")
    d["label"] = d.apply(lambda r: f"{r.factor} = {r.value:g}", axis=1)
    d = d.reindex(d.contribution.abs().sort_values(ascending=False).index).head(10)
    return (alt.Chart(d).mark_bar().encode(
        x=alt.X("contribution:Q", title="Contribution to predicted risk (SHAP)"),
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=360, labelFontSize=12, labelOverlap=False)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=["#c2553f", "#3e7c8c"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["factor", "value", alt.Tooltip("contribution:Q", format=".3f")],
    ).properties(height=40 * len(d)))


# ----------------------------------------------------------------------------- pages
page = st.sidebar.radio("Page", ["Commit risk checker", "Results explorer", "About this project"])
st.sidebar.caption("MSc Computer Science, Ulster University (London). Cross-project defect prediction.")

if page == "Commit risk checker":
    st.title("Commit risk checker")
    st.write("Pick a real commit from an Apache project. The model was trained **only on the other projects**, "
             "the situation of a brand-new project with no defect history. It estimates how likely the commit is to introduce a bug, "
             "and shows **why**.")
    commits, models = load_commits(), load_models()
    c1, c2 = st.columns([1, 2])
    project = c1.selectbox("Project", sorted(commits.project.unique()))
    show = c1.radio("Show", ["All", "Actually bug-inducing", "Actually clean"], horizontal=True)
    pool = commits[commits.project == project]
    if show != "All":
        pool = pool[pool.buggy == (1 if show.startswith("Actually bug") else 0)]
    pool = pool.sort_values("date", ascending=False)
    options = {f"{r.date}  {r.commit_id[:8]}  {r.message[:80]}": i for i, r in pool.iterrows()}
    row = commits.loc[options[c2.selectbox("Commit", list(options))]]
    meta = models["projects"][project]
    c2.caption(f"Model for {project}: trained on {meta['n_source']:,} commits from the other projects; "
               f"{meta['test_buggy_rate']:.0%} of {project}'s recent commits are bug-inducing.")
    c2.markdown(f"[View this commit on GitHub](https://github.com/apache/{project}/commit/{row.commit_id})")

    with st.expander("What if the commit were different? Adjust its metrics", expanded=False):
        cols = st.columns(4)
        values = []
        for i, f in enumerate(models["features"]):
            v0 = float(row[f])
            if f == "fix":
                v = float(cols[i % 4].checkbox(LABELS[f], value=bool(v0), key=f"{f}{row.commit_id}"))
            elif f in INT_FEATURES:
                v = float(cols[i % 4].number_input(LABELS[f], min_value=0, value=int(round(v0)), step=1, key=f"{f}{row.commit_id}"))
            else:
                v = float(cols[i % 4].number_input(LABELS[f], min_value=0.0, value=round(v0, 2), key=f"{f}{row.commit_id}"))
            values.append(v)
    original = [float(int(round(float(row[f])))) if f in INT_FEATURES else
                (float(bool(row[f])) if f == "fix" else round(float(row[f]), 2)) for f in models["features"]]
    risk0, _, _ = predict(project, original)
    risk, contrib, pct = predict(project, values)
    changed = not np.allclose(values, original)

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted risk", f"{risk:.0%}", delta=f"{(risk - risk0) * 100:+.0f} pts vs original" if changed else None,
              delta_color="inverse")
    m2.metric("Percentile in project", f"{pct:.0f}%", help=f"Riskier than {pct:.0f}% of {project}'s recent commits")
    m3.metric("What actually happened", "Bug-inducing" if row.buggy == 1 else "Clean")
    verdict = "flag it for careful review" if risk >= 0.5 else "rate it as low priority"
    st.info(f"At the default threshold of 50%, the model would **{verdict}**. "
            "Ranking commits by risk is usually more useful than the yes/no call.")
    st.subheader("Why this score?")
    st.altair_chart(shap_chart(models["features"], values, contrib), use_container_width=True)
    st.caption("Red bars push the risk up, teal bars push it down. Larger and more spread-out changes, and bug-fix commits, "
               "are the strongest warning signs across all 13 projects (Step 4 of the study).")

elif page == "Results explorer":
    st.title("Results explorer")
    tabs = st.tabs(["1 · File level", "2 · Commit level", "3 · CodeBERT", "4 · Domain adaptation & SHAP", "5 · Hand-checked labels"])

    def table(path, **kw):
        if path.exists():
            st.dataframe(pd.read_csv(path, **kw).round(3), use_container_width=True)

    def image(path, caption=None):
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)

    with tabs[0]:
        st.markdown("**RQ1.** On classic file-level data (NASA, PROMISE), no cross-project method beat the rule "
                    "*bigger files are riskier* on AUC. The simple log-transform with logistic regression was the most reliable.")
        image(RESULTS / "step1" / "auc_boxplots.png")
        table(RESULTS / "step1" / "summary_mean_scores.csv", index_col=[0, 1])
    with tabs[1]:
        st.markdown("**Commit level (ApacheJIT, 106,674 commits).** Here cross-project training works: it beats the size rule "
                    "on every project and even matches training on the project's own history.")
        image(RESULTS / "step2" / "auc_boxplots.png")
        table(RESULTS / "step2" / "summary_mean_scores.csv", index_col=0)
        table(RESULTS / "step2" / "gap_file_vs_commit.csv", index_col=0)
    with tabs[2]:
        st.markdown("**RQ2.** Frozen CodeBERT features of the code change were weaker than the 13 change metrics, "
                    "and adding them to the metrics gave no gain.")
        image(RESULTS / "step3" / "auc_boxplots.png")
        table(RESULTS / "step3" / "summary_mean_scores.csv", index_col=0)
    with tabs[3]:
        st.markdown("**RQ4.** The same few factors (size, bug-fix commits, spread across files and subsystems) drive "
                    "the cross-project model on every project.")
        image(RESULTS / "step4" / "shap_importance_cp_vs_wp.png")
        image(RESULTS / "step4" / "shap_heatmap_targets.png")
        table(RESULTS / "step4" / "shap_consistency.csv")
        if (RESULTS / "step4" / "dann_summary.csv").exists():
            st.markdown("**RQ3. Domain-adversarial training**")
            table(RESULTS / "step4" / "dann_summary.csv", index_col=[0, 1])
    with tabs[4]:
        st.markdown("**Validation on JIT-Defects4J** (21 projects, labels checked by hand): the commit-level conclusions hold.")
        image(RESULTS / "step5" / "step2_vs_step5_auc.png")
        table(RESULTS / "step5" / "summary_mean_scores.csv", index_col=0)

else:
    st.title("About this project")
    st.markdown("""
**Question.** Can a model trained on *other* software projects predict which changes in a *new* project will introduce bugs?

**Data.** NASA and PROMISE (file level), ApacheJIT (106,674 commits from 13 Apache projects, extended with the code of every commit),
and JIT-Defects4J (27,319 commits with hand-checked labels).

**How the demo model works.** A Random Forest on 13 change metrics, such as lines added, files touched and author experience. Each project's metrics are
log-transformed and standardised against that project's own recent commits, so projects of different sizes become comparable. For each project shown
here, the model never saw that project's data.

**Limitations.** Labels in ApacheJIT come from the SZZ algorithm and contain noise. The model gives a risk ranking, not a verdict on any developer.
Risk scores must not be used to judge individual people.
""")
