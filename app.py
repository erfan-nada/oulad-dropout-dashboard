# Student early-warning dashboard (Streamlit + Plotly).
# Reads the result tables and figures that the notebook saved in data/.
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"

# same colours as the notebook
BLUE, ORANGE, GREEN, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
MODEL_COLORS = {"Majority baseline": GREY, "Logistic Regression": BLUE, "Random Forest": ORANGE, "Gradient Boosting": GREEN}
OUTCOME_COLORS = {"Distinction": YELLOW, "Pass": BLUE, "Fail": GREEN, "Withdrawn": ORANGE}
AT_RISK = ["Withdrawn", "Fail"]
METRIC_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC",
                "balanced_accuracy": "Balanced accuracy", "equalized_odds_difference": "Equalized-odds difference"}
GROUP_NAMES = {"gender": "Gender", "age_band": "Age band", "disability": "Disability", "imd_band": "IMD band",
               "imd_group": "Deprivation (IMD)", "highest_education": "Highest education"}

st.set_page_config(page_title="Student early-warning dashboard", page_icon="🎓", layout="wide")
st.markdown("<style>.block-container {padding-top: 2.2rem; max-width: 1300px;}</style>", unsafe_allow_html=True)

if not (DATA / "tables").exists():
    st.error(f"Results folder not found: {DATA}. Run the notebook first (Step 12 creates it).")
    st.stop()


# ---------- helpers ----------
@st.cache_data
def table(name):
    return pd.read_csv(DATA / name)


@st.cache_data
def read_json(name):
    return json.loads((DATA / name).read_text())


def style(fig, height=360, title=None):
    """Common layout for all charts."""
    fig.update_layout(height=height, title=title, margin=dict(l=8, r=8, t=60 if title else 20, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
                      bargap=0.3, hoverlabel=dict(font_size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def pct(x):
    return f"{x:.1%}"


BEST = read_json("tables/best_model.json")
SHAP_INFO = read_json("dashboard/shap_info.json")


# ---------- page 1: overview ----------
def overview():
    st.title("Student early-warning dashboard")
    st.markdown("Which students are **at risk of not completing their course** (they withdraw or fail), **why**, "
                "and does the model treat every group **fairly**? Built with Apache Spark on the "
                "Open University Learning Analytics Dataset (OULAD).")

    outcomes = table("tables/eda_outcomes.csv")
    sizes = table("tables/dataset_tables.csv").set_index("table")
    at_risk_share = outcomes[outcomes.final_result.isin(AT_RISK)].share.sum()
    c = st.columns(4)
    c[0].metric("Enrolments", f"{outcomes.students.sum():,}", border=True)
    c[1].metric("Click records processed", f"{int(sizes.loc['studentVle', 'rows']):,}", border=True)
    c[2].metric("At risk (withdrew or failed)", pct(at_risk_share), border=True)
    c[3].metric(f"Accuracy: {BEST['model']}, day {BEST['day']}", pct(BEST["accuracy"]),
                f"{(BEST['accuracy'] - BEST['baseline_accuracy']) * 100:+.1f} points vs baseline", border=True)

    left, right = st.columns([2, 3], gap="large")
    with left:
        fig = px.bar(outcomes, x="students", y="final_result", orientation="h", color="final_result",
                     color_discrete_map=OUTCOME_COLORS, text=outcomes.share.map(pct))
        fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:,} enrolments<extra></extra>")
        fig.update_yaxes(title=None, categoryorder="array", categoryarray=list(OUTCOME_COLORS)[::-1])
        fig.update_xaxes(title=None, showticklabels=False)
        show(style(fig, 340, "Final result of all enrolments").update_layout(showlegend=False))
    with right:
        weekly = table("tables/eda_weekly_clicks.csv")
        fig = px.line(weekly, x="week", y="clicks_per_student", color="final_result", color_discrete_map=OUTCOME_COLORS,
                      category_orders={"final_result": list(OUTCOME_COLORS)})
        fig.update_traces(line_width=2, hovertemplate="%{y:.0f} clicks<extra>%{fullData.name}</extra>")
        for day in sorted(table("tables/model_results.csv").day.unique()):
            fig.add_vline(x=day / 7, line_dash="dot", line_color=GREY, annotation_text=f"day {day}",
                          annotation_position="top right", annotation_font_color="gray")
        fig.update_layout(hovermode="x unified")
        fig.update_xaxes(title="Week of the course")
        fig.update_yaxes(title="Clicks per student")
        show(style(fig, 340, "Weekly online activity: at-risk students are less active from week 1"))

    st.subheader("Who is more at risk?")
    groups = table("tables/eda_rate_by_group.csv")
    attributes = list(groups.attribute.unique())
    attribute = st.segmented_control("Compare by", attributes, default=attributes[0],
                                     format_func=lambda a: GROUP_NAMES.get(a, a), key="overview_group") or attributes[0]
    d = groups[groups.attribute == attribute]
    fig = px.bar(d, x="at_risk_rate", y="grp", orientation="h", color_discrete_sequence=[ORANGE],
                 text=d.at_risk_rate.map(pct), custom_data=["students"])
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}: %{x:.1%} at risk<br>%{customdata[0]:,} students<extra></extra>")
    fig.add_vline(x=at_risk_share, line_dash="dash", line_color="gray",
                  annotation_text=f"all students {pct(at_risk_share)}", annotation_position="top right")
    fig.update_yaxes(title=None, autorange="reversed")
    fig.update_xaxes(title="Share who withdrew or failed", tickformat=".0%")
    show(style(fig, 110 + 36 * len(d)))

    with st.expander("How this was built"):
        st.markdown("""
1. **Bronze → Silver → Gold** (Parquet): 7 OULAD tables and 10.6 million click rows are loaded, cleaned and turned into **one row per student** with Apache Spark.
2. **Early prediction:** on day 30, 60 and 90 of the course, using only the data up to that day. Students who already left are not scored.
3. **Models (Spark MLlib):** Logistic Regression, Random Forest and Gradient Boosting, compared with a majority-class baseline. Trained on 2013–2014B, tested on the newest presentation (2014J).
4. **SHAP** explains each prediction; **Fairlearn** checks the model for each student group.
""")


# ---------- page 2: model results ----------
def model_results():
    st.title("Model results")
    results = table("tables/model_results.csv")
    days = [int(d) for d in sorted(results.day.unique())]
    day = st.segmented_control("Prediction day (data used up to this day of the course)", days, default=BEST["day"],
                               format_func=lambda d: f"Day {d}", key="model_day") or BEST["day"]
    d = results[results.day == day].set_index("model")
    baseline = d.loc["Majority baseline"]
    best_name = d.drop("Majority baseline").f1.idxmax()
    best = d.loc[best_name]

    st.markdown(f"**{best_name}** has the best F1 on day {day}. The *majority baseline* always gives the most common "
                f"answer: it is right {pct(baseline.accuracy)} of the time but finds no at-risk student.")
    c = st.columns(5)
    c[0].metric("Accuracy", pct(best.accuracy), f"{(best.accuracy - baseline.accuracy) * 100:+.1f} points vs baseline", border=True)
    c[1].metric("Precision", pct(best.precision), border=True, help="Of the flagged students, the share who really withdrew or failed")
    c[2].metric("Recall", pct(best.recall), border=True, help="Of the students who withdrew or failed, the share the model flagged")
    c[3].metric("F1", f"{best.f1:.2f}", border=True, help="Balance of precision and recall (0 to 1)")
    c[4].metric("ROC-AUC", f"{best.roc_auc:.2f}", border=True, help="How well the risk scores rank students: 0.5 = guessing, 1 = perfect")

    long = d.reset_index().melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"], var_name="metric")
    long["metric"] = long.metric.map(METRIC_NAMES)
    fig = px.bar(long, x="metric", y="value", color="model", barmode="group", color_discrete_map=MODEL_COLORS,
                 category_orders={"model": list(MODEL_COLORS)})
    fig.update_traces(hovertemplate="%{fullData.name}<br>%{x}: %{y:.3f}<extra></extra>")
    fig.add_hline(y=baseline.accuracy, line_dash="dash", line_color="gray",
                  annotation_text=f"baseline accuracy {pct(baseline.accuracy)}", annotation_position="top right")
    fig.update_yaxes(title=None, range=[0, 1.05])
    fig.update_xaxes(title=None)
    show(style(fig, 400, f"All models on the 2014J test students, day {day}"))

    left, right = st.columns(2, gap="large")
    with left:
        names = [m for m in MODEL_COLORS if m in d.index]
        name = st.selectbox("Confusion matrix of", names, index=names.index(best_name))
        r = d.loc[name]
        z = [[int(r.tn), int(r.fp)], [int(r.fn), int(r.tp)]]
        fig = go.Figure(go.Heatmap(z=z, x=["Predicted: not at risk", "Predicted: at risk"],
                                   y=["Really passed", "Really withdrew or failed"],
                                   colorscale=[[0, "#eef5fd"], [1, BLUE]], showscale=False,
                                   text=[[f"{v:,}" for v in row] for row in z], texttemplate="%{text}",
                                   textfont_size=17, hovertemplate="%{y}<br>%{x}: %{z:,} students<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(style(fig, 330))
    with right:
        metric = st.selectbox("Metric by prediction day", ["roc_auc", "f1", "recall", "accuracy"], format_func=METRIC_NAMES.get)
        fig = px.line(results, x="day", y=metric, color="model", markers=True, color_discrete_map=MODEL_COLORS,
                      category_orders={"model": list(MODEL_COLORS)})
        fig.update_traces(line_width=2, marker_size=9, hovertemplate="day %{x}: %{y:.3f}<extra>%{fullData.name}</extra>")
        fig.for_each_trace(lambda t: t.update(line_dash="dash") if t.name == "Majority baseline" else None)
        fig.update_xaxes(title="Prediction day", tickvals=days)
        fig.update_yaxes(title=None, range=[0, 1])
        show(style(fig, 330))

    with st.expander("All numbers"):
        st.dataframe(results, hide_index=True, column_config={
            m: st.column_config.NumberColumn(METRIC_NAMES[m], format="%.3f") for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]})

    if (DATA / "tables/table4_scalability.csv").exists():
        st.subheader("Spark scalability")
        st.markdown("Time to build the day-60 feature table with 1 and 2 Spark workers, on 25%, 50% and 100% of the click data "
                    "(median of 3 runs).")
        t4 = table("tables/table4_scalability.csv")
        order = sorted(t4.data_size, key=lambda s: float(str(s).rstrip("%")))
        time_columns = [c for c in t4.columns if c.endswith("(s)")]
        left, right = st.columns(2, gap="large")
        with left:
            long = t4.melt(id_vars="data_size", value_vars=time_columns, var_name="workers", value_name="seconds")
            fig = px.line(long, x="data_size", y="seconds", color="workers", markers=True,
                          color_discrete_sequence=[BLUE, ORANGE], category_orders={"data_size": order})
            fig.update_traces(line_width=2, marker_size=9)
            fig.update_xaxes(title="Share of the click data")
            fig.update_yaxes(title="Seconds", rangemode="tozero")
            show(style(fig, 320, "Time vs. data size"))
        with right:
            fig = px.bar(t4, x="data_size", y="speedup", color_discrete_sequence=[BLUE],
                         category_orders={"data_size": order})
            fig.add_hline(y=2, line_dash="dot", line_color="gray", annotation_text="ideal 2×", annotation_position="top right")
            fig.update_traces(texttemplate="%{y:.2f}×", textposition="outside", cliponaxis=False)
            fig.update_xaxes(title="Share of the click data")
            fig.update_yaxes(title="Speedup (1 worker ÷ 2 workers)", range=[0, 2.3])
            show(style(fig, 320, "Speedup from a second worker"))


# ---------- page 3: SHAP ----------
def explanations():
    st.title("What drives the risk?")
    st.markdown(f"**SHAP** explains the **{SHAP_INFO['model']}** model (day {SHAP_INFO['day']}): for every student it "
                "measures how much each feature pushed the risk score up or down.")
    importance = table("tables/shap_importance.csv")
    left, right = st.columns(2, gap="large")
    with left:
        fig = px.bar(importance.iloc[::-1], x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_traces(hovertemplate="%{y}: %{x:.3f}<extra></extra>")
        fig.update_xaxes(title="Average impact on the risk score (mean |SHAP|)")
        fig.update_yaxes(title=None)
        show(style(fig, 540, "The 15 most important features"))
    with right:
        st.markdown("**Every student, every feature**")
        st.image(str(DATA / "figures/shap_summary.png"), width="stretch")
    st.info("**How to read the dot chart:** each dot is one student. A dot on the **right** means the feature **raised** "
            "that student's risk; on the left it lowered it. **Red** = high value of the feature, **blue** = low value. "
            "To see the reasons for one student, open the *At-risk students* page.")


# ---------- page 4: fairness ----------
def fairness():
    st.title("Is the model fair to every group?")
    st.markdown("A fair early-warning model should catch at-risk students **equally well in every group** and should not "
                "wrongly flag one group more than another.")
    groups = table("tables/fairness_by_group.csv")
    summary = table("tables/fairness_summary.csv").set_index("attribute")
    attributes = list(summary.index)
    attribute = st.segmented_control("Student group", attributes, default=attributes[0],
                                     format_func=lambda a: GROUP_NAMES.get(a, a), key="fair_group") or attributes[0]
    s = summary.loc[attribute]
    c = st.columns(4)
    c[0].metric("Accuracy gap", f"{s.accuracy_gap:.3f}", border=True, help="Largest accuracy difference between two groups")
    c[1].metric("Recall gap", f"{s.recall_gap:.3f}", border=True, help="Largest difference in the share of at-risk students caught")
    c[2].metric("Demographic parity difference", f"{s.demographic_parity_difference:.3f}", border=True,
                help="Largest difference in the share of students flagged")
    c[3].metric("Equalized odds difference", f"{s.equalized_odds_difference:.3f}", border=True,
                help="Largest difference in recall or false-positive rate. 0 = perfectly fair")

    d = groups[groups.attribute == attribute]
    panels = [("accuracy", "Accuracy"), ("recall", "Recall: at-risk students caught"),
              ("false_positive_rate", "False-positive rate: passed but flagged")]
    for column, (metric, title) in zip(st.columns(3, gap="medium"), panels):
        fig = px.bar(d, x="group", y=metric, color_discrete_sequence=[BLUE], text=d[metric].map(lambda v: f"{v:.2f}"),
                     custom_data=["students"])
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{x}: %{y:.3f}<br>%{customdata[0]:,.0f} test students<extra></extra>")
        fig.update_xaxes(title=None)
        fig.update_yaxes(title=None, range=[0, 1.1])
        with column:
            show(style(fig, 330, title))
    small = d[d.students < 100]
    if len(small):
        st.caption("Small groups (fewer than 100 test students), so their numbers are less reliable: "
                   + ", ".join(f"{g} ({n:.0f})" for g, n in zip(small.group, small.students)))

    st.subheader("Can we reduce the gap?")
    mitigation = table("tables/fairness_mitigation.csv")
    chosen = mitigation.attribute.iloc[0]
    st.markdown(f"Three versions of the model, compared on **{GROUP_NAMES.get(chosen, chosen)}**: the original; the same "
                "model trained **without** gender, disability, age and IMD; and Fairlearn's **ThresholdOptimizer**, which "
                "picks a different risk threshold per group to equalise recall and false alarms.")
    long = mitigation.melt(id_vars="version", value_vars=["accuracy", "balanced_accuracy", "recall", "f1", "equalized_odds_difference"],
                           var_name="metric")
    long["metric"] = long.metric.map(METRIC_NAMES)
    fig = px.bar(long, x="metric", y="value", color="version", barmode="group", color_discrete_sequence=[GREY, BLUE, ORANGE])
    fig.update_traces(hovertemplate="%{fullData.name}<br>%{x}: %{y:.3f}<extra></extra>")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=None, range=[0, 1])
    show(style(fig, 380))
    st.caption("Equalized-odds difference: lower is fairer. All other metrics: higher is better.")


# ---------- page 5: at-risk students ----------
def why_chart(student):
    """SHAP waterfall of the 10 strongest features for one student."""
    features = SHAP_INFO["features"]
    values = pd.Series({f: student["shap_" + f] for f in features})
    top = values.abs().sort_values(ascending=False).index[:10]
    labels = [f"{SHAP_INFO['names'][f]} = {student['value_' + f]:.4g}" for f in top]
    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
        y=["Average student"] + labels + ["All other features", "This student"],
        x=[SHAP_INFO["base_value"]] + list(values[top]) + [values.drop(top).sum(), 0],
        increasing={"marker": {"color": ORANGE}}, decreasing={"marker": {"color": BLUE}},
        totals={"marker": {"color": GREY}}, connector={"line": {"color": "rgba(128,128,128,0.4)", "width": 1}}))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Model score (orange raises the risk, blue lowers it)")
    return style(fig, 470)


def at_risk_students():
    st.title("At-risk students")
    st.markdown(f"Students of the newest presentation (2014J), scored on **day {SHAP_INFO['day']}**. "
                "Click a row in the table to see **why** that student is flagged.")
    students = table("dashboard/at_risk_students.csv")
    explanations_table = table("dashboard/student_shap.csv")

    f = st.columns([3, 3, 2, 2], vertical_alignment="bottom")
    threshold = f[0].slider("Risk threshold", 0.05, 0.95, 0.5, 0.05, help="Students with a risk score at or above this are flagged")
    modules = f[1].multiselect("Module", sorted(students.code_module.unique()), placeholder="All modules")
    search = f[2].text_input("Student ID", placeholder="Search")
    show_result = f[3].toggle("Show real result", help="The real final result, only for checking the model")

    scope = students[students.code_module.isin(modules)] if modules else students
    flagged = scope[scope.risk >= threshold]
    c = st.columns(4)
    c[0].metric("Students scored", f"{len(scope):,}", border=True)
    c[1].metric("Flagged at this threshold", f"{len(flagged):,}", border=True)
    c[2].metric("Precision", pct(flagged.label.mean()) if len(flagged) else "–", border=True,
                help="Of the flagged students, the share who really withdrew or failed")
    c[3].metric("Recall", pct(flagged.label.sum() / max(scope.label.sum(), 1)), border=True,
                help="Of all students who withdrew or failed, the share that is flagged")

    view = flagged[flagged.id_student.astype(str).str.contains(search.strip())] if search.strip() else flagged
    view = view.sort_values("risk", ascending=False).reset_index(drop=True)
    columns = ["id_student", "code_module", "risk", "top_reasons", "days_since_last_activity", "submission_rate",
               "mean_score", "total_clicks"] + (["final_result"] if show_result else [])
    event = st.dataframe(
        view[columns], hide_index=True, height=360, on_select="rerun", selection_mode="single-row", key="student_table",
        column_config={
            "id_student": st.column_config.NumberColumn("Student ID", format="%d"),
            "code_module": "Module",
            "risk": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0, format="%.2f"),
            "top_reasons": st.column_config.TextColumn("Main reasons (SHAP)", width="large"),
            "days_since_last_activity": st.column_config.NumberColumn("Days inactive", format="%d"),
            "submission_rate": st.column_config.NumberColumn("Submission rate", format="%.2f"),
            "mean_score": st.column_config.NumberColumn("Average score", format="%.0f"),
            "total_clicks": st.column_config.NumberColumn("Clicks", format="%d"),
            "final_result": "Real result"})
    st.download_button("Download this list (CSV)", view[columns].to_csv(index=False), "at_risk_students.csv",
                       icon=":material/download:")

    st.subheader("Why is this student flagged?")
    if view.empty:
        st.info("No student matches these filters.")
        return
    rows = event.selection.rows
    student = view.iloc[rows[0]] if rows else view.iloc[0]
    if not rows:
        st.caption("Showing the highest-risk student. Click a row in the table to choose another one.")
    match = explanations_table[(explanations_table.id_student == student.id_student)
                               & (explanations_table.code_module == student.code_module)]
    left, right = st.columns([3, 1], gap="large")
    with right:
        st.metric(f"Student {student.id_student} · {student.code_module}", f"{student.risk:.0%} risk", border=True)
        st.markdown(f"- Age band: **{student.age_band}**\n- Deprivation: **{student.imd_group}**\n"
                    f"- Days inactive: **{student.days_since_last_activity:.0f}**\n"
                    f"- Submission rate: **{student.submission_rate:.0%}**\n- Average score: **{student.mean_score:.0f}**"
                    + (f"\n- Real result: **{student.final_result}**" if show_result else ""))
    with left:
        if match.empty:
            st.info("Detailed reasons were computed for the students flagged at the 0.5 threshold. Choose one of them.")
        else:
            show(why_chart(match.iloc[0]))

    scored = scope.assign(status=scope.risk.ge(threshold).map({True: "Flagged", False: "Not flagged"}))
    fig = px.histogram(scored, x="risk", color="status", color_discrete_map={"Flagged": ORANGE, "Not flagged": GREY},
                       category_orders={"status": ["Flagged", "Not flagged"]})
    fig.update_traces(xbins=dict(start=0, end=1, size=0.025))              # same bins for both groups
    fig.add_vline(x=threshold, line_dash="dash", line_color="gray", annotation_text=f"threshold {threshold:.2f}",
                  annotation_position="top right")
    fig.update_xaxes(title="Risk score", range=[0, 1])
    fig.update_yaxes(title="Students")
    show(style(fig, 280, "Risk scores of all scored students"))


# ---------- navigation ----------
navigation = st.navigation([
    st.Page(overview, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(model_results, title="Model results", icon=":material/insights:"),
    st.Page(explanations, title="Explanations (SHAP)", icon=":material/psychology:"),
    st.Page(fairness, title="Fairness", icon=":material/balance:"),
    st.Page(at_risk_students, title="At-risk students", icon=":material/warning:"),
])
with st.sidebar:
    st.caption("OULAD · Apache Spark · SHAP · Fairlearn")
navigation.run()
