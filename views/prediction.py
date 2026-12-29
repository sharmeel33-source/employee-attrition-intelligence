import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, explain, labels, train, ui

INPUT_LABELS = {
    "Education": "Education (1 below college ... 5 doctor)",
    "JobSatisfaction": "Job satisfaction (1-4)",
    "EnvironmentSatisfaction": "Environment satisfaction (1-4)",
    "RelationshipSatisfaction": "Relationship satisfaction (1-4)",
    "JobInvolvement": "Job involvement (1-4)", "WorkLifeBalance": "Work-life balance (1-4)",
}
GROUPS = [
    ("Work and role", ["Department", "JobRole", "JobLevel", "OverTime", "BusinessTravel",
                       "DistanceFromHome", "TrainingTimesLastYear", "PerformanceRating"]),
    ("History", ["TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany", "YearsInCurrentRole",
                 "YearsSinceLastPromotion", "YearsWithCurrManager"]),
    ("Pay", ["MonthlyIncome", "PercentSalaryHike", "StockOptionLevel", "DailyRate", "HourlyRate",
             "MonthlyRate"]),
    ("Satisfaction", ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
                      "JobInvolvement", "WorkLifeBalance"]),
]


FRAME = """<meta name="color-scheme" content="dark"><style>
@font-face{font-family:Nunito;src:url(app/static/nunito-sans-400.woff2)}
@font-face{font-family:Fraunces;src:url(app/static/fraunces-600.woff2)}
html,body{margin:0;background:#2a1430;overflow:hidden}
svg{display:block;width:100%;height:250px}
text{fill:#eeded7;font-family:Nunito,sans-serif}
.value{font-family:Fraunces,serif;font-size:52px}</style>"""


def point(share: float, radius: float) -> tuple[float, float]:
    angle = math.pi * (1 - share)
    return 200 + radius * math.cos(angle), 190 - radius * math.sin(angle)


def gauge(probability: float, threshold: float) -> str:
    """The probability on a half circle, with the threshold marked."""
    x, y = point(probability, 150)
    inner, outer = point(threshold, 124), point(threshold, 176)
    label = point(threshold, 190)
    anchor = "start" if threshold > 0.5 else "end"
    return f"""<svg class="gauge" viewBox="-20 -14 440 252" role="img"
 aria-label="Estimated probability {probability:.0%}; threshold {threshold:.0%}">
<path d="M50 190 A150 150 0 0 1 350 190" fill="none" stroke="#5d3b68" stroke-width="30"
 stroke-linecap="round"/>
<path d="M50 190 A150 150 0 0 1 {x:.1f} {y:.1f}" fill="none" stroke="#ffa96b" stroke-width="30"
 stroke-linecap="round"/>
<line x1="{inner[0]:.1f}" y1="{inner[1]:.1f}" x2="{outer[0]:.1f}" y2="{outer[1]:.1f}"
 stroke="#fbeee8" stroke-width="3" stroke-dasharray="6 4"/>
<text x="{label[0]:.1f}" y="{label[1]:.1f}" text-anchor="{anchor}" font-size="13">threshold {threshold:.0%}</text>
<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="#fbeee8"/>
<text class="value" x="200" y="178" text-anchor="middle">{probability:.0%}</text>
<text x="50" y="226" text-anchor="middle" font-size="13">0%</text>
<text x="350" y="226" text-anchor="middle" font-size="13">100%</text></svg>"""


training = ui.bundled_data()
key, variant = ui.current_variant()
features = variant["features"]
typical = explain.starting_profile(training, features)
top = st.container()

left, right = st.columns([5, 6], gap="large")
with left:
    st.subheader("A made-up profile")
    values = {}
    listed = [name for _, names in GROUPS for name in names]
    extra = [name for name in features if name not in listed]
    for index, (title, names) in enumerate([*GROUPS, ("About the person", extra)]):
        names = [name for name in names if name in features]
        if not names:
            continue
        with st.expander(title, expanded=index == 0):
            wide = [name for name in names if name in ("Department", "JobRole", "EducationField")]
            columns = st.columns(2)
            for position, name in enumerate([n for n in names if n not in wide] + wide):
                with (st.container() if name in wide else columns[position % 2]):
                    if name in config.CATEGORIES:
                        options = config.CATEGORIES[name]
                        values[name] = st.selectbox(labels.label(name), options,
                                                    index=options.index(typical[name]),
                                                    format_func=labels.value)
                    else:
                        low, high = int(training[name].min()), int(training[name].max())
                        values[name] = st.number_input(INPUT_LABELS.get(name, labels.label(name)),
                                                       low, high,
                                                       int(round(typical[name])))

profile = pd.DataFrame([{name: values[name] for name in features}])
probability = float(train.predict_probability(variant, profile)[0])
threshold = variant["threshold"]
above = probability >= threshold
explanation = explain.explain(variant, profile)
effects = explanation.values.iloc[0]
largest = effects.reindex(effects.abs().sort_values(ascending=False).index).head(10)[::-1]

with top:
    pushes = effects.idxmax()
    ui.header("Attrition Prediction",
              f"This made-up profile scores <em>{probability:.0%}</em>, "
              f"{'above' if above else 'below'} the line at {threshold:.0%}. "
              f"{labels.label(pushes)} pushes it up the most.",
              "Change anything on the left and the result follows.")
    st.info("This estimates a pattern learned from fictional data. It cannot tell whether any "
            "person will leave, and must not be used to make decisions about individuals.")

with right:
    with st.container(key="result"):
        # An iframe, because Streamlit's HTML sanitiser removes SVG.
        st.iframe(FRAME + gauge(probability, threshold), height=250)
        st.markdown(f"Estimated model probability: **{probability:.0%}** · "
                    f"**{'Above' if above else 'Below'} threshold** ({threshold:.2f})")
        with st.container(key="switch"):
            ui.mode_switch()
        for name, count in data.consistency_checks(profile).items():
            if count:
                readable = " ".join(labels.inline(word) if word in labels.LABELS else word
                                    for word in name.split())
                st.warning(f"Unrealistic combination: {readable}. The estimate is unreliable.")
        up = largest.values > 0
        figure = go.Figure(go.Bar(
            x=largest.values, y=[labels.label(n) for n in largest.index], orientation="h",
            marker_color=[ui.APRICOT if v else ui.ROSE for v in up],
            marker_pattern_shape=["" if v else "/" for v in up],
            text=["up" if v else "down" for v in up], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        figure.update_layout(title="What pushes it up or down",
                             xaxis_title=f"Contribution ({explanation.units})")
        figure.add_vline(x=0, line_color=ui.INK, line_width=1)
        span = float(largest.abs().max()) * 1.8 or 1.0
        figure.update_xaxes(range=[-span, span])
        ui.show(figure, legend=False, height=440)

ui.model_controls(switch=False)
st.caption(f"Method: {explanation.method}. Apricot bars raise the estimate and hatched rose bars "
           "lower it, relative to the model's average. These describe the model's arithmetic, not "
           "why anyone would leave.")
st.markdown("**Limitations:** trained on 1,176 fictional records; no information about "
            "personal circumstances, labour market or events over time; uncertainty on "
            "any single estimate is large.")
