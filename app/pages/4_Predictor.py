import json
from datetime import date, time

import pandas as pd
import plotly.express as px
import streamlit as st

from common import LEVEL_COLORS, SERIES, camera_picker, load, page
from src.viz.figures import models_fig
from src import config

page("Predictor")
d = load()
ctx = d["camera_context"]
st.title("Will it be congested?")
st.caption("Planner model: predicts Low / Medium / High for any camera, day, time and rain amount. "
           "Trained with Pipeline + GridSearchCV (leave-one-day-out CV, macro F1), tested on the last day.")

if not (config.MODELS / "congestion_planner.joblib").exists():
    st.error("No trained model yet - run `python -m src.pipeline train`.")
    st.stop()
from src.serve import service  # noqa: E402

cam = camera_picker(ctx, default=137)
c1, c2, c3 = st.columns(3)
day = c1.date_input("Day", date(2026, 9, 4))
t = c2.time_input("Time", time(18, 0), step=900)
rain = c3.slider("Rain in that hour (mm)", 0.0, 30.0, 0.0, 0.5)
when = pd.Timestamp.combine(day, t)
res = service.predict(cam, when, rain)

a, b = st.columns([1, 2])
a.metric("Predicted level", res["level"])
a.caption(f"Model: {res['model']}")
pr = pd.DataFrame({"level": list(res["probabilities"]), "p": list(res["probabilities"].values())})
fig = px.bar(pr, x="p", y="level", orientation="h", color="level", color_discrete_map=LEVEL_COLORS,
             category_orders={"level": config.LEVELS}, height=200)
fig.update_layout(showlegend=False, xaxis_tickformat=".0%", xaxis_title="probability", yaxis_title=None)
b.plotly_chart(fig, width="stretch", theme=None)

st.subheader("The whole day at this camera")
rows = [service.predict(cam, pd.Timestamp.combine(day, time(h, 0)), rain) for h in range(24)]
day_df = pd.DataFrame([{"hour": h, **r["probabilities"]} for h, r in enumerate(rows)])
fig = px.bar(day_df.melt("hour", var_name="level", value_name="p"), x="hour", y="p", color="level",
             color_discrete_map=LEVEL_COLORS, category_orders={"level": config.LEVELS[::-1]}, height=300)
fig.update_layout(yaxis_tickformat=".0%", bargap=0.1)
st.plotly_chart(fig, width="stretch", theme=None)

st.divider()
st.subheader("How good is the model? (honest evaluation)")
mr = d["model_results"]
if mr is not None:
    st.plotly_chart(models_fig(mr), width="stretch", theme=None)
    fs = st.radio("Framing", mr["feature_set"].unique().tolist(), horizontal=True)
    m = mr[mr["feature_set"] == fs].sort_values("cv_f1_macro", ascending=False)
    st.dataframe(m[["model", "cv_f1_macro", "test_f1_macro", "test_f1_high", "test_accuracy", "best_params"]],
                 hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in ["cv_f1_macro", "test_f1_macro", "test_f1_high", "test_accuracy"]})
    b = service.load_bundle(fs)
    x, y = st.columns(2)
    cm = pd.DataFrame(b["confusion"], index=b["labels"], columns=b["labels"])
    x.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale=["#fcfcfb", "#2a78d6"],
                             labels=dict(x="Predicted", y="Actual"), height=320,
                             title=f"Confusion matrix - {b['model_name']}"), width="stretch")
    fi = b["importance"].head(12)
    f2 = px.bar(fi[::-1], x="importance", y="feature", orientation="h", height=320,
                title="Permutation importance (drop in macro F1)")
    f2.update_traces(marker_color=SERIES[0])
    y.plotly_chart(f2, width="stretch", theme=None)
    st.caption("planner = calendar + weather + location context; nowcast = + the last hour of the same "
               "camera; unseen_camera = 20% of cameras held out entirely (can context replace history?).")
