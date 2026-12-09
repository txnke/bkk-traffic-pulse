import pandas as pd
import plotly.express as px
import streamlit as st

from common import SERIES, load, page
from src.viz import figures as F
from src.analysis.weather_effect import pm25_vs_traffic, rain_profile, rain_threshold_note

page("Weather & Air")
d = load()
s = d["slots_weather"]
st.title("Rain, heat and air quality")
st.caption("Weather and PM2.5 from the Open-Meteo API, hourly, ~5 km grid. " + rain_threshold_note())

st.subheader("What changes in steady rain (≥ 2 mm per hour)?")
re_ = d["rain_effect"]
if re_ is not None and len(re_):
    names = {"pcu": "Car equivalents (PCU)", "n_vehicle": "Vehicles in view",
             "occupancy": "Road occupancy", "moto_share": "Motorcycle share"}
    steady = re_[re_["threshold_mm"] == 2.0] if "threshold_mm" in re_ else re_
    cols = st.columns(len(steady))
    for col, r in zip(cols, steady.itertuples()):
        unit = "pp" if r.metric == "moto_share" else "%"
        col.metric(names.get(r.metric, r.metric), f"{r.change * 100:+.1f} {unit}",
                   help=f"95% bootstrap CI {r.ci_low * 100:+.1f} to {r.ci_high * 100:+.1f} {unit}; "
                        f"{r.n_rainy_slots:,} rainy slots")
    st.caption("Each rainy slot is compared with the same camera, same time of day, on dry days - "
               "so the afternoon rush hour does not masquerade as a rain effect. Light rain "
               "(≥ 0.5 mm/h) shows no measurable change in load.")
    st.plotly_chart(F.rain_ci_fig(re_), width="stretch", theme=None)

metric = st.radio("Measure", ["occupancy", "pcu", "n_vehicle"], horizontal=True)
rp = rain_profile(s, metric)
fig = px.line(rp, x="hour", y="rel", color="weather", height=300,
              color_discrete_map={"dry": SERIES[0], "rain": SERIES[1]},
              labels={"rel": "Traffic vs camera mean", "hour": "Hour"})
fig.update_traces(line_width=2)
st.plotly_chart(fig, width="stretch", theme=None)

st.subheader("Rain does not change the average - but it brings more jams")
an = d["anomalies"]
if an is not None and len(an):
    dd = F.jams_per_day(s, an)
    st.plotly_chart(F.jams_scatter_fig(dd), width="stretch", theme=None)
    r = dd[["jams", "rain"]].corr().iloc[0, 1]
    st.caption(f"Jam = far above the camera's normal for that hour (IQR rule). Across the 7 days "
               f"r = {r:.2f} - only 7 points, so a pattern worth testing, not a proof.")

st.subheader("Traffic and PM2.5 over the week")
pv = pm25_vs_traffic(s)
a = px.line(pv, x="wx_time", y="traffic", height=230, labels={"wx_time": "", "traffic": "Traffic (rel.)"})
a.update_traces(line_color=SERIES[0], line_width=2)
b = px.line(pv, x="wx_time", y="pm2_5", height=230, labels={"wx_time": "", "pm2_5": "PM2.5 µg/m³"})
b.update_traces(line_color=SERIES[1], line_width=2)
st.plotly_chart(a, width="stretch", theme=None)
st.plotly_chart(b, width="stretch", theme=None)
corr = pv[["traffic", "pm2_5"]].corr().iloc[0, 1]
st.caption(f"Two separate charts on purpose (no double y-axis). Hourly correlation r = {corr:.2f}; "
           "weather drives both, so this is descriptive, not causal.")
