"""BKK Traffic Pulse - overview page.   Run:  streamlit run app/Home.py"""
import plotly.express as px
import streamlit as st

from common import LEVEL_COLORS, SEQ_SCALE, fmt_hour, load, page

page("Overview")
d = load()
s, ctx, rep = d["slots_weather"], d["camera_context"], d["report"]
obs = s[s["observed"]]

st.title("BKK Traffic Pulse")
st.caption("A week of Bangkok traffic, measured from 61,000 CCTV snapshots of 100 BMA cameras, "
           f"every 10 minutes from 06:00 to 22:00 ({s['slot_ts'].min():%a %d %b} – {s['slot_ts'].max():%a %d %b} 2026)")

# ---- KPI row: the headline numbers first
k = st.columns(5)
fr = d["frames"]
n_img = len(fr) if fr is not None else rep.get("quality", {}).get("frames", 0)
usable = fr["valid"].mean() if fr is not None else rep.get("quality", {}).get("valid", 0) / max(n_img, 1)
k[0].metric("Images analysed", f"{n_img:,}")
k[1].metric("Usable images", f"{100 * usable:.1f}%")
k[2].metric("Vehicles detected", f"{int(obs['n_vehicle'].sum()):,}")
k[3].metric("Motorbike share (detected)", f"{100 * obs['n_motorcycle'].sum() / max(obs['n_vehicle'].sum(), 1):.0f}%",
            help="The detector misses many motorbikes; corrected with the hand-counted images it is about 32% "
                 "(see Data Quality).")
k[4].metric("Rainy hours", f"{100 * s.drop_duplicates('wx_time')['is_raining'].mean():.0f}%")

# ---- sidebar filters (one place for all filters)
st.sidebar.header("Filters")
day_type = st.sidebar.radio("Day type", ["Weekday", "Weekend"], horizontal=True)
h0, h1 = int(s["hour"].min()), int(s["hour"].max())      # cameras were recorded 06-22 h
hour = st.sidebar.slider("Hour of day", h0, h1, min(max(8, h0), h1))
weekend = day_type == "Weekend"

left, right = st.columns([3, 2])
with left:
    st.subheader(f"Where is it congested at {hour:02d}:00 on a {day_type.lower()}?")
    m = obs[(obs["hour"] == hour) & (obs["is_weekend"] == weekend)]
    m = m.groupby("camera_id").agg(ci=("ci", "mean"), vehicles=("n_vehicle", "mean")).reset_index()
    m = m.merge(ctx[["camera_id", "label", "latitude", "longitude"]], on="camera_id")
    fig = px.scatter_map(m, lat="latitude", lon="longitude", color="ci", size="vehicles",
                         size_max=18, color_continuous_scale=SEQ_SCALE, range_color=(0, 1),
                         hover_name="label", hover_data={"ci": ":.2f", "vehicles": ":.1f",
                                                         "latitude": False, "longitude": False},
                         zoom=11.3, height=520, map_style="carto-positron")
    fig.update_layout(coloraxis_colorbar=dict(title="Congestion<br>index", thickness=10),
                      margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Congestion index = how busy a camera is compared with its own week "
               "(0 = its quietest, 1 = its busiest moment). Dot size = vehicles in view.")

with right:
    st.subheader("Busiest right now (relative)")
    top = m.nlargest(10, "ci")[["label", "ci", "vehicles"]]
    st.dataframe(top, hide_index=True, width="stretch",
                 column_config={"label": "Camera", "ci": st.column_config.ProgressColumn(
                     "Congestion index", min_value=0, max_value=1, format="%.2f"),
                     "vehicles": st.column_config.NumberColumn("Vehicles", format="%.1f")})
    lv = obs[(obs["hour"] == hour) & (obs["is_weekend"] == weekend)]["level"].value_counts(normalize=True)
    st.markdown("**Share of cameras by level at this hour**")
    fig = px.bar(lv.reindex(list(LEVEL_COLORS)).reset_index(), x="proportion", y="level",
                 orientation="h", color="level", color_discrete_map=LEVEL_COLORS, height=180)
    fig.update_layout(showlegend=False, xaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig, width="stretch", theme=None)

st.subheader("The city's daily rhythm")
from src.analysis.patterns import city_profile  # noqa: E402

from src.viz.figures import profile_fig  # noqa: E402

st.plotly_chart(profile_fig(city_profile(s)), width="stretch", theme=None)
ins = rep.get("insights", {})
if ins:
    st.caption(f"Weekday peaks at {fmt_hour(ins.get('am_peak', 0))} and {fmt_hour(ins.get('pm_peak', 0))}. "
               "1.0 = an average moment for that camera, so wide highways and small streets count equally.")
