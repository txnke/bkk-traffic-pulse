import pandas as pd

from src import config
import plotly.express as px
import streamlit as st

from common import SERIES, load, page

page("Data Quality")
d = load()
rep, fr, s = d["report"], d["frames"], d["slots_weather"]
st.title("From raw images to trustworthy numbers")
st.caption("Every frame removed or imputed is counted here. Nothing is deleted silently.")

inv, q, det = rep.get("inventory", {}), rep.get("quality", {}), rep.get("detection", {})
funnel = pd.DataFrame({
    "step": ["files in zip", "known camera + timestamp", "readable", "not frozen / blank / placeholder"],
    "frames": [inv.get("files_total"), inv.get("files_clean"),
               (q.get("frames") or 0) - (q.get("unreadable") or 0), q.get("valid")]}).dropna()
if len(funnel):
    fig = px.funnel(funnel, x="frames", y="step", height=280)
    fig.update_traces(marker_color=SERIES[0])
    st.plotly_chart(fig, width="stretch", theme=None)

c = st.columns(4)
c[0].metric("Frozen-feed frames", f"{q.get('frozen', 0):,}")
c[1].metric("Camera moved (flagged)", f"{q.get('view_shift', 0):,}")
c[2].metric("Parked vehicles removed", f"{det.get('parked_boxes_removed', 0):,}")
c[3].metric("Riders recovered as motorcycles", f"{det.get('persons_counted_as_motorcycle', 0):,}")

a, b = st.columns(2)
with a:
    st.subheader("Light conditions")
    if fr is not None:
        fig = px.histogram(fr[fr["readable"]], x="brightness", color="light", nbins=60, height=300,
                           color_discrete_sequence=SERIES, barmode="overlay",
                           category_orders={"light": ["day", "twilight", "night"]})
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption("Day / twilight / night from the sun's elevation at each camera, not from the clock.")
with b:
    st.subheader("Detected vehicles: day vs night")
    o = s[s["observed"]]
    g = o.groupby("hour").agg(n_vehicle=("n_vehicle", "mean"),
                              light=("light", lambda x: x.mode().iloc[0])).reset_index()
    fig = px.bar(g, x="hour", y="n_vehicle", color="light", height=300, color_discrete_sequence=SERIES,
                 category_orders={"light": ["day", "twilight", "night"]},
                 labels={"n_vehicle": "vehicles per image (mean)"})
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Part of the night-time drop is the detector missing vehicles in the dark: "
               "quantified with the hand-labelled validation sample (see notebook 01).")

st.subheader("Completeness per camera")
cov = s.groupby("camera_id")["frame_status"].value_counts(normalize=True).unstack(fill_value=0)
cov = cov.reindex(columns=["ok", "invalid_image", "no_image"], fill_value=0).sort_values("ok").head(15)
long = cov.reset_index().melt("camera_id", var_name="status", value_name="share")
long["camera_id"] = long["camera_id"].astype(str)
fig = px.bar(long, x="share", y="camera_id", color="status", orientation="h", height=380,
             color_discrete_sequence=[SERIES[0], SERIES[1], "#898781"],
             category_orders={"camera_id": cov.index.astype(str).tolist()})
fig.update_layout(xaxis_tickformat=".0%")
st.plotly_chart(fig, width="stretch", theme=None)
st.caption("15 least complete cameras (images are collected 06:00-22:00 only). Gaps ≤ 30 min are "
           "interpolated, longer ones filled with the camera's median for that hour - models train on "
           "observed slots only.")

lab_file = config.DATA / "validation" / "labels.csv"
if lab_file.exists() and fr is not None:
    from src.de.validation import corrected_mix, evaluate
    fc = pd.read_parquet(config.INTERIM / "frame_counts.parquet")
    ev = evaluate(pd.read_csv(lab_file), fc, fr)
    st.subheader("How accurate is the detector? (hand-counted validation images)")
    a, b = st.columns([3, 2])
    from src.viz.figures import detector_fig, mix_fig
    a.markdown("**Share of hand-counted vehicles the detector finds** (images per light condition)")
    a.plotly_chart(detector_fig(ev), width="stretch", theme=None)
    b.markdown("**Vehicle mix: detected vs corrected for misses**")
    b.plotly_chart(mix_fig(corrected_mix(fc, ev)), width="stretch", theme=None)
    st.caption(f"{int(ev.loc[ev['light'] == 'all', 'n_images'].iloc[0])} images counted by hand. Heavy "
               "vehicles are over-counted because Thai pickup trucks are detected as 'truck'.")

if d["audit"] is not None:
    st.subheader("Metadata fixes (cctv_info.csv)")
    st.dataframe(d["audit"], hide_index=True, width="stretch")
