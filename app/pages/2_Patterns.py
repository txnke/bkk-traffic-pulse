import plotly.express as px
import streamlit as st

from common import BLUE, ORANGE, SERIES, load, page
from src.viz import figures as F
from src.analysis.patterns import mode_share_by_hour, weekday_weekend

page("Patterns")
d = load()
s, ctx = d["slots_weather"], d["camera_context"]
st.title("Traffic patterns across the city")

# ------------------------------------------------------------- clusters
cl, cen = d["camera_clusters"], d["cluster_centers"]
rep = d["report"].get("insights", {})
st.subheader("What kinds of road are there? Clustering cameras by their daily rhythm")
sil = ", ".join(f"k={k}: {v:.2f}" for k, v in rep.get("silhouette", {}).items())
st.caption(f"KMeans on each camera's hourly profile (shape only). k = {rep.get('k_clusters')} "
           f"chosen by the silhouette score ({sil}).")
order = sorted(cl["cluster"].unique())
big = cl["cluster"].value_counts().idxmax()
cmap = {c: BLUE if c == big else ORANGE for c in order}
a, b = st.columns([3, 2])
with a:
    dt = st.radio("Day type", ["weekday", "weekend"], horizontal=True, key="cl_day")
    st.plotly_chart(F.clusters_fig(cen, cl, day_type=dt), width="stretch", theme=None)
with b:
    m = cl.merge(ctx[["camera_id", "label", "latitude", "longitude"]], on="camera_id")
    fig = px.scatter_map(m, lat="latitude", lon="longitude", color="cluster", hover_name="label",
                         zoom=10.8, height=360, map_style="carto-positron",
                         category_orders={"cluster": order}, color_discrete_map=cmap)
    fig.update_traces(marker_size=10)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    st.plotly_chart(fig, width="stretch", theme=None)

# ------------------------------------------------------------- direction pairs
st.subheader("Same road, opposite directions")
dp = d["direction_pairs"]
sites = dp.groupby("site_id")["name"].first()
site = st.selectbox("Site with several cameras", sites.index, format_func=lambda i: sites[i])
one = dp[dp["site_id"] == site]
st.plotly_chart(F.direction_fig(one, hours=(6, 21), labels=dict(zip(one["camera_id"], one["approach"]))),
                width="stretch", theme=None)
st.caption("Inbound approaches should peak in the morning and outbound ones in the evening - "
           "the camera data shows which direction carries the commute without any manual labels.")

# ------------------------------------------------------------- weekend & mode share
a, b = st.columns(2)
with a:
    st.subheader("Weekend vs weekday (07–21 h)")
    ww = weekday_weekend(s).merge(ctx[["camera_id", "label"]], on="camera_id")
    top = ww.nlargest(2, "weekend_vs_weekday")
    names = {r.camera_id: f"{r.label[:34]} {r.weekend_vs_weekday:+.0%}" for r in top.itertuples()}
    st.plotly_chart(F.weekend_fig(ww, names, height=300), width="stretch", theme=None)
with b:
    st.subheader("Who is on the road, hour by hour")
    ms = mode_share_by_hour(s)
    fig = px.area(ms, x="hour", y="share", color="class", height=300, color_discrete_sequence=SERIES,
                  category_orders={"class": ["car", "motorcycle", "bus", "truck", "bicycle"]})
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch", theme=None)

st.subheader("Peak times per camera (weekdays)")
pk = d["peak_hours"].merge(ctx[["camera_id", "label"]], on="camera_id")
st.dataframe(pk.sort_values("am_pm_ratio", ascending=False), hide_index=True, width="stretch",
             column_config={"am_pm_ratio": st.column_config.NumberColumn("AM / PM ratio", format="%.2f")})
