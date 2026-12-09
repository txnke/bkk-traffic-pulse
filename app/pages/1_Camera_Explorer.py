import pandas as pd
import plotly.express as px
import streamlit as st

from common import CLASS_ORDER, SEQ_SCALE, SERIES, camera_picker, frame_image, load, page

page("Camera Explorer")
d = load()
s, ctx = d["slots_weather"], d["camera_context"]
cam = camera_picker(ctx, default=137)
c = ctx[ctx["camera_id"] == cam].iloc[0]
cs = s[s["camera_id"] == cam].sort_values("slot_ts")

st.title(c["name"])
cl = d["camera_clusters"]
lanes = f"{int(c['lanes'])} lanes" if pd.notna(c.get("lanes")) else "lanes n/a"
facts = {"Direction": f"from {c.get('from_place') or '?'} → {c.get('to_place') or '?'}",
         "Road (OpenStreetMap)": f"{c.get('road_class') or 'n/a'}, {lanes}",
         "District": f"{c.get('district') or 'n/a'} (pop. {c['population']:,.0f})"
         if pd.notna(c.get("population")) else str(c.get("district") or "n/a"),
         "Traffic pattern": cl.set_index("camera_id").loc[cam, "cluster"] if cl is not None else "n/a"}
st.markdown(" &nbsp;·&nbsp; ".join(f"**{k}:** {v}" for k, v in facts.items()))

metric = st.sidebar.radio("Measure", ["pcu", "n_vehicle", "occupancy"],
                          format_func={"pcu": "Car equivalents (PCU)", "n_vehicle": "Vehicles",
                                       "occupancy": "Road occupancy"}.get)

st.subheader("The whole week, 10-minute resolution")
fig = px.line(cs, x="slot_ts", y=metric, height=320, labels={"slot_ts": "", metric: metric})
fig.update_layout(hovermode="x unified")
fig.update_traces(line_color=SERIES[0], line_width=1.5)
imp = cs[cs["imputation"] != "none"]
if len(imp):
    fig.add_scatter(x=imp["slot_ts"], y=imp[metric], mode="markers", name="imputed",
                    marker=dict(color="#898781", size=5))
rain = cs[cs["is_raining"].fillna(False).astype(bool)]
for t in rain["wx_time"].drop_duplicates():
    fig.add_vrect(x0=t, x1=t + pd.Timedelta(hours=1), fillcolor="#86b6ef", opacity=0.18, line_width=0)
st.plotly_chart(fig, width="stretch", theme=None)
st.caption("Shaded = rain in that hour (Open-Meteo). Grey dots = imputed (missing image).")

a, b = st.columns(2)
with a:
    st.subheader("Hour × day heat-map")
    hm = cs.pivot_table(index="date", columns="hour", values=metric, aggfunc="mean")
    fig = px.imshow(hm, color_continuous_scale=SEQ_SCALE, aspect="auto", height=330,
                    labels=dict(x="Hour", y="", color=metric))
    st.plotly_chart(fig, width="stretch", theme=None)
with b:
    st.subheader("Vehicle mix by hour")
    mix = cs[cs["observed"]].groupby("hour")[[f"n_{k}" for k in CLASS_ORDER]].mean()
    mix.columns = CLASS_ORDER
    fig = px.bar(mix.reset_index().melt("hour", var_name="class", value_name="vehicles"),
                 x="hour", y="vehicles", color="class", height=330,
                 category_orders={"class": CLASS_ORDER}, color_discrete_sequence=SERIES)
    fig.update_layout(bargap=0.15)
    st.plotly_chart(fig, width="stretch", theme=None)

st.subheader("Unusual moments at this camera")
an = d["anomalies"]
an = an[an["camera_id"] == cam].head(6) if an is not None else pd.DataFrame()
if an.empty:
    st.info("No slot was far above this camera's normal for its hour (Q3 + 1.5·IQR, at least 2 car-equivalents normal).")
else:
    m = "pcu" if "pcu" in an else "occupancy"
    st.dataframe(an[["slot_ts", m, "median_same_hour", "excess", "light"]], hide_index=True,
                 column_config={m: st.column_config.NumberColumn("car-equivalents", format="%.1f"),
                                "median_same_hour": st.column_config.NumberColumn("normal at this hour", format="%.1f"),
                                "excess": st.column_config.NumberColumn("× normal", format="%.1f")})
    pick = st.selectbox("Show image", an["slot_ts"].astype(str).tolist())
    row = an[an["slot_ts"].astype(str) == pick].iloc[0]
    fr = d["frames"]
    fid = fr.loc[fr["path"] == row["path"], "frame_id"]
    img = frame_image(row["path"], int(fid.iloc[0]) if len(fid) else None)
    if img is not None:
        st.image(img, caption=f"{row['path']} with detections")
    else:
        st.caption("Raw images not available on this machine (place cctv_images.zip in data/raw).")
