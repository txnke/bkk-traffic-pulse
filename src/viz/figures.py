"""Plotly figures shared by the Streamlit dashboard and the LaTeX slides.

One function per chart, so the dashboard and the slides show exactly the same picture
(scripts/export_figures.py writes them as vector PDFs for slides/main.tex).

Design rules from the course (2_HowToDesignDashboard) applied to every chart:
* the chart type follows the question: trend -> line, comparison -> bar/dot,
  relationship -> scatter, composition -> stacked bar, pattern -> heatmap, location -> map;
* 60-30-10 colour: neutral background, grey for context, blue for the subject and
  orange only for the one thing the viewer should look at;
* direct labels instead of legends, light horizontal grid only, no double y-axis,
  no chart titles inside the figure (the page or slide headline states the finding).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------- palette
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, ORANGE, GREEN = SERIES[0], SERIES[1], SERIES[2]
CONTEXT = "#b9b7ae"          # grey for everything that is only context
LEVEL_COLORS = {"Low": "#86b6ef", "Medium": "#2a78d6", "High": "#104281"}
SEQ_SCALE = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
INK, MUTED, GRID, SURFACE = "#1d1d1b", "#77756e", "#e6e4dd", "#fcfcfb"
FONT = "system-ui, -apple-system, Segoe UI, sans-serif"

pio.templates["pulse"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13),
    colorway=SERIES, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(showgrid=False, linecolor="#c3c2b7", ticks="outside", tickcolor="#c3c2b7", zeroline=False,
               title_font=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, linecolor="rgba(0,0,0,0)", zeroline=False, title_font=dict(color=MUTED)),
    hovermode="closest", margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="")))
pio.templates.default = "plotly_white+pulse"

HOURS = list(range(6, 23, 2))


def _hour_axis(fig, lo=6, hi=22, step=2):
    fig.update_xaxes(range=[lo, hi], tickvals=list(range(lo, hi + 1, step)),
                     ticktext=[f"{h:02d}:00" for h in range(lo, hi + 1, step)], title=None)


def _label(fig, x, y, text, color, **kw):
    fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>", showarrow=False, font=dict(color=color),
                       xanchor=kw.pop("xanchor", "left"), yanchor=kw.pop("yanchor", "middle"), **kw)


# ---------------------------------------------------------------- daily rhythm (trend -> line)
def profile_fig(prof: pd.DataFrame, height: int = 340) -> go.Figure:
    """prof = patterns.city_profile(slots): time_of_day, mean, is_weekend."""
    fig = go.Figure()
    fig.add_vrect(x0=18.5, x1=22, fillcolor="#efede6", line_width=0, layer="below")
    fig.add_annotation(x=20.25, y=1.62, text="after dark the detector<br>sees fewer vehicles",
                       showarrow=False, font=dict(color=MUTED, size=11))
    fig.add_hline(y=1, line_dash="dot", line_color=MUTED, line_width=1)
    for we, color, name, lab in [(True, CONTEXT, "Weekend", (9.2, 0.62)), (False, BLUE, "Weekday", (10.3, 1.32))]:
        p = prof[prof["is_weekend"] == we].sort_values("time_of_day")
        y = p["mean"].rolling(3, center=True, min_periods=1).mean()
        fig.add_scatter(x=p["time_of_day"], y=y, mode="lines", name=name,
                        line=dict(color=color, width=3 if not we else 2.5),
                        hovertemplate="%{x:.2f} h: %{y:.2f}×<extra>" + name + "</extra>")
        _label(fig, *lab, name, color if we is False else MUTED)
    wd = prof[~prof["is_weekend"]].sort_values("time_of_day")
    wd = wd.assign(sm=wd["mean"].rolling(3, center=True, min_periods=1).mean())
    for lo, hi, txt in [(7, 9, "AM peak"), (16, 18.5, "PM peak")]:
        r = wd[wd["time_of_day"].between(lo, hi)].nlargest(1, "sm").iloc[0]
        h = r["time_of_day"]
        fig.add_scatter(x=[h], y=[r["sm"]], mode="markers", marker=dict(color=ORANGE, size=9),
                        hoverinfo="skip")
        fig.add_annotation(x=h, y=r["sm"], text=f"{txt} {int(h):02d}:{int(round(h % 1 * 60)):02d}",
                           ay=-28, ax=0, arrowcolor=MUTED, arrowwidth=1, font=dict(color=INK))
    fig.add_annotation(x=12.5, y=0.97, text="1.0 = the camera's average moment", showarrow=False,
                       yanchor="top", font=dict(color=MUTED, size=11))
    _hour_axis(fig)
    fig.update_yaxes(title="traffic vs camera's weekly mean", range=[0.3, 1.75])
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- clusters (trend -> line)
def clusters_fig(cen: pd.DataFrame, assign: pd.DataFrame, day_type: str = "weekday",
                 height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_hline(y=1, line_dash="dot", line_color=MUTED, line_width=1)
    sizes = assign["cluster"].value_counts()
    for c, g in cen[cen["day_type"] == day_type].groupby("cluster"):
        g = g.sort_values("hour")
        main = sizes.get(c, 0) == sizes.max()
        color = CONTEXT if main else ORANGE
        short = "All-day plateau" if main else "Evening-rush corridors"
        fig.add_scatter(x=g["hour"], y=g["rel"], mode="lines", line=dict(color=color, width=3), name=short,
                        hovertemplate="%{x} h: %{y:.2f}×<extra>" + c + "</extra>")
        pk = g.loc[g["rel"].idxmax()]
        if main:
            _label(fig, 9.3, g["rel"].max() + 0.17, f"{short} · {sizes[c]} cameras", MUTED)
        else:
            _label(fig, pk["hour"] - 0.5, pk["rel"], f"{short}<br>{sizes[c]} cameras", ORANGE, xanchor="right")
    _hour_axis(fig, 6, 21, 3)
    fig.update_yaxes(title=f"{day_type} traffic vs mean")
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- direction pair (trend -> line)
def direction_fig(dp_site: pd.DataFrame, highlight: int | None = None, height: int = 330,
                  hours=(6, 18), labels: dict | None = None) -> go.Figure:
    """dp_site = direction_pairs rows of one site (camera_id, hour, rel, approach)."""
    fig = go.Figure()
    fig.add_vrect(x0=7, x1=9, fillcolor="#efede6", line_width=0, layer="below")
    fig.add_hline(y=1, line_dash="dot", line_color=MUTED, line_width=1)
    d = dp_site[dp_site["hour"].between(*hours)]
    cams = list(d["camera_id"].unique())
    highlight = highlight if highlight in cams else cams[0]
    for i, cam in enumerate(sorted(cams, key=lambda c: c == highlight)):
        g = d[d["camera_id"] == cam].sort_values("hour")
        color = ORANGE if cam == highlight else BLUE
        fig.add_scatter(x=g["hour"], y=g["rel"], mode="lines", line=dict(color=color, width=3),
                        hovertemplate="%{x} h: %{y:.2f}×<extra>camera " + str(cam) + "</extra>")
        pk = g.loc[g["rel"].idxmax()]
        app = str(g["approach"].iloc[0])
        app = app if len(app) < 38 else app[:36] + "…"
        _label(fig, pk["hour"] + 0.3, pk["rel"] + 0.06, (labels or {}).get(cam, f"camera {cam}"), color, yanchor="bottom")
    fig.add_annotation(x=8, y=0.02, yref="paper", text="07–09 h", showarrow=False,
                       font=dict(color=MUTED, size=11), yanchor="bottom")
    _hour_axis(fig, hours[0], hours[1], 3)
    fig.update_yaxes(title="weekday traffic vs mean")
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- weekend (comparison -> bars)
def weekend_fig(ww: pd.DataFrame, names: dict | None = None, height: int = 320) -> go.Figure:
    """ww = patterns.weekday_weekend(slots) with camera_id, weekend_vs_weekday."""
    w = ww.sort_values("weekend_vs_weekday").reset_index(drop=True)
    v = w["weekend_vs_weekday"] * 100
    fig = go.Figure(go.Bar(x=w.index, y=v, marker_color=[ORANGE if x > 0 else "#c9d9ee" for x in v],
                           customdata=w["camera_id"], hovertemplate="camera %{customdata}: %{y:+.0f}%<extra></extra>"))
    fig.add_hline(y=0, line_color=INK, line_width=1)
    m = v.mean()
    fig.add_hline(y=m, line_dash="dot", line_color=BLUE, line_width=1.5)
    _label(fig, 1, m - 3, f"average {m:.0f}%", BLUE, yanchor="top")
    for k, (cam, txt) in enumerate((names or {}).items()):
        if cam in set(w["camera_id"]):
            i = int(w.index[w["camera_id"] == cam][0])
            fig.add_annotation(x=i, y=v[i], text=txt, axref="x", ayref="y", ax=len(w) * 0.72,
                               ay=42 - 22 * k, arrowcolor=MUTED, arrowwidth=1, xanchor="right",
                               font=dict(color=ORANGE if k == 0 else INK))
    fig.update_xaxes(showticklabels=False, ticks="", title=f"{len(w)} cameras, sorted")
    fig.update_yaxes(title="weekend vs weekday", ticksuffix="%", range=[-90, 55])
    fig.update_layout(height=height, bargap=0.25, showlegend=False)
    return fig


# ---------------------------------------------------------------- rain effect (comparison with CI -> dot plot)
RAIN_NAMES = {"occupancy": "Road occupancy", "pcu": "Load (PCU)", "n_vehicle": "Vehicle count",
              "moto_share": "Motorbike share (pp)"}


def rain_ci_fig(re_: pd.DataFrame, height: int = 300) -> go.Figure:
    """Forest plot: estimated change in rain vs matched dry slots, with 95% bootstrap CI."""
    order = ["occupancy", "pcu", "n_vehicle", "moto_share"]
    fig = go.Figure()
    fig.add_vline(x=0, line_color=INK, line_width=1)
    for thr, color, off, name in [(0.5, CONTEXT, 0.19, "≥ 0.5 mm/h"), (2.0, BLUE, -0.19, "≥ 2 mm/h")]:
        r = re_[re_["threshold_mm"] == thr].set_index("metric").reindex(order)
        y = np.arange(len(order))[::-1] + off
        fig.add_scatter(x=r["change"] * 100, y=y, mode="markers", name=name,
                        marker=dict(color=color, size=11, symbol="circle"),
                        error_x=dict(type="data", symmetric=False, array=(r["ci_high"] - r["change"]) * 100,
                                     arrayminus=(r["change"] - r["ci_low"]) * 100, color=color, thickness=2, width=0),
                        hovertemplate="%{x:+.1f}<extra>" + name + "</extra>")
        _label(fig, float(r["ci_high"].iloc[0]) * 100 + 0.3, y[0], name, color if thr == 2 else MUTED)
    fig.update_yaxes(tickvals=np.arange(len(order))[::-1], ticktext=[RAIN_NAMES[m] for m in order],
                     showgrid=False, range=[-0.6, len(order) - 0.4])
    fig.update_xaxes(title="change in % (95% CI)", ticksuffix="", zeroline=False,
                     showgrid=True, gridcolor=GRID)
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- jams vs rain (relationship -> scatter)
def jams_per_day(slots: pd.DataFrame, anomalies: pd.DataFrame) -> pd.DataFrame:
    o = slots[slots["observed"]]
    per = anomalies.groupby(anomalies["slot_ts"].dt.date).size() / o.groupby(o["slot_ts"].dt.date).size() * 1000
    wx = slots.drop_duplicates(["grid_id", "wx_time"])
    rain = wx.groupby(wx["wx_time"].dt.date)["precipitation"].sum() / wx["grid_id"].nunique()
    d = pd.DataFrame({"jams": per, "rain": rain}).reset_index(names="day")
    d["label"] = pd.to_datetime(d["day"]).dt.strftime("%a %d")
    return d


def jams_scatter_fig(d: pd.DataFrame, height: int = 320) -> go.Figure:
    r = d[["jams", "rain"]].corr().iloc[0, 1]
    b, a = np.polyfit(d["rain"], d["jams"], 1)
    xs = np.array([0, d["rain"].max() * 1.08])
    fig = go.Figure()
    fig.add_scatter(x=xs, y=a + b * xs, mode="lines", line=dict(color=CONTEXT, dash="dash", width=1.5),
                    hoverinfo="skip")
    top = d["jams"].idxmax()
    fig.add_scatter(x=d["rain"], y=d["jams"], mode="markers+text", text=d["label"],
                    textposition=[{"Sat": "middle left", "Wed": "top center", "Sun": "bottom center"}.get(lab[:3], "middle right")
                                  for lab in d["label"]],
                    marker=dict(size=13, color=[ORANGE if i == top else BLUE for i in d.index]),
                    textfont=dict(color=INK), hovertemplate="%{text}: %{x:.1f} mm, %{y:.1f}<extra></extra>")
    fig.add_annotation(x=0.02, y=0.98, xref="paper", yref="paper", text=f"r = {r:.2f}  (n = {len(d)} days)",
                       showarrow=False, xanchor="left", yanchor="top", font=dict(color=MUTED))
    fig.update_xaxes(title="rain that day (mm)", range=[0, d["rain"].max() * 1.12], showgrid=False)
    fig.update_yaxes(title="jams per 1,000 slots", range=[0, d["jams"].max() * 1.2])
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- detector check (pattern -> heatmap)
def detector_fig(ev: pd.DataFrame, height: int = 260) -> go.Figure:
    lights = [c for c in ["day", "twilight", "night"] if c in set(ev["light"])]
    classes = ["car", "motorcycle"]
    piv = ev.pivot(index="class", columns="light", values="recall_proxy").reindex(index=classes, columns=lights)
    n = ev[ev["class"] == "car"].set_index("light")["n_images"].reindex(lights)
    z = piv.clip(upper=1.0).values
    fig = go.Figure(go.Heatmap(z=z, x=[f"{l} ({int(k)})" for l, k in zip(lights, n)],
                               y=["cars", "motorbikes"], zmin=0, zmax=1,
                               colorscale=[[0, "#fcfcfb"], [1, BLUE]], showscale=False,
                               text=[[f"{v:.0%}" for v in row] for row in piv.values], texttemplate="%{text}",
                               textfont=dict(size=15), xgap=3, ygap=3,
                               hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showline=False, ticks="", tickangle=0)
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- vehicle mix (composition -> stacked bar)
def mix_fig(mix: pd.DataFrame, height: int = 200) -> go.Figure:
    """mix = validation.corrected_mix(): index class, detected_share, corrected_share."""
    fig = go.Figure()
    names = {"car": "cars", "motorcycle": "motorbikes", "heavy": "bus / truck"}
    for cls, color in [("car", BLUE), ("motorcycle", ORANGE), ("heavy", CONTEXT)]:
        if cls not in mix.index:
            continue
        v = mix.loc[cls, ["corrected_share", "detected_share"]].values * 100
        fig.add_bar(y=["corrected", "detected"], x=v, orientation="h", marker_color=color, name=names[cls],
                    text=[f"{x:.0f}%" if x >= 9 else "" for x in v], textangle=0,
                    textposition="inside", insidetextanchor="middle", textfont=dict(color="white"),
                    marker_line=dict(color="white", width=2), hovertemplate="%{x:.0f}%<extra>" + names[cls] + "</extra>")
    for k, (txt, color) in enumerate([("cars", BLUE), ("motorbikes", ORANGE), ("bus / truck", MUTED)]):
        fig.add_annotation(x=[0, 30, 66][k], y=1.0, xref="x", yref="paper", text=f"<b>■ {txt}</b>",
                           showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=color))
    fig.update_layout(barmode="stack", height=height, bargap=0.3, margin=dict(t=30), showlegend=False)
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- model comparison (comparison -> dot plot)
FRAMING_NAMES = {"planner": "Plan ahead<br>(calendar, weather, place)", "nowcast": "Nowcast<br>(+ last hour)",
                 "unseen_camera": "Unseen camera<br>(20% held out)"}


def models_fig(mr: pd.DataFrame, height: int = 300) -> go.Figure:
    fs = [f for f in FRAMING_NAMES if f in set(mr["feature_set"])]
    fig = go.Figure()
    for i, f in enumerate(fs[::-1]):
        g = mr[mr["feature_set"] == f]
        base = g[g["model"].str.startswith("Baseline")]
        mods = g[~g["model"].str.startswith("Baseline")]
        best = mods.loc[mods["cv_f1_macro"].idxmax()]
        fig.add_shape(type="line", x0=base["test_f1_macro"].iloc[0], x1=best["test_f1_macro"], y0=i, y1=i,
                      line=dict(color=GRID, width=6))
        fig.add_scatter(x=mods["test_f1_macro"], y=[i] * len(mods), mode="markers",
                        marker=dict(color=CONTEXT, size=10), text=mods["model"],
                        hovertemplate="%{text}: %{x:.3f}<extra></extra>")
        fig.add_scatter(x=base["test_f1_macro"], y=[i], mode="markers+text", text=["baseline"],
                        textposition="bottom center", marker=dict(color=INK, size=11, symbol="x-thin",
                                                                  line=dict(width=2, color=INK)),
                        textfont=dict(color=MUTED, size=11), hoverinfo="skip")
        name = best["model"].replace("RandomForest", "Random Forest").replace("DecisionTree", "Decision Tree")
        fig.add_scatter(x=[best["test_f1_macro"]], y=[i], mode="markers+text",
                        text=[f"<b>{best['test_f1_macro']:.2f}</b> {name}"], textposition="middle right",
                        marker=dict(color=BLUE, size=15), textfont=dict(color=BLUE), hoverinfo="skip")
    fig.update_yaxes(tickvals=list(range(len(fs))), ticktext=[FRAMING_NAMES[f] for f in fs[::-1]],
                     showgrid=False, range=[-0.6, len(fs) - 0.4])
    fig.update_xaxes(title="macro F1, test day", range=[0.1, 0.72],
                     showgrid=True, gridcolor=GRID)
    fig.update_layout(height=height, showlegend=False)
    return fig


# ---------------------------------------------------------------- where the cameras are (location -> map)
def camera_map_fig(ctx: pd.DataFrame, assign: pd.DataFrame | None = None, pois: pd.DataFrame | None = None,
                   height: int = 420) -> go.Figure:
    """Tile-free map: OSM points of interest as a faint backdrop, cameras on top."""
    fig = go.Figure()
    lat0 = ctx["latitude"].mean()
    pad = 0.02
    lo = (ctx["longitude"].min() - pad, ctx["longitude"].max() + pad)
    la = (ctx["latitude"].min() - pad, ctx["latitude"].max() + pad)
    if pois is not None and {"lat", "lon"} <= set(pois.columns):
        p = pois[pois["lon"].between(*lo) & pois["lat"].between(*la)]
        fig.add_scatter(x=p["lon"], y=p["lat"], mode="markers", marker=dict(color="#e2dfd6", size=2.5),
                          hoverinfo="skip")
    m = ctx.merge(assign, on="camera_id", how="left") if assign is not None else ctx.assign(cluster="")
    sizes = m["cluster"].value_counts()
    for c, g in m.groupby("cluster"):
        main = sizes[c] == sizes.max()
        fig.add_scatter(x=g["longitude"], y=g["latitude"], mode="markers", text=g.get("label", g["camera_id"]),
                        marker=dict(color=BLUE if main else ORANGE, size=8 if main else 12, opacity=0.95),
                        hovertemplate="%{text}<extra></extra>")
    fig.update_xaxes(visible=False, range=lo)
    fig.update_yaxes(visible=False, range=la, scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat0)))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig
