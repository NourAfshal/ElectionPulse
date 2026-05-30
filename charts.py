from __future__ import annotations

import math
import random
from typing import Any

import plotly.graph_objects as go

# ── Shared theme ──────────────────────────────────────────────────────────────
CHART_FONT = dict(
    family="'DM Sans', 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif",
    size=12,
    color="#334155",
)
HOVER_LABEL = dict(
    bgcolor="#1e293b",
    font=dict(size=12, color="#f1f5f9"),
    bordercolor="rgba(148,163,184,0.5)",
    align="left",
)
PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "displaylogo":    False,
    "responsive":     True,
    "scrollZoom":     False,
    "doubleClick":    False,
}

TIER_COLORS: dict[str, str] = {
    "mega":  "#7c3aed",
    "macro": "#0284c7",
    "micro": "#0d9488",
    "nano":  "#64748b",
}
TIER_SIZES: dict[str, float] = {
    "mega": 22.0, "macro": 16.0, "micro": 11.0, "nano": 7.5,
}


# ─────────────────────────────────────────────────────────────────────────────
# Layout helper
# ─────────────────────────────────────────────────────────────────────────────

def _spring_layout(
    node_ids: list[str],
    edges: list[tuple[str, str]],
    iterations: int = 70,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = random.Random(seed)
    pos = {nid: (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)) for nid in node_ids}
    id_set = set(node_ids)
    pairs  = [(u, v) for u, v in edges if u in id_set and v in id_set]
    k = 0.85 / math.sqrt(max(len(node_ids), 1))

    for _ in range(iterations):
        disp = {nid: [0.0, 0.0] for nid in node_ids}
        for i, a in enumerate(node_ids):
            for b in node_ids[i + 1:]:
                dx = pos[a][0] - pos[b][0]
                dy = pos[a][1] - pos[b][1]
                dist = math.hypot(dx, dy) + 1e-6
                rep  = k * k / dist
                fx, fy = dx / dist * rep, dy / dist * rep
                disp[a][0] += fx;  disp[a][1] += fy
                disp[b][0] -= fx;  disp[b][1] -= fy
        for u, v in pairs:
            dx = pos[v][0] - pos[u][0]
            dy = pos[v][1] - pos[u][1]
            dist = math.hypot(dx, dy) + 1e-6
            att  = dist * dist / k
            fx, fy = dx / dist * att * 0.04, dy / dist * att * 0.04
            disp[u][0] += fx;  disp[u][1] += fy
            disp[v][0] -= fx;  disp[v][1] -= fy
        for nid in node_ids:
            dx, dy = disp[nid]
            dist = math.hypot(dx, dy) + 1e-6
            pos[nid] = (
                max(-1.2, min(1.2, pos[nid][0] + dx / dist * min(dist, 0.12))),
                max(-1.2, min(1.2, pos[nid][1] + dy / dist * min(dist, 0.12))),
            )
    return pos


def _radar_color(record: dict[str, Any]) -> str:
    p = float(record["prediction"]["probability"])
    if 0.4 <= p <= 0.6:
        return "#ca8a04"
    return "#be123c" if int(record["label"]) == 1 else "#0369a1"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Propagation graph
# ─────────────────────────────────────────────────────────────────────────────

def fig_cascade(graph: dict[str, Any]) -> go.Figure:
    """D3 renders this in the template; this Plotly version is for the API."""
    EDGE_COL = "rgba(148,163,184,0.35)"
    nodes    = graph["nodes"]
    links    = graph["links"]
    node_ids = [n["id"] for n in nodes]
    edges    = [(str(e["source"]), str(e["target"])) for e in links]
    pos      = _spring_layout(node_ids, edges)

    src_id = next((n["id"] for n in nodes if n.get("is_source")), node_ids[0])
    ox, oy = pos[src_id]
    pos    = {nid: (pos[nid][0] - ox, pos[nid][1] - oy) for nid in pos}

    ex, ey = [], []
    for u, v in edges:
        x0, y0 = pos[u]; x1, y1 = pos[v]
        ex += [x0, x1, None]; ey += [y0, y1, None]

    traces: list[Any] = [go.Scatter(
        x=ex, y=ey, mode="lines",
        line=dict(color=EDGE_COL, width=0.8),
        hoverinfo="skip", showlegend=False,
    )]

    src_node = next(n for n in nodes if n.get("is_source"))
    sx, sy   = pos[src_node["id"]]
    traces.append(go.Scatter(
        x=[sx], y=[sy], mode="markers", name="Source",
        marker=dict(size=28, color="#1e1b4b", symbol="star",
                    line=dict(color="#a5b4fc", width=2.5)),
        customdata=[
            f"<b>Source post</b><br>{int(src_node['followers']):,} followers"
            f"<br>Bot score: {src_node.get('bot_score', 0):.2f}"
            f"<br>Reach ×{src_node.get('reach_multiplier', 1):.1f}"
        ],
        hovertemplate="%{customdata}<extra></extra>",
    ))

    for tier in ("mega", "macro", "micro", "nano"):
        grp = [n for n in nodes if not n.get("is_source") and n.get("influence_tier") == tier]
        if not grp:
            continue
        xs    = [pos[n["id"]][0] for n in grp]
        ys    = [pos[n["id"]][1] for n in grp]
        sizes = [max(6.0, TIER_SIZES[tier] * float(n.get("reach_multiplier", 1)) ** 0.4) for n in grp]
        cd    = [
            f"<b>{tier.capitalize()}</b><br>{int(n['followers']):,} followers"
            f"<br>Bot: {n.get('bot_score', 0):.2f}  Reach ×{n.get('reach_multiplier', 1):.1f}"
            f"<br>Sentiment: {n.get('sentiment', 0):+.2f}"
            for n in grp
        ]
        traces.append(go.Scatter(
            x=xs, y=ys, mode="markers",
            name=f"{tier.capitalize()} ({len(grp)})",
            marker=dict(size=sizes, color=TIER_COLORS[tier], opacity=0.88,
                        line=dict(width=1.2, color="#ffffff")),
            customdata=cd,
            hovertemplate="%{customdata}<extra></extra>",
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=4, r=4, t=4, b=72),
        xaxis=dict(visible=False, range=[-1.3, 1.3], fixedrange=False),
        yaxis=dict(visible=False, range=[-1.3, 1.3], scaleanchor="x", scaleratio=1),
        plot_bgcolor="#f1f5f9", paper_bgcolor="rgba(0,0,0,0)",
        height=420, dragmode="pan", hovermode="closest",
        legend=dict(orientation="h", yanchor="top", y=-0.06,
                    xanchor="center", x=0.5,
                    font=dict(size=10, color="#475569"),
                    itemclick=False, itemdoubleclick=False),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Emotion radar  — 7 real dimensions from the dataset
# ─────────────────────────────────────────────────────────────────────────────

def fig_radar(record: dict[str, Any]) -> go.Figure:
    em   = record["emotion"]
    # include neutral for clarity / completeness
    keys = ["anger", "fear", "joy", "sadness", "surprise", "disgust", "neutral"]
    theta = [k.capitalize() for k in keys] + [keys[0].capitalize()]
    r     = [float(em.get(k, 0)) for k in keys] + [float(em.get(keys[0], 0))]
    col   = _radar_color(record)
    axis_cols = {
        "anger":    "#ef4444",
        "fear":     "#8b5cf6",
        "joy":      "#f59e0b",
        "sadness":  "#3b82f6",
        "surprise": "#22c55e",
        "disgust":  "#14b8a6",
        "neutral":  "#94a3b8",
    }
    marker_cols = [axis_cols[k] for k in keys] + [axis_cols[keys[0]]]

    fig = go.Figure()
    for frac, alpha in [(0.33, 0.08), (0.66, 0.06), (1.0, 0.03)]:
        fig.add_trace(go.Scatterpolar(
            r=[frac] * len(theta), theta=theta, fill="toself",
            fillcolor=f"rgba(148,163,184,{alpha})",
            line=dict(color=f"rgba(148,163,184,{alpha * 3.5:.2f})", width=1),
            hoverinfo="skip", showlegend=False,
        ))
    fig.add_trace(go.Scatterpolar(
        r=r, theta=theta, fill="toself",
        fillcolor=col, opacity=0.48,
        line=dict(color=col, width=4.0),
        marker=dict(size=11, color=marker_cols, line=dict(color="#fff", width=1.7)),
        hovertemplate="<b>%{theta}</b><br>%{r:.3f}<extra></extra>",
    ))
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1],
                            tickmode="linear", tick0=0, dtick=0.25,
                            gridcolor="rgba(226,232,240,0.9)",
                            linecolor="#cbd5e1",
                            tickfont=dict(size=10, color="#64748b")),
            angularaxis=dict(linecolor="#e2e8f0",
                             gridcolor="rgba(241,245,249,0.8)",
                             tickfont=dict(size=11, color="#475569")),
            bgcolor="#ffffff",
        ),
        margin=dict(l=44, r=44, t=16, b=16),
        paper_bgcolor="rgba(0,0,0,0)", height=340, showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Temporal volume
# ─────────────────────────────────────────────────────────────────────────────

def fig_temporal(temporal: dict[str, Any]) -> go.Figure:
    tl     = temporal["timeline"]
    hours  = [int(x["hour"])  for x in tl]
    counts = [int(x["count"]) for x in tl]
    peak_h = hours[counts.index(max(counts))]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours, y=counts, mode="lines",
        line=dict(color="#0f766e", width=2.2, shape="spline"),
        fill="tozeroy", fillcolor="rgba(13,148,136,0.12)",
        hovertemplate="Hour %{x}<br>%{y:,} interactions<extra></extra>",
    ))
    fig.add_vline(x=peak_h, line=dict(color="#f59e0b", dash="dot", width=1.5))
    fig.add_annotation(
        x=peak_h, y=max(counts),
        text=f"Peak h{peak_h}", showarrow=True, arrowhead=2,
        font=dict(size=10, color="#92400e"), arrowcolor="#f59e0b",
        bgcolor="rgba(254,243,199,0.85)", bordercolor="#fcd34d",
        borderwidth=1, borderpad=3, ax=30, ay=-28,
    )
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=48, r=16, t=24, b=40),
        xaxis_title="Hours after post", yaxis_title="Interactions",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fafafa",
        height=240, hovermode="x unified",
        xaxis=dict(gridcolor="#e2e8f0", zeroline=False,
                   showspikes=True, spikecolor="#cbd5e1",
                   spikethickness=1, spikedash="dot"),
        yaxis=dict(gridcolor="#f1f5f9", zeroline=False),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Credibility — real engagement + derived network metrics
# ─────────────────────────────────────────────────────────────────────────────

def fig_credibility(cred: dict[str, Any]) -> go.Figure:
    """
    Clear, readable summary:
      - Engagement totals only (log-scaled bars for readability)
    """
    # ── engagement panel ──────────────────────────────────────────────────────
    pairs = [
        ("Views", int(cred.get("views", 0)), "#4f46e5"),
        ("Retweets", int(cred.get("retweets", 0)), "#0d9488"),
        ("Replies", int(cred.get("replies", 0)), "#0369a1"),
        ("Likes", int(cred.get("likes", 0)), "#db2777"),
    ]
    quotes_val = int(cred.get("quotes", 0))
    if quotes_val > 0:
        pairs.append(("Quotes", quotes_val, "#d97706"))

    eng_labels = [p[0] for p in pairs]
    eng_raw = [p[1] for p in pairs]
    eng_colors = [p[2] for p in pairs]
    fig = go.Figure(go.Bar(
        y=eng_labels, x=[math.log1p(v) for v in eng_raw], orientation="h",
        marker=dict(color=eng_colors, opacity=0.9, line=dict(width=0)),
        customdata=eng_raw,
        hovertemplate="<b>%{y}</b>: %{customdata:,}<extra></extra>",
    ))

    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=8, r=8, t=10, b=10),
        height=220,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fafafa",
        xaxis=dict(title="Engagement (log scale)", gridcolor="#e2e8f0", zeroline=False),
        yaxis=dict(autorange="reversed", tickfont=dict(size=10)),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Bot-score density violin by influence tier
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# 6. Risk gauge
# ─────────────────────────────────────────────────────────────────────────────

def fig_gauge(probability: float) -> go.Figure:
    val = float(probability) * 100
    if probability > 0.65:
        verdict, vcol = "Likely misinformation", "#b91c1c"
    elif probability < 0.35:
        verdict, vcol = "Likely credible", "#15803d"
    else:
        verdict, vcol = "Unclear / borderline", "#a16207"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        number=dict(suffix="%", font=dict(size=32, color=vcol)),
        title=dict(text="Misinformation risk", font=dict(size=12, color="#64748b")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#94a3b8", tickfont=dict(size=10)),
            bar=dict(color=vcol, thickness=0.3, line=dict(width=0)),
            bgcolor="#e2e8f0", borderwidth=0,
            steps=[
                dict(range=[0, 35],  color="rgba(21,128,61,0.12)"),
                dict(range=[35, 65], color="rgba(161,98,7,0.1)"),
                dict(range=[65, 100],color="rgba(185,28,28,0.12)"),
            ],
            threshold=dict(line=dict(color="#334155", width=2),
                           thickness=0.8, value=val),
        ),
    ))
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=24, r=24, t=40, b=44),
        height=260, paper_bgcolor="rgba(0,0,0,0)",
        annotations=[dict(
            text=f"<span style='color:{vcol};font-weight:600;font-size:13px'>{verdict}</span>",
            xref="paper", yref="paper", x=0.5, y=0.02, showarrow=False,
        )],
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. SHAP-style attribution
# ─────────────────────────────────────────────────────────────────────────────

SHAP_LABELS: dict[str, str] = {
    "anger":             "Anger",
    "fear":              "Fear",
    "joy":               "Joy",
    "sadness":           "Sadness",
    "disgust":           "Disgust",
    "surprise":          "Surprise",
    "views_log":         "Views (log)",
    "retweets_log":      "Retweets (log)",
    "replies_log":       "Replies (log)",
    "likes_log":         "Likes (log)",
    "followers_log":     "Followers (log)",
    "burst_score":       "Burst Score",
    "lifespan_min":      "Cascade Lifespan",
}


def fig_shap(shap: dict[str, Any]) -> go.Figure:
    items = [(k, float(shap.get(k, 0.0))) for k in SHAP_LABELS]
    items = [(k, max(v, 0.0)) for k, v in items]
    # Mirror credibility behavior: don't render empty contribution dimensions.
    items = [(k, v) for k, v in items if v > 0]
    if not items:
        items = [("burst_score", 1.0)]
    items.sort(key=lambda t: t[1], reverse=True)
    labels = [SHAP_LABELS[k] for k, _ in items]
    values = [v for _, v in items]
    colors = ["#9f1239" for _ in values]

    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker=dict(color=colors, opacity=0.88, line=dict(width=0)),
        hovertemplate="%{y}<br>%{x:.2%}<extra></extra>",
    ))
    max_val = max(values) if values else 1.0
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL, dragmode=False,
        margin=dict(l=8, r=12, t=8, b=8),
        xaxis=dict(range=[0, max_val * 1.08 if max_val > 0 else 1],
                   tickformat=".0%",
                   fixedrange=True, zeroline=True,
                   zerolinewidth=1, zerolinecolor="#e2e8f0",
                   gridcolor="#f1f5f9"),
        yaxis=dict(autorange="reversed", tickfont=dict(size=11),
                   fixedrange=True, automargin=True),
        height=max(280, 28 + len(labels) * 24),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fafafa",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 8. Tier breakdown stacked bar
# ─────────────────────────────────────────────────────────────────────────────

def fig_tier_breakdown(graph: dict[str, Any]) -> go.Figure:
    tier_order  = ["mega", "macro", "micro", "nano"]
    tier_labels = ["Mega", "Macro", "Micro", "Nano"]
    nodes  = [n for n in graph["nodes"] if not n.get("is_source")]
    total  = max(len(nodes), 1)
    counts = {t: sum(1 for n in nodes if n.get("influence_tier") == t) for t in tier_order}

    fig = go.Figure()
    for tier, label in zip(tier_order, tier_labels):
        pct = counts[tier] / total * 100
        fig.add_trace(go.Bar(
            x=[pct], y=["Cascade"], name=f"{label} ({counts[tier]})",
            orientation="h",
            marker=dict(color=TIER_COLORS[tier], line=dict(width=0)),
            hovertemplate=f"<b>{label}</b><br>{counts[tier]} nodes ({pct:.1f}%)<extra></extra>",
            text=f"{label}<br>{pct:.0f}%" if pct > 5 else "",
            textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#ffffff", size=10),
        ))
    fig.update_layout(
        barmode="stack", font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=8, r=8, t=8, b=8),
        xaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="#e2e8f0"),
        yaxis=dict(showticklabels=False),
        height=110, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fafafa",
        legend=dict(orientation="h", yanchor="top", y=-0.15,
                    xanchor="center", x=0.5,
                    font=dict(size=10), itemclick=False),
    )
    return fig



# ─────────────────────────────────────────────────────────────────────────────
# 3. Temporal volume (legacy — per-post cascade shape for Behavior/Model panels)
# ─────────────────────────────────────────────────────────────────────────────

def fig_temporal(temporal: dict[str, Any]) -> go.Figure:
    tl     = temporal["timeline"]
    hours  = [int(x["hour"])  for x in tl]
    counts = [int(x["count"]) for x in tl]
    peak_h = hours[counts.index(max(counts))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours, y=counts, mode="lines",
        line=dict(color="#0f766e", width=2.2, shape="spline"),
        fill="tozeroy", fillcolor="rgba(13,148,136,0.12)",
        hovertemplate="Hour %{x}<br>%{y:,} interactions<extra></extra>",
    ))
    fig.add_vline(x=peak_h, line=dict(color="#f59e0b", dash="dot", width=1.5))
    fig.add_annotation(x=peak_h, y=max(counts), text=f"Peak h{peak_h}",
        showarrow=True, arrowhead=2, font=dict(size=10, color="#92400e"),
        arrowcolor="#f59e0b", bgcolor="rgba(254,243,199,0.85)",
        bordercolor="#fcd34d", borderwidth=1, borderpad=3, ax=30, ay=-28)
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL, dragmode=False,
        margin=dict(l=48, r=16, t=24, b=40),
        xaxis_title="Hours after post", yaxis_title="Interactions",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fafafa",
        height=240, hovermode="x unified",
        xaxis=dict(gridcolor="#e2e8f0", zeroline=False,
                   showspikes=True, spikecolor="#cbd5e1", spikethickness=1, spikedash="dot"),
        yaxis=dict(gridcolor="#f1f5f9", zeroline=False),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Emotional Consensus Gap figures
# ─────────────────────────────────────────────────────────────────────────────

_ECG_EMO_COLORS: dict[str, str] = {
    "anger":   "#ef4444",
    "fear":    "#8b5cf6",
    "joy":     "#f59e0b",
    "sadness": "#3b82f6",
    "surprise":"#22c55e",
    "disgust": "#14b8a6",
    "neutral": "#94a3b8",
}


def fig_ecg_scatter(payload: dict[str, Any]) -> go.Figure:
    pts      = payload.get("points", [])
    avg_gap  = float(payload.get("avg_gap_magnitude", 0))
    high_thr = float(payload.get("high_gap_threshold", avg_gap * 1.5))

    by_emo: dict[str, list] = {}
    for p in pts:
        e = p.get("dominant_gap_emotion", "neutral")
        by_emo.setdefault(e, []).append(p)

    fig = go.Figure()
    for emo, group in by_emo.items():
        fig.add_trace(go.Scattergl(
            x=[p["gap_magnitude"] for p in group],
            y=[p["probability"]   for p in group],
            mode="markers",
            name=emo.title(),
            marker=dict(
                color=_ECG_EMO_COLORS.get(emo, "#94a3b8"),
                size=7,
                opacity=0.72,
                line=dict(width=0.4, color="rgba(255,255,255,0.25)"),
            ),
            customdata=[
                [p["post_id"], p["text_preview"], p["claim_type"],
                 p["gap_direction"], p["peer_count"], p["community_source"]]
                for p in group
            ],
            hovertemplate=(
                "<b>Gap:</b> %{x:.3f} · <b>Prob:</b> %{y:.2f}<br>"
                "<b>Direction:</b> %{customdata[3]}<br>"
                "<b>Peers:</b> %{customdata[4]} · <b>Source:</b> %{customdata[5]}<br>"
                "<i>%{customdata[1]}</i><extra>%{customdata[2]}</extra>"
            ),
        ))

    fig.add_vline(x=avg_gap,  line=dict(color="#94a3b8", dash="dash", width=1.2))
    fig.add_vline(x=high_thr, line=dict(color="#f59e0b", dash="dot",  width=1.2))
    fig.add_hline(y=0.5,      line=dict(color="#64748b", dash="dot",  width=1.0))

    qa = dict(font=dict(size=9, color="#94a3b8"), showarrow=False, xref="paper", yref="paper")
    fig.add_annotation(x=0.02, y=0.97, text="Low Gap · High Risk",  xanchor="left",  yanchor="top",    **qa)
    fig.add_annotation(x=0.98, y=0.97, text="High Gap · High Risk", xanchor="right", yanchor="top",    **qa)
    fig.add_annotation(x=0.02, y=0.03, text="Low Gap · Low Risk",   xanchor="left",  yanchor="bottom", **qa)
    fig.add_annotation(x=0.98, y=0.03, text="High Gap · Low Risk",  xanchor="right", yanchor="bottom", **qa)

    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=56, r=24, t=32, b=64),
        xaxis_title="Gap Magnitude (L2)", yaxis_title="Misinformation Probability",
        xaxis=dict(gridcolor="#e2e8f0", zeroline=False, tickfont=dict(size=11)),
        yaxis=dict(gridcolor="#e2e8f0", zeroline=False, range=[0, 1.05], tickfont=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        autosize=True, height=520, dragmode="pan",
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5,
                    font=dict(size=11), itemclick="toggleothers"),
    )
    return fig


def fig_ecg_radar(point: dict[str, Any]) -> go.Figure:
    emo_keys = list(point.get("source_emotion", {}).keys())
    src_vals = [point["source_emotion"].get(k, 0) for k in emo_keys]
    com_vals = [point["community_emotion"].get(k, 0) for k in emo_keys]
    labels   = [k.title() for k in emo_keys]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=src_vals + [src_vals[0]], theta=labels + [labels[0]],
        fill="toself", name="Post emotion",
        line=dict(color="#0284c7", width=2.5),
        fillcolor="rgba(2,132,199,0.18)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=com_vals + [com_vals[0]], theta=labels + [labels[0]],
        fill="toself", name="Community emotion",
        line=dict(color="#dc2626", width=2.5),
        fillcolor="rgba(220,38,38,0.14)",
    ))
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        polar=dict(
            bgcolor="#f8fafc",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#cbd5e1",
                            tickfont=dict(size=10, color="#475569")),
            angularaxis=dict(gridcolor="#cbd5e1", tickfont=dict(size=12, color="#334155")),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        height=280,
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5,
                    font=dict(size=10)),
        margin=dict(l=32, r=32, t=24, b=48),
    )
    return fig


def fig_ecg_bar(point: dict[str, Any]) -> go.Figure:
    gap      = point.get("gap", {})
    emo_keys = list(gap.keys())
    vals     = [gap[k] for k in emo_keys]
    colors   = ["#dc2626" if v >= 0 else "#0284c7" for v in vals]

    fig = go.Figure(go.Bar(
        x=vals,
        y=[k.title() for k in emo_keys],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="<b>%{y}</b>: %{x:+.4f}<extra></extra>",
        text=[f"{v:+.3f}" for v in vals],
        textposition="outside",
        textfont=dict(size=10),
    ))
    fig.add_vline(x=0, line=dict(color="#94a3b8", width=1.5))
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        margin=dict(l=80, r=56, t=24, b=40),
        xaxis=dict(title="Gap (community − post)", gridcolor="#e2e8f0", zeroline=False,
                   tickfont=dict(size=11)),
        yaxis=dict(gridcolor="#e2e8f0", tickfont=dict(size=12)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        height=280,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Community Infection Forecast figure
# ─────────────────────────────────────────────────────────────────────────────

_CIF_TIERS = ["nano", "micro", "macro", "mega"]

_CIF_TIER_COLORS: dict[str, str] = {
    "mega":  "#7c3aed",
    "macro": "#0284c7",
    "micro": "#0d9488",
    "nano":  "#64748b",
}

# Diamond layout: nano=left, micro=bottom, macro=top, mega=right
_CIF_POS: dict[str, tuple[float, float]] = {
    "nano":  (-1.4,  0.0),
    "micro": ( 0.0, -1.1),
    "macro": ( 0.0,  1.1),
    "mega":  ( 1.4,  0.0),
}

_CIF_STATE_FILL:    dict[str, str | None] = {
    "active":   None,       # uses tier colour
    "likely":   "#f59e0b",
    "possible": "#fde68a",
    "safe":     "#f1f5f9",
}
_CIF_STATE_BORDER: dict[str, str]   = {"active": "#ffffff", "likely": "#dc2626", "possible": "#ca8a04", "safe": "#cbd5e1"}
_CIF_STATE_BW:     dict[str, float] = {"active": 3.5,       "likely": 3.0,       "possible": 2.0,       "safe": 1.5}
_CIF_STATE_SIZE:   dict[str, int]   = {"active": 56,        "likely": 48,        "possible": 42,        "safe": 36}
_CIF_STATE_TC:     dict[str, str]   = {"active": "#ffffff",  "likely": "#1e293b", "possible": "#78350f",  "safe": "#94a3b8"}


def fig_infection_forecast(forecast: dict[str, Any]) -> go.Figure:
    states = forecast.get("states",    {t: "safe" for t in _CIF_TIERS})
    gen1   = forecast.get("gen1_dist", {t: 0.0    for t in _CIF_TIERS})
    gen2   = forecast.get("gen2_dist", {t: 0.0    for t in _CIF_TIERS})
    trans  = forecast.get("trans_prob",{})

    fig = go.Figure()

    # ── Directed edges ────────────────────────────────────────────────────────
    for ft in _CIF_TIERS:
        for tt in _CIF_TIERS:
            if ft == tt:
                continue
            p = trans.get(ft, {}).get(tt, 0.0)
            if p < 0.07:
                continue
            x0, y0 = _CIF_POS[ft]
            x1, y1 = _CIF_POS[tt]
            dx, dy = x1 - x0, y1 - y0
            length = max(math.sqrt(dx * dx + dy * dy), 1e-9)
            # Slight perpendicular offset so reverse edges don't overlap
            ox, oy = -dy / length * 0.10, dx / length * 0.10
            mx, my = (x0 + x1) / 2 + ox, (y0 + y1) / 2 + oy
            alpha  = min(0.88, 0.20 + p * 1.1)
            width  = 0.8 + p * 5.5
            fig.add_trace(go.Scatter(
                x=[x0, mx, x1], y=[y0, my, y1],
                mode="lines",
                line=dict(color=f"rgba(100,116,139,{alpha:.2f})", width=width, shape="spline"),
                hoverinfo="skip", showlegend=False,
            ))
            # Arrow at ~75 % along the edge
            ax = x0 + (x1 - x0) * 0.76
            ay = y0 + (y1 - y0) * 0.76
            fig.add_annotation(
                x=ax, y=ay,
                ax=x0 + (x1 - x0) * 0.64, ay=y0 + (y1 - y0) * 0.64,
                xref="x", yref="y", axref="x", ayref="y",
                text="", showarrow=True, arrowhead=2, arrowsize=1.1,
                arrowwidth=max(1.0, width * 0.55),
                arrowcolor=f"rgba(100,116,139,{alpha:.2f})",
            )

    # ── Nodes ─────────────────────────────────────────────────────────────────
    for tier in _CIF_TIERS:
        x, y  = _CIF_POS[tier]
        state = states.get(tier, "safe")
        fill  = _CIF_STATE_FILL[state] or _CIF_TIER_COLORS[tier]
        g1, g2 = gen1.get(tier, 0), gen2.get(tier, 0)
        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode="markers+text",
            marker=dict(
                size=_CIF_STATE_SIZE[state] * 2,
                color=fill,
                line=dict(color=_CIF_STATE_BORDER[state], width=_CIF_STATE_BW[state]),
                symbol="circle",
            ),
            text=[f"<b>{tier.title()}</b>"],
            textposition="middle center",
            textfont=dict(size=13, color=_CIF_STATE_TC[state],
                          family="DM Sans, Segoe UI, system-ui, sans-serif"),
            hovertemplate=(
                f"<b>{tier.title()}</b><br>"
                f"State: <b>{state}</b><br>"
                f"Gen 1 reach: {g1:.1%}<br>"
                f"Gen 2 reach: {g2:.1%}<extra></extra>"
            ),
            showlegend=False,
        ))
        # Gen1 / Gen2 badge positioned away from centre
        badge_y = y - 0.32 if y <= 0 else y + 0.32
        fig.add_annotation(
            x=x, y=badge_y,
            text=f"G1 {g1:.0%} · G2 {g2:.0%}",
            showarrow=False,
            font=dict(size=9, color="#475569"),
            xref="x", yref="y",
            bgcolor="rgba(241,245,249,0.85)",
            bordercolor="#e2e8f0", borderwidth=1, borderpad=2,
        )

    # ── State legend ──────────────────────────────────────────────────────────
    legend_defs = [
        ("Active",   None,       "#ffffff"),
        ("Likely",   "#f59e0b",  "#dc2626"),
        ("Possible", "#fde68a",  "#ca8a04"),
        ("Safe",     "#f1f5f9",  "#cbd5e1"),
    ]
    for i, (lbl, lf, lb) in enumerate(legend_defs):
        lx = -1.55 + i * 0.85
        if lf is None:
            lf = "#0284c7"
        fig.add_trace(go.Scatter(
            x=[lx], y=[-1.72],
            mode="markers+text",
            marker=dict(size=18, color=lf, line=dict(color=lb, width=2)),
            text=[f"  {lbl}"],
            textposition="middle right",
            textfont=dict(size=10, color="#475569"),
            hoverinfo="skip", showlegend=False,
        ))

    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        xaxis=dict(visible=False, range=[-2.1, 2.1]),
        yaxis=dict(visible=False, range=[-2.05, 1.65], scaleanchor="x", scaleratio=1),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        height=440,
        margin=dict(l=16, r=16, t=12, b=12),
        showlegend=False,
    )
    return fig


def fig_anomaly_scatter(
    posts: list[dict[str, Any]],
    flagged_ids: set[str],
) -> go.Figure:
    BG       = "#ffffff"
    GRID     = "#e2e8f0"
    AXIS_COL = "#64748b"

    unflagged = [p for p in posts if p["post_id"] not in flagged_ids]
    flagged   = [p for p in posts if p["post_id"] in     flagged_ids]

    uf_colors = [
        "rgba(220,38,38,0.30)" if p["label"] == 1 else "rgba(100,116,139,0.22)"
        for p in unflagged
    ]
    tr_uf = go.Scattergl(
        x=[p["probability"]     for p in unflagged],
        y=[p["emotion_intensity"] for p in unflagged],
        mode="markers",
        name="Other",
        text=[p["text"][:70]    for p in unflagged],
        marker=dict(size=4, color=uf_colors, symbol="circle"),
        hovertemplate="<b>%{text}</b><br>p=%{x:.3f} · emo=%{y:.3f}<extra>Other</extra>",
        showlegend=False,
    )

    fl_colors = ["#ef4444" if p["label"] == 1 else "#fb923c" for p in flagged]
    fl_custom = [
        [p["post_id"], p["engagement_velocity"], p["emotion_intensity"],
         p["follower_absence"], p["cascade_breadth_ratio"], p["verified_absence"],
         "⚠ Misinformation" if p["label"] == 1 else "Credible",
         p["claim_type"]]
        for p in flagged
    ]
    tr_fl = go.Scattergl(
        x=[p["probability"]      for p in flagged],
        y=[p["emotion_intensity"] for p in flagged],
        mode="markers",
        name="Flagged",
        text=[p["text"][:70]     for p in flagged],
        customdata=fl_custom,
        marker=dict(
            size=10, color=fl_colors, symbol="diamond", opacity=0.92,
            line=dict(color="#ffffff", width=1.2),
        ),
        hovertemplate=(
            "<b>%{text}</b><br>p=%{x:.3f} · %{customdata[6]}<br>"
            "ev=%{customdata[1]:.3f} · ei=%{customdata[2]:.3f}<br>"
            "fa=%{customdata[3]:.3f} · cbr=%{customdata[4]:.3f} · va=%{customdata[5]:.0f}"
            "<extra>Flagged</extra>"
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[tr_uf, tr_fl])
    fig.add_shape(
        type="line", x0=0.5, x1=0.5, y0=0, y1=1, xref="x", yref="paper",
        line=dict(color="rgba(148,163,184,0.40)", width=1, dash="dot"),
    )
    fig.add_annotation(
        x=0.5, y=1, xref="x", yref="paper", text="p = 0.5",
        showarrow=False, yanchor="bottom",
        font=dict(size=9, color=AXIS_COL),
        bgcolor="rgba(241,245,249,0.9)", borderpad=2,
    )
    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        plot_bgcolor=BG, paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=52, r=16, t=20, b=52),
        xaxis=dict(
            title=dict(text="Probability score", font=dict(size=11, color=AXIS_COL)),
            range=[-0.02, 1.02], gridcolor=GRID, zerolinecolor=GRID,
            tickfont=dict(size=10, color=AXIS_COL), showgrid=True,
        ),
        yaxis=dict(
            title=dict(text="Emotion intensity", font=dict(size=11, color=AXIS_COL)),
            range=[-0.02, 1.05], gridcolor=GRID, zerolinecolor=GRID,
            tickfont=dict(size=10, color=AXIS_COL), showgrid=True,
        ),
        showlegend=False,
    )
    return fig


def fig_flow_field(flow: dict[str, Any]) -> go.Figure:
    """
    4×4 tier interaction vector field.

    Background heatmap: net imbalance per cell
      blue  = balanced (≈ equal bi-directional flow)
      green = outward dominance (source tier drives target)
      red   = inward dominance (target tier sends back more)

    Arrow annotations inside each non-empty cell:
      direction: right for ascending-tier flow, left for descending
      width:     proportional to normalized_strength
      color:     mirrors net-imbalance scheme above

    Y-axis reversed → nano tier appears at top (closest to source position).
    """
    tier_order = flow.get("tier_order", ["nano", "micro", "macro", "mega"])
    matrix     = flow.get("flow_matrix",  [[0] * 4 for _ in range(4)])
    vectors    = flow.get("flow_vectors", [])
    total      = max(flow.get("total_edges", 1), 1)
    n          = len(tier_order)

    # ── z-matrix: net imbalance per cell (positive = outward) ────────────────
    z_vals: list[list[int]] = []
    for si in range(n):
        row = []
        for ti in range(n):
            row.append(matrix[si][ti] - matrix[ti][si])
        z_vals.append(row)

    # ── hover text ────────────────────────────────────────────────────────────
    hover_text: list[list[str]] = []
    vmap = {(v["src_idx"], v["tgt_idx"]): v for v in vectors}
    for si, src in enumerate(tier_order):
        row_txt = []
        for ti, tgt in enumerate(tier_order):
            v = vmap.get((si, ti))
            if v and v["count"] > 0:
                pct = round(v["count"] / total * 100, 1)
                row_txt.append(
                    f"<b>{src.capitalize()} → {tgt.capitalize()}</b><br>"
                    f"Edges: {v['count']:,} ({pct}% of cascade)<br>"
                    f"Reverse flow: {v['reverse_count']:,}<br>"
                    f"Net imbalance: {v['net_imbalance']:+d}<br>"
                    f"Norm. strength: {v['normalized_strength']:.3f}<br>"
                    f"Dominance: <b>{v['direction'].capitalize()}</b>"
                )
            else:
                row_txt.append(
                    f"<b>{src.capitalize()} → {tgt.capitalize()}</b><br>"
                    f"No edges in this tier pair"
                )
        hover_text.append(row_txt)

    # ── heatmap background ────────────────────────────────────────────────────
    colorscale = [
        [0.00, "#991b1b"],   # strong inward (deep red)
        [0.30, "#ef4444"],   # mild inward
        [0.50, "#3b82f6"],   # balanced (blue)
        [0.70, "#22c55e"],   # mild outward
        [1.00, "#15803d"],   # strong outward (deep green)
    ]
    heatmap = go.Heatmap(
        z=z_vals,
        x=[t.capitalize() for t in tier_order],
        y=[t.capitalize() for t in tier_order],
        text=hover_text,
        hovertemplate="%{text}<extra></extra>",
        colorscale=colorscale,
        zmid=0,
        showscale=True,
        colorbar=dict(
            title=dict(text="Net<br>flow", side="right",
                       font=dict(size=9, color="#475569")),
            thickness=10, len=0.65, x=1.02,
            tickfont=dict(size=9, color="#64748b"),
            outlinecolor="rgba(0,0,0,0)",
        ),
        xgap=3, ygap=3,
        opacity=0.82,
        name="",
        customdata=[
            [{"src": tier_order[si], "tgt": tier_order[ti]}
             for ti in range(n)]
            for si in range(n)
        ],
    )

    fig = go.Figure(heatmap)

    # ── per-cell arrows + count labels ────────────────────────────────────────
    # Max off-diagonal count for arrow sizing
    off_diag_max = max(
        (v["count"] for v in vectors if v["src_idx"] != v["tgt_idx"]),
        default=1,
    ) or 1

    annotations: list[dict] = []
    for v in vectors:
        si, ti   = v["src_idx"], v["tgt_idx"]
        count    = v["count"]
        ns       = v["normalized_strength"]

        if count == 0:
            annotations.append(dict(
                x=ti, y=si, xref="x", yref="y",
                text="<span style='font-size:9px;color:#94a3b8'>—</span>",
                showarrow=False, font=dict(size=9, color="#94a3b8"),
            ))
            continue

        # Count + percentage label — offset below arrow centre
        pct = round(count / total * 100, 1)
        annotations.append(dict(
            x=ti, y=si + 0.26, xref="x", yref="y",
            text=f"<b>{count}</b> <span style='font-size:9px;color:#475569'>({pct}%)</span>",
            showarrow=False,
            font=dict(size=10, color="#0f172a"),
            xanchor="center", yanchor="middle",
        ))

        if si == ti:
            # Self-loop: circling arrow symbol above count
            annotations.append(dict(
                x=float(ti), y=float(si) - 0.18, xref="x", yref="y",
                text="↺", showarrow=False,
                font=dict(size=16, color="#475569"),
                xanchor="center", yanchor="middle",
            ))
            continue

        # Directional arrow
        # Ascending (nano→micro etc.): arrow points right; descending: points left
        scale = 0.12 + 0.20 * (count / off_diag_max)
        dx    = scale if ti > si else -scale
        width = round(1.5 + 3.5 * ns, 2)

        nim = v["net_imbalance"]
        if nim > 0:
            arrow_color = "#15803d"    # outward dominant → green
        elif nim < 0:
            arrow_color = "#dc2626"    # inward dominant  → red
        else:
            arrow_color = "#2563eb"    # balanced          → blue

        annotations.append(dict(
            x=float(ti) + dx,   y=float(si) - 0.10,
            ax=float(ti) - dx,  ay=float(si) - 0.10,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=2, arrowsize=1.4,
            arrowwidth=width, arrowcolor=arrow_color,
            text="",
        ))

    fig.update_layout(
        annotations=annotations,
        xaxis=dict(
            title=dict(text="Target Tier", font=dict(size=11)),
            tickvals=list(range(n)),
            ticktext=[t.capitalize() for t in tier_order],
            side="top",
            tickfont=dict(size=11),
            showgrid=False, zeroline=False,
            range=[-0.5, n - 0.5],
            fixedrange=True,
        ),
        yaxis=dict(
            title=dict(text="Source Tier", font=dict(size=11)),
            tickvals=list(range(n)),
            ticktext=[t.capitalize() for t in tier_order],
            autorange="reversed",
            tickfont=dict(size=11),
            showgrid=False, zeroline=False,
            range=[-0.5, n - 0.5],
            fixedrange=True,
        ),
        margin=dict(l=72, r=68, t=52, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#f8fafc",
        font=CHART_FONT,
        hoverlabel=HOVER_LABEL,
        height=340,
        dragmode=False,
    )
    return fig


def fig_dataset_statistics(stats: dict[str, Any]) -> go.Figure:
    """
    2×2 subplot summary figure for the Dataset Statistical Explorer API payload.
    Score histogram (TL), tier composition (TR), engagement-by-tier (BL), correlation heatmap (BR).
    """
    from plotly.subplots import make_subplots

    TIER_ORDER  = ["nano", "micro", "macro", "mega"]
    TIER_COLORS = ["#64748b", "#0d9488", "#0284c7", "#7c3aed"]
    CRED_COL    = "rgba(21,128,61,0.78)"
    MIS_COL     = "rgba(220,38,38,0.78)"

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Score Distribution", "Tier Composition",
                        "Engagement by Tier (log)", "Correlation Matrix"],
        vertical_spacing=0.18, horizontal_spacing=0.14,
    )

    # (1,1) Score histogram
    bins = stats.get("score_bins", [])
    if bins:
        xs = [round((b["bin_start"] + b["bin_end"]) / 2, 4) for b in bins]
        ws = [round(b["bin_end"] - b["bin_start"], 4) for b in bins]
        fig.add_trace(go.Bar(x=xs, y=[b["label_0"] for b in bins], width=ws, name="Credible",
            marker_color=CRED_COL, hovertemplate="Score %{x:.2f}<br>Credible: %{y}<extra></extra>"),
            row=1, col=1)
        fig.add_trace(go.Bar(x=xs, y=[b["label_1"] for b in bins], width=ws, name="Misinfo",
            marker_color=MIS_COL, hovertemplate="Score %{x:.2f}<br>Misinfo: %{y}<extra></extra>"),
            row=1, col=1)

    # (1,2) Tier composition bar
    td   = stats.get("tier_distribution", {})
    tots = sum(td.values()) or 1
    fig.add_trace(go.Bar(
        y=[t.capitalize() for t in TIER_ORDER],
        x=[td.get(t, 0) / tots * 100 for t in TIER_ORDER],
        orientation="h", marker_color=TIER_COLORS, showlegend=False,
        hovertemplate="<b>%{y}</b>: %{x:.1f}%<extra></extra>",
    ), row=1, col=2)

    # (2,1) Engagement by tier (bar of medians with IQR error bars)
    tb       = stats.get("tier_box", {})
    medians  = [tb.get(t, {}).get("engagement", {}).get("p50", 0)  for t in TIER_ORDER]
    p25s     = [tb.get(t, {}).get("engagement", {}).get("p25", 0)  for t in TIER_ORDER]
    p75s     = [tb.get(t, {}).get("engagement", {}).get("p75", 0)  for t in TIER_ORDER]
    fig.add_trace(go.Bar(
        x=[t.capitalize() for t in TIER_ORDER], y=medians,
        error_y=dict(type="data", symmetric=False,
                     array=[max(0, p75s[i] - medians[i]) for i in range(4)],
                     arrayminus=[max(0, medians[i] - p25s[i]) for i in range(4)]),
        marker_color=TIER_COLORS, showlegend=False,
        hovertemplate="<b>%{x}</b><br>Median: %{y:.3f}<extra></extra>",
    ), row=2, col=1)

    # (2,2) Correlation heatmap
    corr  = stats.get("correlation_matrix", [])
    clbls = stats.get("correlation_labels", [])
    if corr and clbls:
        fig.add_trace(go.Heatmap(
            z=corr, x=clbls, y=clbls,
            colorscale=[[0, "#2563eb"], [0.5, "#f1f5f9"], [1, "#dc2626"]],
            zmid=0, zmin=-1, zmax=1,
            text=[[f"{corr[i][j]:+.3f}" for j in range(len(clbls))] for i in range(len(clbls))],
            texttemplate="%{text}", textfont=dict(size=9), showscale=False,
            hovertemplate="<b>%{y} × %{x}</b><br>r = %{z:+.3f}<extra></extra>",
        ), row=2, col=2)

    fig.update_layout(
        font=CHART_FONT, hoverlabel=HOVER_LABEL,
        barmode="stack", paper_bgcolor="rgba(0,0,0,0)",
        height=600, margin=dict(l=52, r=52, t=72, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.03,
                    xanchor="right", x=0.48, font=dict(size=10)),
        showlegend=True,
    )
    fig.update_xaxes(row=1, col=1, title_text="Probability score", tickfont=dict(size=10))
    fig.update_yaxes(row=1, col=1, title_text="Posts",             tickfont=dict(size=10))
    fig.update_xaxes(row=1, col=2, title_text="% of dataset",      tickfont=dict(size=10))
    fig.update_yaxes(row=2, col=1, title_text="Median log(eng+1)", tickfont=dict(size=10))
    return fig


def ecg_figures_payload(payload: dict[str, Any]) -> dict[str, Any]:
    import json, plotly.io as pio

    def pack(fig: go.Figure) -> dict[str, Any]:
        return json.loads(pio.to_json(fig))

    top = payload.get("top_divergent_post") or (payload["points"][0] if payload.get("points") else {})
    return {
        "scatter":                 pack(fig_ecg_scatter(payload)),
        "top_radar":               pack(fig_ecg_radar(top)) if top else {},
        "top_bar":                 pack(fig_ecg_bar(top))   if top else {},
        "avg_gap_magnitude":       payload.get("avg_gap_magnitude", 0),
        "high_gap_count":          payload.get("high_gap_count", 0),
        "high_gap_threshold":      payload.get("high_gap_threshold", 0),
        "most_common_gap_emotion": payload.get("most_common_gap_emotion", ""),
        "top_divergent_post":      top,
    }


# ─────────────────────────────────────────────────────────────────────────────
# API payload
# ─────────────────────────────────────────────────────────────────────────────

def figures_payload(record: dict[str, Any]) -> dict[str, Any]:
    import json, plotly.io as pio

    def pack(fig: go.Figure) -> dict[str, Any]:
        return json.loads(pio.to_json(fig))

    return {
        "cascade":             pack(fig_cascade(record["graph"])),
        "radar":               pack(fig_radar(record)),
        "temporal":            pack(fig_temporal(record["temporal"])),
        "credibility":         pack(fig_credibility(record["credibility"])),
        "gauge":               pack(fig_gauge(float(record["prediction"]["probability"]))),
        "shap":                pack(fig_shap(record["prediction"]["shap"])),
        "tier_breakdown":      pack(fig_tier_breakdown(record["graph"])),
        "infection_forecast":  pack(fig_infection_forecast(record["forecast"])),
    }