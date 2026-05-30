from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import plotly.io as pio
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from charts import (
    PLOTLY_CONFIG,
    ecg_figures_payload,
    fig_credibility,
    fig_gauge,
    fig_radar,
    fig_shap,
    fig_tier_breakdown,
    figures_payload,
)
from data import (
    DATA_META,
    DATA_BY_ID,
    SAMPLE_DATA,
    anomaly_data,
    anomaly_lab_dataset,
    anomaly_lab_filter,
    anomaly_lab_posts,
    build_claim_browser_payload,
    compare_payload,
    ecg_cascade_breakdown,
    emotional_consensus_gap_sample,
    scatter_sample,
    search_posts,
)
from election_data import ELECTION_2024_META, SWING_STATES_2024, overview_payload
from open_signal_explorer import (
    NUMERIC_FIELDS as OSE_NUMERIC,
    COLOR_FIELDS   as OSE_COLOR,
    scatter_payload      as ose_scatter,
    clusters_payload     as ose_clusters,
    selection_analysis   as ose_selection,
    axis_recommendations as ose_recommendations,
)
from election_map_data import county_summary, load_county_data
from pipeline import DATA_SOURCE_LABEL, PIPELINE_VERSION, fetch_viral_feed, run_diagnostic

BASE_DIR  = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


async def _prewarm() -> None:
    """Pre-build the default post record in background."""
    try:
        if SAMPLE_DATA:
            default_id = SAMPLE_DATA[0]["source_id"]
            await asyncio.to_thread(lambda: DATA_BY_ID[default_id])
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(_prewarm())
    yield


app = FastAPI(
    title="The Anatomy of a Political Rumor — 2024 US Election API",
    description=(
        "Diagnostic API for election-related cascade analytics driven by the real "
        "posts_scored.json dataset. No hardcoded records."
    ),
    version="1.3.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cascade_stats(record: dict) -> dict:
    cred  = record.get("credibility", {})
    temp  = record.get("temporal",    {})
    graph = record.get("graph",       {})
    return {
        "node_count":         len(graph.get("nodes", [])),
        "cascade_size":       int(temp.get("size", 0)),
        "burst_score":        float(temp.get("burst_score", 0)),
        "pct_high_influence": round(float(cred.get("pct_high_influence", 0)) * 100, 1),
        "mean_reach_mult":    round(float(cred.get("mean_reach_multiplier", 1)), 2),
        "views":              int(cred.get("views",    0)),
        "retweets":           int(cred.get("retweets", 0)),
        "replies":            int(cred.get("replies",  0)),
        "likes":              int(cred.get("likes",    0)),
        "quotes":             int(cred.get("quotes",   0)),
    }


_PLOT_DIV_CACHE: dict[str, dict[str, str]] = {}


def _plot_divs(record: dict) -> dict[str, str]:
    cache_key = str(record.get("source_id") or record.get("post_id") or "")
    if cache_key and cache_key in _PLOT_DIV_CACHE:
        return _PLOT_DIV_CACHE[cache_key]

    panels = [
        ("plot_radar",          fig_radar(record)),
        ("plot_credibility",    fig_credibility(record["credibility"])),
        ("plot_gauge",          fig_gauge(float(record["prediction"]["probability"]))),
        ("plot_shap",           fig_shap(record["prediction"]["shap"])),
        ("plot_tier_breakdown", fig_tier_breakdown(record["graph"])),
    ]
    out: dict[str, str] = {}
    for i, (key, fig) in enumerate(panels):
        out[key] = pio.to_html(
            fig, full_html=False,
            include_plotlyjs="cdn" if i == 0 else False,
            config=PLOTLY_CONFIG,
        )
    if cache_key:
        _PLOT_DIV_CACHE[cache_key] = out
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def dashboard(
    request:    Request,
    cascade_id: str | None = None,
) -> HTMLResponse:
    if not SAMPLE_DATA:
        raise HTTPException(
            status_code=503,
            detail="Dataset is empty. Load posts_scored.json with at least one row.",
        )
    cid = cascade_id or SAMPLE_DATA[0]["source_id"]
    if cid not in DATA_BY_ID:
        raise HTTPException(status_code=404, detail="Unknown post_id")

    record = DATA_BY_ID[cid]
    divs   = _plot_divs(record)
    stats  = _cascade_stats(record)

    cb = build_claim_browser_payload()
    claim_browser_summary = {
        "total_claim_types": cb["total_claim_types"],
        "total_posts":       cb["total_posts"],
    }

    label_text = "Misinformation" if int(record["label"]) == 1 else "Credible"
    return templates.TemplateResponse(
        request, "dashboard.html",
        {
            "request":               request,
            "cascade_id":            cid,
            "cascades":              SAMPLE_DATA,
            "record":                record,
            "stats":                 stats,
            "label_text":            label_text,
            "claim_browser_summary": claim_browser_summary,
            **divs,
        },
    )


@app.get("/api/v1/claim-browser")
def api_claim_browser() -> JSONResponse:
    return JSONResponse(build_claim_browser_payload())


@app.get("/api/v1/search")
def api_search(q: str = Query(min_length=1), limit: int = Query(default=40, ge=1, le=80)) -> JSONResponse:
    results = search_posts(q, limit=limit)
    return JSONResponse({"count": len(results), "results": results})


@app.get("/api/v1/meta")
def api_dataset_meta() -> JSONResponse:
    return JSONResponse({
        "pipeline_version": PIPELINE_VERSION,
        "data_source": DATA_SOURCE_LABEL,
        "posts_loaded": len(SAMPLE_DATA),
        **DATA_META,
    })


@app.get("/api/v1/anomaly-data")
def api_anomaly_data() -> JSONResponse:
    posts = anomaly_data()
    return JSONResponse({"count": len(posts), "posts": posts})


@app.get("/api/v1/scatter")
def api_scatter(limit: int = Query(default=5000, ge=200, le=20000), seed: int = Query(default=13, ge=0, le=1_000_000)) -> JSONResponse:
    pts = scatter_sample(limit=limit, seed=seed)
    return JSONResponse({"count": len(pts), "points": pts})



# ── Open Signal Explorer ──────────────────────────────────────────────────────

_OSE_ROWS_CACHE: list[dict] | None = None

def _ose_rows() -> list[dict]:
    global _OSE_ROWS_CACHE
    if _OSE_ROWS_CACHE is None:
        from data import _RAW_BY_ID
        _OSE_ROWS_CACHE = list(_RAW_BY_ID.values())
    return _OSE_ROWS_CACHE


@app.get("/api/v1/ose/fields")
def api_ose_fields() -> JSONResponse:
    return JSONResponse({"numeric": OSE_NUMERIC, "color": OSE_COLOR})


@app.get("/api/v1/ose/scatter")
def api_ose_scatter(
    x: str = Query(default="probability"),
    y: str = Query(default="emo_anger"),
    color: str = Query(default="label"),
    n: int = Query(default=4000, ge=200, le=8000),
) -> JSONResponse:
    if x not in OSE_NUMERIC or y not in OSE_NUMERIC:
        raise HTTPException(status_code=400, detail="Unknown field")
    if color not in OSE_COLOR:
        raise HTTPException(status_code=400, detail="Unknown color field")
    return JSONResponse(ose_scatter(_ose_rows(), x, y, color, sample_n=n))


@app.post("/api/v1/ose/clusters")
async def api_ose_clusters(request: Request) -> JSONResponse:
    body = await request.json()
    x = body.get("x", "probability")
    y = body.get("y", "emo_anger")
    k = int(body.get("k", 4))
    if x not in OSE_NUMERIC or y not in OSE_NUMERIC:
        raise HTTPException(status_code=400, detail="Unknown field")
    k = max(2, min(6, k))
    return JSONResponse(ose_clusters(_ose_rows(), x, y, k))


@app.post("/api/v1/ose/selection")
async def api_ose_selection(request: Request) -> JSONResponse:
    body = await request.json()
    indices = [int(i) for i in body.get("indices", [])]
    x = body.get("x", "probability")
    y = body.get("y", "emo_anger")
    all_x = [float(v) for v in body.get("all_x", [])]
    all_y = [float(v) for v in body.get("all_y", [])]
    if not indices:
        raise HTTPException(status_code=400, detail="No indices provided")
    return JSONResponse(ose_selection(_ose_rows(), indices, x, y, all_x, all_y))


@app.get("/api/v1/ose/recommendations")
def api_ose_recommendations() -> JSONResponse:
    return JSONResponse({"recommendations": ose_recommendations(_ose_rows())})


@app.get("/api/v1/compare/{post_id}")
def api_compare(post_id: str) -> JSONResponse:
    try:
        payload = compare_payload(post_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown post_id") from None
    return JSONResponse(payload)


# ─────────────────────────────────────────────────────────────────────────────
# Election context
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/v1/election/2024/overview")
def api_election_overview() -> JSONResponse:
    return JSONResponse(overview_payload())

@app.get("/api/v1/election/2024/swing-states")
def api_swing_states() -> JSONResponse:
    return JSONResponse({"swing_states": SWING_STATES_2024})

@app.get("/api/v1/election/2024/candidates")
def api_candidates() -> JSONResponse:
    return JSONResponse({"candidates": ELECTION_2024_META.get("major_party_candidates", [])})

@app.get("/api/v1/election/2024/meta")
def api_meta() -> JSONResponse:
    return JSONResponse(ELECTION_2024_META)

@app.get("/api/v1/election/2024/county-data")
def api_county_data() -> JSONResponse:
    counties = load_county_data()
    return JSONResponse({
        "count":    len(counties),
        "counties": counties,
        "summary":  county_summary(),
    })


# ─────────────────────────────────────────────────────────────────────────────
# Feed & diagnostics
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/v1/feed/viral")
def api_viral_feed(limit: int | None = Query(default=None, ge=1, le=500)) -> JSONResponse:
    feed = fetch_viral_feed(limit)
    return JSONResponse({
        "pipeline_version": PIPELINE_VERSION,
        "data_source":      DATA_SOURCE_LABEL,
        "count":            len(feed),
        "posts":            feed,
    })


@app.get("/api/v1/diagnostic/{post_id}")
def api_diagnostic(post_id: str) -> JSONResponse:
    try:
        payload = run_diagnostic(post_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown post_id") from None
    return JSONResponse(payload)


@app.get("/api/v1/cascades")
def api_cascades_list() -> JSONResponse:
    slim = [
        {
            "source_id":          d["source_id"],
            "claim_type":         d["claim_type"],
            "label":              d["label"],
            "probability":        d["probability"],
            "text_preview":       d["text"][:120],
            "date":               d.get("date", ""),
            "views":              d.get("views", 0),
            "retweets":           d.get("retweets", 0),
        }
        for d in SAMPLE_DATA
    ]
    return JSONResponse({"count": len(slim), "cascades": slim})


@app.get("/api/v1/cascades/{source_id}")
def api_cascade_detail(source_id: str) -> JSONResponse:
    if source_id not in DATA_BY_ID:
        raise HTTPException(status_code=404, detail="Unknown source_id")
    return JSONResponse(DATA_BY_ID[source_id])


@app.get("/api/v1/cascades/{source_id}/figures")
def api_cascade_figures(source_id: str) -> JSONResponse:
    if source_id not in DATA_BY_ID:
        raise HTTPException(status_code=404, detail="Unknown source_id")
    return JSONResponse(figures_payload(DATA_BY_ID[source_id]))


@app.get("/api/v1/emotional-consensus-gap")
def api_ecg(
    limit: int = Query(default=2000, ge=200, le=20000),
    seed: int = Query(default=13, ge=0, le=1_000_000),
    prob_threshold: float = Query(default=0.0, ge=0.0, le=1.0),
) -> JSONResponse:
    payload = emotional_consensus_gap_sample(limit=limit, seed=seed, prob_threshold=prob_threshold)
    return JSONResponse({"count": len(payload["points"]), **payload})


@app.get("/api/v1/emotional-consensus-gap/figures")
def api_ecg_figures(
    limit: int = Query(default=2000, ge=200, le=20000),
    seed: int = Query(default=13, ge=0, le=1_000_000),
    prob_threshold: float = Query(default=0.0, ge=0.0, le=1.0),
) -> JSONResponse:
    payload = emotional_consensus_gap_sample(limit=limit, seed=seed, prob_threshold=prob_threshold)
    return JSONResponse(ecg_figures_payload(payload))


@app.get("/api/v1/anomaly-lab/dataset")
def api_anomaly_lab_dataset() -> JSONResponse:
    ds = anomaly_lab_dataset()
    return JSONResponse({
        "count":        len(ds["posts"]),
        "signal_stats": ds["signal_stats"],
    })


@app.get("/api/v1/anomaly-lab/posts")
def api_anomaly_lab_posts() -> JSONResponse:
    posts = anomaly_lab_posts()
    return JSONResponse({"count": len(posts), "posts": posts})


@app.get("/api/v1/anomaly-lab/sensitivity")
def api_anomaly_sensitivity(
    steps: int = Query(default=25, ge=10, le=50),
    signal: str = Query(default="engagement_velocity"),
) -> JSONResponse:
    _valid = {"engagement_velocity", "emotion_intensity", "follower_absence",
              "cascade_breadth_ratio", "verified_absence"}
    if signal not in _valid:
        raise HTTPException(status_code=400, detail=f"signal must be one of {sorted(_valid)}")
    ds     = anomaly_lab_dataset()
    posts  = ds["posts"]
    n_mis  = sum(1 for p in posts if p["label"] == 1)
    if n_mis == 0:
        return JSONResponse({"curves": [], "total": len(posts), "total_misinfo": 0})
    curves = []
    for i in range(steps + 1):
        t      = round(i / steps, 4)
        flagged = [p for p in posts if p[signal] >= t]
        fc     = len(flagged)
        tp     = sum(1 for p in flagged if p["label"] == 1)
        prec   = round(tp / fc, 4) if fc else 0.0
        rec    = round(tp / n_mis, 4)
        f1     = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0
        curves.append({"t": t, "precision": prec, "recall": rec, "f1": f1, "flagged": fc})
    return JSONResponse({"curves": curves, "total": len(posts), "total_misinfo": n_mis, "signal": signal})


@app.get("/api/v1/emotional-consensus-gap/cascade-breakdown")
def api_ecg_cascade_breakdown(
    limit: int = Query(default=2000, ge=200, le=20000),
    seed: int = Query(default=13, ge=0, le=1_000_000),
) -> JSONResponse:
    return JSONResponse(ecg_cascade_breakdown(limit=limit, seed=seed))


@app.post("/api/v1/anomaly-lab/filter")
async def api_anomaly_lab_filter(request: Request) -> JSONResponse:
    body = await request.json()
    thresholds: dict[str, float] = {}
    raw = body.get("thresholds", {})
    for k in ["engagement_velocity", "emotion_intensity", "follower_absence",
              "cascade_breadth_ratio", "verified_absence"]:
        v = raw.get(k, 0.0)
        thresholds[k] = max(0.0, min(1.0, float(v)))

    result = anomaly_lab_filter(thresholds)

    return JSONResponse({
        "flagged_count":   result["flagged_count"],
        "fake_count":      result["fake_count"],
        "real_count":      result["real_count"],
        "precision":       result["precision"],
        "recall":          result["recall"],
        "f1":              result["f1"],
        "top_posts":       result["top_posts"],
        "signal_averages": result["signal_averages"],
    })


@app.get("/api/v1/health")
def api_health() -> JSONResponse:
    return JSONResponse({
        "status":           "ok",
        "service":          "election-rumor-diagnostic",
        "pipeline_version": PIPELINE_VERSION,
        "data_source":      DATA_SOURCE_LABEL,
        "posts_loaded":     len(SAMPLE_DATA),
    })


@app.get("/health")
def health_simple() -> JSONResponse:
    return JSONResponse({"status": "ok", "posts_loaded": len(SAMPLE_DATA)})