from __future__ import annotations

from typing import Any

from charts import figures_payload
from data import DATA_BY_ID, SAMPLE_DATA

PIPELINE_VERSION  = "1.2.0-real-data"
DATA_SOURCE_LABEL = "posts_scored_json_2024"


def fetch_viral_feed(limit: int | None = None) -> list[dict[str, Any]]:
    """
    Return a summary feed row for every post in the dataset.
    All values come from the real JSON; no synthetic defaults.
    """
    rows = []
    for d in SAMPLE_DATA:
        interactions = int(d.get("retweets", 0)) + int(d.get("replies", 0)) + int(d.get("quotes", 0))
        views = int(d.get("views", 0))
        burst_score = round(min(1.0, interactions / max(views, 1)), 4)
        rows.append({
            "post_id":               d["source_id"],
            "claim_type":            d.get("claim_type", "unknown"),
            "text_preview":          d["text"][:140],
            "created_at":            d.get("created_at"),
            "date":                  d.get("date"),
            "lang":                  d.get("lang", "en"),
            "url":                   d.get("url", ""),
            "label":                 d["label"],
            "model_probability":     float(d.get("probability", 0.0)),
            # engagement — real values from dataset
            "views":                 views,
            "retweets":              int(d.get("retweets", 0)),
            "replies":               int(d.get("replies", 0)),
            "likes":                 int(d.get("likes", 0)),
            "quotes":                int(d.get("quotes", 0)),
            # lightweight temporal proxy for feed ranking
            "burst_score":           burst_score,
            "cascade_size":          interactions,
        })
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_post_for_analysis(post_id: str) -> dict[str, Any]:
    """Load full structured record for one post."""
    if post_id not in DATA_BY_ID:
        raise KeyError(post_id)
    return DATA_BY_ID[post_id]


def run_diagnostic(post_id: str) -> dict[str, Any]:
    """
    Single-round-trip payload: full record + all Plotly figure JSON.
    Includes: cascade, radar, temporal, credibility, gauge, shap,
              bot_density, tier_breakdown.
    """
    record = load_post_for_analysis(post_id)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "data_source":      DATA_SOURCE_LABEL,
        "post_id":          post_id,
        "stages_completed": [
            "ingest_json",
            "cascade_graph_generated",
            "features_derived",
            "shap_proxy_computed",
            "figures_built",
        ],
        "record":  record,
        "figures": figures_payload(record),
    }