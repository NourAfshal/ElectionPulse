from __future__ import annotations

import math
from typing import Any

# ── Field catalogue ───────────────────────────────────────────────────────────

FIELD_DEFS: dict[str, dict[str, str]] = {
    # Model
    "probability":  {"label": "Probability Score",        "group": "Model",      "fmt": ".3f"},
    # Emotion
    "emo_anger":    {"label": "Anger",                    "group": "Emotion",    "fmt": ".3f"},
    "emo_fear":     {"label": "Fear",                     "group": "Emotion",    "fmt": ".3f"},
    "emo_joy":      {"label": "Joy",                      "group": "Emotion",    "fmt": ".3f"},
    "emo_sadness":  {"label": "Sadness",                  "group": "Emotion",    "fmt": ".3f"},
    "emo_surprise": {"label": "Surprise",                 "group": "Emotion",    "fmt": ".3f"},
    "emo_disgust":  {"label": "Disgust",                  "group": "Emotion",    "fmt": ".3f"},
    "emo_neutral":  {"label": "Neutral",                  "group": "Emotion",    "fmt": ".3f"},
    # Engagement
    "views":        {"label": "Views",                    "group": "Engagement", "fmt": ","},
    "retweets":     {"label": "Retweets",                 "group": "Engagement", "fmt": ","},
    "replies":      {"label": "Replies",                  "group": "Engagement", "fmt": ","},
    "likeCount":    {"label": "Likes",                    "group": "Engagement", "fmt": ","},
    "quoteCount":   {"label": "Quotes",                   "group": "Engagement", "fmt": ","},
    "followers":    {"label": "Followers",                "group": "Engagement", "fmt": ","},
    # Derived
    "eai":          {"label": "Emotion Activation Index", "group": "Derived",    "fmt": ".3f"},
    "evi":          {"label": "Emotion Volatility Index", "group": "Derived",    "fmt": ".3f"},
}

_EMO_KEYS = [
    "emo_anger", "emo_fear", "emo_joy", "emo_sadness",
    "emo_surprise", "emo_disgust", "emo_neutral",
]

# ── Derived-field computation ─────────────────────────────────────────────────

def _eai(row: dict) -> float:
    """Emotion Activation Index: peak of the six non-neutral emotion scores."""
    vals = [float(row.get(k, 0) or 0) for k in _EMO_KEYS if k != "emo_neutral"]
    return max(vals) if vals else 0.0


def _evi(row: dict) -> float:
    """Emotion Volatility Index: sample std dev across all 7 emotion scores."""
    vals = [float(row.get(k, 0) or 0) for k in _EMO_KEYS]
    n = len(vals)
    if n < 2:
        return 0.0
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def _field_val(row: dict, field: str) -> float:
    if field == "eai":
        return _eai(row)
    if field == "evi":
        return _evi(row)
    return float(row.get(field, 0) or 0)


# ── Pure-Python statistics ────────────────────────────────────────────────────

def _pct(sv: list[float], p: float) -> float:
    """Linear-interpolation percentile on a pre-sorted list."""
    n = len(sv)
    if n == 0:
        return 0.0
    if n == 1:
        return sv[0]
    pos = p * (n - 1)
    lo  = int(pos)
    hi  = min(lo + 1, n - 1)
    return sv[lo] + (pos - lo) * (sv[hi] - sv[lo])


def _std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def _five_num(sv: list[float]) -> dict[str, float]:
    """Five-number summary + mean, std, IQR, P10, P90 from a sorted list."""
    n   = len(sv)
    q1  = _pct(sv, 0.25)
    med = _pct(sv, 0.50)
    q3  = _pct(sv, 0.75)
    return {
        "min":    round(sv[0], 6),
        "p10":    round(_pct(sv, 0.10), 6),
        "q1":     round(q1, 6),
        "median": round(med, 6),
        "mean":   round(sum(sv) / n, 6),
        "q3":     round(q3, 6),
        "p90":    round(_pct(sv, 0.90), 6),
        "max":    round(sv[-1], 6),
        "std":    round(_std(sv), 6),
        "iqr":    round(q3 - q1, 6),
        "count":  n,
        "skew":   _skew_label(q1, med, q3),
    }


def _iqr_fences(sv: list[float]) -> tuple[float, float, float, float, float]:
    """q1, median, q3, lower_fence (q1-1.5*IQR), upper_fence (q3+1.5*IQR)."""
    q1  = _pct(sv, 0.25)
    med = _pct(sv, 0.50)
    q3  = _pct(sv, 0.75)
    iqr = q3 - q1
    return q1, med, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _skew_label(q1: float, median: float, q3: float) -> str:
    """Approximate shape based on median position within the IQR."""
    iqr = q3 - q1
    if iqr < 1e-9:
        return "symmetric (no measurable spread)"
    pos = (median - q1) / iqr          # 0.5 = perfectly symmetric
    if pos < 0.35:
        return "right-skewed — median sits closer to Q1"
    if pos > 0.65:
        return "left-skewed — median sits closer to Q3"
    return "approximately symmetric"


# ── Metadata helpers ──────────────────────────────────────────────────────────

def _fmt_val(v: float, fmt: str) -> str:
    if fmt == ",":
        return f"{int(v):,}"
    return f"{v:{fmt}}"


def _fmt_date(created_at: str) -> str:
    if not created_at:
        return "unknown date"
    try:
        from datetime import datetime
        s  = str(created_at).replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        return dt.strftime("%b %-d, %Y at %-I %p")
    except Exception:
        try:
            return str(created_at)[:16].replace("T", " at ")
        except Exception:
            return str(created_at)


def _meta(row: dict, field: str, fmt: str) -> dict[str, Any]:
    val = _field_val(row, field)
    return {
        "post_id":    str(row.get("post_id", "")),
        "source_id":  str(row.get("source_id", "") or row.get("post_id", "")),
        "text":       str(row.get("text", "") or "")[:130],
        "created_at": _fmt_date(str(row.get("created_at", ""))),
        "claim_type": str(row.get("claim_type", "—") or "—"),
        "label":      int(row.get("label", 0) or 0),
        "value":      round(val, 6),
        "value_fmt":  _fmt_val(val, fmt),
    }


# ── Background subsample ──────────────────────────────────────────────────────

def _bg_sample(sv: list[float], n: int = 500) -> list[float]:
    """Uniform subsample of a sorted list for background scatter context."""
    if len(sv) <= n:
        return list(sv)
    step = max(1, len(sv) // n)
    return [sv[i] for i in range(0, len(sv), step)][:n]


# ── Per-label box stats ───────────────────────────────────────────────────────

def _box_by_label(valued: list[tuple[float, dict]], field: str, fmt: str) -> list[dict]:
    groups: dict[int, list[float]] = {0: [], 1: []}
    for v, r in valued:
        groups[int(r.get("label", 0) or 0)].append(v)
    out = []
    for lb in (0, 1):
        vals = groups[lb]
        if not vals:
            continue
        sv = sorted(vals)
        fn = _five_num(sv)
        fn.update({
            "label": lb,
            "name":  "Credible" if lb == 0 else "Misinformation",
            "color": "#15803d"  if lb == 0 else "#dc2626",
        })
        out.append(fn)
    return out


# ── Query cache ───────────────────────────────────────────────────────────────

_QUERY_CACHE: dict[tuple, dict[str, Any]] = {}


# ── Main entry point ──────────────────────────────────────────────────────────

def run_query(
    rows: list[dict],
    field: str,
    agg: str,
    label_filter: int | None = None,
) -> dict[str, Any]:
    """
    Run a Distribution Identifier query and return a chart-ready payload.

    Parameters
    ----------
    rows         : full raw post dicts (from data.raw_rows())
    field        : key in FIELD_DEFS
    agg          : max | min | top_10 | bottom_10 | outliers | distribution_shape
    label_filter : None = all, 0 = credible only, 1 = misinformation only

    Returns a dict with chart_type, summary, chart_data, and metadata.
    """
    cache_key = (field, agg, label_filter)
    if cache_key in _QUERY_CACHE:
        return _QUERY_CACHE[cache_key]

    if field not in FIELD_DEFS:
        return {"error": f"Unknown field '{field}'"}
    valid_aggs = {"max", "min", "top_10", "bottom_10", "outliers", "distribution_shape"}
    if agg not in valid_aggs:
        return {"error": f"Unknown aggregation '{agg}'"}

    if label_filter is not None:
        rows = [r for r in rows if int(r.get("label", 0) or 0) == label_filter]
    if not rows:
        return {"error": "No posts match the selected filter."}

    fd    = FIELD_DEFS[field]
    lbl   = fd["label"]
    fmt   = fd["fmt"]
    fdesc = (
        ""                        if label_filter is None else
        " (misinformation posts)" if label_filter == 1   else
        " (credible posts)"
    )

    valued: list[tuple[float, dict]] = [((_field_val(r, field)), r) for r in rows]
    valued.sort(key=lambda x: x[0])
    sv    = [v for v, _ in valued]
    n     = len(sv)
    q1, med, q3, lf, uf = _iqr_fences(sv)

    # ── max ──────────────────────────────────────────────────────────────────
    if agg == "max":
        val, row = valued[-1]
        m = _meta(row, field, fmt)
        result = {
            "chart_type": "strip",
            "agg": agg,
            "field_label": lbl,
            "field_key": field,
            "summary": (
                f"The post with the highest {lbl}{fdesc} "
                f"was published {m['created_at']} "
                f"with a value of {_fmt_val(val, fmt)}. "
                f"Claim type: {m['claim_type']}. "
                f"“{m['text'][:80]}…”"
            ),
            "highlighted": m,
            "background":  _bg_sample(sv),
            "stats": {
                "q1":     round(q1, 4), "median": round(med, 4),
                "q3":     round(q3, 4), "mean":   round(sum(sv)/n, 4),
                "std":    round(_std(sv), 4),
            },
        }

    # ── min ──────────────────────────────────────────────────────────────────
    elif agg == "min":
        val, row = valued[0]
        m = _meta(row, field, fmt)
        result = {
            "chart_type": "strip",
            "agg": agg,
            "field_label": lbl,
            "field_key": field,
            "summary": (
                f"The post with the lowest {lbl}{fdesc} "
                f"was published {m['created_at']} "
                f"with a value of {_fmt_val(val, fmt)}. "
                f"Claim type: {m['claim_type']}. "
                f"“{m['text'][:80]}…”"
            ),
            "highlighted": m,
            "background":  _bg_sample(sv),
            "stats": {
                "q1":     round(q1, 4), "median": round(med, 4),
                "q3":     round(q3, 4), "mean":   round(sum(sv)/n, 4),
                "std":    round(_std(sv), 4),
            },
        }

    # ── top_10 ───────────────────────────────────────────────────────────────
    elif agg == "top_10":
        top   = list(reversed(valued[-10:]))
        items = [{"rank": i + 1, "value": round(v, 6), "meta": _meta(r, field, fmt)}
                 for i, (v, r) in enumerate(top)]
        m0 = items[0]
        result = {
            "chart_type": "bar_h",
            "agg": agg,
            "field_label": lbl,
            "field_key": field,
            "summary": (
                f"Top 10 posts by {lbl}{fdesc}. "
                f"Highest: {_fmt_val(m0['value'], fmt)} — "
                f"published {m0['meta']['created_at']}, "
                f"claim: {m0['meta']['claim_type']}. "
                f"Dataset median: {_fmt_val(med, fmt)}."
            ),
            "items":  items,
            "median": round(med, 4),
        }

    # ── bottom_10 ────────────────────────────────────────────────────────────
    elif agg == "bottom_10":
        bot   = valued[:10]
        items = [{"rank": i + 1, "value": round(v, 6), "meta": _meta(r, field, fmt)}
                 for i, (v, r) in enumerate(bot)]
        m0 = items[0]
        result = {
            "chart_type": "bar_h",
            "agg": agg,
            "field_label": lbl,
            "field_key": field,
            "summary": (
                f"Bottom 10 posts by {lbl}{fdesc}. "
                f"Lowest: {_fmt_val(m0['value'], fmt)} — "
                f"published {m0['meta']['created_at']}, "
                f"claim: {m0['meta']['claim_type']}. "
                f"Dataset median: {_fmt_val(med, fmt)}."
            ),
            "items":  items,
            "median": round(med, 4),
        }

    # ── outliers ─────────────────────────────────────────────────────────────
    elif agg == "outliers":
        high = [(v, r) for v, r in valued if v > uf]
        low  = [(v, r) for v, r in valued if v < lf]
        all_out = sorted(high + low, key=lambda x: abs(x[0] - med), reverse=True)[:60]
        out_items = [
            {
                "value":     round(v, 6),
                "direction": "high" if v > uf else "low",
                "meta":      _meta(r, field, fmt),
            }
            for v, r in all_out
        ]
        iqr_val = q3 - q1
        result = {
            "chart_type": "scatter_outlier",
            "agg": agg,
            "field_label": lbl,
            "field_key": field,
            "summary": (
                f"Found {len(high) + len(low):,} outlier(s) for {lbl}{fdesc} "
                f"using the IQR rule (1.5 × IQR = {iqr_val:.3f}). "
                f"Fences: [{_fmt_val(lf, fmt)}, {_fmt_val(uf, fmt)}]. "
                f"{len(high):,} above upper fence, {len(low):,} below lower fence."
            ),
            "outliers":     out_items,
            "background":   _bg_sample(sv, n=350),
            "fences":       {"lower": round(lf, 4), "upper": round(uf, 4)},
            "stats":        {"q1": round(q1,4), "median": round(med,4), "q3": round(q3,4)},
            "high_count":   len(high),
            "low_count":    len(low),
            "total_outliers": len(high) + len(low),
        }

    # ── distribution_shape ───────────────────────────────────────────────────
    else:  # distribution_shape
        fn   = _five_num(sv)
        skew = fn["skew"]
        result = {
            "chart_type": "boxplot",
            "agg": agg,
            "field_label": lbl,
            "field_key": field,
            "summary": (
                f"Distribution of {lbl}{fdesc} across {n:,} posts. "
                f"Range: [{_fmt_val(fn['min'], fmt)}, {_fmt_val(fn['max'], fmt)}]. "
                f"Median: {_fmt_val(fn['median'], fmt)}, "
                f"IQR: {_fmt_val(fn['iqr'], fmt)}, "
                f"Std dev: {_fmt_val(fn['std'], fmt)}. "
                f"Shape: {skew}."
            ),
            "box":          fn,
            "box_by_label": _box_by_label(valued, field, fmt),
        }

    _QUERY_CACHE[cache_key] = result
    return result
