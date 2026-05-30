from __future__ import annotations

import math
import random
from itertools import combinations
from typing import Any

# ── Field catalogue ───────────────────────────────────────────────────────────

NUMERIC_FIELDS: dict[str, str] = {
    "probability":  "Probability",
    "emo_anger":    "Anger",
    "emo_fear":     "Fear",
    "emo_joy":      "Joy",
    "emo_sadness":  "Sadness",
    "emo_surprise": "Surprise",
    "emo_disgust":  "Disgust",
    "emo_neutral":  "Neutral",
    "views":        "Views",
    "retweets":     "Retweets",
    "replies":      "Replies",
    "likeCount":    "Likes",
    "quoteCount":   "Quotes",
    "eai":          "Emotion Intensity",
    "evi":          "Emotion Spread",
}

COLOR_FIELDS: dict[str, str] = {
    "label":            "Label (Credible / Misinfo)",
    "dominant_emotion": "Dominant Emotion",
    "claim_type":       "Claim Type",
}

_EMO_KEYS = [
    "emo_anger", "emo_fear", "emo_joy", "emo_sadness",
    "emo_surprise", "emo_disgust", "emo_neutral",
]

# ── Derived field helpers ─────────────────────────────────────────────────────

def _eai(row: dict) -> float:
    vals = [float(row.get(k, 0) or 0) for k in _EMO_KEYS if k != "emo_neutral"]
    return max(vals) if vals else 0.0


def _evi(row: dict) -> float:
    vals = [float(row.get(k, 0) or 0) for k in _EMO_KEYS]
    n = len(vals)
    if n < 2:
        return 0.0
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


def _dominant_emotion(row: dict) -> str:
    best_k, best_v = "neutral", -1.0
    for k in _EMO_KEYS:
        v = float(row.get(k, 0) or 0)
        if v > best_v:
            best_v, best_k = v, k
    return best_k.replace("emo_", "")


def _numeric(row: dict, field: str) -> float:
    if field == "eai":
        return _eai(row)
    if field == "evi":
        return _evi(row)
    return float(row.get(field, 0) or 0)


def _color_val(row: dict, field: str) -> str:
    if field == "dominant_emotion":
        return _dominant_emotion(row)
    if field == "label":
        return "Misinformation" if int(row.get("label", 0) or 0) == 1 else "Credible"
    return str(row.get(field, "unknown") or "unknown")


# ── Pure-Python statistics ────────────────────────────────────────────────────

def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _var(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mu = _mean(vals)
    return sum((v - mu) ** 2 for v in vals) / (n - 1)


def _std(vals: list[float]) -> float:
    return math.sqrt(max(_var(vals), 0.0))


def _median(vals: list[float]) -> float:
    sv = sorted(vals)
    n = len(sv)
    if n == 0:
        return 0.0
    mid = n // 2
    return (sv[mid - 1] + sv[mid]) / 2 if n % 2 == 0 else sv[mid]


def _pct(sv: list[float], p: float) -> float:
    n = len(sv)
    if n == 0:
        return 0.0
    pos = p * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return sv[lo] + (pos - lo) * (sv[hi] - sv[lo])


def _iqr_outlier_count(vals: list[float]) -> int:
    sv = sorted(vals)
    q1 = _pct(sv, 0.25)
    q3 = _pct(sv, 0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return sum(1 for v in vals if v < lo or v > hi)


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((v - mx) ** 2 for v in xs))
    dy = math.sqrt(sum((v - my) ** 2 for v in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def _zscore_norm(vals: list[float]) -> list[float]:
    mu = _mean(vals)
    sd = _std(vals)
    if sd < 1e-12:
        return [0.0] * len(vals)
    return [(v - mu) / sd for v in vals]


# ── Separability score for surprising pairs ───────────────────────────────────

def _separability(x_vals: list[float], y_vals: list[float],
                  labels: list[int]) -> float:
    """
    Distance between class centroids divided by pooled std dev
    for the 2D (x, y) space.  Labels must be 0 or 1.
    """
    x0 = [x_vals[i] for i in range(len(labels)) if labels[i] == 0]
    x1 = [x_vals[i] for i in range(len(labels)) if labels[i] == 1]
    y0 = [y_vals[i] for i in range(len(labels)) if labels[i] == 0]
    y1 = [y_vals[i] for i in range(len(labels)) if labels[i] == 1]
    if not x0 or not x1:
        return 0.0
    cx0, cy0 = _mean(x0), _mean(y0)
    cx1, cy1 = _mean(x1), _mean(y1)
    dist = math.sqrt((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2)
    pooled_std = math.sqrt(
        (_var(x0 + x1) + _var(y0 + y1)) / 2 + 1e-12
    )
    return dist / pooled_std


# ── K-means (Lloyd's algorithm) ───────────────────────────────────────────────

def _kmeans(points: list[tuple[float, float]], k: int,
            max_iter: int = 60, seed: int = 7) -> list[int]:
    """Return cluster assignments (length == len(points)) for k clusters."""
    n = len(points)
    if n <= k:
        return list(range(n)) + [0] * (k - n)
    rng = random.Random(seed)
    # k-means++ initialisation
    centroids: list[tuple[float, float]] = [rng.choice(points)]
    for _ in range(k - 1):
        dists = []
        for p in points:
            d = min((p[0]-c[0])**2 + (p[1]-c[1])**2 for c in centroids)
            dists.append(d)
        total = sum(dists)
        if total < 1e-15:
            centroids.append(rng.choice(points))
            continue
        r = rng.random() * total
        cum = 0.0
        for i, d in enumerate(dists):
            cum += d
            if cum >= r:
                centroids.append(points[i])
                break
        else:
            centroids.append(points[-1])

    assignments = [0] * n
    for _ in range(max_iter):
        # Assign
        new_assignments = []
        for p in points:
            best_c = min(range(k), key=lambda c: (p[0]-centroids[c][0])**2 + (p[1]-centroids[c][1])**2)
            new_assignments.append(best_c)
        if new_assignments == assignments:
            break
        assignments = new_assignments
        # Update centroids
        sums = [(0.0, 0.0, 0)] * k
        for i, c in enumerate(assignments):
            s = sums[c]
            sums[c] = (s[0] + points[i][0], s[1] + points[i][1], s[2] + 1)
        new_centroids = []
        for c in range(k):
            cnt = sums[c][2]
            if cnt == 0:
                new_centroids.append(centroids[c])
            else:
                new_centroids.append((sums[c][0] / cnt, sums[c][1] / cnt))
        centroids = new_centroids

    return assignments


def _cluster_summary(
    cluster_id: int,
    assignments: list[int],
    rows_sample: list[dict],
    x_field: str,
    y_field: str,
) -> dict[str, Any]:
    """Build a textual + numeric profile for one cluster."""
    idxs = [i for i, a in enumerate(assignments) if a == cluster_id]
    if not idxs:
        return {"id": cluster_id, "count": 0, "profile": "Empty cluster"}

    def vals(field: str) -> list[float]:
        return [_numeric(rows_sample[i], field) for i in idxs]

    # Centroid in original (un-normalised) scale
    cx = _mean(vals(x_field))
    cy = _mean(vals(y_field))

    # Label breakdown
    lab_counts = {0: 0, 1: 0}
    for i in idxs:
        lb = int(rows_sample[i].get("label", 0) or 0)
        lab_counts[lb] = lab_counts.get(lb, 0) + 1
    total = len(idxs)
    misinfo_pct = lab_counts[1] / total * 100

    # Dominant emotion in cluster
    emo_sums: dict[str, float] = {}
    for k in _EMO_KEYS:
        emo_sums[k] = _mean([float(rows_sample[i].get(k, 0) or 0) for i in idxs])
    dom_emo = max(emo_sums, key=lambda e: emo_sums[e]).replace("emo_", "")

    # High-level axis description
    def _level(v: float, all_v: list[float]) -> str:
        mu = _mean(all_v)
        sd = _std(all_v)
        if v > mu + 0.5 * sd:
            return "high"
        if v < mu - 0.5 * sd:
            return "low"
        return "mid"

    all_x = [_numeric(r, x_field) for r in rows_sample]
    all_y = [_numeric(r, y_field) for r in rows_sample]
    x_lbl = NUMERIC_FIELDS.get(x_field, x_field)
    y_lbl = NUMERIC_FIELDS.get(y_field, y_field)

    profile = (
        f"{_level(cx, all_x)} {x_lbl} · "
        f"{_level(cy, all_y)} {y_lbl} · "
        f"{dom_emo} dominant · "
        f"{misinfo_pct:.0f}% misinformation"
    )

    return {
        "id":           cluster_id,
        "count":        total,
        "cx":           round(cx, 4),
        "cy":           round(cy, 4),
        "misinfo_pct":  round(misinfo_pct, 1),
        "dom_emo":      dom_emo,
        "profile":      profile,
    }


# ── Caches ────────────────────────────────────────────────────────────────────

_SCATTER_CACHE: dict[tuple, dict] = {}
_PAIRS_CACHE:   dict[int, list]   = {}

# ── Public API ────────────────────────────────────────────────────────────────

def scatter_payload(
    rows: list[dict],
    x_field: str,
    y_field: str,
    color_field: str = "label",
    sample_n: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Return a scatter-ready payload (sampled for browser performance)."""
    cache_key = (x_field, y_field, color_field, sample_n, seed)
    if cache_key in _SCATTER_CACHE:
        return _SCATTER_CACHE[cache_key]

    rng = random.Random(seed)
    pool = rows if len(rows) <= sample_n else rng.sample(rows, sample_n)

    xs, ys, colors, texts, labels = [], [], [], [], []
    for r in pool:
        xs.append(_numeric(r, x_field))
        ys.append(_numeric(r, y_field))
        colors.append(_color_val(r, color_field))
        labels.append(int(r.get("label", 0) or 0))
        txt = str(r.get("text", "") or "")[:80]
        texts.append(txt)

    # Auto-insights
    r_val = _pearson(xs, ys)
    out_x = _iqr_outlier_count(xs)
    out_y = _iqr_outlier_count(ys)
    sep   = _separability(xs, ys, labels)

    def _insight_text() -> str:
        parts = []
        abs_r = abs(r_val)
        if abs_r >= 0.5:
            dir_ = "positive" if r_val > 0 else "negative"
            strength = "strong" if abs_r >= 0.7 else "moderate"
            parts.append(f"{strength.capitalize()} {dir_} correlation (r = {r_val:.2f})")
        elif abs_r >= 0.25:
            parts.append(f"Weak correlation (r = {r_val:.2f})")
        else:
            parts.append(f"No notable linear relationship (r = {r_val:.2f})")

        total_out = out_x + out_y
        if total_out > 0:
            parts.append(f"{total_out:,} IQR outlier(s) detected")

        if sep >= 1.5:
            parts.append(f"High class separation (score {sep:.2f}) — axes discriminate well")
        elif sep >= 0.7:
            parts.append(f"Moderate class separation (score {sep:.2f})")
        else:
            parts.append(f"Low class separation (score {sep:.2f}) — classes overlap")

        return " · ".join(parts)

    result = {
        "x":           xs,
        "y":           ys,
        "color":       colors,
        "text":        texts,
        "labels":      labels,
        "x_label":     NUMERIC_FIELDS.get(x_field, x_field),
        "y_label":     NUMERIC_FIELDS.get(y_field, y_field),
        "color_label": COLOR_FIELDS.get(color_field, color_field),
        "insight":     _insight_text(),
        "pearson_r":   round(r_val, 4),
        "outlier_x":   out_x,
        "outlier_y":   out_y,
        "separability": round(sep, 4),
        "n":           len(xs),
    }
    _SCATTER_CACHE[cache_key] = result
    return result


def surprising_pairs(rows: list[dict], top_n: int = 5) -> list[dict]:
    """
    Rank all (x, y) axis pairs by separability between label=0 and label=1.
    Uses a 2000-point sample for speed.
    """
    cache_key = len(rows)
    if cache_key in _PAIRS_CACHE:
        return _PAIRS_CACHE[cache_key]

    rng = random.Random(99)
    pool = rows if len(rows) <= 2000 else rng.sample(rows, 2000)
    labels = [int(r.get("label", 0) or 0) for r in pool]

    field_keys = list(NUMERIC_FIELDS.keys())
    field_vals: dict[str, list[float]] = {
        f: [_numeric(r, f) for r in pool] for f in field_keys
    }

    scored: list[dict] = []
    for fx, fy in combinations(field_keys, 2):
        xs = field_vals[fx]
        ys = field_vals[fy]
        # Variance filter: skip near-constant axes
        if _var(xs) < 1e-10 or _var(fy) < 1e-10 or _std(xs) < 1e-8 or _std(ys) < 1e-8:
            continue
        sep = _separability(xs, ys, labels)
        scored.append({
            "x":     fx,
            "y":     fy,
            "x_label": NUMERIC_FIELDS[fx],
            "y_label": NUMERIC_FIELDS[fy],
            "score": round(sep, 4),
            "hint":  f"{NUMERIC_FIELDS[fx]} vs {NUMERIC_FIELDS[fy]} — separability {sep:.2f}",
        })

    scored.sort(key=lambda d: d["score"], reverse=True)
    result = scored[:top_n]
    _PAIRS_CACHE[cache_key] = result
    return result


def clusters_payload(
    rows: list[dict],
    x_field: str,
    y_field: str,
    k: int,
    sample_n: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run k-means on the 2D projection and return assignments + summaries."""
    rng = random.Random(seed)
    pool = rows if len(rows) <= sample_n else rng.sample(rows, sample_n)

    raw_x = [_numeric(r, x_field) for r in pool]
    raw_y = [_numeric(r, y_field) for r in pool]

    # Normalise for clustering
    nx = _zscore_norm(raw_x)
    ny = _zscore_norm(raw_y)
    points = list(zip(nx, ny))

    assignments = _kmeans(points, k, seed=seed)

    # Compute centroid in original scale per cluster
    centroids_orig = []
    for c in range(k):
        idxs = [i for i, a in enumerate(assignments) if a == c]
        if idxs:
            cx = _mean([raw_x[i] for i in idxs])
            cy = _mean([raw_y[i] for i in idxs])
        else:
            cx, cy = 0.0, 0.0
        centroids_orig.append({"cx": round(cx, 4), "cy": round(cy, 4)})

    summaries = [
        _cluster_summary(c, assignments, pool, x_field, y_field)
        for c in range(k)
    ]

    return {
        "assignments": assignments,
        "centroids":   centroids_orig,
        "summaries":   summaries,
        "x":           raw_x,
        "y":           raw_y,
        "k":           k,
        "n":           len(pool),
    }


def selection_analysis(
    rows: list[dict],
    indices: list[int],
    x_field: str,
    y_field: str,
    all_x: list[float],
    all_y: list[float],
) -> dict[str, Any]:
    """Mini-analysis for lasso-selected points."""
    if not indices:
        return {"error": "No points selected"}

    sel_rows = [rows[i] for i in indices if i < len(rows)]
    if not sel_rows:
        return {"error": "Selection out of range"}

    sx = [_numeric(r, x_field) for r in sel_rows]
    sy = [_numeric(r, y_field) for r in sel_rows]

    label_counts = {0: 0, 1: 0}
    for r in sel_rows:
        lb = int(r.get("label", 0) or 0)
        label_counts[lb] = label_counts.get(lb, 0) + 1

    total = len(sel_rows)
    misinfo_pct = label_counts[1] / total * 100

    emo_means: dict[str, float] = {}
    for k in _EMO_KEYS:
        emo_means[k] = _mean([float(r.get(k, 0) or 0) for r in sel_rows])
    lead_emo = max(emo_means, key=lambda e: emo_means[e]).replace("emo_", "")

    # Deviation from global
    gx_mu = _mean(all_x)
    gy_mu = _mean(all_y)
    gx_sd = _std(all_x) or 1.0
    gy_sd = _std(all_y) or 1.0
    x_dev = (_mean(sx) - gx_mu) / gx_sd
    y_dev = (_mean(sy) - gy_mu) / gy_sd

    x_lbl = NUMERIC_FIELDS.get(x_field, x_field)
    y_lbl = NUMERIC_FIELDS.get(y_field, y_field)

    def _dir(z: float) -> str:
        if z >  0.5: return f"+{z:.2f}σ above average"
        if z < -0.5: return f"{z:.2f}σ below average"
        return "near dataset average"

    summary = (
        f"{total} posts selected · "
        f"{misinfo_pct:.0f}% misinformation · "
        f"dominant emotion: {lead_emo} · "
        f"{x_lbl}: {_dir(x_dev)} · "
        f"{y_lbl}: {_dir(y_dev)}"
    )

    return {
        "count":        total,
        "x_mean":       round(_mean(sx), 4),
        "x_median":     round(_median(sx), 4),
        "y_mean":       round(_mean(sy), 4),
        "y_median":     round(_median(sy), 4),
        "misinfo_pct":  round(misinfo_pct, 1),
        "lead_emo":     lead_emo,
        "x_dev_z":      round(x_dev, 3),
        "y_dev_z":      round(y_dev, 3),
        "summary":      summary,
        "label_counts": label_counts,
    }


def axis_recommendations(rows: list[dict], top_n: int = 3) -> list[dict]:
    """
    Lightweight single-axis recommendations by variance + separability heuristic.
    Returns fields most likely to show structure.
    """
    rng = random.Random(11)
    pool = rows if len(rows) <= 1500 else rng.sample(rows, 1500)
    labels = [int(r.get("label", 0) or 0) for r in pool]

    scored = []
    for f, lbl in NUMERIC_FIELDS.items():
        vals = [_numeric(r, f) for r in pool]
        v = _var(vals)
        if v < 1e-10:
            continue
        v0 = [vals[i] for i in range(len(labels)) if labels[i] == 0]
        v1 = [vals[i] for i in range(len(labels)) if labels[i] == 1]
        sep1d = 0.0
        if v0 and v1:
            d = abs(_mean(v1) - _mean(v0))
            ps = math.sqrt((_var(v0 + v1) + 1e-12))
            sep1d = d / ps
        scored.append({"field": f, "label": lbl, "variance": round(v, 6), "sep": round(sep1d, 4)})

    scored.sort(key=lambda d: d["sep"], reverse=True)
    return scored[:top_n]
