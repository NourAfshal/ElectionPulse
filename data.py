from __future__ import annotations

import hashlib
import json
import math
import os
import random
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

# ── Dataset path ──────────────────────────────────────────────────────────────
_HERE        = Path(__file__).resolve().parent
_DEFAULT_JSON = _HERE / "data" / "processing" / "posts_scored.json"
JSON_PATH    = Path(os.environ.get("POSTS_JSON", str(_DEFAULT_JSON)))

ENGAGEMENT_COLS = ["views", "retweets", "replies", "likeCount", "quoteCount"]

_STOPWORDS = {
    "a","an","the","and","or","but","if","then","so","to","of","in","on","at","for","from","with",
    "is","are","was","were","be","been","being","i","me","my","we","our","you","your","he","she",
    "they","them","it","this","that","these","those","as","by","not","no","yes","do","does","did",
    "have","has","had","will","would","can","could","should","may","might","just","very","more",
    "about","into","over","under","again","rt",
}


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic helpers
# ─────────────────────────────────────────────────────────────────────────────

def _stable_seed(post_id: Any) -> int:
    h = hashlib.sha256(str(post_id).encode()).digest()
    return int.from_bytes(h[:4], "big")


def _influence_tier(followers: int) -> str:
    if followers >= 100_000: return "mega"
    if followers >= 10_000:  return "macro"
    if followers >= 1_000:   return "micro"
    return "nano"


def _bot_score(followers: int, total_eng: int, rng: random.Random) -> float:
    base = rng.betavariate(1.5, 5.0)
    if followers < 200 and total_eng < 5:
        base = min(1.0, base + 0.20)
    elif followers < 50:
        base = min(1.0, base + 0.10)
    return round(base, 3)


def _reach_multiplier(followers: int, rng: random.Random) -> float:
    return round(1.0 + rng.random() * max(1.0, followers) ** 0.38, 2)


def _tokenize(text: str) -> list[str]:
    # lightweight tokenizer: keeps only alphabetic words, strips mentions/urls
    t = (text or "").lower()
    out: list[str] = []
    cur: list[str] = []
    for ch in t:
        if "a" <= ch <= "z":
            cur.append(ch)
        else:
            if cur:
                w = "".join(cur)
                cur = []
                if len(w) >= 3 and w not in _STOPWORDS:
                    out.append(w)
    if cur:
        w = "".join(cur)
        if len(w) >= 3 and w not in _STOPWORDS:
            out.append(w)
    return out


def _build_word_graph(row: dict[str, Any]) -> dict[str, Any]:
    """
    Word-node network derived ONLY from JSON fields:
    - main tweet text provides the vocabulary
    - retweet/quote/reply counts scale the weights (amplification proxy)
    """
    text = str(row.get("text", "") or "")
    toks = _tokenize(text)
    if not toks:
        return {"nodes": [], "links": []}

    rt = int(row.get("retweets", 0) or 0)
    rp = int(row.get("replies", 0) or 0)
    qt = int(row.get("quoteCount", 0) or 0)
    amp = 1.0 + math.log1p(max(rt + rp + qt, 0))

    freq: dict[str, float] = {}
    for w in toks:
        freq[w] = freq.get(w, 0.0) + amp

    top = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:26]
    vocab = [w for w, _ in top]
    vocab_set = set(vocab)
    counts = {w: c for w, c in top}

    # co-occurrence edges within a small window
    links_w: dict[tuple[str, str], float] = {}
    window = 3
    for i in range(len(toks)):
        a = toks[i]
        if a not in vocab_set:
            continue
        for j in range(i + 1, min(len(toks), i + 1 + window)):
            b = toks[j]
            if b not in vocab_set or b == a:
                continue
            u, v = (a, b) if a < b else (b, a)
            links_w[(u, v)] = links_w.get((u, v), 0.0) + amp

    nodes = [{"id": w, "count": round(counts[w], 2)} for w in vocab]
    links = [
        {"source": u, "target": v, "weight": round(w, 2)}
        for (u, v), w in sorted(links_w.items(), key=lambda kv: kv[1], reverse=True)[:60]
    ]
    return {"nodes": nodes, "links": links}


# ─────────────────────────────────────────────────────────────────────────────
# Graph generation (on demand)
# ─────────────────────────────────────────────────────────────────────────────

def _node_count(row: dict[str, Any]) -> int:
    rts     = int(row.get("retweets",   0) or 0)
    replies = int(row.get("replies",    0) or 0)
    quotes  = int(row.get("quoteCount", 0) or 0)
    return max(10, min(120, 10 + rts + replies + quotes))


def generate_cascade_graph(post_id: Any, row: dict[str, Any]) -> dict[str, Any]:
    rng        = random.Random(_stable_seed(post_id))
    node_count = _node_count(row)
    src_follow = max(int(row.get("followers", 0) or 0), 0)
    total_eng  = sum(int(row.get(c, 0) or 0) for c in ENGAGEMENT_COLS)
    src_id     = f"src_{post_id}"

    nodes: list[dict[str, Any]] = []
    links: list[dict[str, str]] = []

    nodes.append({
        "id": src_id, "depth": 0,
        "followers": src_follow, "is_source": True,
        "influence_tier":   _influence_tier(src_follow),
        "bot_score":        _bot_score(src_follow, total_eng, rng),
        "reach_multiplier": _reach_multiplier(src_follow, rng),
        "sentiment":        round(rng.uniform(-1.0, 1.0), 3),
    })

    assigned = 1
    queue: list[int] = [0]

    while assigned < node_count:
        parent_idx = queue.pop(0) if queue else None
        if parent_idx is None:
            break
        max_new = node_count - assigned
        if max_new <= 0:
            break
        n_kids = min(max_new, 1 + int(rng.random() * 5))
        for _ in range(n_kids):
            nid   = f"n_{post_id}_{assigned}"
            depth = nodes[parent_idx]["depth"] + 1
            rf    = rng.random()
            if rf < 0.80:
                f = 50 + int(rng.random() * 450)
            elif rf < 0.95:
                f = 1_000 + int(rng.random() * 9_000)
            else:
                f = 12_000 + int(rng.random() * 38_000)
            nodes.append({
                "id": nid, "depth": depth,
                "followers": f, "is_source": False,
                "influence_tier":   _influence_tier(f),
                "bot_score":        round(rng.betavariate(1.5, 5.0), 3),
                "reach_multiplier": _reach_multiplier(f, rng),
                "sentiment":        round(rng.uniform(-1.0, 1.0), 3),
            })
            links.append({"source": nodes[parent_idx]["id"], "target": nid})
            queue.append(len(nodes) - 1)
            assigned += 1

    while len(nodes) < node_count:
        nid  = f"n_{post_id}_{len(nodes)}"
        pick = 1 + int(rng.random() * (len(nodes) - 1))
        f    = 50 + int(rng.random() * 450)
        if rng.random() < 0.15:
            f = 1_000 + int(rng.random() * 15_000)
        nodes.append({
            "id": nid, "depth": nodes[pick]["depth"] + 1,
            "followers": f, "is_source": False,
            "influence_tier":   _influence_tier(f),
            "bot_score":        round(rng.betavariate(1.5, 5.0), 3),
            "reach_multiplier": _reach_multiplier(f, rng),
            "sentiment":        round(rng.uniform(-1.0, 1.0), 3),
        })
        links.append({"source": nodes[pick]["id"], "target": nid})

    return {"nodes": nodes, "links": links}


# ─────────────────────────────────────────────────────────────────────────────
# Cascade Flow Field — tier vector map
# ─────────────────────────────────────────────────────────────────────────────

_TIER_ORDER = ["nano", "micro", "macro", "mega"]
_TIER_IDX   = {t: i for i, t in enumerate(_TIER_ORDER)}


def build_flow_field(graph: dict[str, Any]) -> dict[str, Any]:
    """
    Transform a cascade graph into a 4×4 tier interaction vector field.

    Returns
    -------
    flow_matrix         : 4×4 list-of-lists of edge counts (row=source, col=target)
    flow_vectors        : list of per-cell dicts with count, imbalance, direction, etc.
    tier_order          : ["nano", "micro", "macro", "mega"]
    total_edges         : total link count
    row_totals          : per-source-tier outgoing edge counts
    global_flow_coherence : average directional concentration per active row (0–1)
    """
    n = len(_TIER_ORDER)

    # node_id → influence_tier
    node_tier: dict[str, str] = {}
    for nd in graph.get("nodes", []):
        node_tier[str(nd["id"])] = nd.get("influence_tier", "nano")

    # 4×4 count matrix
    matrix: list[list[int]] = [[0] * n for _ in range(n)]
    for lnk in graph.get("links", []):
        si = _TIER_IDX.get(node_tier.get(str(lnk.get("source", "")), "nano"), 0)
        ti = _TIER_IDX.get(node_tier.get(str(lnk.get("target", "")), "nano"), 0)
        matrix[si][ti] += 1

    total_edges = sum(matrix[si][ti] for si in range(n) for ti in range(n))
    row_totals  = [sum(matrix[si]) for si in range(n)]

    # Per-cell vector metadata
    flow_vectors: list[dict[str, Any]] = []
    for si, src in enumerate(_TIER_ORDER):
        for ti, tgt in enumerate(_TIER_ORDER):
            count   = matrix[si][ti]
            reverse = matrix[ti][si]
            net     = count - reverse
            rt      = row_totals[si]
            ns      = round(count / rt, 4) if rt > 0 else 0.0
            flow_vectors.append({
                "src_tier":            src,
                "tgt_tier":            tgt,
                "src_idx":             si,
                "tgt_idx":             ti,
                "count":               count,
                "reverse_count":       reverse,
                "net_imbalance":       net,
                "normalized_strength": ns,
                "row_total":           rt,
                "direction": "outward" if net > 0 else ("inward" if net < 0 else "balanced"),
            })

    # Global flow coherence — average of (max_cell / row_total) across active rows
    coh_vals = [
        max(matrix[si]) / row_totals[si]
        for si in range(n) if row_totals[si] > 0
    ]
    coherence = round(sum(coh_vals) / len(coh_vals), 4) if coh_vals else 0.0

    return {
        "flow_matrix":           matrix,
        "flow_vectors":          flow_vectors,
        "tier_order":            _TIER_ORDER,
        "total_edges":           total_edges,
        "row_totals":            row_totals,
        "global_flow_coherence": coherence,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Statistical Explorer
# ─────────────────────────────────────────────────────────────────────────────

_STATS_CACHE: dict[tuple, dict[str, Any]] = {}


def _se_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"mean":0.0,"median":0.0,"variance":0.0,"std":0.0,
                "p25":0.0,"p50":0.0,"p75":0.0,"p90":0.0,
                "skew":0.0,"min":0.0,"max":0.0,"count":0}
    sv  = sorted(vals)
    n   = len(sv)
    mu  = sum(sv) / n
    med = sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) * 0.5
    var = sum((v - mu) ** 2 for v in sv) / max(n - 1, 1)
    sd  = var ** 0.5
    def _pct(p: float) -> float:
        return round(sv[min(int(p * (n - 1)), n - 1)], 6)
    skew = (sum(((v - mu) / sd) ** 3 for v in sv) / n) if sd > 1e-9 else 0.0
    return {
        "mean": round(mu, 6), "median": round(med, 6),
        "variance": round(var, 6), "std": round(sd, 6),
        "p25": _pct(0.25), "p50": _pct(0.50), "p75": _pct(0.75), "p90": _pct(0.90),
        "skew": round(skew, 4), "min": round(sv[0], 6), "max": round(sv[-1], 6), "count": n,
    }


def _se_histogram_labeled(vals_labels: list[tuple], n_bins: int = 20) -> list[dict[str, Any]]:
    if not vals_labels:
        return []
    vals = [v for v, _ in vals_labels]
    lo, hi = min(vals), max(vals)
    if lo == hi:
        c0 = sum(1 for _, lb in vals_labels if lb == 0)
        c1 = len(vals_labels) - c0
        return [{"bin_start": round(lo, 4), "bin_end": round(hi, 4),
                 "count": len(vals), "label_0": c0, "label_1": c1}]
    width = (hi - lo) / n_bins
    bins = [{"bin_start": round(lo + i * width, 4), "bin_end": round(lo + (i+1) * width, 4),
             "count": 0, "label_0": 0, "label_1": 0} for i in range(n_bins)]
    for v, lb in vals_labels:
        idx = min(int((v - lo) / width), n_bins - 1)
        bins[idx]["count"] += 1
        if lb == 0:
            bins[idx]["label_0"] += 1
        else:
            bins[idx]["label_1"] += 1
    return bins


def _se_pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx  = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy  = sum((y - my) ** 2 for y in ys) ** 0.5
    return round(num / (dx * dy), 4) if dx > 1e-9 and dy > 1e-9 else 0.0


def stats_engine(sample_size: int | None = None, seed: int = 42) -> dict[str, Any]:
    """
    Compute descriptive and structural statistics over the raw dataset (or a sample).
    Pure Python — no NumPy or Pandas. Results are cached per (sample_size, seed).
    """
    key = (sample_size, seed)
    if key in _STATS_CACHE:
        return _STATS_CACHE[key]

    rows  = list(_RAW_BY_ID.values())
    total = len(rows)

    if sample_size is not None and sample_size < total:
        rng  = random.Random(seed)
        rows = rng.sample(rows, sample_size)

    n = len(rows)
    if n == 0:
        return {"dataset_size": total, "sample_size_used": 0}

    # Tier distribution
    tier_dist: dict[str, int] = {"nano": 0, "micro": 0, "macro": 0, "mega": 0}

    # Per-row signals
    scores:       list[float] = []
    log_eng:      list[float] = []
    log_depth:    list[float] = []
    tier_indices: list[float] = []
    labels:       list[int]   = []
    sl: list[tuple] = []
    el: list[tuple] = []
    dl: list[tuple] = []

    tier_engagement: dict[str, list[float]] = {"nano": [], "micro": [], "macro": [], "mega": []}
    tier_scores:     dict[str, list[float]] = {"nano": [], "micro": [], "macro": [], "mega": []}

    for r in rows:
        lb   = int(r.get("label", 0) or 0)
        sc   = float(r.get("probability", 0.0) or 0.0)
        vs   = int(r.get("views",     0) or 0)
        rt   = int(r.get("retweets",  0) or 0)
        rp   = int(r.get("replies",   0) or 0)
        lk   = int(r.get("likeCount", 0) or 0)
        fol  = int(r.get("followers", 0) or 0)
        tier = _influence_tier(fol)

        le = math.log1p(vs + rt + rp + lk)
        ld = math.log1p(rt + rp)  # spread proxy: retweets + replies (not tree depth)
        ti = float(_TIER_IDX.get(tier, 0))

        tier_dist[tier] += 1
        scores.append(sc);  log_eng.append(le);  log_depth.append(ld)
        tier_indices.append(ti);  labels.append(lb)
        sl.append((sc, lb));  el.append((le, lb));  dl.append((ld, lb))
        tier_engagement[tier].append(le)
        tier_scores[tier].append(sc)

    # Histograms with credible/misinfo breakdown
    score_bins      = _se_histogram_labeled(sl, n_bins=20)
    engagement_bins = _se_histogram_labeled(el, n_bins=20)
    depth_bins      = _se_histogram_labeled(dl, n_bins=20)

    # Per-tier box stats (5-number summary for client-side Plotly box trace)
    tier_box: dict[str, dict] = {}
    for t in ("nano", "micro", "macro", "mega"):
        te = tier_engagement[t]
        ts = tier_scores[t]
        tier_box[t] = {
            "engagement": _se_summary(te),
            "score":      _se_summary(ts),
            "count":      tier_dist[t],
        }

    # Correlation matrix: tier_index × score × log_engagement × log_spread
    var_names = ["Tier Index", "Score", "Log Engagement", "Log Spread"]
    var_vals  = [tier_indices, scores, log_eng, log_depth]
    corr_matrix = [
        [_se_pearson(var_vals[i], var_vals[j]) for j in range(4)]
        for i in range(4)
    ]

    n_cred = sum(1 for lb in labels if lb == 0)

    result: dict[str, Any] = {
        "dataset_size":         total,
        "sample_size_used":     n,
        "seed":                 seed,
        "tier_distribution":    tier_dist,
        "score_bins":           score_bins,
        "engagement_bins":      engagement_bins,
        "depth_bins":           depth_bins,
        "score_stats":          _se_summary(scores),
        "engagement_stats":     _se_summary(log_eng),
        "cascade_depth_stats":  _se_summary(log_depth),
        "tier_box":             tier_box,
        "correlation_matrix":   corr_matrix,
        "correlation_labels":   var_names,
        "label_distribution":   {"credible": n_cred, "misinformation": n - n_cred},
    }
    _STATS_CACHE[key] = result
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Temporal / credibility / shap derivation (on demand)
# ─────────────────────────────────────────────────────────────────────────────

def _build_timeline(row: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    total = max(sum(int(row.get(c, 0) or 0) for c in ENGAGEMENT_COLS), 1)
    prob  = float(row.get("probability", 0.5))
    burst = prob > 0.5
    hours = [0, 1, 2, 3, 4, 6, 8, 12, 18, 24, 36, 48, 72]
    timeline: list[dict[str, Any]] = []
    remaining = total
    for i, h in enumerate(hours):
        if remaining <= 0:
            break
        if i == len(hours) - 1:
            count = remaining
        else:
            frac  = rng.uniform(0.25, 0.45) if (burst and i == 0) else rng.uniform(0.05, 0.18)
            count = max(1, int(remaining * frac))
            remaining -= count
        timeline.append({"hour": h, "count": max(1, count)})
    return timeline


def _build_temporal(row: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    views   = int(row.get("views",      0) or 0)
    rts     = int(row.get("retweets",   0) or 0)
    replies = int(row.get("replies",    0) or 0)
    quotes  = int(row.get("quoteCount", 0) or 0)
    likes   = int(row.get("likeCount",  0) or 0)
    size    = max(views + rts + replies + quotes + likes, 1)
    prob    = float(row.get("probability", 0.5))

    burst_score   = round(min(1.0, max(0.0, prob * 1.1 + rng.uniform(-0.08, 0.08))), 3)
    lifespan      = round(max(30.0, 960.0 * (1.0 - prob) + rng.uniform(-30, 30)), 1)
    time_to_peak  = max(5, int(30 * (1.0 - prob) + rng.uniform(0, 20)))
    mean_interval = round(max(0.1, lifespan / size), 2)

    return {
        "size":              size,
        "lifespan_min":      lifespan,
        "burst_score":       burst_score,
        "time_to_peak_min":  time_to_peak,
        "mean_interval_min": mean_interval,
        "timeline":          _build_timeline(row, rng),
        "depth":             2 + int(prob * 2),
        "breadth":           size,
    }


def _effective_signals(row: dict[str, Any], graph: dict[str, Any]) -> dict[str, int]:
    """
    Engagement/follower signals with graph-aware fallbacks.
    Prefer raw dataset values; if missing/zero, derive conservative proxies
    from generated cascade structure.
    """
    nodes = graph.get("nodes", [])
    links = graph.get("links", [])
    non_src = [n for n in nodes if not n.get("is_source")]
    src = next((n for n in nodes if n.get("is_source")), {})
    activity = max(int(len(links)), 0)
    node_activity = max(int(len(non_src)), 0)

    raw_views = int(row.get("views", 0) or 0)
    raw_retweets = int(row.get("retweets", 0) or 0)
    raw_replies = int(row.get("replies", 0) or 0)
    raw_likes = int(row.get("likeCount", 0) or 0)
    raw_quotes = int(row.get("quoteCount", 0) or 0)
    raw_followers = int(row.get("followers", 0) or 0)

    fallback_retweets = activity
    fallback_replies = max(1, int(round(activity * 0.55))) if activity > 0 else node_activity
    fallback_likes = max(1, int(round(activity * 1.4))) if activity > 0 else node_activity
    fallback_views = max(1, int(round((fallback_retweets + fallback_replies + fallback_likes) * 8.0)))
    fallback_followers = int(src.get("followers", 0) or 0)

    return {
        "views": raw_views if raw_views > 0 else fallback_views,
        "retweets": raw_retweets if raw_retweets > 0 else fallback_retweets,
        "replies": raw_replies if raw_replies > 0 else fallback_replies,
        "likes": raw_likes if raw_likes > 0 else fallback_likes,
        # Quotes should remain data-truthful; no synthetic fallback.
        "quotes": raw_quotes,
        "followers": raw_followers if raw_followers > 0 else fallback_followers,
    }


def _build_credibility(row: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    non_src  = [n for n in graph["nodes"] if not n.get("is_source")]
    n        = max(len(non_src), 1)
    f_list   = sorted(nd["followers"] for nd in non_src) if non_src else [0]
    median_f = f_list[len(f_list) // 2]
    high_inf = sum(1 for nd in non_src if nd.get("influence_tier") in ("mega", "macro"))
    mean_reach = round(sum(float(nd.get("reach_multiplier", 1)) for nd in non_src) / n, 2)

    signals = _effective_signals(row, graph)

    return {
        "median_followers":      median_f,
        "pct_high_influence":    round(high_inf / n, 3),
        "unique_users":          len(non_src),
        "mean_reach_multiplier": mean_reach,
        "views":    int(signals["views"]),
        "retweets": int(signals["retweets"]),
        "replies":  int(signals["replies"]),
        "likes":    int(signals["likes"]),
        "quotes":   int(signals["quotes"]),
    }


def _build_shap_proxy(row: dict[str, Any], graph: dict[str, Any] | None = None) -> dict[str, float]:
    """
    Build non-negative contribution proportions for the UI.
    Values are clamped to >= 0 and normalized to sum to 1.
    """
    prob = float(row.get("probability", 0.5) or 0.5)
    anger = max(float(row.get("emo_anger", 0) or 0), 0.0)
    fear = max(float(row.get("emo_fear", 0) or 0), 0.0)
    joy = max(float(row.get("emo_joy", 0) or 0), 0.0)
    sadness = max(float(row.get("emo_sadness", 0) or 0), 0.0)
    disgust = max(float(row.get("emo_disgust", 0) or 0), 0.0)
    surprise = max(float(row.get("emo_surprise", 0) or 0), 0.0)
    if graph is not None:
        signals = _effective_signals(row, graph)
        views = max(float(signals["views"]), 0.0)
        retweets = max(float(signals["retweets"]), 0.0)
        replies = max(float(signals["replies"]), 0.0)
        likes = max(float(signals["likes"]), 0.0)
        followers = max(float(signals["followers"]), 0.0)
    else:
        views = max(float(row.get("views", 0) or 0), 0.0)
        retweets = max(float(row.get("retweets", 0) or 0), 0.0)
        replies = max(float(row.get("replies", 0) or 0), 0.0)
        likes = max(float(row.get("likeCount", 0) or 0), 0.0)
        followers = max(float(row.get("followers", 0) or 0), 0.0)

    raw = {
        "anger": anger * 0.30,
        "fear": fear * 0.30,
        "joy": joy * 0.16,
        "sadness": sadness * 0.22,
        "disgust": disgust * 0.20,
        "surprise": surprise * 0.14,
        "views_log": math.log1p(views) * 0.05,
        "retweets_log": math.log1p(retweets) * 0.07,
        "replies_log": math.log1p(replies) * 0.05,
        "likes_log": math.log1p(likes) * 0.04,
        "followers_log": math.log1p(followers) * 0.03,
        "text_credibility": max(1.0 - prob, 0.0) * 0.12,
        "burst_score": min(max(prob, 0.0), 1.0) * 0.18,
        "mean_interval_min": max(1.0 - prob, 0.0) * 0.06,
        "lifespan_min": max(1.0 - prob, 0.0) * 0.04,
    }
    total = sum(max(v, 0.0) for v in raw.values())
    if total <= 0:
        uniform = round(1.0 / max(len(raw), 1), 4)
        return {k: uniform for k in raw}
    return {k: round(max(v, 0.0) / total, 4) for k, v in raw.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Community infection forecast — empirical tier transition model
# ─────────────────────────────────────────────────────────────────────────────

_TIER_TRANS_CACHE: dict[str, dict[str, float]] | None = None

_TIERS = ["nano", "micro", "macro", "mega"]


def _get_tier_transition_matrix() -> dict[str, dict[str, float]]:
    """
    Build and cache a 4×4 empirical transition probability matrix.
    For each cascade in the dataset, the originating post's tier is the
    source state; every other post in that cascade is a target state.
    When the dataset has no multi-post cascades, derives the matrix from
    the actual tier distribution of all posts, weighted by tier proximity.
    """
    global _TIER_TRANS_CACHE
    if _TIER_TRANS_CACHE is not None:
        return _TIER_TRANS_CACHE

    counts: dict[str, dict[str, int]] = {t: {tt: 0 for tt in _TIERS} for t in _TIERS}
    totals: dict[str, int]            = {t: 0 for t in _TIERS}

    by_source: dict[str, list] = {}
    for r in _RAW_BY_ID.values():
        sid = str(r.get("source_id", "") or r.get("post_id", ""))
        by_source.setdefault(sid, []).append(r)

    for sid, posts in by_source.items():
        src_list = [p for p in posts if str(p.get("post_id", "")) == sid]
        src      = src_list[0] if src_list else posts[0]
        src_tier = _influence_tier(int(src.get("followers", 0) or 0))
        for p in posts:
            if str(p.get("post_id", "")) == sid:
                continue
            dst_tier = _influence_tier(int(p.get("followers", 0) or 0))
            counts[src_tier][dst_tier] += 1
            totals[src_tier]           += 1

    # When no cross-post cascade transitions exist, derive the matrix from
    # the actual tier distribution of every post in the dataset, weighted
    # by how close the destination tier is to the source tier.
    if not any(totals[t] > 0 for t in _TIERS):
        tier_dist: dict[str, int] = {t: 0 for t in _TIERS}
        for r in _RAW_BY_ID.values():
            t = _influence_tier(int(r.get("followers", 0) or 0))
            tier_dist[t] += 1

        for from_idx, from_t in enumerate(_TIERS):
            for to_idx, to_t in enumerate(_TIERS):
                # Spread is more probable within adjacent tiers
                proximity = 1.0 / (1.0 + abs(from_idx - to_idx) * 0.7)
                counts[from_t][to_t] = max(1, int(tier_dist[to_t] * proximity))
            totals[from_t] = sum(counts[from_t].values())

    matrix: dict[str, dict[str, float]] = {}
    for from_t in _TIERS:
        n = totals[from_t]
        if n > 0:
            matrix[from_t] = {to_t: counts[from_t][to_t] / n for to_t in _TIERS}
        else:
            matrix[from_t] = {to_t: 0.25 for to_t in _TIERS}

    _TIER_TRANS_CACHE = matrix
    return matrix


def _build_infection_forecast(row: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """
    Predict which influence-tier communities this post will spread into
    over the next two cascade generations.
    """
    trans = _get_tier_transition_matrix()

    # Current tier distribution from the cascade graph
    tier_counts: dict[str, int] = {t: 0 for t in _TIERS}
    for node in graph.get("nodes", []):
        t = node.get("influence_tier", "nano")
        if t in tier_counts:
            tier_counts[t] += 1
    total = max(sum(tier_counts.values()), 1)
    curr  = {t: tier_counts[t] / total for t in _TIERS}

    # Generation 1: multiply current distribution by transition matrix
    gen1 = {
        to_t: sum(curr[ft] * trans[ft][to_t] for ft in _TIERS)
        for to_t in _TIERS
    }
    # Generation 2: apply once more
    gen2 = {
        to_t: sum(gen1[ft] * trans[ft][to_t] for ft in _TIERS)
        for to_t in _TIERS
    }

    # Assign the four visual states
    states: dict[str, str] = {}
    for t in _TIERS:
        if tier_counts[t] > 0:
            states[t] = "active"
        elif gen1[t] >= 0.25:
            states[t] = "likely"
        elif gen2[t] >= 0.15 or gen1[t] >= 0.10:
            states[t] = "possible"
        else:
            states[t] = "safe"

    # Plain-language warning for non-experts
    likely_tiers  = [t for t in _TIERS if states[t] == "likely"]
    at_risk_tiers = [t for t in _TIERS if states[t] in ("likely", "possible")]

    if "mega" in likely_tiers:
        level = "critical"
        text  = ("This post is highly likely to reach mega-influencer accounts "
                 "(1 M+ followers) within the next cascade generation — extreme amplification risk.")
    elif "macro" in likely_tiers:
        level = "high"
        text  = ("Spread into macro-influencer accounts (100 K–1 M followers) "
                 "is predicted in the next generation — high amplification risk.")
    elif likely_tiers:
        names = " and ".join(t.title() for t in likely_tiers)
        level = "medium"
        text  = f"Likely spread into {names}-tier communities in the next cascade generation."
    elif at_risk_tiers:
        names = " and ".join(t.title() for t in at_risk_tiers)
        level = "low"
        text  = f"Possible spread into {names}-tier communities within two generations."
    else:
        level = "minimal"
        text  = "Spread appears contained within the current tier distribution — low amplification risk."

    return {
        "tier_counts":   tier_counts,
        "current_dist":  {t: round(curr[t], 4)  for t in _TIERS},
        "gen1_dist":     {t: round(gen1[t], 4)  for t in _TIERS},
        "gen2_dist":     {t: round(gen2[t], 4)  for t in _TIERS},
        "trans_prob":    {ft: {tt: round(trans[ft][tt], 4) for tt in _TIERS} for ft in _TIERS},
        "states":        states,
        "warning_level": level,
        "warning":       text,
    }


def _row_to_record(row: dict[str, Any]) -> dict[str, Any]:
    """Build the full diagnostic record for one row (called on demand)."""
    post_id = str(row["post_id"])
    rng     = random.Random(_stable_seed(post_id))
    graph   = generate_cascade_graph(post_id, row)
    temporal    = _build_temporal(row, rng)
    credibility = _build_credibility(row, graph)
    word_graph  = _build_word_graph(row)
    forecast    = _build_infection_forecast(row, graph)

    emotion = {
        "anger":    round(float(row.get("emo_anger",   0) or 0), 4),
        "fear":     round(float(row.get("emo_fear",    0) or 0), 4),
        "joy":      round(float(row.get("emo_joy",     0) or 0), 4),
        "sadness":  round(float(row.get("emo_sadness", 0) or 0), 4),
        "surprise": round(float(row.get("emo_surprise",0) or 0), 4),
        "disgust":  round(float(row.get("emo_disgust", 0) or 0), 4),
        "neutral":  round(float(row.get("emo_neutral", 0) or 0), 4),
    }

    return {
        "source_id":  post_id,
        "post_id":    post_id,
        "created_at": str(row.get("created_at", "")),
        "date":       str(row.get("date", "")),
        "lang":       str(row.get("lang", "en")),
        "url":        str(row.get("url", "")),
        "text":       str(row.get("text", "")),
        "claim_type": str(row.get("claim_type", "unknown")),
        "hashtags":   row.get("hashtags"),
        "label":      int(row.get("label", 0)),
        "prediction": {
            "probability": round(float(row.get("probability", 0.0)), 6),
            "shap":        _build_shap_proxy(row, graph),
        },
        "emotion":     emotion,
        "temporal":    temporal,
        "credibility": credibility,
        "graph":       graph,
        "word_graph":  word_graph,
        "forecast":    forecast,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loading — fast: reads JSON once, keeps raw rows only
# ─────────────────────────────────────────────────────────────────────────────

def _load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"\nDataset not found at:\n  {path}\n\n"
            "Set the POSTS_JSON environment variable:\n"
            "  Windows : set POSTS_JSON=C:\\Users\\Dell\\Desktop\\DV\\data\\processing\\posts_scored.json\n"
            "  Mac/Linux: export POSTS_JSON=/path/to/posts_scored.json\n"
        )
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    # newline-delimited JSON
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


# ── Load raw rows at startup (fast — no graph/temporal computation) ────────────
def iter_dataset(path: Path):
    # Keep a single ingestion path so both JSON-array and NDJSON are supported.
    for row in _load_dataset(path):
        if row:
            yield row

# Index raw rows by post_id for O(1) lookup
_RAW_BY_ID: dict[str, dict[str, Any]] = {}

for row in iter_dataset(JSON_PATH):
    _RAW_BY_ID[str(row["post_id"])] = row

# Lightweight feed-style list — used for the dropdown and /cascades endpoint
# Only carries what the UI needs to populate the selector; no heavy computation
SAMPLE_DATA = []

for r in _RAW_BY_ID.values():
    SAMPLE_DATA.append({
        "source_id": str(r["post_id"]),
        "post_id": str(r["post_id"]),
        "text": str(r.get("text", ""))[:120],
        "claim_type": str(r.get("claim_type", "unknown") or "unknown"),
        "created_at": str(r.get("created_at", "") or ""),
        "date": str(r.get("date", "") or ""),
        "lang": str(r.get("lang", "en") or "en"),
        "url": str(r.get("url", "") or ""),
        "label": int(r.get("label", 0)),
        "probability": round(float(r.get("probability", 0.0)), 6),
        "views": int(r.get("views", 0) or 0),
        "retweets": int(r.get("retweets", 0) or 0),
        "replies": int(r.get("replies", 0) or 0),
        "likes": int(r.get("likeCount", 0) or 0),
        "quotes": int(r.get("quoteCount", 0) or 0),
    })

SAMPLE_DATA.sort(key=lambda d: (d["probability"], d["views"], d["retweets"]), reverse=True)


# ── Anomaly Threshold Laboratory payload ──────────────────────────────────────
_ANOMALY_DATA_CACHE: list[dict[str, Any]] | None = None


def anomaly_data() -> list[dict[str, Any]]:
    """Compact per-post payload for the Anomaly Threshold Laboratory."""
    global _ANOMALY_DATA_CACHE
    if _ANOMALY_DATA_CACHE is not None:
        return _ANOMALY_DATA_CACHE
    rows: list[dict[str, Any]] = []
    for r in _RAW_BY_ID.values():
        rows.append({
            "post_id":     str(r["post_id"]),
            "probability": round(float(r.get("probability", 0.0) or 0.0), 4),
            "label":       int(r.get("label", 0)),
            "anger":       round(float(r.get("emo_anger",   0) or 0), 4),
            "fear":        round(float(r.get("emo_fear",    0) or 0), 4),
            "joy":         round(float(r.get("emo_joy",     0) or 0), 4),
            "sadness":     round(float(r.get("emo_sadness", 0) or 0), 4),
            "views":       int(r.get("views",     0) or 0),
            "retweets":    int(r.get("retweets",  0) or 0),
            "followers":   int(r.get("followers", 0) or 0),
            "claim_type":  str(r.get("claim_type", "unknown") or "unknown"),
            "text":        str(r.get("text", ""))[:120],
        })
    _ANOMALY_DATA_CACHE = rows
    return rows


# ── Anomaly Threshold Laboratory v2 ──────────────────────────────────────────
_AL_DS_CACHE:     dict[str, Any] | None = None
_AL_FILTER_CACHE: dict[str, dict[str, Any]] = {}

_AL_SKEYS = [
    "engagement_velocity", "emotion_intensity", "follower_absence",
    "cascade_breadth_ratio", "verified_absence",
]


def _al_median(sorted_vals: list[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    m = n // 2
    return sorted_vals[m] if n % 2 else (sorted_vals[m - 1] + sorted_vals[m]) * 0.5


def anomaly_lab_dataset() -> dict[str, Any]:
    global _AL_DS_CACHE
    if _AL_DS_CACHE is not None:
        return _AL_DS_CACHE

    # Pass 1: raw engagement scores for normalization denominator
    raw_ev: list[float] = []
    for d in SAMPLE_DATA:
        raw_ev.append(
            float(d.get("views",    0) or 0)
            + float(d.get("retweets", 0) or 0) * 10.0
            + float(d.get("replies",  0) or 0) * 5.0
        )
    max_ev = max(raw_ev) if raw_ev else 1.0
    max_ev = max_ev or 1.0

    # Pass 2: compute all signals
    posts: list[dict[str, Any]] = []
    for i, d in enumerate(SAMPLE_DATA):
        pid = str(d["post_id"])
        raw = _RAW_BY_ID.get(pid, {})
        followers = int(raw.get("followers", 0) or 0)
        retweets  = int(d.get("retweets",   0) or 0)
        replies   = int(d.get("replies",    0) or 0)
        emo_max = max(
            float(raw.get("emo_anger",    0) or 0),
            float(raw.get("emo_fear",     0) or 0),
            float(raw.get("emo_joy",      0) or 0),
            float(raw.get("emo_sadness",  0) or 0),
            float(raw.get("emo_surprise", 0) or 0),
            float(raw.get("emo_disgust",  0) or 0),
            float(raw.get("emo_neutral",  0) or 0),
        )
        ev  = min(raw_ev[i] / max_ev, 1.0)
        ei  = min(emo_max, 1.0)
        fa  = 1.0 - min(followers / 10000.0, 1.0)
        cbr = retweets / max(replies + retweets + 1, 1)
        va  = 1.0 if followers < 1000 else 0.0
        posts.append({
            "post_id":               pid,
            "text":                  d.get("text", "")[:120],
            "claim_type":            str(d.get("claim_type", "unknown") or "unknown"),
            "probability":           round(float(d.get("probability", 0.0)), 4),
            "label":                 int(d.get("label", 0)),
            "engagement_velocity":   round(ev,  4),
            "emotion_intensity":     round(ei,  4),
            "follower_absence":      round(fa,  4),
            "cascade_breadth_ratio": round(cbr, 4),
            "verified_absence":      va,
        })

    signal_stats: dict[str, dict[str, float]] = {}
    for k in _AL_SKEYS:
        vals = sorted(p[k] for p in posts)
        n = len(vals)
        signal_stats[k] = {
            "min":    round(vals[0]  if n else 0.0, 4),
            "max":    round(vals[-1] if n else 1.0, 4),
            "mean":   round(sum(vals) / max(n, 1),  4),
            "median": round(_al_median(vals),        4),
        }

    _AL_DS_CACHE = {"posts": posts, "signal_stats": signal_stats}
    return _AL_DS_CACHE


def anomaly_lab_filter(thresholds: dict[str, float]) -> dict[str, Any]:
    key = "|".join(
        f"{k}={round(float(thresholds.get(k, 0.0)), 4)}" for k in _AL_SKEYS
    )
    if key in _AL_FILTER_CACHE:
        return _AL_FILTER_CACHE[key]

    ds    = anomaly_lab_dataset()
    posts = ds["posts"]
    t_ev  = float(thresholds.get("engagement_velocity",   0.0))
    t_ei  = float(thresholds.get("emotion_intensity",     0.0))
    t_fa  = float(thresholds.get("follower_absence",      0.0))
    t_cbr = float(thresholds.get("cascade_breadth_ratio", 0.0))
    t_va  = float(thresholds.get("verified_absence",      0.0))

    flagged:       list[dict[str, Any]] = []
    scatter_flags: dict[str, bool]      = {}
    total_misinfo = 0
    for p in posts:
        if p["label"] == 1:
            total_misinfo += 1
        if (p["engagement_velocity"]   >= t_ev  and
                p["emotion_intensity"]     >= t_ei  and
                p["follower_absence"]      >= t_fa  and
                p["cascade_breadth_ratio"] >= t_cbr and
                p["verified_absence"]      >= t_va):
            flagged.append(p)
            scatter_flags[p["post_id"]] = True

    flagged_count = len(flagged)
    fake_count    = sum(1 for p in flagged if p["label"] == 1)
    real_count    = flagged_count - fake_count
    precision     = fake_count / flagged_count if flagged_count > 0 else 0.0
    recall        = fake_count / total_misinfo  if total_misinfo > 0  else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    top_posts = sorted(flagged, key=lambda p: p["probability"], reverse=True)[:10]

    all_avg = {k: ds["signal_stats"][k]["mean"] for k in _AL_SKEYS}
    if flagged:
        flagged_avg = {k: sum(p[k] for p in flagged) / len(flagged) for k in _AL_SKEYS}
    else:
        flagged_avg = {k: 0.0 for k in _AL_SKEYS}

    result: dict[str, Any] = {
        "flagged_count":    flagged_count,
        "fake_count":       fake_count,
        "real_count":       real_count,
        "precision":        round(precision, 4),
        "recall":           round(recall,    4),
        "f1":               round(f1,        4),
        "top_posts":        top_posts,
        "scatter_flags":    scatter_flags,
        "signal_averages":  {"all": all_avg, "flagged": flagged_avg},
    }
    _AL_FILTER_CACHE[key] = result
    return result


DATA_META = {
    "emotions": ["anger", "fear", "joy", "sadness", "surprise", "disgust", "neutral"],
    "labels": [
        {"value": 0, "name": "Credible"},
        {"value": 1, "name": "Misinformation"},
    ],
    "claim_types": sorted(
        {d.get("claim_type", "unknown") for d in SAMPLE_DATA if d.get("claim_type")},
        key=lambda s: str(s).lower(),
    ),
}


def anomaly_lab_posts() -> list[dict[str, Any]]:
    """Slim per-post payload for client-side anomaly lab filtering.
    Returns the normalized-signal posts from anomaly_lab_dataset()."""
    return anomaly_lab_dataset()["posts"]


def ecg_cascade_breakdown(limit: int = 2000, seed: int = 13) -> dict[str, Any]:
    """Group ECG points by cascade size and return directional gap stats per bucket."""
    payload = emotional_consensus_gap_sample(limit=limit, seed=seed)
    points  = payload.get("points", [])

    buckets: dict[str, list] = {"solo": [], "small": [], "medium": [], "large": []}
    for p in points:
        pc = p.get("peer_count", 0)
        if pc == 0:
            buckets["solo"].append(p)
        elif pc <= 3:
            buckets["small"].append(p)
        elif pc <= 10:
            buckets["medium"].append(p)
        else:
            buckets["large"].append(p)

    def _bucket_stats(pts: list) -> dict[str, Any]:
        if not pts:
            return {"count": 0, "avg_gap": 0.0, "amplified_pct": 0.0, "avg_gap_amplified": 0.0, "avg_gap_suppressed": 0.0}
        amp  = [p for p in pts if p.get("gap_direction") == "amplified"]
        sup  = [p for p in pts if p.get("gap_direction") == "suppressed"]
        return {
            "count":              len(pts),
            "avg_gap":            round(sum(p["gap_magnitude"] for p in pts) / len(pts), 4),
            "amplified_pct":      round(len(amp) / len(pts), 4),
            "avg_gap_amplified":  round(sum(p["gap_magnitude"] for p in amp) / len(amp), 4) if amp else 0.0,
            "avg_gap_suppressed": round(sum(p["gap_magnitude"] for p in sup) / len(sup), 4) if sup else 0.0,
        }

    result = {k: _bucket_stats(v) for k, v in buckets.items()}
    result["labels"] = ["Solo (no peers)", "Small (1–3)", "Medium (4–10)", "Large (11+)"]
    result["keys"]   = ["solo", "small", "medium", "large"]
    amp_count = sum(1 for p in points if p.get("gap_direction") == "amplified")
    result["overall_amplified_pct"] = round(amp_count / len(points), 4) if points else 0.0
    return result

def search_posts(query: str, limit: int = 40) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    if not q:
        return []
    out: list[dict[str, Any]] = []
    for r in SAMPLE_DATA:
        if q in str(r.get("text", "")).lower():
            out.append({
                "post_id": r["post_id"],
                "source_id": r["source_id"],
                "label": r["label"],
                "probability": r["probability"],
                "text": r["text"],
            })
            if len(out) >= limit:
                break
    return out


def scatter_sample(limit: int = 5000, seed: int = 13) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    ids = list(_RAW_BY_ID.keys())
    if not ids:
        return []
    k = min(max(200, int(limit)), len(ids))
    picks = rng.sample(ids, k=k) if k < len(ids) else ids

    pts: list[dict[str, Any]] = []
    for pid in picks:
        r = _RAW_BY_ID[pid]
        views = int(r.get("views", 0) or 0)
        likes = int(r.get("likeCount", 0) or 0)
        replies = int(r.get("replies", 0) or 0)
        retweets = int(r.get("retweets", 0) or 0)
        pts.append({
            "post_id": str(r["post_id"]),
            "probability": float(r.get("probability", 0.0) or 0.0),
            "label": int(r.get("label", 0) or 0),
            "claim_type": str(r.get("claim_type", "unknown") or "unknown"),
            "text_preview": str(r.get("text", "") or "")[:140],
            "engagement": {
                "views": views,
                "likes": likes,
                "replies": replies,
                "retweets": retweets,
                "total": views + likes + replies + retweets,
            },
            "emotion": {
                "anger": float(r.get("emo_anger", 0) or 0),
                "fear": float(r.get("emo_fear", 0) or 0),
                "joy": float(r.get("emo_joy", 0) or 0),
                "sadness": float(r.get("emo_sadness", 0) or 0),
                "surprise": float(r.get("emo_surprise", 0) or 0),
                "disgust": float(r.get("emo_disgust", 0) or 0),
            },
        })
    return pts

def compare_payload(post_id: str) -> dict[str, Any]:
    """
    Lightweight payload for comparison mode.
    Uses ONLY the raw dataset row (no graph/temporal build) for speed.
    """
    pid = str(post_id)
    row = _RAW_BY_ID[pid]
    followers = int(row.get("followers", 0) or 0)
    views = int(row.get("views", 0) or 0)
    likes = int(row.get("likeCount", 0) or 0)
    replies = int(row.get("replies", 0) or 0)
    retweets = int(row.get("retweets", 0) or 0)
    quotes = int(row.get("quoteCount", 0) or 0)
    total_eng = views + likes + replies + retweets + quotes
    emo = {
        "anger": float(row.get("emo_anger", 0) or 0),
        "fear": float(row.get("emo_fear", 0) or 0),
        "joy": float(row.get("emo_joy", 0) or 0),
        "sadness": float(row.get("emo_sadness", 0) or 0),
        "surprise": float(row.get("emo_surprise", 0) or 0),
        "disgust": float(row.get("emo_disgust", 0) or 0),
        "neutral": float(row.get("emo_neutral", 0) or 0),
    }
    dom = max(emo.items(), key=lambda kv: kv[1])[0] if emo else "unknown"
    return {
        "post_id": pid,
        "claim_type": str(row.get("claim_type", "unknown") or "unknown"),
        "text": str(row.get("text", "") or ""),
        "emotion": {k: round(v, 4) for k, v in emo.items()},
        "dominance": dom,
        "engagement": {
            "views": views,
            "likes": likes,
            "replies": replies,
            "retweets": retweets,
            "quotes": quotes,
        },
        "cascade_size": int(_node_count(row)),
        "model": {
            "probability": float(row.get("probability", 0.0) or 0.0),
            "label": int(row.get("label", 0) or 0),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Emotional Consensus Gap sample
# ─────────────────────────────────────────────────────────────────────────────

def emotional_consensus_gap_sample(
    limit: int = 2000,
    seed: int = 13,
    prob_threshold: float = 0.0,
) -> dict[str, Any]:
    """
    For each post, compute the gap between its own emotion vector and the
    weighted-mean emotion of its cascade peers (or claim_type fallback).
    Returns a dict with points list + summary statistics.
    """
    emo_keys = DATA_META["emotions"]

    # Group raw rows by source_id for cascade peer lookup
    by_source: dict[str, list] = {}
    for r in _RAW_BY_ID.values():
        sid = str(r.get("source_id", "") or r.get("post_id", ""))
        by_source.setdefault(sid, []).append(r)

    # Pre-compute per-claim_type mean emotion for fallback
    ct_emo_sums: dict[str, dict[str, float]] = {}
    ct_counts: dict[str, int] = {}
    for r in _RAW_BY_ID.values():
        ct = str(r.get("claim_type", "unknown") or "unknown")
        if ct not in ct_emo_sums:
            ct_emo_sums[ct] = {k: 0.0 for k in emo_keys}
            ct_counts[ct] = 0
        for k in emo_keys:
            ct_emo_sums[ct][k] += float(r.get(f"emo_{k}", 0) or 0)
        ct_counts[ct] += 1
    ct_emo_mean = {
        ct: {k: ct_emo_sums[ct][k] / max(ct_counts[ct], 1) for k in emo_keys}
        for ct in ct_emo_sums
    }

    rows = []
    for r in _RAW_BY_ID.values():
        prob = float(r.get("probability", 0.0) or 0.0)
        if prob < prob_threshold:
            continue
        post_id = str(r["post_id"])
        sid = str(r.get("source_id", "") or post_id)
        src_emo = {k: float(r.get(f"emo_{k}", 0) or 0) for k in emo_keys}

        peers = [p for p in by_source.get(sid, []) if str(p["post_id"]) != post_id]

        if peers:
            total_w = 0.0
            com_emo: dict[str, float] = {k: 0.0 for k in emo_keys}
            for p in peers:
                eng = sum(int(p.get(col, 0) or 0) for col in ["retweets", "replies", "likeCount", "quoteCount"])
                w = math.log1p(eng) + 0.1
                total_w += w
                for k in emo_keys:
                    com_emo[k] += float(p.get(f"emo_{k}", 0) or 0) * w
            com_emo = {k: com_emo[k] / total_w for k in emo_keys}
            community_source = "cascade"
        else:
            ct = str(r.get("claim_type", "unknown") or "unknown")
            ct_mean = ct_emo_mean.get(ct, {k: 0.0 for k in emo_keys})
            n = ct_counts.get(ct, 1)
            if n > 1:
                com_emo = {k: (ct_mean[k] * n - src_emo[k]) / (n - 1) for k in emo_keys}
            else:
                com_emo = dict(ct_mean)
            community_source = "claim_type_mean"

        gap = {k: round(com_emo[k] - src_emo[k], 4) for k in emo_keys}
        gap_mag = round(math.sqrt(sum(v ** 2 for v in gap.values())), 4)

        norm_s = math.sqrt(sum(v ** 2 for v in src_emo.values()))
        norm_c = math.sqrt(sum(v ** 2 for v in com_emo.values()))
        dot = sum(src_emo[k] * com_emo[k] for k in emo_keys)
        cosine_dist = round(1.0 - dot / (norm_s * norm_c), 4) if norm_s > 1e-9 and norm_c > 1e-9 else 1.0

        dom_gap = max(emo_keys, key=lambda k: abs(gap[k]))
        gap_direction = "amplified" if gap[dom_gap] > 0 else "suppressed"

        rows.append({
            "post_id":              post_id,
            "text_preview":         str(r.get("text", "") or "")[:140],
            "claim_type":           str(r.get("claim_type", "unknown") or "unknown"),
            "probability":          round(prob, 4),
            "label":                int(r.get("label", 0) or 0),
            "source_emotion":       {k: round(src_emo[k], 4) for k in emo_keys},
            "community_emotion":    {k: round(com_emo[k], 4) for k in emo_keys},
            "gap":                  gap,
            "gap_magnitude":        gap_mag,
            "cosine_distance":      cosine_dist,
            "dominant_gap_emotion": dom_gap,
            "gap_direction":        gap_direction,
            "community_source":     community_source,
            "peer_count":           len(peers),
        })

    rng = random.Random(seed)
    if len(rows) > limit:
        rows = rng.sample(rows, limit)
    rows.sort(key=lambda x: x["gap_magnitude"], reverse=True)

    avg_gap = round(sum(r["gap_magnitude"] for r in rows) / len(rows), 4) if rows else 0.0
    emo_counts: dict[str, int] = {}
    for r in rows:
        emo_counts[r["dominant_gap_emotion"]] = emo_counts.get(r["dominant_gap_emotion"], 0) + 1
    most_common = max(emo_counts, key=lambda k: emo_counts[k]) if emo_counts else "neutral"
    high_thr = avg_gap * 1.5
    high_count = sum(1 for r in rows if r["gap_magnitude"] >= high_thr)

    return {
        "points":                  rows,
        "avg_gap_magnitude":       avg_gap,
        "high_gap_threshold":      round(high_thr, 4),
        "high_gap_count":          high_count,
        "most_common_gap_emotion": most_common,
        "top_divergent_post":      rows[0] if rows else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Lazy record cache — full records built on first access, then cached
# ─────────────────────────────────────────────────────────────────────────────

_RECORD_CACHE: dict[str, dict[str, Any]] = {}


class _LazyDataByID:
    """
    Dict-like interface.  Full record is built on first access and cached.
    Startup cost: O(n) for raw JSON parse only.
    Per-request cost: one graph + temporal build, then free from cache.
    """

    def __contains__(self, key: str) -> bool:
        return key in _RAW_BY_ID

    def __getitem__(self, key: str) -> dict[str, Any]:
        if key not in _RAW_BY_ID:
            raise KeyError(key)
        if key not in _RECORD_CACHE:
            _RECORD_CACHE[key] = _row_to_record(_RAW_BY_ID[key])
        return _RECORD_CACHE[key]

    def keys(self):
        return _RAW_BY_ID.keys()

    def values(self):
        for k in _RAW_BY_ID:
            yield self[k]

    def items(self):
        for k in _RAW_BY_ID:
            yield k, self[k]


DATA_BY_ID: _LazyDataByID = _LazyDataByID()


# ─────────────────────────────────────────────────────────────────────────────
# Claim Type Browser payload  (lazy, computed once)
# ─────────────────────────────────────────────────────────────────────────────

_CLAIM_BROWSER_CACHE: dict[str, Any] | None = None

_CTB_EMO_KEYS = (
    "emo_anger", "emo_fear", "emo_joy", "emo_sadness",
    "emo_surprise", "emo_disgust", "emo_neutral",
)
_CTB_PUNCT = frozenset("#,.!?")


def build_claim_browser_payload() -> dict[str, Any]:
    """
    Group all posts by claim_type, compute per-group stats.
    Result is cached on first call; subsequent calls return the same object.
    """
    global _CLAIM_BROWSER_CACHE
    if _CLAIM_BROWSER_CACHE is not None:
        return _CLAIM_BROWSER_CACHE

    # Single pass: bucket raw rows by claim_type
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in _RAW_BY_ID.values():
        ct = str(row.get("claim_type") or "").strip() or "uncategorized"
        if ct not in groups:
            groups[ct] = []
        groups[ct].append(row)

    result_groups: list[dict[str, Any]] = []

    for ct, rows in groups.items():
        count      = len(rows)
        fake_count = sum(1 for r in rows if int(r.get("label", 0) or 0) == 1)
        real_count = count - fake_count
        fake_pct   = round(fake_count / count * 100, 1) if count else 0.0

        # avg_probability — ignore nulls
        probs: list[float] = []
        for r in rows:
            v = r.get("probability")
            if v is not None:
                try:
                    probs.append(float(v))
                except (ValueError, TypeError):
                    pass
        avg_probability = round(sum(probs) / len(probs), 3) if probs else 0.0

        # dominant_emotion: mean of each emo_* across group, pick highest mean
        emo_sums:   dict[str, float] = {k: 0.0 for k in _CTB_EMO_KEYS}
        emo_cnts:   dict[str, int]   = {k: 0   for k in _CTB_EMO_KEYS}
        for r in rows:
            for k in _CTB_EMO_KEYS:
                v = r.get(k)
                if v is not None:
                    try:
                        emo_sums[k] += float(v)
                        emo_cnts[k] += 1
                    except (ValueError, TypeError):
                        pass
        valid_means = {
            k: emo_sums[k] / emo_cnts[k]
            for k in _CTB_EMO_KEYS if emo_cnts[k] > 0
        }
        if valid_means:
            dom_emo_raw      = max(valid_means, key=lambda k: valid_means[k])
            dominant_emotion = dom_emo_raw[4:]      # strip "emo_" prefix
        else:
            dominant_emotion = "unknown"

        # top_hashtags: split → strip punct → lowercase → top 3 by frequency
        tag_freq: dict[str, int] = {}
        for r in rows:
            raw = r.get("hashtags") or []
            if isinstance(raw, str):
                tokens: list[str] = raw.split()
            else:
                tokens = []
                for item in raw:
                    tokens.extend(str(item).split())
            for tok in tokens:
                clean = "".join(ch for ch in tok if ch not in _CTB_PUNCT).lower().strip()
                if clean:
                    tag_freq[clean] = tag_freq.get(clean, 0) + 1
        top_hashtags = sorted(tag_freq, key=lambda k: tag_freq[k], reverse=True)[:3]

        # engagement totals — missing treated as 0
        total_views    = sum(int(r.get("views",     0) or 0) for r in rows)
        total_retweets = sum(int(r.get("retweets",  0) or 0) for r in rows)
        total_replies  = sum(int(r.get("replies",   0) or 0) for r in rows)
        total_likes    = sum(int(r.get("likeCount", 0) or 0) for r in rows)

        # posts list
        posts: list[dict[str, Any]] = []
        for r in rows:
            text    = str(r.get("text", "") or "")
            preview = (text[:140] + "…") if len(text) > 140 else text

            raw_prob = r.get("probability")
            prob     = float(raw_prob) if raw_prob is not None else 0.0

            label = int(r.get("label", 0) or 0)

            # per-post dominant emotion: key with the max emo value
            post_emos: dict[str, float] = {}
            for k in _CTB_EMO_KEYS:
                v = r.get(k)
                if v is not None:
                    try:
                        post_emos[k] = float(v)
                    except (ValueError, TypeError):
                        pass
            if post_emos:
                dom_k        = max(post_emos, key=lambda k: post_emos[k])
                dom_post_emo = dom_k[4:]            # strip "emo_"
                dom_post_val = post_emos[dom_k]
            else:
                dom_post_emo = "unknown"
                dom_post_val = 0.0

            views    = int(r.get("views",     0) or 0)
            retweets = int(r.get("retweets",  0) or 0)
            replies  = int(r.get("replies",   0) or 0)
            likes    = int(r.get("likeCount", 0) or 0)
            engagement = views + retweets + replies + likes

            posts.append({
                "post_id":           str(r.get("post_id", "")),
                "text_preview":      preview,
                "probability":       round(prob, 4),
                "label":             label,
                "dominant_emotion":  dom_post_emo,
                "views":             views,
                "retweets":          retweets,
                "replies":           replies,
                "likeCount":         likes,
                "claim_type":        ct,
                "created_at":        str(r.get("created_at", "") or ""),
                "engagement":        engagement,
                "emotion_intensity": round(dom_post_val, 4),
            })

        total_eng      = sum(p["engagement"] for p in posts)
        avg_engagement = round(total_eng / count, 1) if count else 0.0

        ei_vals = [p["emotion_intensity"] for p in posts]
        emotion_intensity = round(sum(ei_vals) / len(ei_vals), 4) if ei_vals else 0.0

        result_groups.append({
            "claim_type":        ct,
            "count":             count,
            "fake_count":        fake_count,
            "real_count":        real_count,
            "fake_pct":          fake_pct,
            "avg_probability":   avg_probability,
            "dominant_emotion":  dominant_emotion,
            "top_hashtags":      top_hashtags,
            "total_views":       total_views,
            "total_retweets":    total_retweets,
            "total_replies":     total_replies,
            "total_likes":       total_likes,
            "avg_engagement":    avg_engagement,
            "emotion_intensity": emotion_intensity,
            "posts":             posts,
        })

    # sort: fake_pct descending, tie-break by count descending
    result_groups.sort(key=lambda g: (-g["fake_pct"], -g["count"]))

    total_posts = sum(g["count"] for g in result_groups)

    _CLAIM_BROWSER_CACHE = {
        "claim_types":       result_groups,
        "total_claim_types": len(result_groups),
        "total_posts":       total_posts,
    }
    return _CLAIM_BROWSER_CACHE
