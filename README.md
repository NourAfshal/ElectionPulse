# The Anatomy of a Political Rumor

Interactive visual analytics dashboard for 2024 U.S. presidential election discourse, driven entirely by the real **posts_scored.json** dataset (429 757 posts). Built with FastAPI, Plotly, and D3.js.

---

## Table of Contents

1. [Project overview](#project-overview)
2. [Dashboard layout](#dashboard-layout)
3. [Panel summaries](#panel-summaries)
4. [Architecture](#architecture)
5. [Repository layout](#repository-layout)
6. [Data source & schema](#data-source--schema)
7. [Module reference](#module-reference)
   - [data.py](#datapy)
   - [charts.py](#chartspy)
   - [open_signal_explorer.py](#open_signal_explorerpy)
   - [main.py — API reference](#mainpy--api-reference)
   - [pipeline.py](#pipelinepy)
   - [election_data.py](#election_datapy)
8. [Local run](#local-run)
9. [Docker](#docker)
10. [Notes & limitations](#notes--limitations)

---

## Project overview

Each post in `posts_scored.json` carries a model-assigned **misinformation probability**, emotion scores, engagement metrics, and a claim type label. The dashboard lets analysts:

- Inspect individual posts through a cascade graph, emotion radar, risk gauge, and SHAP-proxy feature chart
- Freely explore 2D relationships across all 15 numeric fields with optional k-means clustering
- Compare multiple posts side-by-side
- Cluster posts by emotion or engagement using client-side k-means
- Browse posts grouped by claim type
- Explore 2024 county-level presidential election results

All data processing is pure Python — no Pandas, no NumPy. Cascade graphs, credibility signals, SHAP proxies, and tier-transition matrices are derived on demand from raw post fields and cached per post (or dataset-wide). The server prewarms the default post record in a background task at startup so first-request latency is minimal.

---

## Dashboard layout

All visualizations are displayed as stacked sections on a single scrollable page — no tab switching required. Sections appear in this order:

| # | Section | Render | Description |
|---|---------|--------|-------------|
| 1 | **Propagation** | D3 force graph | Retweet cascade network. Nodes sized by reach multiplier, colored by influence tier (nano / micro / macro / mega). High-influence % computed dynamically from graph nodes. |
| 2 | **Behavior** | Plotly | 7-axis emotion radar + credibility engagement bar. |
| 3 | **Model** | Plotly | Risk gauge (0–100 %) with verdict label and SHAP-proxy feature contributions. |
| 4 | **Post Comparison** | Plotly | Select up to 5 posts and compare on radar overlay and parallel-coordinates chart. |
| 5 | **Open Signal Explorer** | Plotly ScatterGL | Free-form 2D scatter across all 15 numeric fields. Axis selectors, clustering toggle (k-means k 2–6), lasso selection mini-analysis, and real-time auto-insights (Pearson r, IQR outliers, class separability). All computation in pure Python. |
| 6 | **Clusters** | Plotly | Client-side k-means grouping by emotion or engagement vector. Configurable k and sample size. |
| 7 | **Claim Type Browser** | Client-side HTML | Two-pane browse panel: left sidebar lists claim types with live search and sort; right panel shows per-type summary cards. |
| 8 | **Election Map** | Plotly choropleth | County-level 2024 presidential results. Counties colored by Trump–Harris margin. Loaded automatically on page load. |

---

## Panel summaries

### Propagation — Retweet Cascade Network
A D3 force-directed graph where every node is an account that interacted with the post and every edge is a retweet. Node size encodes the **reach multiplier** and node color maps to the **influence tier** — nano (< 1 K followers), micro (1 K–9 K), macro (10 K–99 K), and mega (≥ 100 K). The **High influence %** metric is computed directly from the embedded graph JSON at render time — it is the fraction of non-source amplifier nodes with tier `mega` or `macro`. A compact **Tier Composition** stacked bar shows the breakdown per tier.

### Behavior — Emotion Radar & Credibility Engagement Bar
A **7-axis radar chart** (anger, fear, joy, sadness, surprise, disgust, neutral) filled with a colored polygon. A second horizontal bar chart shows raw engagement totals on a log scale.

### Model — Risk Gauge & Feature Contributions
A **semicircular gauge** from 0 % to 100 % displaying the model's misinformation probability. Below it, a **SHAP-proxy bar chart** ranks the top feature contributions (emotion intensities, engagement signals, burst score, cascade lifespan).

### Post Comparison — Radar Overlay & Parallel Coordinates
Selecting 2–5 posts produces two charts. The **radar overlay** places all selected posts' emotion polygons on the same 7-axis chart. The **parallel-coordinates chart** traces each post as a polyline across model probability, cascade size, and engagement metrics.

### Open Signal Explorer
An open-ended 2D scatter explorer built around the **explore** analytical task — both the target and relevant variables start unknown.

- **Axis selectors** — X and Y dropdowns over all 15 numeric fields: probability, 7 emotions (anger, fear, joy, sadness, surprise, disgust, neutral), views, retweets, replies, likes, quotes, **Emotion Intensity** (peak of the 6 non-neutral emotion scores), and **Emotion Spread** (standard deviation across all 7 emotion scores).
- **Color encoding** — always by label (Credible / Misinformation) for consistent class-level comparison.
- **Auto-refresh** — scatter updates immediately on any axis change; no explicit submit button needed.
- **Clustering toggle** — the **Clustering Off / On** button is a stateful toggle. When on, k-means (k 2–6, adjustable via the inline slider) runs on a z-score-normalised 2D projection using Lloyd's algorithm with k-means++ initialisation. Centroid markers are overlaid; per-cluster profile cards describe dominant emotion, misinformation %, and axis level (high / mid / low).
- **Lasso selection** — drag to select points; a contextual panel appears with mean/median, misinformation %, dominant emotion, and z-score deviation from dataset averages.
- **Auto-insights** — a bar above the chart shows Pearson r, IQR outlier count, and class-separability assessment in plain English, updated on every fetch.
- **Axis recommendations** — a lightweight heuristic bar suggests the 3 most informative single axes by separability score to reduce the blank-canvas problem.

### Clusters — K-means Grouping
Posts are projected onto a scatter and grouped by **emotion vector** or **engagement vector** using client-side k-means (configurable k and sample size).

### Claim Type Browser
A two-pane layout: the **left sidebar** lists all claim types sortable by fake %, post count, or average probability, with a live search filter and mini fake-vs-real bar per type. The **right panel** shows a per-type summary strip and a responsive post card grid.

### Election Map — County-level Choropleth
A Plotly choropleth on Albers USA projection. Each county is filled on a diverging blue–white–red scale (−80 to +80 pp). Hovering shows name, winner, Trump %, Harris %, margin, and total votes.

---

## Architecture

```
Browser
  └─ GET /                        → Jinja2-rendered dashboard (server-side)
  └─ GET /api/v1/*                → JSON REST APIs
            │
            ▼
FastAPI  (main.py)
  ├─ data.py                 — dataset loader, lazy record cache
  ├─ charts.py               — Plotly figure builders
  ├─ open_signal_explorer.py — pure-Python scatter stats, k-means, surprising pairs
  ├─ pipeline.py             — viral feed aggregation, single-post diagnostic runner
  └─ election_data.py        — static 2024 election metadata
```

**Request lifecycle for a post detail view:**

1. Browser loads `/` with `?cascade_id=<post_id>`
2. `main.py` calls `DATA_BY_ID[post_id]` → triggers `_row_to_record` on first access
3. `_row_to_record` calls `generate_cascade_graph`, `_build_temporal`, `_build_credibility`, and `_build_shap_proxy`
4. `_plot_divs` renders 5 Plotly figures to static HTML `<div>` strings via `pio.to_html`
5. Jinja2 template injects all pre-rendered divs — no client-side API calls needed for the initial view

---

## Repository layout

```
DV/
├── main.py                          FastAPI app — all routes and view logic
├── data.py                          Dataset loader, record builder, sampling functions
├── charts.py                        Plotly figure builders
├── open_signal_explorer.py          Pure-Python OSE backend (scatter, k-means, pairs)
├── pipeline.py                      Viral feed + single-post diagnostic runner
├── election_data.py                 Static 2024 US election metadata
├── election_map_data.py             County xlsx parser (API endpoints retained)
├── templates/
│   └── dashboard.html               Jinja2 template — full dashboard UI + D3 + JS
├── static/
│   └── css/dashboard.css            Dashboard styling
├── requirements.txt                 Python dependencies
├── dockerfile                       Container build
└── data/
    └── processing/
        └── posts_scored.json        Required dataset (not included in repo)
```

---

## Data source & schema

### Environment variable

```bash
# Windows
set POSTS_JSON=C:\Users\Dell\Desktop\DV\data\processing\posts_scored.json

# Mac / Linux
export POSTS_JSON=/path/to/posts_scored.json
```

The app reads the path from `POSTS_JSON` at startup. If unset it falls back to the relative path `data/processing/posts_scored.json`.

### Expected post schema

| Field | Type | Description |
|-------|------|-------------|
| `post_id` | str | Unique post identifier |
| `source_id` | str | Source / root post ID for cascade grouping |
| `text` | str | Full post text |
| `probability` | float 0–1 | Model misinformation probability |
| `label` | int 0/1 | Ground-truth label (0 = credible, 1 = misinformation) |
| `claim_type` | str | Claim category (e.g. "ballot irregularity") |
| `created_at` | str ISO-8601 | Post timestamp |
| `followers` | int | Author follower count |
| `views` | int | View count |
| `retweets` | int | Retweet count |
| `replies` | int | Reply count |
| `likeCount` | int | Like count |
| `quoteCount` | int | Quote count |
| `emo_anger` … `emo_neutral` | float 0–1 | Per-emotion intensity scores (7 emotions) |

---

## Module reference

### data.py

Central data layer. Parses `posts_scored.json` once at import, then serves all requests from an in-memory index.

#### Public exports

| Name | Type | Description |
|------|------|-------------|
| `SAMPLE_DATA` | `list[dict]` | Lightweight post list (id, text preview, label, probability, engagement) |
| `DATA_META` | `dict` | Dataset-level metadata: emotion labels, class labels, claim type list |
| `DATA_BY_ID` | `_LazyDataByID` | Dict-like proxy — builds full record on first access, caches thereafter |
| `scatter_sample(limit, seed)` | function | Reproducible random sample for scatter charts (default 5 000) |
| `compare_payload(post_id)` | function | Lightweight compare payload for a single post (no graph build) |
| `search_posts(query, limit)` | function | Case-insensitive full-text search across post text |
| `build_claim_browser_payload()` | function | Groups all posts by `claim_type`, computes per-group stats. Cached after first call. |

#### Influence tier thresholds

| Tier | Follower range |
|------|---------------|
| nano | < 1 000 |
| micro | 1 000 – 9 999 |
| macro | 10 000 – 99 999 |
| mega | ≥ 100 000 |

---

### charts.py

All Plotly figure builders. Each function returns a `go.Figure`.

| Function | Chart type | Description |
|----------|-----------|-------------|
| `fig_radar(record)` | Scatterpolar | 7-axis emotion radar colored by dominant emotion |
| `fig_credibility(cred)` | Horizontal bar | Log-scaled engagement totals |
| `fig_gauge(probability)` | Indicator gauge | Risk gauge 0–100 % with color zones |
| `fig_shap(shap)` | Horizontal bar | Feature importances (excludes Retweet Interval and Text Credibility) |
| `fig_tier_breakdown(graph)` | Stacked bar | Percentage of cascade nodes per influence tier |

---

### open_signal_explorer.py

Pure-Python backend for the Open Signal Explorer. No NumPy, no Pandas.

| Function | Description |
|----------|-------------|
| `scatter_payload(rows, x, y, color, n)` | Samples up to `n` rows, computes Pearson r, IQR outlier counts, class separability score, and a natural-language insight string |
| `clusters_payload(rows, x, y, k)` | Runs k-means++ Lloyd's algorithm on z-score-normalised 2D projection; returns assignments, original-scale centroids, and per-cluster profile cards |
| `selection_analysis(rows, indices, x, y, all_x, all_y)` | Summarises a lasso selection: mean/median per axis, misinfo %, dominant emotion, z-score deviation from dataset averages |
| `axis_recommendations(rows, top_n)` | Ranks individual axes by 1D separability; returns top `top_n` as quick-start suggestions |

**Derived field definitions**

- **Emotion Intensity** — max of the 6 non-neutral emotion scores (anger, fear, joy, sadness, surprise, disgust). Represents the single strongest emotional signal in a post.
- **Emotion Spread** — sample standard deviation across all 7 emotion scores. High values indicate a post triggers multiple strong emotions simultaneously; low values indicate emotional focus.

---

### main.py — API reference

All endpoints return JSON. The dashboard page is served at `GET /`.

#### Dashboard

| Endpoint | Params | Description |
|----------|--------|-------------|
| `GET /` | `cascade_id` (optional) | Server-rendered dashboard. Loads the matching post and pre-renders 5 Plotly figures server-side. |

#### Open Signal Explorer endpoints

| Endpoint | Method | Params | Description |
|----------|--------|--------|-------------|
| `GET /api/v1/ose/fields` | GET | — | Returns all numeric and color field catalogues |
| `GET /api/v1/ose/scatter` | GET | `x`, `y`, `color`, `n` (200–8000) | Sampled scatter payload with auto-insights (Pearson r, IQR outliers, separability) |
| `POST /api/v1/ose/clusters` | POST | `{x, y, k}` | K-means (k 2–6) on z-score-normalised 2D projection; returns assignments, centroids, and cluster profile cards |
| `POST /api/v1/ose/selection` | POST | `{indices, x, y, all_x, all_y}` | Mini-analysis for lasso-selected point indices: mean/median, misinfo %, dominant emotion, z-score deviation |
| `GET /api/v1/ose/recommendations` | GET | — | Top 3 single-axis recommendations by separability score |

#### Post / search endpoints

| Endpoint | Params | Description |
|----------|--------|-------------|
| `GET /api/v1/search` | `q` (required), `limit` (1–80) | Full-text search across post text |
| `GET /api/v1/scatter` | `limit`, `seed` | Random sample for scatter plots |
| `GET /api/v1/compare/{post_id}` | — | Lightweight payload for one post |

#### Cascade / diagnostic endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/v1/cascades` | Summary list of all posts |
| `GET /api/v1/cascades/{source_id}` | Full record including graph, temporal, credibility, SHAP |
| `GET /api/v1/diagnostic/{post_id}` | Full record + all figures |
| `GET /api/v1/feed/viral` | Posts ranked by engagement proxy |

#### Election metadata endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/v1/election/2024/overview` | High-level 2024 election summary |
| `GET /api/v1/election/2024/swing-states` | Swing state results and margins |
| `GET /api/v1/election/2024/county-data` | County-level results + national summary |

#### Claim Type Browser

| Endpoint | Description |
|----------|-------------|
| `GET /api/v1/claim-browser` | Full grouped payload by claim type, sorted by fake % descending |

#### Health

| Endpoint | Description |
|----------|-------------|
| `GET /api/v1/health` | Service health check |
| `GET /health` | Minimal liveness probe |

---

### pipeline.py

Thin orchestration layer wrapping `data.py`.

| Function | Description |
|----------|-------------|
| `fetch_viral_feed(limit)` | Posts sorted by engagement proxy |
| `run_diagnostic(post_id)` | Loads record, builds all figures, returns figure keys alongside the record |

---

### election_data.py

Static metadata for the 2024 U.S. presidential election. No external calls.

| Export | Description |
|--------|-------------|
| `ELECTION_2024_META` | Election date, winner, total votes, turnout rate |
| `SWING_STATES_2024` | Per-state margin, winner, and electoral votes for key swing states |
| `overview_payload()` | Combines all metadata into a single response dict |

---

## Local run

```bash
cd DV
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8888
```

Open `http://127.0.0.1:8888/`

---

## Docker

```bash
docker build -f dockerfile -t rumor-dashboard:2024 .
docker run --rm -p 8888:8888 \
  -v "C:/Users/Dell/Desktop/DV/data:/data" \
  -e POSTS_JSON=/data/processing/posts_scored.json \
  rumor-dashboard:2024
```

---

## Notes & limitations

- **Lazy record cache** — full records are built on first `DATA_BY_ID[id]` access and cached. First-request latency for an uncached post is higher; subsequent requests are instant.
- **Background prewarming** — at startup a background task pre-builds the default post record so the first real request is fast.
- **No external ML inference** — the `probability` and `label` fields come directly from `posts_scored.json`. The dashboard visualises pre-scored data; it does not run a model at request time.
- **SHAP proxies** — feature importances are approximated from engagement and graph signals, not computed from the real model. They are directionally meaningful but not exact Shapley values.
- **Pure Python stats** — no NumPy or Pandas dependency. All aggregations (percentiles, standard deviations, k-means, Pearson r, IQR) are implemented in plain Python.
- **OSE sampling** — the Open Signal Explorer samples up to 4 000 points per scatter request and 2 000 points for surprising-pair computation to keep response times fast across the full 429 K dataset.
- **Single-page scroll layout** — all visualizations are stacked in a single scrollable page. The Clusters, Claim Type Browser, Election Map, and Open Signal Explorer load their data asynchronously after page load.

## License / attribution

No dedicated `LICENSE` file is included. Add one before distributing beyond coursework / personal use.
