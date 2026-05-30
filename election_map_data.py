from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_XLSX = Path(__file__).resolve().parent / "data" / "processing" / "election_2024.xlsx"
_NS   = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"

_CACHE:   list[dict[str, Any]] | None = None
_SUMMARY: dict[str, Any]       | None = None


# ── xlsx parser ───────────────────────────────────────────────────────────────

def _col_idx(letters: str) -> int:
    """'A'→0, 'Z'→25, 'AA'→26 …"""
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _parse_xlsx(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as f:
                root = ET.parse(f).getroot()
                for si in root.findall(f"{{{_NS}}}si"):
                    shared.append(
                        "".join(t.text or "" for t in si.iter(f"{{{_NS}}}t"))
                    )

        with zf.open("xl/worksheets/sheet1.xml") as f:
            ws = ET.parse(f).getroot()

    rows: list[list[Any]] = []
    for row_el in ws.findall(f".//{{{_NS}}}row"):
        cells: dict[int, Any] = {}
        for c in row_el.findall(f"{{{_NS}}}c"):
            ref      = c.get("r", "A1")
            col_str  = "".join(ch for ch in ref if ch.isalpha())
            col_i    = _col_idx(col_str)
            t_attr   = c.get("t", "n")
            v_el     = c.find(f"{{{_NS}}}v")
            raw      = v_el.text if v_el is not None else None

            if raw is None:
                cells[col_i] = None
            elif t_attr == "s":
                cells[col_i] = shared[int(raw)]
            elif t_attr == "inlineStr":
                is_el = c.find(f"{{{_NS}}}is")
                cells[col_i] = "".join(
                    t.text or "" for t in is_el.iter(f"{{{_NS}}}t")
                ) if is_el is not None else None
            else:
                try:
                    cells[col_i] = float(raw)
                except ValueError:
                    cells[col_i] = raw

        if not cells:
            continue
        width = max(cells) + 1
        rows.append([cells.get(i) for i in range(width)])

    if not rows:
        return []
    header = [str(v) if v is not None else f"col{i}" for i, v in enumerate(rows[0])]
    return [
        {header[i]: row[i] if i < len(row) else None for i in range(len(header))}
        for row in rows[1:]
    ]


# ── helpers ───────────────────────────────────────────────────────────────────

def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v) if v is not None else default
    except (ValueError, TypeError):
        return default


# ── public API ────────────────────────────────────────────────────────────────

def load_county_data() -> list[dict[str, Any]]:
    """Return (cached) processed list of county election records."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    raw  = _parse_xlsx(_XLSX)
    out: list[dict[str, Any]] = []

    for rec in raw:
        fips_raw = rec.get("FIPS")
        if fips_raw is None:
            continue
        try:
            fips = str(int(float(fips_raw))).zfill(5)
        except (ValueError, TypeError):
            continue

        raw_t = _f(rec.get("Pct_Trump"))
        raw_h = _f(rec.get("Pct_Harris"))
        # Values stored as fractions (0–1) in the xlsx; convert to percentage points.
        pct_t = round(raw_t * 100, 2) if raw_t <= 1.0 else round(raw_t, 2)
        pct_h = round(raw_h * 100, 2) if raw_h <= 1.0 else round(raw_h, 2)
        w24   = str(rec.get("Winner_2024") or "").strip()

        out.append({
            "fips":         fips,
            "county":       str(rec.get("COUNTY_NAME") or "").strip(),
            "state":        str(rec.get("STATE_NAME")  or "").strip(),
            "state_abbr":   str(rec.get("STATE_ABBR")  or "").strip(),
            "votes_tot":    int(_f(rec.get("Votes_Tot"))),
            "votes_trump":  int(_f(rec.get("Votes_Trump"))),
            "votes_harris": int(_f(rec.get("Votes_Harris"))),
            "pct_trump":    pct_t,
            "pct_harris":   pct_h,
            "winner_2024":  w24,
            "margin":       round(pct_t - pct_h, 2),
        })

    _CACHE = out
    return _CACHE


def county_summary() -> dict[str, Any]:
    """Aggregate totals across all counties."""
    global _SUMMARY
    if _SUMMARY is not None:
        return _SUMMARY

    cs = load_county_data()
    if not cs:
        _SUMMARY = {}
        return _SUMMARY

    trump_c  = sum(1 for c in cs if c["winner_2024"] == "Trump")
    harris_c = sum(1 for c in cs if c["winner_2024"] == "Harris")
    tot_t    = sum(c["votes_trump"]  for c in cs)
    tot_h    = sum(c["votes_harris"] for c in cs)
    tot_v    = sum(c["votes_tot"]    for c in cs)

    _SUMMARY = {
        "total_counties":  len(cs),
        "trump_counties":  trump_c,
        "harris_counties": harris_c,
        "pct_trump":       round(tot_t / tot_v * 100, 2) if tot_v else 0.0,
        "pct_harris":      round(tot_h / tot_v * 100, 2) if tot_v else 0.0,
        "total_votes":     tot_v,
    }
    return _SUMMARY
