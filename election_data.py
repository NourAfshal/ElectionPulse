from __future__ import annotations

from datetime import date
from typing import Any

ELECTION_2024_META: dict[str, Any] = {
    "election_day": "2024-11-05",
    "office": "President of the United States",
    "cycle": "2024_general",
    "major_party_candidates": [
        {
            "name": "Donald J. Trump",
            "party": "Republican",
            "ticket_role": "presidential_nominee",
        },
        {
            "name": "Kamala D. Harris",
            "party": "Democratic",
            "ticket_role": "presidential_nominee",
        },
    ],
    "notes": "Sample analytics context for misinformation cascade monitoring; not official results.",
}

SWING_STATES_2024: list[dict[str, Any]] = [
    {
        "state": "Pennsylvania",    "abbr": "PA", "electoral_votes": 19,
        "narrative_focus": "Mail voting rules, counting pace, Philadelphia metro rumors",
        "misinformation_risk_index": 0.72,
    },
    {
        "state": "Georgia",         "abbr": "GA", "electoral_votes": 16,
        "narrative_focus": "Absentee ballots, signature rules, Fulton County claims",
        "misinformation_risk_index": 0.78,
    },
    {
        "state": "Wisconsin",       "abbr": "WI", "electoral_votes": 10,
        "narrative_focus": "Green Bay / Milwaukee reporting lag, drop-box narratives",
        "misinformation_risk_index": 0.65,
    },
    {
        "state": "Michigan",        "abbr": "MI", "electoral_votes": 15,
        "narrative_focus": "Detroit TCF narratives, auto industry claims",
        "misinformation_risk_index": 0.69,
    },
    {
        "state": "Arizona",         "abbr": "AZ", "electoral_votes": 11,
        "narrative_focus": "Maricopa counting, ballot chain-of-custody rumors",
        "misinformation_risk_index": 0.81,
    },
    {
        "state": "Nevada",          "abbr": "NV", "electoral_votes": 6,
        "narrative_focus": "Clark County processing time, late mail ballot frames",
        "misinformation_risk_index": 0.63,
    },
]

NATIONAL_POLLING_CONTEXT: dict[str, Any] = {
    "as_of": str(date(2024, 10, 15)),
    "generic_ballot_trend_note": "Illustrative field for tying narrative volume to polling windows.",
    "battleground_ad_spend_index": 1.24,
    "foreign_narrative_attention_index": 0.41,
}


def overview_payload() -> dict[str, Any]:
    return {
        "meta":   ELECTION_2024_META,
        "swing_states": SWING_STATES_2024,
        "national": NATIONAL_POLLING_CONTEXT,
        "misinformation_watch": {
            "top_themes": [
                "ballot irregularity",
                "voting machine conspiracy",
                "election rigging claim",
                "candidate health rumor",
                "general political comment",
            ],
            "recommended_api_queries": [
                "/api/v1/election/2024/overview",
                "/api/v1/election/2024/swing-states",
                "/api/v1/cascades",
            ],
        },
    }