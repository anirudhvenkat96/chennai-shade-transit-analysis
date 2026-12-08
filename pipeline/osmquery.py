"""A small Overpass query helper for the one-off source fetch scripts (00_*).

The walk network download has its own, more patient client (overpass.py).
"""

from __future__ import annotations

import time

import requests

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
USER_AGENT = "transit-shade-pipeline/1.0 (research; open-data fetch)"


def run_query(ql: str, attempts_per_endpoint: int = 2) -> dict:
    """POST a query to each endpoint in turn. Raises SystemExit if all fail or the
    reply carries a remark (Overpass's sign that the data is incomplete)."""
    errors = []
    for url in ENDPOINTS:
        for _ in range(attempts_per_endpoint):
            try:
                reply = requests.post(url, data={"data": ql}, timeout=300,
                                      headers={"User-Agent": USER_AGENT})
                if reply.status_code == 200:
                    data = reply.json()
                    if data.get("remark"):
                        raise ValueError(f"remark: {data['remark']}")
                    return data
                errors.append(f"{url}: HTTP {reply.status_code}")
            except (requests.RequestException, ValueError) as exc:
                errors.append(f"{url}: {exc}")
            time.sleep(10)
    raise SystemExit("Overpass failed:\n  " + "\n  ".join(errors))
