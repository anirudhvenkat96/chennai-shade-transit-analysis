"""Tests for building the walk network (pipeline/overpass.py and pipeline/pbf.py).

Run from the repository root:

    python -m unittest tests.test_network -v

No internet connection and no pyrosm are needed. Overpass is replaced by fake
replies, and nothing waits: the delays are only recorded. The PBF test compares
the converter with OSMnx's own graph builder on the same few made-up streets; it
does not test pyrosm or a real extract.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
import zlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import osmnx as ox
import pandas as pd
import requests
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.network import ARRAYS, graph_to_arrays  # noqa: E402
from pipeline.overpass import (NetworkError, OverpassFetcher, backoff_delay,  # noqa: E402
                               mark_complete, prepare_cache)
from pipeline.pbf import (arrays_from_segments, read_pbf_header,  # noqa: E402
                          walk_filter_clauses, walkable)


class TempTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)


# ── Overpass ────────────────────────────────────────────────────────────────

class Reply:
    def __init__(self, status=200, body=None, text=None):
        if text is None:
            text = json.dumps({"elements": []} if body is None else body)
        self.status_code, self.text = status, text
        self.content = text.encode("utf-8")

    def json(self):
        return json.loads(self.text)


class FetcherTest(TempTest):
    def fetcher(self, replies, **options):
        """A fetcher that is given `replies` in turn. Records calls and waits."""
        self.sent, self.waits = [], []
        queue = list(replies)

        def send(url, data):
            self.sent.append(data["data"])
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        return OverpassFetcher(self.tmp, "https://example.invalid/api", send=send,
                               sleep=self.waits.append, log=lambda text: None, **options)

    def test_delay_doubles_from_60_seconds_up_to_15_minutes(self):
        self.assertEqual([backoff_delay(n) for n in range(1, 8)],
                         [60, 120, 240, 480, 900, 900, 900])

    def test_busy_server_and_network_errors_are_retried(self):
        fetch = self.fetcher([Reply(504), Reply(502), Reply(429),
                              requests.ConnectionError("no route"), Reply()])
        self.assertEqual(fetch({"data": "q1"}), {"elements": []})
        self.assertEqual(self.waits, [60, 120, 240, 480])

    def test_stops_after_eight_attempts_by_default(self):
        fetch = self.fetcher([Reply(504)] * 20)
        with self.assertRaises(NetworkError):
            fetch({"data": "q1"})
        self.assertEqual(len(self.sent), 8)
        self.assertEqual(self.waits, [60, 120, 240, 480, 900, 900, 900])
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_maximum_is_configurable(self):
        fetch = self.fetcher([Reply(504)] * 5, max_attempts=3)
        with self.assertRaises(NetworkError):
            fetch({"data": "q1"})
        self.assertEqual((len(self.sent), self.waits), (3, [60, 120]))

    def test_rerun_fetches_only_what_is_missing(self):
        first = self.fetcher([Reply(), Reply(), Reply(504), Reply(504)], max_attempts=2)
        first({"data": "q1"})
        self.assertEqual(len(list(self.tmp.glob("*.json"))), 1)   # saved straight away
        first({"data": "q2"})
        with self.assertRaises(NetworkError):
            first({"data": "q3"})
        self.assertEqual(len(list(self.tmp.glob("*.json"))), 2)

        again = self.fetcher([Reply()])
        for query in ("q1", "q2", "q3"):
            again({"data": query})
        self.assertEqual(self.sent, ["q3"])
        self.assertEqual((again.requests_made, again.from_cache), (3, 2))

    def test_incomplete_or_unreadable_replies_are_not_cached(self):
        fetch = self.fetcher([
            Reply(body={"elements": [], "remark": "runtime error: Query timed out"}),
            Reply(text="<html>server at capacity</html>"),
            Reply(body={"unexpected": True}),
        ], max_attempts=3)
        with self.assertRaises(NetworkError):
            fetch({"data": "q1"})
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_rejected_query_fails_at_once(self):
        fetch = self.fetcher([Reply(400, text="parse error")])
        with self.assertRaises(NetworkError):
            fetch({"data": "q1"})
        self.assertEqual((len(self.sent), self.waits), (1, []))

    def test_damaged_cache_file_is_fetched_again(self):
        fetch = self.fetcher([Reply()])
        fetch.cache_path({"data": "q1"}).write_text('{"elements": [', encoding="utf-8")
        self.assertEqual(fetch({"data": "q1"}), {"elements": []})
        self.assertEqual(self.sent, ["q1"])

    def test_refresh_continues_an_unfinished_download_only(self):
        folder = self.tmp / "chennai-current"
        prepare_cache(folder, refresh=False)
        (folder / "one.json").write_text("{}", encoding="utf-8")
        prepare_cache(folder, refresh=True)                       # unfinished: kept
        self.assertTrue((folder / "one.json").is_file())
        mark_complete(folder)
        prepare_cache(folder, refresh=False)                      # finished: reused
        self.assertTrue((folder / "one.json").is_file())
        prepare_cache(folder, refresh=True)                       # finished: set aside
        self.assertEqual(list(folder.iterdir()), [])
        self.assertTrue((self.tmp / "chennai-current.previous-1" / "one.json").is_file())


# ── PBF ─────────────────────────────────────────────────────────────────────

COORDS = {1: (80.200, 13.000), 2: (80.201, 13.000), 3: (80.202, 13.001),
          4: (80.203, 13.001), 5: (80.204, 13.002), 6: (80.203, 13.003),
          7: (80.205, 13.003), 8: (80.206, 13.004)}
WAYS = {10: [1, 2, 3], 20: [3, 4], 30: [2, 3],        # 30 runs parallel to part of 10
        40: [4, 5, 6, 4],                              # a loop
        50: [6, 7, 7, 8]}                              # a repeated node


def segments_for(ways: dict, tags: dict | None = None) -> pd.DataFrame:
    """One row per pair of neighbouring nodes, as pyrosm's edges frame has."""
    rows = []
    for way, nodes in ways.items():
        for u, v in pairwise(nodes):
            rows.append({"id": way, "u": u, "v": v, "highway": "residential",
                         "geometry": LineString([COORDS[u], COORDS[v]]),
                         **(tags or {}).get(way, {})})
    return pd.DataFrame(rows)


class PbfConversionTest(unittest.TestCase):
    def test_matches_the_graph_osmnx_builds(self):
        elements = [{"type": "node", "id": i, "lon": x, "lat": y}
                    for i, (x, y) in COORDS.items()]
        elements += [{"type": "way", "id": way, "nodes": list(nodes),
                      "tags": {"highway": "residential"}} for way, nodes in WAYS.items()]
        expected = graph_to_arrays(ox.graph._create_graph([{"elements": elements}], True))
        actual = arrays_from_segments(segments_for(WAYS), (80.0, 12.0, 81.0, 14.0),
                                      walk_filter_clauses())
        for name in ARRAYS:
            with self.subTest(array=name):
                if name in ("x", "y", "length"):
                    np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-9)
                else:
                    np.testing.assert_array_equal(actual[name], expected[name])

    def test_keeps_only_edges_with_both_ends_in_the_bbox(self):
        arrays = arrays_from_segments(segments_for({10: [1, 2, 3, 4]}),
                                      (80.0, 12.0, 80.2025, 14.0), walk_filter_clauses())
        self.assertEqual(arrays["node_id"].tolist(), [1, 2, 3])
        self.assertEqual(sorted(zip(arrays["u"].tolist(), arrays["v"].tolist())),
                         [(1, 2), (2, 1), (2, 3), (3, 2)])

    def test_walk_filter_follows_osmnx(self):
        cases = [
            ({"highway": "residential"}, True),
            ({"highway": "footway"}, True),
            ({"highway": "motorway"}, False),
            ({"highway": "motorway_link"}, False),
            ({"highway": "cycleway"}, False),
            ({"highway": "construction"}, False),
            ({"highway": "service", "service": "alley"}, True),
            ({"highway": "service", "service": "private"}, False),
            ({"highway": "residential", "access": "private"}, False),
            ({"highway": "residential", "access": "yes"}, True),
            ({"highway": "residential", "foot": "no"}, False),
            ({"highway": "pedestrian", "area": "yes"}, False),
            ({"highway": "primary", "sidewalk": "separate"}, False),
            ({"highway": "primary", "sidewalk:both": "separate"}, False),
            # the same tag, left in pyrosm's catch-all column
            ({"highway": "primary", "tags": json.dumps({"sidewalk:left": "separate"})}, False),
            ({"highway": "primary", "tags": json.dumps({"surface": "asphalt"})}, True),
            ({"highway": None}, False),
        ]
        frame = pd.DataFrame([tags for tags, _ in cases])
        result = walkable(frame, walk_filter_clauses()).tolist()
        for (tags, expected), actual in zip(cases, result):
            with self.subTest(tags=tags):
                self.assertEqual(actual, expected)


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes(out + bytes([value]))


def _number(field: int, value: int) -> bytes:
    return _encode_varint(field << 3) + _encode_varint(value)


def _data(field: int, value: bytes) -> bytes:
    return _encode_varint(field << 3 | 2) + _encode_varint(len(value)) + value


class PbfHeaderTest(TempTest):
    def write(self, blob: bytes) -> Path:
        head = _data(1, b"OSMHeader") + _number(3, len(blob))
        path = self.tmp / "test.osm.pbf"
        path.write_bytes(struct.pack(">I", len(head)) + head + blob)
        return path

    def test_reads_the_extract_date(self):
        block = (_data(16, b"test") + _number(32, 1767225600)
                 + _data(34, b"https://example.invalid/updates"))
        for name, blob in [("compressed", _data(3, zlib.compress(block))),
                           ("raw", _data(1, block))]:
            with self.subTest(blob=name):
                self.assertEqual(read_pbf_header(self.write(blob)), {
                    "timestamp": "2026-01-01T00:00:00Z",
                    "replication_url": "https://example.invalid/updates"})

    def test_rejects_a_file_that_is_not_pbf(self):
        path = self.tmp / "page.osm.pbf"
        path.write_bytes(b"<html>Not Found</html>")
        with self.assertRaises(NetworkError):
            read_pbf_header(path)


if __name__ == "__main__":
    unittest.main()
