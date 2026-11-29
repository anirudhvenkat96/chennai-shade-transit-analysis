"""Polite, resumable Overpass requests for the city network download.

OSMnx splits a large area into several requests. On its own it retries only
429 and 504, every 55 s with no limit, and fails outright on 502. This class
replaces its request function:

- each response is saved as soon as it succeeds, so a rerun fetches only the
  requests that are still missing;
- a busy server (429, 5xx), a network error, unreadable JSON, or a "remark"
  (Overpass's way of saying the data is incomplete) is retried with
  exponential backoff: 60 s, doubling, at most 15 minutes, 8 attempts in all
  by default;
- any other 4xx fails at once, because repeating it cannot help.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

DEFAULT_MAX_ATTEMPTS = 8
BASE_DELAY_S = 60
MAX_DELAY_S = 15 * 60
COMPLETE_MARKER = "COMPLETE"


class NetworkError(Exception):
    """The walk network cannot be downloaded or used."""


def backoff_delay(failures: int, base: float = BASE_DELAY_S, cap: float = MAX_DELAY_S) -> float:
    """Seconds to wait after the given number of failed attempts (1, 2, ...)."""
    return min(base * 2 ** (failures - 1), cap)


def prepare_cache(folder: Path, refresh: bool) -> None:
    """Make the cache folder ready for one download.

    A finished download is reused unless refresh is set, which sets it aside
    first. An unfinished download is always continued, even with refresh.
    """
    folder = Path(folder)
    if refresh and (folder / COMPLETE_MARKER).is_file():
        number = 1
        while (aside := folder.with_name(f"{folder.name}.previous-{number}")).exists():
            number += 1
        os.rename(folder, aside)
    folder.mkdir(parents=True, exist_ok=True)


def mark_complete(folder: Path) -> None:
    (Path(folder) / COMPLETE_MARKER).write_text("", encoding="ascii")


def _send(url: str, data: dict):
    """POST one query the way OSMnx does, after waiting for a free server slot."""
    import osmnx as ox

    ox._http._config_dns(ox.settings.overpass_url)
    if ox.settings.overpass_rate_limit:
        time.sleep(ox._overpass._get_overpass_pause(ox.settings.overpass_url))
    return requests.post(url, data=data, timeout=ox.settings.requests_timeout,
                         headers=ox._http._get_http_headers())


class OverpassFetcher:
    """Call it with OSMnx's request data; it returns the response JSON."""

    def __init__(self, cache_dir: Path, url: str, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 send=_send, sleep=time.sleep, log=print):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.cache_dir = Path(cache_dir)
        self.url = url.rstrip("/") + "/interpreter"
        self.max_attempts = max_attempts
        self._send, self._sleep, self._log = send, sleep, log
        self.requests_made = 0                  # sub-requests asked for
        self.from_cache = 0
        self.server_timestamps: set[str] = set()

    def cache_path(self, data: dict) -> Path:
        prepared = requests.Request("GET", self.url, params=data).prepare().url
        return self.cache_dir / f"{hashlib.sha1(prepared.encode('utf-8')).hexdigest()}.json"

    def __call__(self, data: dict) -> dict:
        self.requests_made += 1
        label = f"Overpass request {self.requests_made}"
        path = self.cache_path(data)
        cached = self._read_cache(path)
        if cached is not None:
            self.from_cache += 1
            self._log(f"{label}: already downloaded, read from the cache")
            return self._record(cached)

        for attempt in range(1, self.max_attempts + 1):
            self._log(f"{label}: attempt {attempt} of {self.max_attempts}")
            response, content, problem = self._try_once(data)
            if problem is None:
                self._save(path, content)       # saved before anything else happens
                self._log(f"{label}: done, {len(content) / 1e6:.1f} MB saved")
                return self._record(response)
            if attempt == self.max_attempts:
                raise NetworkError(
                    f"{label} failed {attempt} time(s); last problem: {problem}\n"
                    f"{self.requests_made - 1} earlier request(s) are saved in "
                    f"{self.cache_dir}. Run the same command again to fetch only the rest.")
            delay = backoff_delay(attempt)
            self._log(f"{label}: {problem}. Waiting {delay / 60:g} minute(s).")
            self._sleep(delay)

    def _try_once(self, data: dict):
        """Return (json, raw bytes, None), or (None, None, problem) to retry."""
        try:
            reply = self._send(self.url, data)
        except OSError as exc:                  # includes all requests errors
            return None, None, f"{type(exc).__name__}: {exc}"
        status = reply.status_code
        if status != 200:
            if 400 <= status < 500 and status not in (408, 429):
                raise NetworkError(f"Overpass rejected the query (HTTP {status}): "
                                   f"{reply.text[:500]}")
            return None, None, f"HTTP {status}"
        try:
            body = reply.json()
        except ValueError:
            return None, None, "HTTP 200 but the reply is not JSON"
        if not isinstance(body, dict) or "elements" not in body:
            return None, None, "HTTP 200 but the reply has no map data"
        if "remark" in body:
            return None, None, f"incomplete data ({body['remark']})"
        return body, reply.content, None

    def _record(self, response: dict) -> dict:
        stamp = response.get("osm3s", {}).get("timestamp_osm_base")
        if stamp:
            self.server_timestamps.add(stamp)
        return response

    @staticmethod
    def _read_cache(path: Path):
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_bytes())
        except ValueError:
            return None                         # damaged: fetch it again

    def _save(self, path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
