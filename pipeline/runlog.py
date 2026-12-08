"""Resume log for an analysis run: SQLite, one row per stop. See REFACTOR_PLAN.md section 5.

A run folder holds everything one run produces:

    {base}/run.lock                      held while a process is writing
    {base}/current/run.sqlite            the resume log
    {base}/current/networks/             one network file per completed stop
    {base}/archive/{time}-{settings}/    earlier runs, moved here whole

For a city, {base} is outputs/{city}/run.

Guarantees:

- A completed stop is never selected or overwritten again.
- A stop is marked complete only after its network file is in place, and each
  stop is committed on its own. After an interruption, only the stop that was
  in progress is processed again.
- A run keeps the settings it started with. Different settings, or a stop that
  moved, changed mode or disappeared, stop the run with an explanation. Only
  new_run=True starts over, and it archives the old run first.

Only the standard library is used.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import math
import os
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Raise this when a code change alters results without changing any setting.
ANALYSIS_VERSION = 1
MAX_ATTEMPTS = 3
# Step 6: a stop with this diagnostic keeps and publishes its score, with a
# caveat, but is left out of city-wide and per-mode averages and of rankings.
HELD_OUT_FLAG = "limited_walk_network"

_STOP_ID = re.compile(r"[A-Za-z0-9_-]+")

_SCHEMA = (
    """CREATE TABLE run_meta (
        fingerprint TEXT NOT NULL,
        settings_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE stops (
        stop_id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        lon REAL NOT NULL,
        lat REAL NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'success', 'failed')),
        attempts INTEGER NOT NULL DEFAULT 0,
        shade_score REAL,
        mean_ndvi REAL,
        segments_total INTEGER,
        segments_shaded INTEGER,
        segments_missing INTEGER,
        network_file TEXT,
        error TEXT,
        updated_at TEXT,
        diagnostics TEXT
    )""",
)

COLUMNS = ("stop_id", "mode", "lon", "lat", "status", "attempts", "shade_score", "mean_ndvi",
           "segments_total", "segments_shaded", "segments_missing", "network_file", "error",
           "updated_at")


class RunLogError(Exception):
    """The run cannot continue."""


class RunLocked(RunLogError):
    """Another process is writing to this city's run."""


class SettingsChanged(RunLogError):
    """The analysis settings differ from the ones the run started with."""


class InputChanged(RunLogError):
    """A stop already in the run no longer matches the input."""


class MissingOutputs(RunLogError):
    """A completed stop has no network file."""


@dataclass(frozen=True)
class StopResult:
    """What processing one stop produces. Use None, not NaN, for no value."""
    shade_score: float | None
    mean_ndvi: float | None
    segments_total: int
    segments_shaded: int
    segments_missing: int
    network: dict                 # GeoJSON for the stop's streets
    diagnostics: dict | None = None      # step 6: distances and flags
    review: dict | None = None           # step 6: GeoJSON for a flagged stop


def is_held_out(row: dict) -> bool:
    """Whether a run-log row is left out of averages and rankings. Every summary,
    and later the export and the map, must use this."""
    return bool(json.loads(row.get("diagnostics") or "{}").get(HELD_OUT_FLAG, False))


# ── Settings ────────────────────────────────────────────────────────────────

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_settings(config, graph_fingerprint: str,
                   way_tags_fingerprint: str | None = None,
                   road_widths_fingerprint: str | None = None) -> dict:
    """Collect everything that affects a stop's result.

    `config` is a CityConfig. `graph_fingerprint` identifies the cached walk
    graph. The raster is identified by its contents, not its path.
    """
    data = config.data
    walk, ndvi = data["walk"], data["ndvi"]
    settings = {
        "analysis_version": ANALYSIS_VERSION,
        "graph": graph_fingerprint,
        "raster_sha256": file_sha256(config.path(ndvi["path"])),
        "ndvi_threshold": ndvi["threshold"],
        "ndvi_nodata": ndvi["nodata"],
        "utm_epsg": data["geo"]["utm_epsg"],
        "distance_m": walk["distance_m"],
        "method": walk["method"],
        "network_type": walk["network_type"],
        "segment_buffer_m": walk["segment_buffer_m"],
        "score_weighting": walk["score_weighting"],
        "missing_segment": walk["missing_segment"],
        "undirected": walk["undirected"],
        "trim_at_limit": walk["trim_at_limit"],
        "all_touched": False,
    }
    # Added only for the network method, so that earlier runs keep their settings.
    if walk["method"] == "network":
        if way_tags_fingerprint is None:
            raise RunLogError("the network method needs the way tags")
        settings["snap_to"] = "nearest_street_on_main_network"
        for key, value in walk["limited_walk"].items():
            settings[f"limited_{key}"] = float(value)
        for key, value in walk["snap"].items():
            settings[f"snap_{key}"] = float(value)
        settings["way_tags"] = way_tags_fingerprint
        settings["snap_overrides"] = sorted(
            [o["stop_id"], o["way_id"]] for o in data.get("snap_overrides", []))
        # Only for edge sampling, so that centre-line runs keep their settings.
        sampling = walk.get("sampling") or {}
        if sampling.get("method", "centre") == "edge":
            from pipeline.edgesample import sampling_settings
            if road_widths_fingerprint is None:
                raise RunLogError("edge sampling needs the road widths")
            for key, value in sampling_settings(walk).items():
                settings[f"sampling_{key}"] = json.dumps(value, sort_keys=True)
            settings["road_widths"] = road_widths_fingerprint
    return settings


def _canonical(settings: dict) -> str:
    # 600 and 600.0 are the same setting.
    normal = {k: float(v) if type(v) is int else v for k, v in settings.items()}
    return json.dumps(normal, sort_keys=True, allow_nan=False)


def settings_fingerprint(settings: dict) -> str:
    return hashlib.sha256(_canonical(settings).encode("utf-8")).hexdigest()


def read_stops(path: Path) -> list[dict]:
    """Read stations_input.geojson into the form that sync() expects."""
    with open(path, encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    return [{"stop_id": f["properties"]["stop_id"],
             "mode": f["properties"]["transit_type"],
             "lon": f["geometry"]["coordinates"][0],
             "lat": f["geometry"]["coordinates"][1]} for f in features]


# ── Files and locking ───────────────────────────────────────────────────────

def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class _FileLock:
    """An operating-system lock. It is released even if the process is killed,
    so a crash never leaves a stale lock behind."""

    def __init__(self, path: Path):
        self.handle = open(path, "a+b")
        try:
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise RunLocked(f"another process is using this run (lock file: {path})") from exc

    def release(self) -> None:
        if self.handle.closed:
            return
        if os.name == "nt":
            import msvcrt
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        self.handle.close()      # also releases a flock


# ── The run log ─────────────────────────────────────────────────────────────

class RunLog:
    """Use as a context manager, or call close()."""

    def __init__(self, run_dir: Path, connection: sqlite3.Connection, lock: _FileLock):
        self.run_dir = run_dir
        self.networks_dir = run_dir / "networks"
        self._db = connection
        self._lock = lock
        self.archived_to: Path | None = None

    # Opening

    @classmethod
    def open(cls, base_dir: Path | str, settings: dict, new_run: bool = False) -> "RunLog":
        """Start a run, or resume the current one.

        Raises SettingsChanged if the current run used other settings. With
        new_run=True the current run is archived and a new one starts.
        """
        base_dir = Path(base_dir)
        base_dir.mkdir(parents=True, exist_ok=True)
        lock = _FileLock(base_dir / "run.lock")
        connection = None
        try:
            current = base_dir / "current"
            archived_to = cls._archive(base_dir, current) if new_run else None
            (current / "networks").mkdir(parents=True, exist_ok=True)
            connection = cls._connect(current / "run.sqlite")
            cls._start_or_check(connection, settings)
        except BaseException:
            if connection is not None:
                connection.close()
            lock.release()
            raise
        run = cls(current, connection, lock)
        run.archived_to = archived_to
        return run

    @staticmethod
    def _connect(path: Path) -> sqlite3.Connection:
        # isolation_level=None: each statement commits unless a BEGIN is open.
        connection = sqlite3.connect(path, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    @staticmethod
    def _has_run(connection) -> bool:
        return connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'run_meta'"
        ).fetchone() is not None

    @classmethod
    def _start_or_check(cls, connection, settings: dict) -> None:
        fingerprint = settings_fingerprint(settings)
        if not cls._has_run(connection):
            connection.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA:
                connection.execute(statement)
            connection.execute("INSERT INTO run_meta VALUES (?, ?, ?)",
                               (fingerprint, _canonical(settings), _now()))
            connection.execute("COMMIT")
            return

        meta = connection.execute("SELECT * FROM run_meta").fetchone()
        if meta["fingerprint"] == fingerprint:
            # Runs started before step 6 have no diagnostics column.
            columns = [r["name"] for r in connection.execute("PRAGMA table_info(stops)")]
            if "diagnostics" not in columns:
                connection.execute("ALTER TABLE stops ADD COLUMN diagnostics TEXT")
            return
        old = json.loads(meta["settings_json"])
        new = json.loads(_canonical(settings))
        changes = "\n".join(
            f"  {key}: {old.get(key, '(not set)')!r} -> {new.get(key, '(not set)')!r}"
            for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key))
        raise SettingsChanged(
            f"The current run started on {meta['created_at']} with different settings:\n"
            f"{changes}\n"
            "Results from different settings are never mixed. Restore the old settings to "
            "resume, or start a new run (--new-run); the current one is then archived.")

    @classmethod
    def _archive(cls, base_dir: Path, current: Path) -> Path | None:
        database = current / "run.sqlite"
        if not database.is_file():
            return None
        connection = cls._connect(database)
        try:
            if not cls._has_run(connection):
                return None
            meta = connection.execute("SELECT * FROM run_meta").fetchone()
        finally:
            connection.close()       # Windows cannot move a folder with an open file
        stamp = re.sub(r"\D", "", meta["created_at"])[:14]
        name = f"{stamp}-{meta['fingerprint'][:8]}"
        target = base_dir / "archive" / name
        number = 2
        while target.exists():
            target = base_dir / "archive" / f"{name}-{number}"
            number += 1
        target.parent.mkdir(exist_ok=True)
        os.rename(current, target)
        return target

    def close(self) -> None:
        self._db.close()
        self._lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # Reading

    def rows(self) -> list[dict]:
        return [dict(r) for r in self._db.execute("SELECT * FROM stops ORDER BY stop_id")]

    def row(self, stop_id: str) -> dict | None:
        found = self._db.execute("SELECT * FROM stops WHERE stop_id = ?", (stop_id,)).fetchone()
        return dict(found) if found else None

    def progress(self) -> dict:
        """Counts from the database: total, pending, success and failed."""
        counts = dict(self._db.execute("SELECT status, COUNT(*) FROM stops GROUP BY status"))
        result = {key: counts.get(key, 0) for key in ("pending", "success", "failed")}
        result["total"] = sum(result.values())
        return result

    def work_list(self, max_attempts: int = MAX_ATTEMPTS) -> list[dict]:
        """Pending stops, and failed stops with attempts left. Never completed ones."""
        return [dict(r) for r in self._db.execute(
            "SELECT * FROM stops WHERE status = 'pending' "
            "OR (status = 'failed' AND attempts < ?) ORDER BY stop_id", (max_attempts,))]

    def missing_outputs(self) -> list[str]:
        return [r["stop_id"] for r in self.rows()
                if r["status"] == "success"
                and not (self.networks_dir / r["network_file"]).is_file()]

    # Writing

    def sync(self, stops: list[dict]) -> int:
        """Match the run to the input stops and add new ones as pending.

        Returns the number added. Nothing is changed if any stop already in the
        run has moved, changed mode or disappeared.
        """
        repeated = sorted(i for i, n in Counter(s["stop_id"] for s in stops).items() if n > 1)
        if repeated:
            raise InputChanged(f"the input repeats these stop_ids: {', '.join(repeated[:10])}")
        for stop in stops:
            if not _STOP_ID.fullmatch(stop["stop_id"]):
                raise InputChanged(f"stop_id {stop['stop_id']!r} cannot be used as a filename")

        incoming = {s["stop_id"]: s for s in stops}
        existing = {r["stop_id"]: r for r in self.rows()}
        problems = []
        for stop_id, row in existing.items():
            stop = incoming.get(stop_id)
            if stop is None:
                problems.append(f"{stop_id}: no longer in the input")
            elif stop["mode"] != row["mode"]:
                problems.append(f"{stop_id}: mode changed from {row['mode']} to {stop['mode']}")
            elif (abs(stop["lon"] - row["lon"]) > 1e-9
                  or abs(stop["lat"] - row["lat"]) > 1e-9):
                problems.append(f"{stop_id}: moved")
        if problems:
            shown = "\n".join(f"  {p}" for p in problems[:10])
            raise InputChanged(
                f"{len(problems)} stop(s) in the current run no longer match the input:\n{shown}\n"
                "Restore the input to resume, or start a new run (--new-run).")

        new = [s for s in stops if s["stop_id"] not in existing]
        self._db.execute("BEGIN IMMEDIATE")
        try:
            self._db.executemany(
                "INSERT INTO stops (stop_id, mode, lon, lat) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (stop_id) DO NOTHING",
                [(s["stop_id"], s["mode"], s["lon"], s["lat"]) for s in new])
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")
        return len(new)

    @staticmethod
    def _serialise(result: StopResult) -> str:
        """Check a result and return the network file's text."""
        for name in ("shade_score", "mean_ndvi"):
            value = getattr(result, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number or None, got {value!r}")
        for name in ("segments_total", "segments_shaded", "segments_missing"):
            int(getattr(result, name))        # fail here, before anything is written
        for extra in (result.diagnostics, result.review):
            json.dumps(extra, allow_nan=False)
        return json.dumps(result.network, ensure_ascii=False, allow_nan=False)

    def _require_open_stop(self, stop_id: str) -> None:
        row = self.row(stop_id)
        if row is None:
            raise RunLogError(f"{stop_id} is not in this run")
        if row["status"] == "success":
            raise RunLogError(f"{stop_id} is already complete and cannot be written again")

    def complete(self, stop_id: str, result: StopResult) -> None:
        """Write the network file, then mark the stop complete."""
        self._complete(stop_id, result, self._serialise(result))

    def _complete(self, stop_id: str, result: StopResult, network_text: str) -> None:
        self._require_open_stop(stop_id)       # before touching its network file
        filename = f"{stop_id}.geojson"
        _write_atomic(self.networks_dir / filename, network_text)
        if result.review is not None:
            (self.run_dir / "review").mkdir(exist_ok=True)
            _write_atomic(self.run_dir / "review" / filename,
                          json.dumps(result.review, ensure_ascii=False, allow_nan=False))
        self._mark_success(stop_id, result, filename)

    def _mark_success(self, stop_id: str, result: StopResult, filename: str) -> None:
        cursor = self._db.execute(
            "UPDATE stops SET status = 'success', attempts = attempts + 1, shade_score = ?, "
            "mean_ndvi = ?, segments_total = ?, segments_shaded = ?, segments_missing = ?, "
            "network_file = ?, error = NULL, updated_at = ?, diagnostics = ? "
            "WHERE stop_id = ? AND status != 'success'",
            # sqlite3 rejects some NumPy number types, so convert to plain ones.
            (None if result.shade_score is None else float(result.shade_score),
             None if result.mean_ndvi is None else float(result.mean_ndvi),
             int(result.segments_total), int(result.segments_shaded),
             int(result.segments_missing), filename, _now(),
             None if result.diagnostics is None
             else json.dumps(result.diagnostics, allow_nan=False), stop_id))
        if cursor.rowcount != 1:
            raise RunLogError(f"{stop_id} could not be marked complete")

    def fail(self, stop_id: str, error: str) -> None:
        self._require_open_stop(stop_id)
        self._db.execute(
            "UPDATE stops SET status = 'failed', attempts = attempts + 1, error = ?, "
            "updated_at = ? WHERE stop_id = ? AND status != 'success'",
            (error, _now(), stop_id))

    def repair(self, stop_id: str) -> None:
        """Reopen one completed stop whose network file is missing."""
        if stop_id not in self.missing_outputs():
            raise RunLogError(f"{stop_id} is not a completed stop with a missing network file")
        self._db.execute(
            "UPDATE stops SET status = 'pending', attempts = 0, shade_score = NULL, "
            "mean_ndvi = NULL, segments_total = NULL, segments_shaded = NULL, "
            "segments_missing = NULL, network_file = NULL, error = NULL, diagnostics = NULL, "
            "updated_at = ? "
            "WHERE stop_id = ?", (_now(), stop_id))

    def process_pending(self, process_stop, max_attempts: int = MAX_ATTEMPTS,
                        limit: int | None = None) -> dict:
        """Run process_stop(row) -> StopResult once for each stop that needs it.

        A stop that raises an Exception is recorded as failed, to be retried by
        a later call. Ctrl+C and other interruptions are not caught: the stop in
        progress stays unfinished. Returns progress().
        """
        missing = self.missing_outputs()
        if missing:
            raise MissingOutputs(
                f"{len(missing)} completed stop(s) have no network file: "
                f"{', '.join(missing[:10])}. Reopen each one with --repair STOP_ID.")
        for row in self.work_list(max_attempts)[:limit]:
            try:
                result = process_stop(row)
                network_text = self._serialise(result)
            except Exception as exc:
                self.fail(row["stop_id"], f"{type(exc).__name__}: {exc}")
                continue
            # Errors while saving are not the stop's fault, so they end the run.
            self._complete(row["stop_id"], result, network_text)
        return self.progress()

    def export_csv(self, path: Path | str) -> None:
        """Rebuild the CSV report from the database. Resume never reads it.

        Diagnostics, where a run has them, become one column each."""
        rows = self.rows()
        extra: dict = {}                      # an ordered set of names
        for row in rows:
            found = json.loads(row.pop("diagnostics", None) or "{}")
            extra.update(dict.fromkeys(found))
            row.update(found)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=[*COLUMNS, *extra], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        _write_atomic(Path(path), buffer.getvalue())
