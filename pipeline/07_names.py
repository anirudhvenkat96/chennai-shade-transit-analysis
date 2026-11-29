"""Name every stop, and list the names that need a person's decision.

Run from the repository root:

    python pipeline/07_names.py --city chennai

Reads outputs/{city}/stations_input.geojson, the names CSV, the saved lookups and
the review notes. Writes, under outputs/{city}/:

    stop_names.csv     one row per stop: stop_id, name and where it came from
    names_report.md    counts and the review table

No network is used unless --geocode is given. It looks up only the stops that
need an address and have none saved, one request a second, and saves each answer
to the city's cache file as it arrives.

The rules are in pipeline/naming.py. The same inputs give the same two files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import naming  # noqa: E402
from pipeline.config import REPO_ROOT, ConfigError, load_config  # noqa: E402

NAME_COLUMNS = ["stop_id", "mode", "name", "name_source", "needs_review", "review_reasons"]


def read_stops(path: Path) -> list[dict]:
    if not path.is_file():
        raise naming.NamingError(f"{path} does not exist; run the import first")
    with open(path, encoding="utf-8") as handle:
        features = json.load(handle)["features"]
    return [{"stop_id": p["stop_id"], "mode": p["transit_type"], "stop_name": p["stop_name"],
             "source_name": p["source_name"] or "", "name_en": p["name_en"] or "",
             "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1]}
            for f in features for p in [f["properties"]]]


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def geocode_missing(stops, cache: dict, cache_path: Path, rules: dict,
                    fetch=naming.nominatim, wait=None) -> tuple[int, list]:
    """Look up the stops with no usable saved lookup. Returns (saved, failures)."""
    waiting = [s for s in stops
               if naming.needs_lookup(s, rules) and naming.cached_for(s, cache) is None]
    saved, failures = 0, []
    for number, stop in enumerate(waiting, start=1):
        print(f"  looking up {number}/{len(waiting)}: {stop['stop_id']}", flush=True)
        try:
            row = naming.look_up(stop, rules, fetch, **({"wait": wait} if wait else {}))
        except Exception as error:          # one failure must not lose the others
            failures.append(f"{stop['stop_id']}: {error}")
            if len(failures) >= 5:
                failures.append("stopped after 5 failures; run again later")
                break
            continue
        if row is None:
            failures.append(f"{stop['stop_id']}: the lookup returned nothing")
            continue
        cache[stop["stop_id"]] = row
        write_atomic(cache_path, naming.csv_text(
            naming.CACHE_COLUMNS, [cache[i] for i in sorted(cache)]))
        saved += 1
    return saved, failures


def names_csv(results) -> str:
    return naming.csv_text(NAME_COLUMNS, [
        {"stop_id": r.stop_id, "mode": r.mode, "name": r.name, "name_source": r.source,
         "needs_review": "yes" if r.reasons else "no",
         "review_reasons": "; ".join(r.reasons)} for r in results])


def cell(text: str) -> str:
    return str(text).replace("|", "\\|")


def review_rows(results) -> list[list]:
    return [[f"`{r.stop_id}`", r.current or "(unnamed)", r.reading or "—", r.name or "(none)",
             "; ".join(r.reasons), r.suggestion or "Keep proposed"]
            for r in results if r.reasons]


def report(config, results) -> str:
    def table(headers, rows):
        def line(cells):
            return "| " + " | ".join(cell(c) for c in cells) + " |"
        return [line(headers), line(["---"] * len(headers)), *map(line, rows), ""]

    sources = Counter(r.source for r in results)
    repeats = Counter(r.name for r in results if r.source == "lookup")
    shared = {name: n for name, n in repeats.items() if n > 1}
    flagged = review_rows(results)
    settled = sum(r.settled for r in results)
    out = [f"# Stop names: {config.data['city']['name']}", "",
           f"{len(results)} stops. {len(flagged)} are flagged for review; {settled} more were "
           "accepted as they are (settled). "
           "Suggestions are not applied: an approved one is added to the names CSV.", "",
           "## Where the names come from", ""]
    out += table(["Source", "Stops"], sorted(sources.items(), key=lambda kv: (-kv[1], kv[0])))
    out += ["## Looked-up names shared by several stops", "",
            f"{sum(shared.values())} stops share {len(shared)} names. They are not numbered; "
            "`stop_id` keeps them distinct.", ""]
    out += table(["Name", "Stops"], sorted(shared.items(), key=lambda kv: (-kv[1], kv[0])))
    out += ["## Review", ""]
    out += table(["Stop ID", "Current name", "Tamil, by sound" if
                  (config.data["naming"]["local_script"] or {}).get("id") == "tamil"
                  else "Local name, by sound", "Proposed", "Why flagged",
                  "Suggested override"], flagged)
    return "\n".join(out)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Name a city's transit stops.")
    parser.add_argument("--city", required=True, help="city id, for example: chennai")
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    parser.add_argument("--geocode", action="store_true",
                        help="look up stops that have no saved lookup (uses the network)")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.city, args.root)
        rules = config.data["naming"]
        folder = config.root / "outputs" / config.city_id
        stops = read_stops(folder / "stations_input.geojson")
        cache_path = config.path(rules["reverse_geocode"]["cache"])
        cache = {r["stop_id"]: r for r in naming.read_csv(cache_path, naming.CACHE_COLUMNS)}
        notes = {r["stop_id"]: r for r in naming.read_csv(
            config.path(rules["review_notes"]), naming.REVIEW_COLUMNS)}
        if args.geocode:
            if not rules["reverse_geocode"]["enabled"]:
                raise naming.NamingError("reverse_geocode is not enabled for this city")
            saved, failures = geocode_missing(stops, cache, cache_path, rules)
            print(f"Saved {saved} new lookup(s)")
            for failure in failures:
                print(f"  failed: {failure}")
        results = naming.resolve(stops, config.name_overrides, cache, notes, rules)
    except (ConfigError, naming.NamingError) as exc:
        print(f"ERROR: {exc}\nNo names were written.", file=sys.stderr)
        return 1

    write_atomic(folder / "stop_names.csv", names_csv(results))
    write_atomic(folder / "names_report.md", report(config, results))
    print(f"Named {len(results)} stops for {config.data['city']['name']}")
    for source, count in Counter(r.source for r in results).most_common():
        print(f"  {source:<18} {count:>5}")
    unnamed = sum(not r.name for r in results)
    local = sum(naming.in_script(r.name, rules["local_script"]) for r in results)
    print(f"  without a name     {unnamed:>5}")
    print(f"  in local script    {local:>5}")
    print(f"  flagged for review {sum(bool(r.reasons) for r in results):>5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
