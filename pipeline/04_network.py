"""Build a city's walk network once and save it for the analysis.

Run from the repository root, with one of:

    python pipeline/04_network.py --city chennai --source overpass --osm-date 2026-04-16T20:00:00Z
    python pipeline/04_network.py --city chennai --source pbf

Both write data/{city}/interim/walk.npz. An existing graph is reused; pass
--refresh-network to build it again, or to switch source. The old file is kept
beside the new one, because a run started on it can only be resumed with it.

    overpass   downloads from the Overpass API. Each request is cached as soon
               as it succeeds, in cache/overpass/, so running the command again
               fetches only what is missing. --max-attempts limits the retries.
    pbf        reads the extract named in network.pbf in the city config.
               Download it yourself first. Needs pyrosm.

    python pipeline/04_network.py --city chennai --way-tags

reads the bridge, tunnel and layer tags of the saved graph's ways from the same
extract, into data/{city}/interim/way_tags.npz (needed by the network method).
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import REPO_ROOT, ConfigError, load_config  # noqa: E402
from pipeline.network import CityNetwork, download_arrays, graph_path, save_graph  # noqa: E402
from pipeline.overpass import (DEFAULT_MAX_ATTEMPTS, NetworkError,  # noqa: E402
                               OverpassFetcher, mark_complete, prepare_cache)


def osm_date(text: str) -> str:
    try:
        datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise argparse.ArgumentTypeError("use the form 2026-04-16T20:00:00Z") from None
    return text


def describe(path: Path, metadata: dict) -> str:
    source = metadata.get("source", "overpass")
    if source == "pbf":
        source = f"pbf ({metadata['extract_file']}, extract date {metadata['extract_date']})"
    return "\n".join([
        f"  file         {path}  ({path.stat().st_size / 1e6:.0f} MB)",
        f"  source       {source}",
        f"  map date     {metadata['osm_date'] or 'current at download time'}",
        f"  size         {metadata['nodes']:,} nodes, {metadata['edges']:,} edges (unsimplified)",
        f"  fingerprint  {metadata['fingerprint'][:16]}",
    ])


def check_reusable(old: dict, source: str, date: str | None) -> None:
    """Refuse to pass off a saved graph as the one that was asked for."""
    saved = old.get("source", "overpass")
    if saved != source:
        raise NetworkError(f"the saved graph came from {saved}, not {source}. "
                           "Pass --refresh-network to replace it.")
    if date and date != old["osm_date"]:
        raise NetworkError(f"the saved graph has map date {old['osm_date'] or 'current'}, "
                           f"not {date}. Pass --refresh-network to replace it.")


def save_way_tags(config, network, started: float) -> int:
    from pipeline.resources import describe_peak
    from pipeline.waytags import WayTags, build_way_tags, way_tags_path

    path = way_tags_path(config)
    tags = WayTags.load(path) if path.is_file() else None
    if tags and tags.graph_fingerprint == network.fingerprint:
        print("The way tags are already saved; nothing was built.")
    else:
        tags = build_way_tags(config, network)
        tags.save(path)
        print(f"\nSaved in {(time.monotonic() - started) / 60:.1f} minutes")
    print(f"  file         {path}  ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"  ways         {tags.metadata['ways']:,}, all found")
    for tag in ("bridge", "tunnel", "layer", "covered"):
        print(f"  with {tag:<8} {int((tags.table[tag] != '').sum()):,}")
    print(f"  not for snapping  {tags.blocked_count:,}")
    print(f"  fingerprint  {tags.fingerprint[:16]}")
    print(describe_peak())
    return 0


def save_road_widths(config, network, started: float) -> int:
    from pipeline.edgesample import RoadWidths, read_road_table, road_widths_path, save_road_table

    path = road_widths_path(config)
    if path.is_file() and RoadWidths.load(path).metadata["graph_fingerprint"] == network.fingerprint:
        print("The road widths are already saved; nothing was built.")
    else:
        table, metadata = read_road_table(config, network)
        save_road_table(path, table, metadata)
        print(f"\nSaved in {(time.monotonic() - started) / 60:.1f} minutes")
    table = RoadWidths.load(path).table
    print(f"  file         {path}  ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"  ways         {len(table['way_id']):,}")
    for tag in ("width", "lanes", "oneway"):
        print(f"  with {tag:<7} {int((table[tag] != '').sum()):,}")
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build a city's walk network.")
    parser.add_argument("--city", required=True)
    parser.add_argument("--source", choices=("overpass", "pbf"), default="overpass")
    parser.add_argument("--osm-date", type=osm_date,
                        help="overpass only: the map as it was then, "
                             "for example 2026-04-16T20:00:00Z")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS,
                        help="overpass only: attempts per request (default %(default)s)")
    parser.add_argument("--refresh-network", action="store_true",
                        help="build again even though a graph exists")
    parser.add_argument("--way-tags", action="store_true",
                        help="read bridge, tunnel and layer tags for the saved graph (step 6); "
                             "walk.npz is not changed")
    parser.add_argument("--road-widths", action="store_true",
                        help="read width, lanes and oneway tags for the saved graph, for edge "
                             "sampling (walk.sampling); walk.npz is not changed")
    parser.add_argument("--root", default=REPO_ROOT, help="repository root (default: this repo)")
    args = parser.parse_args(argv)
    if args.osm_date and args.source == "pbf":
        parser.error("--osm-date applies only to --source overpass; "
                     "an extract has its own date")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")

    started = time.monotonic()
    try:
        # The network never reads the NDVI raster, so it can be built before the export.
        config = load_config(args.city, args.root, require_raster=False)
        path = graph_path(config)
        if args.way_tags:
            return save_way_tags(config, CityNetwork.load(path), started)
        if args.road_widths:
            return save_road_widths(config, CityNetwork.load(path), started)
        old = None
        if path.is_file():
            old = CityNetwork.load(path).metadata
            if not args.refresh_network:
                check_reusable(old, args.source, args.osm_date)
                print("A walk network is already saved; nothing was built.")
                print(describe(path, old))
                return 0

        if args.source == "pbf":
            from pipeline.pbf import pbf_arrays
            arrays, metadata = pbf_arrays(config)
            cache = None
        else:
            import osmnx as ox
            tag = args.osm_date.replace(":", "") if args.osm_date else "current"
            cache = config.root / "cache" / "overpass" / f"{config.city_id}-{tag}"
            prepare_cache(cache, args.refresh_network)
            fetcher = OverpassFetcher(cache, ox.settings.overpass_url, args.max_attempts,
                                      log=lambda text: print(text, flush=True))
            arrays, metadata = download_arrays(config, args.osm_date, fetcher)

        if old:
            backup = path.with_name(f"walk-{old['fingerprint'][:8]}.npz")
            os.replace(path, backup)
            print(f"Previous graph kept as {backup}")
        metadata = save_graph(path, arrays, metadata)
        if cache:
            mark_complete(cache)
    except (ConfigError, NetworkError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        kept = " Finished requests stay in cache/." if args.source == "overpass" else ""
        print(f"\nInterrupted. No new graph was saved.{kept}", file=sys.stderr)
        return 130

    print(f"\nSaved the walk network in {(time.monotonic() - started) / 60:.1f} minutes")
    print(describe(path, metadata))
    return 0


if __name__ == "__main__":
    sys.exit(main())
