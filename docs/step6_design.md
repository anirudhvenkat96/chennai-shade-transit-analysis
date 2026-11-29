# Step 6 design: 600 m network walking distance

Status: **approved 2026-11-29; built, and tested on made-up data, 50 stops and 8 fragment stops. The full run has not started.** Real-data results are in `REFACTOR_PLAN.md` section 7. Decisions are at the end. Only `walk.method` changes from 5b. Segment weighting, the undirected graph and the exclusion of missing NDVI stay.

## 1. No downloads, and no per-stop bbox query

There has been no per-stop download since step 4: `local_graph()` cuts each piece out of the saved `walk.npz`. Step 6 uses the same file, with the same fingerprint.

It does **not** build one NetworkX graph of the whole city. For each stop:

1. Find the start point (section 2).
2. Take every raw edge whose bounding box meets a window around the stop, with half-width `600 m + snap distance + 50 m`.
3. Simplify that piece, then make it undirected, with the same OSMnx functions as 5b. No `largest_component` call.
4. Walk from the start point.

- **Why the window is enough:** a point within a 600 m walk of the start is also within 600 m of it in a straight line.
- **Why edges are chosen by bounding box:** `raw_graph()` keeps an edge only if both ends are inside the window. The longest raw segment is 1,423 m (140 directed segments exceed 600 m), so it could drop the street beside the stop.
- **Whole streets (corrected while building):** this design first said that a street cut at the window edge differs only beyond the limit. **That was wrong.** A street that leaves the window and comes back, reached from both sides, was saved as two streets and would count twice. A made-up test found it; the length cross-check would not have. Now a cut street is followed to its real junction or dead end, and every junction or dead end of the city graph is marked so that simplification cannot merge through one whose other arms are outside the window. A test checks, on random made-up networks, that every street matches one from the whole graph.
- **Isolated loops:** OSMnx removes them by default. Step 6 keeps them (`remove_rings=False`) and gives each one an end, so it counts as one street.

### Memory (estimates, not measured)

| Item | Size |
|---|---|
| `walk.npz` | 19 MB on disk; 540,922 nodes and 1,196,942 directed edges |
| Graph arrays in memory | about 57 MB (from the stored array sizes) |
| Edge bounding boxes and indexes | about 50 MB more |
| One stop's local graph | tens of MB at most |
| Whole process, with the Python libraries | expected under 1 GB |
| Whole city as a NetworkX graph (not proposed) | likely 1 GB or more for the graph alone |

The 50-stop test records the actual peak. 5b took about 60 minutes for 1,179 stops (about 3 s each); step 6 time is untested.

## 2. Connecting a stop to the network

**Decided: snap to the nearest point on a street, not the nearest node.** This replaces the earlier rule ("nearest walk node", plan section 4.3 and decision 23).

- A node can be far along a street that passes beside the stop. In the raw graph, 69,422 directed segments exceed 100 m and 1,904 exceed 300 m.
- The nearest node may belong to a side street behind a wall, while the stop's own road is closer.

**Method:**

1. Find the closest point on any eligible **raw segment** (one OSM way each), measured in UTM 44N, then locate it on the simplified street. This matters because simplification can join a bridge to its ground approaches.
2. Do not add a node to the graph. If the point is `s` metres along street (u, v) of length L, start Dijkstra at u with distance `s` and at v with `L − s`. The street is not split, so it still counts once.
3. Measure along streets with the same great-circle lengths the graph stores. Straight-line distances are in UTM; the two can differ by up to about 0.5%.
4. The 600 m starts at the snapped point. The snap distance is not subtracted (as already decided).
5. If no eligible street is within 500 m, the stop fails with that reason.

### Flyovers, bridges and tunnels

`walk.npz` holds only way IDs, coordinates and lengths. It cannot tell a flyover from the road below.

- **Add a small side file** of way tags: `highway`, `bridge`, `tunnel`, `layer`, `covered`, for the way IDs in `walk.npz`, read from the same PBF. `walk.npz` and its fingerprint stay unchanged. The side file's hash joins the run settings.
- **Reading it: use pyrosm 0.29.1, already installed.** pyosmium is not needed. `bridge` and `tunnel` are default highway columns; `layer` and `covered` are requested with `extra_attributes`. All four were read from the 0.7 MB Helsinki sample shipped with pyrosm (2026-11-29). **Not yet confirmed on the January PBF.** The read asks for one row per way (`nodes=False`), keeps only these tags, and must find every way ID in `walk.npz`. It is a heavy step, and its memory use is unmeasured.
- **Rule:** a stop may not snap to a way that has a bridge (`bridge` other than `no`), a tunnel (`tunnel` other than `no` or `building_passage`) or a non-zero `layer`. These ways **stay walkable** if the walk reaches them through the network. `covered` is recorded but does not block a snap.
- **`building_passage` exception** (found in the sample): it is a passage through a building at street level, so it may be snapped to unless its `layer` is non-zero.
- **Check:** where the rule changes a stop's snap, report both the chosen and the rejected street. A stop that really is on a bridge needs a per-stop override.
- Elevated rail stations should then snap to the streets below.

### Medians and wide roads

Tags cannot solve this. A median or wall is often not mapped, and a station point in the middle of a divided road has no correct single side.

- **Use one start point.** Starting from both sides would let the walk cross a barrier for free.
- **Narrowed after the 50-stop test:** only a stop with a snap distance of 5 m or more is checked (`ambiguous_min_snap_m`).
- **Flag "ambiguous side":** look for other eligible streets within `snap distance + 20 m`. Flag the stop if the walk from the chosen point to the nearest point on one of them is over 150 m, or impossible. The walk is recorded only if it is within 600 m. This catches close streets that are far apart on foot.
- Both thresholds are starting values to review after the test. The flag does not change the score.
- It cannot detect a barrier that OSM shows as crossable, or a stop mapped on the wrong side. A flyover with no bridge tag is also missed.
- A confirmed wrong snap gets a per-stop override in the city config (way ID and reason).

## 3. Trimming at 600 m

For each street (u, v) of length L, with `d(n)` the walk distance to node n:

- from u, the reached interval is `[0, a]`, where `a = max(0, 600 − d(u))`;
- from v, it is `[L − b, L]`, where `b = max(0, 600 − d(v))`;
- **on the start street only**, add `[max(0, s − 600), min(L, s + 600)]`.

Limit all intervals to `[0, L]` and merge any that overlap.

**The third interval is missing from the rule in section 4.3.** With a start point inside a street, and especially one whose ends are both over 600 m away, that rule would give `a = b = 0` and drop the stop's own street.

- A street counts once, even with two or three pieces. Its geometry is then a MultiLineString.
- NDVI is sampled on the reached pieces only, as one combined 8 m buffer per street, in one batch per stop.
- Pieces under 1 m are dropped as rounding noise. Anything longer counts as a full segment until step 7, as already decided. The report shows how many streets have under 10 m reached.
- A short piece's buffer can contain few pixel centres, or none. With none, it is "missing" and excluded; report these.

**Recorded for each segment:** `length_full_m`, `length_reached_m`, `trimmed`, `pieces`, and the reached intervals in metres from u.

**Recorded for each stop:** total reached length, shaded reached length, and trimmed street count. Step 6 does not score by length; these let step 7 be checked against step 6.

## 4. Disconnected fragments

The flaw comes from the two "largest connected piece" steps. Step 6 has neither. Dijkstra from the start point can only reach connected streets.

**A new risk:** the nearest street may itself be a small isolated piece, such as an unconnected footway. The stop would be scored on very little, possibly 100% again, and both distances would look fine.

- **Flag "walk ends early":** the farthest point reached is under 600 m, so the connected streets ran out.
- Also report the total reached length and segment count.
- **Recommendation: flag, do not switch automatically.** Moving to a larger piece recreates the flaw. Review flagged stops; use an override where there is a clear mapping gap.

### Test stops

The plan's table has eight stops. The cause was confirmed for the first four; all eight should be tested.

| Stop | 5a result | Step 6 must show |
|---|---|---|
| `bus-n4384985391` (IITM) | 100% of 6, streets 702 m away | Scored from a nearby connected street, not the 702 m group (unless the walk really reaches it, and not as its nearest street) |
| `bus-n4384980791` (IITM) | 100% of 6, 698 m | Same |
| `bus-n4385062589` | 69.2% of 26, 570 m | Same |
| `bus-n4385062689` | 69.2% of 52, 508 m | Same |
| `bus-n4384979890`, `bus-n4384995091`, `bus-n4384996591`, `bus-n4385029489` (IITM) | failed | Completes. 5a notes streets 8 to 26 m away for the four failed stops |

For all eight: nearest scored street within 100 m, or a stated reason. I am not predicting scores. If the nearest street is a small fragment, the "walk ends early" flag must say so.

**Fixtures:** six of the eight are no longer in `stations_input.geojson`. Add `cities/chennai.fragment_stops.csv` with `stop_id`, `mode`, `lon`, `lat`, copied from the 5a stop list. `05_analyze.py` needs a fixture option that reads coordinates from this file. It must always use its own test folder, never the full run.

## 5. Diagnostics

| Field | Meaning |
|---|---|
| `snap_m` | Stop to its start point (straight line) |
| `nearest_scored_m` | Stop to the nearest reached piece **that has NDVI** |
| `nearest_node_m` | Stop to the nearest raw node, to show what node snapping would have done |
| `start_way_id`, `start_lon`, `start_lat` | Where the walk began |
| `max_reached_m`, `length_reached_m` | How far and how much |
| `ambiguous_side`, `walk_ends_early`, `level_rule_applied` | Flags from sections 2 and 4 |

- **Flag if `snap_m` or `nearest_scored_m` is over 100 m** (decided). Flagged stops are still scored.
- With street snapping, the two distances should normally be equal, because the start street is scored. `nearest_scored_m` can be smaller only if another reached street is closer (possible after the bridge rule or an override). It can be larger only if the start street has no NDVI. Any other difference is a bug. So the two checks are less independent than under node snapping.
- Store these in the run log (new columns) and `analysis_log.csv`. `06_compare.py` must still read the 5a and 5b logs, which lack them.
- The report lists every flagged stop. Save a review GeoJSON for each, with the stop, start point, reached pieces and nearby unreached streets.

The new snap settings (method, search limit, level rule, tag file hash and overrides) join the run fingerprint.

## 6. Test plan before the full run

**A. Made-up graphs (light, no real data):**

- Start on a street whose ends are both beyond 600 m.
- A street reached from both ends with a gap, one fully covered, and one ending exactly at 600 m.
- Loops, and parallel streets with different geometry.
- A small isolated piece nearest the stop, with a larger piece farther off.
- A flyover closer than the ground street.
- Two sides of a divided road with a distant crossing.
- A long edge with both ends outside the window.

**B. One real stop:** `--limit 1`, to measure peak memory and time before anything longer.

**C. The 50 stops in `cities/chennai.test_stops.csv`**, unchanged, in the test folder:

- Interrupt and resume, as in step 4.
- Pass: 50 complete, or every failure explained.
- Automatic checks on every stop:
  - Every reached piece is connected to the start point.
  - No piece end is more than 600.5 m away on foot or in a straight line from the start point.
  - Reached length never exceeds full length, and no street appears twice.
  - The two distances agree as described in section 5.
- **Independent cross-check:** a second, simple calculation inserts the start point into the **unsimplified** graph, runs NetworkX Dijkstra, and totals the reachable length. It must match within 1 m per stop.
- Compare with 5b: score differences, segment and length changes, the largest 10 differences, and flag counts. 5b used a square reaching about 849 m at the corners, so changes are expected. There is **no pass limit on score differences**; large ones need an explanation. The comparison must be restricted to the stops in the test.

**D. The 8 fragment stops**, in a separate fixture run, against section 4.

**E. Map review:** every flagged stop from C and D, plus several unflagged stations on wide or elevated roads, including Alandur. The 50-stop list may not include a bus stop beside a flyover; the tag file can find candidates for an extra review.

**Gate:** I report the results, measured peak memory and the estimated full-run time. The full run starts only when you accept them.

**Running heavy steps:** the tag extraction and B, C and D run one at a time, in the foreground. I will tell you before each so you can close other apps.

## Decisions (2026-11-29)

1. **Snap to the nearest street,** not the nearest node. Decision 23 is updated.
2. **Way-tag side file: yes,** read with pyrosm if it can. pyosmium would be proposed only if pyrosm could not, and nothing would be installed without telling you first. pyrosm can (section 2).
3. **Small isolated pieces:** flag for review, with no automatic switch. **Replaced after the first full run:** the start must be on the main connected network, so isolated pieces are passed over (the new start is the nearest main-network point, not a distant larger piece). A `limited_walk_network` flag (under 2,000 m or 10 scored segments) keeps a stop's score but holds it out of averages and rankings. See `REFACTOR_PLAN.md` section 7.
4. **Divided roads:** one start point, plus the ambiguity flag.
5. **Trimming fix:** keep up to 600 m each way along the starting street.

Step 6 keeps April's segment weighting; length weighting is step 7. It is built and tested on made-up graphs first. Before any run on real data, I stop so other apps can be closed. The first real run is a single stop, to measure time and memory. Heavy jobs run one at a time, in the foreground.

## 7. Build status (2026-11-29)

**Built:** `pipeline/netwalk.py` (the walk), `pipeline/waytags.py` (`04_network.py --way-tags`), `pipeline/netcheck.py` (the section 6 checks, run as `python -m pipeline.netcheck`), peak-memory reporting, diagnostics in the run log and CSV, `05_analyze.py --fixtures`, `cities/chennai.fragment_stops.csv`, and step 6 support in `06_compare.py`. The settings are in `walk.snap` in the city config; `cities/chennai.yaml` now says `method: network`. A 5b (`bbox`) run keeps the same settings fingerprint keys as before.

- **Settings:** the snap values, way-tag fingerprint and overrides are part of a network run's fingerprint.
- **Overrides:** `snap_overrides` in the city config (`stop_id`, `way_id`, `reason`).
- **Rounding noise:** dropped pieces are totalled per stop (`dropped_m`) for the cross-check.
- **Cross-check limit:** it counts each pair of nodes once. Two different ways drawn over the same two nodes would show as a mismatch to examine. It has the same window and length rules in common with the walker, but not simplification or the start-street rule.

**Tests (2026-11-29):** 111 of 112 pass on made-up data. The one not run (`ExcludedChennaiStopsTest`) reads the real Chennai sources; its expected exclusions changed to 21 and it has not been run since. The tests include the trimming case, stops on bridges, isolated fragments and loops, divided roads, the narrowed ambiguous-side rule, the cross-check on 25 random grids, and the real commands on a made-up city. Before that rule was added, switching off the whole-street fix, the start-street rule or the level rule made tests fail.

**On real data:** the way-tag read, 50 stops (50 complete; `netcheck` 50 passed) and 8 fragment stops (8 complete) have run. Results are in `REFACTOR_PLAN.md` section 7. `pipeline/spotcheck.py` makes the review maps. **First full run:** 1,166 complete, not accepted. **Not run:** the main-network rule and the short-result flag on real data.
