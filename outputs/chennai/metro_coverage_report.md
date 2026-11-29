# Metro coverage check: Chennai (step 2b)

Retrieved 2026-11-27. **No station or rule was changed.** The reference list is in `data/chennai/reference/cmrl_stations.csv`.

## Basis and limits

- **Our side:** the 36 metro stops from April's cleaning log, with the current name overrides. The new import's `stations_input.geojson` has the same 36 metro names (checked after the run).
- **Blue and Green:** the station index on the [CMRL homepage](https://chennaimetrorail.org/), as read by a web-fetch agent. The index does not state which stations are open. [Wikipedia's station list](https://en.wikipedia.org/wiki/List_of_Chennai_Metro_stations) shows these stations as operating.
- **Yellow:** CMRL [press release 66/2026](https://chennaimetrorail.org/wp-content/uploads/2026/10/Press-Release-10.10.2026-English.pdf) (10.10.2026) announced passenger service from **11 October 2026** at 11 elevated stations, Poonamallee Bypass to Vadapalani. [Press release 68/2026](https://chennaimetrorail.org/wp-content/uploads/2026/10/Press-Release-21.10.2026-English.pdf) confirms it started.
- **Matching:** by name only. No source I used gave official coordinates, so the planned distance check was not possible.
- The press-release list was only partly read, so a notice about further openings could have been missed.

## Totals

| | Count |
|---|---|
| Blue (including Wimco Nagar Depot) | 26 |
| Green | 17 |
| Yellow | 11 |
| Distinct names (Central, Alandur and Vadapalani counted once) | 51 |
| Our metro stops | 36 |
| Matched | 36 |
| **Missing** | **15** |
| Extra | 0 |

## Missing: 15

| Line | Station | What the raw OSM file has |
|---|---|---|
| Blue | Wimco Nagar Depot | Station node `9857416360` (80.3089939, 13.1839706), 548 m from Wimco Nagar. **Our `depot` filter removes it.** |
| Green | Shenoy Nagar | No named station node. 2 named and 4 unnamed entrances near 80.225, 13.079. |
| Green | Anna Nagar East | No named node. 9 unnamed entrances at 80.2175 to 80.2201, 13.0845. Assigning them to this station is my inference from their position. |
| Green | Anna Nagar Tower | No named station node. 2 named entrances near 80.2096, 13.085. |
| Green | Thirumangalam | No named station node. 1 named entrance at 80.2025, 13.0854. |
| Yellow | Poonamallee Bypass | No named node |
| Yellow | Poonamallee Bus stand | No named node |
| Yellow | Poonamallee Government Hospital | No named node |
| Yellow | Karayanchavadi | No named node |
| Yellow | Kumananchavadi | No named node |
| Yellow | Kattupakkam | No named node |
| Yellow | Iyappanthangal | No named node |
| Yellow | Thelliyaragaram | No named node |
| Yellow | Porur Bypass | No named node |
| Yellow | Porur Junction | No named node |

- The four Green stations are **consecutive**, between Pachaiyappa's College and Koyambedu. April's results have no metro stop on that section.
- The raw file is dated 2026-04-13, before the Yellow Line opened.

## Needs your decision

*Decided on 2026-11-27. See step 5a-plus in `REFACTOR_PLAN.md`.*

1. **Wimco Nagar Depot:** CMRL lists it as a station, and Wikipedia gives an opening date of 13 March 2022 (as read by the agent). To include it, the `depot` filter needs an exception.
2. **Yellow Line Vadapalani:** one stop or two? Press release 66/2026 refers to "Corridor 4 Vadapalani Metro" as a terminal, which may mean a separate station. I found nothing stating how far it is from the Green Line station. Our one Vadapalani stop comes from the April file, which predates the Yellow Line.
3. **Coordinates:** each added station needs a sourced location. A fresh OSM query is the obvious source; I have not run one.

## Extra: none

All 36 of our stops match an official name.

## Name differences

" Metro" suffixes and dash spacing are ignored. Nothing was renamed.

| Our name | CMRL spelling | Kind |
|---|---|---|
| Chennai Metro Central | Puratchi Thalaivar Dr. M.G.Ramachandran Central Metro | Different official name |
| Alandur | Arignar Anna Alandur Metro | Longer official name |
| CMBT | Puratchi Thalaivi Dr.J.Jayalalithaa CMBT Metro | Longer official name |
| Nanganallur Road | OTA-Nanganallur Road | Longer official name |
| Thyagaraya College | Sir Thiyagaraya College Metro | "Sir" and spelling |
| Thiruvottiyur | Thiruvotriyur Metro | Spelling |
| Thiruvottiyur Theradi | Thiruvottriyur Theradi Metro | Spelling |
| Washermanpet | Washermenpet Metro | Spelling |
| New Washermanpet | New Washermenpet Metro | Spelling |
| High Court | Highcourt | Spacing |

CMRL's own spelling is not consistent: its index has both "Thiruvotriyur" and "Thiruvottriyur". For the Yellow Line, the homepage index writes "Iyyapanthangal" and the press release "Iyappanthangal". The index also omits Vadapalani from its Yellow group.

A news search summary named a "Mullaithottam" station among the 11. Press release 66/2026 does not; it lists Poonamallee Government Hospital and Poonamallee Bus stand.

## Not open

Press release 66/2026 lists no station between Porur Junction and Vadapalani. [Wikipedia](https://en.wikipedia.org/wiki/Yellow_Line_(Chennai_Metro)) shows the stations there as under construction. They are not counted as missing.
