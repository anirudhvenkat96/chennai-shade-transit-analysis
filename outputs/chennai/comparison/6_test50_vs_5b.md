# Run compared with an earlier run

- New run: `outputs/chennai/run/test-chennai.test_stops/current`
- Earlier run: `outputs/chennai/run/current`
- New run: 50 stops, 50 complete, 0 failed, 0 pending
- Earlier run: 50 stops, 50 complete, 0 failed, 0 pending

Matched by `stop_id`; matched stops have the same mode and coordinates. Differences are new minus earlier, in percentage points.

## Settings that differ

| Setting | Earlier | New |
| --- | --- | --- |
| method | bbox | network |
| snap_ambiguous_extra_m | (not set) | 20.0 |
| snap_ambiguous_walk_m | (not set) | 150.0 |
| snap_flag_distance_m | (not set) | 100.0 |
| snap_max_m | (not set) | 500.0 |
| snap_min_piece_m | (not set) | 1.0 |
| snap_overrides | (not set) | [] |
| snap_to | (not set) | nearest_street |
| way_tags | (not set) | 6cb501c40b83ed634b3cbe897348c4a5b34675f8448ce12adffc4210a2d78f32 |

## Summary (stops scored in both runs)

| Group | Stops | Same score | Mean abs diff | Median abs diff | 95th pct abs diff | Mean signed diff | Within 1 | Within 2 | Within 5 | Largest abs diff | Mean score, earlier | Mean score, new |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 50 | 0 | 7.01 | 3.85 | 24.77 | -5.33 | 9 | 16 | 28 | 28.7 | 24.98 | 19.65 |
| bus | 36 | 0 | 7.74 | 3.85 | 25.90 | -6.39 | 7 | 11 | 20 | 28.7 | 28.58 | 22.18 |
| metro | 4 | 0 | 3.23 | 2.05 | 7.40 | -1.18 | 1 | 2 | 3 | 8.3 | 10.62 | 9.45 |
| mrts | 5 | 0 | 6.76 | 7.80 | 11.60 | -1.28 | 0 | 1 | 2 | 12.3 | 19.94 | 18.66 |
| suburban_rail | 5 | 0 | 5.06 | 4.60 | 9.52 | -5.06 | 1 | 2 | 3 | 9.6 | 15.58 | 10.52 |

## Segments and streets

A street is a segment's geometry, ignoring direction. These totals add up the compared stops, so a street near two stops counts twice.

| Measure | Earlier | New |
| --- | --- | --- |
| Segments | 16,821 | 8,098 |
| Streets | 16,821 | 8,098 |
| Streets saved as more than one segment | 0 | 0 |

| Check | Streets | Stops affected |
| --- | --- | --- |
| Only in the earlier run | 8931 | 50 |
| Only in the new run | 208 | 49 |
| In both, NDVI differs by more than 0.0001 or only one has a value | 0 | 0 |
| In both, shaded status differs | 111 | 39 |

Largest NDVI difference on a street both runs have: 0.0000.

## Walk distance (new run)

- Streets in both runs but trimmed in the new one: 1,409. Their NDVI is not part of the NDVI check above.
- Over the new run's stops: 1,617 trimmed streets, 707 streets with under 10 m reached, 520.1 km reached.
- Snap distance: median 5.4 m, largest 50.0 m.

A flag marks a stop for review and does not change its score.

| Flag | Stops |
| --- | --- |
| far_snap | 0 |
| far_scored | 0 |
| walk_ends_early | 0 |
| ambiguous_side | 14 |
| level_rule_applied | 2 |

### Flagged stops

| Stop | ID | Flags | Snap (m) | Nearest scored (m) | Reached (m) | Farthest walk (m) |
| --- | --- | --- | --- | --- | --- | --- |
| Women's polytechnic | `bus-n1183430572` | ambiguous_side | 1.0 | 1.0 | 5459.2 | 600.0 |
| சேலையூர் | `bus-n3016138305` | ambiguous_side | 1.6 | 1.6 | 9489.6 | 600.0 |
| SIDCO Nagar | `bus-n5338328029` | ambiguous_side | 1.5 | 1.5 | 14421.1 | 600.0 |
| Anna Nagar Roundtana | `bus-n5338612406` | ambiguous_side | 2.9 | 2.9 | 12374.1 | 600.0 |
| Anna Nagar Tower Station | `bus-n5338656232` | ambiguous_side | 2.4 | 2.4 | 15016.7 | 600.0 |
| Anna Nagar West | `bus-n7796591115` | ambiguous_side | 4.2 | 4.2 | 14725.5 | 600.0 |
| Alandur | `metro-n5308690568` | ambiguous_side | 22.9 | 22.9 | 9328.4 | 600.0 |
| Wimco Nagar | `metro-n8430636713` | ambiguous_side | 8.7 | 8.7 | 11709.3 | 600.0 |
| Tambaram | `rail-g103b3f1891` | ambiguous_side | 17.6 | 17.6 | 12082.5 | 600.0 |
| Avadi | `rail-g1377af3376` | ambiguous_side | 43.6 | 43.6 | 11742.3 | 600.0 |
| St Thomas Mount | `rail-g4757d39fb5` | level_rule_applied | 50.0 | 50.0 | 5633.2 | 600.0 |
| Velachery | `rail-ga512d772ec` | ambiguous_side | 26.0 | 26.0 | 4788.2 | 600.0 |
| Thiruvallikeni | `rail-gbf230a5b2e` | ambiguous_side, level_rule_applied | 15.8 | 10.0 | 14186.0 | 600.0 |
| Thirumayilai | `rail-gc9377c854f` | ambiguous_side | 21.5 | 21.5 | 8881.2 | 600.0 |
| Puzhuthivakkam | `rail-n5311755243` | ambiguous_side | 6.5 | 6.5 | 6964.9 | 600.0 |

## Missing NDVI

| Measure (compared stops) | Earlier | New |
| --- | --- | --- |
| Stops with any segment without NDVI | 0 | 0 |
| Segments without NDVI | 0 | 0 |

Stops are split by whether either run found a segment without NDVI. Without one, the missing-segment rule cannot have changed the score.

| Group | Stops | Same score | Mean abs diff | Median abs diff | 95th pct abs diff | Mean signed diff | Within 1 | Within 2 | Within 5 | Largest abs diff | Mean score, earlier | Mean score, new |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| With missing NDVI | 0 |  |  |  |  |  |  |  |  |  |  |
| Without | 50 | 0 | 7.01 | 3.85 | 24.77 | -5.33 | 9 | 16 | 28 | 28.7 | 24.98 | 19.65 |

## 5 largest differences

| Stop | ID | Mode | Earlier | New | Diff | Segments | Without NDVI | Streets only earlier | Streets only new | Streets with changed shading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n9860380970` | bus | 83.2 | 54.5 | -28.7 | 101 → 33 | 0 → 0 | 72 | 4 | 0 |
| Varadharajapuram-Kishkinda | `bus-n9859553148` | bus | 36.5 | 7.9 | -28.6 | 85 → 38 | 0 → 0 | 52 | 5 | 0 |
| (unnamed) | `bus-n9865115252` | bus | 75.0 | 50.0 | -25.0 | 100 → 46 | 0 → 0 | 58 | 4 | 1 |
| (unnamed) | `bus-n9865222174` | bus | 62.3 | 37.8 | -24.5 | 260 → 37 | 0 → 0 | 228 | 5 | 0 |
| Women's polytechnic | `bus-n1183430572` | bus | 62.9 | 41.3 | -21.6 | 229 → 75 | 0 → 0 | 160 | 6 | 2 |

50 stop(s) have a different score.

## Removed stops (in the earlier run only; not in any summary)

None.

## Added stops (in the new run only; not in any summary)

None.

## In both runs but not compared

None.

## Every compared stop

| Stop | ID | Mode | Earlier score | New score | Diff | Earlier segments | New segments | Earlier without NDVI | New without NDVI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n11468853773` | bus | 9.5 | 7.3 | -2.2 | 200 | 55 | 0 | 0 |
| (unnamed) | `bus-n9860380970` | bus | 83.2 | 54.5 | -28.7 | 101 | 33 | 0 | 0 |
| (unnamed) | `bus-n9864935220` | bus | 11.6 | 5.2 | -6.4 | 500 | 154 | 0 | 0 |
| (unnamed) | `bus-n9864935717` | bus | 9.3 | 2.3 | -7.0 | 151 | 86 | 0 | 0 |
| (unnamed) | `bus-n9865115252` | bus | 75.0 | 50.0 | -25.0 | 100 | 46 | 0 | 0 |
| (unnamed) | `bus-n9865222174` | bus | 62.3 | 37.8 | -24.5 | 260 | 37 | 0 | 0 |
| Ambattur Camp | `bus-n11953087600` | bus | 1.9 | 0.7 | -1.2 | 214 | 138 | 0 | 0 |
| Anna Nagar Roundtana | `bus-n5338612406` | bus | 57.4 | 40.0 | -17.4 | 336 | 185 | 0 | 0 |
| Anna Nagar Tower Station | `bus-n5338656232` | bus | 66.8 | 53.6 | -13.2 | 265 | 183 | 0 | 0 |
| Anna Nagar West | `bus-n7796591115` | bus | 63.5 | 55.8 | -7.7 | 444 | 226 | 0 | 0 |
| Avichi bus stop | `bus-n595735860` | bus | 27.5 | 28.6 | +1.1 | 448 | 199 | 0 | 0 |
| Canara Bank Bus Stop | `bus-n7796477442` | bus | 4.9 | 4.8 | -0.1 | 368 | 250 | 0 | 0 |
| ITC Bus Stop | `bus-n12458713956` | bus | 9.0 | 6.0 | -3.0 | 409 | 116 | 0 | 0 |
| Jayanagar Bus Stop | `bus-n373156197` | bus | 31.2 | 27.3 | -3.9 | 439 | 289 | 0 | 0 |
| Karunakaracheri | `bus-n9865807251` | bus | 38.0 | 28.2 | -9.8 | 79 | 71 | 0 | 0 |
| Loyer Square | `bus-n10115882552` | bus | 4.6 | 5.0 | +0.4 | 523 | 279 | 0 | 0 |
| Main Road | `bus-n3264834152` | bus | 20.6 | 16.8 | -3.8 | 199 | 131 | 0 | 0 |
| Nainar Depot | `bus-n3261261651` | bus | 50.7 | 46.2 | -4.5 | 136 | 91 | 0 | 0 |
| Otteri | `bus-n3216985354` | bus | 8.4 | 5.8 | -2.6 | 418 | 278 | 0 | 0 |
| Pammal CSI church | `bus-n9331589294` | bus | 5.5 | 4.7 | -0.8 | 559 | 274 | 0 | 0 |
| Ramarathna | `bus-n1185692895` | bus | 3.5 | 2.1 | -1.4 | 576 | 242 | 0 | 0 |
| SIDCO Nagar | `bus-n5338328029` | bus | 19.3 | 20.2 | +0.9 | 491 | 247 | 0 | 0 |
| Saibaba | `bus-n3262960162` | bus | 13.6 | 11.3 | -2.3 | 494 | 231 | 0 | 0 |
| Sambandam Nagar | `bus-n5631301099` | bus | 13.8 | 11.9 | -1.9 | 477 | 302 | 0 | 0 |
| Sri Chelliamman Temple | `bus-n10237557280` | bus | 56.1 | 71.7 | +15.6 | 123 | 46 | 0 | 0 |
| Stella Maris College | `bus-n3216995837` | bus | 39.9 | 39.1 | -0.8 | 346 | 207 | 0 | 0 |
| Sunnambu Kolathur | `bus-n1883603286` | bus | 16.1 | 6.9 | -9.2 | 404 | 246 | 0 | 0 |
| Thabal Petti | `bus-n1467456714` | bus | 20.0 | 23.2 | +3.2 | 395 | 211 | 0 | 0 |
| Vandalur zoo | `bus-n842831419` | bus | 28.3 | 16.2 | -12.1 | 166 | 68 | 0 | 0 |
| Varadharajapuram-Kishkinda | `bus-n9859553148` | bus | 36.5 | 7.9 | -28.6 | 85 | 38 | 0 | 0 |
| Women's polytechnic | `bus-n1183430572` | bus | 62.9 | 41.3 | -21.6 | 229 | 75 | 0 | 0 |
| அய்யப்பன்தாங்கல் | `bus-n370969655` | bus | 4.7 | 4.2 | -0.5 | 361 | 191 | 0 | 0 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n4763208284` | bus | 13.1 | 16.1 | +3.0 | 428 | 292 | 0 | 0 |
| சேலையூர் | `bus-n3016138305` | bus | 11.5 | 10.7 | -0.8 | 384 | 150 | 0 | 0 |
| பதுவஞ்சேரி | `bus-n5259036521` | bus | 32.3 | 27.2 | -5.1 | 412 | 276 | 0 | 0 |
| பரங்கிமலை ரயில் நிலையம் | `bus-n279150540` | bus | 16.3 | 8.0 | -8.3 | 369 | 125 | 0 | 0 |
| Alandur | `metro-n5308690568` | metro | 18.0 | 17.5 | -0.5 | 355 | 137 | 0 | 0 |
| Chennai Metro Central | `metro-n6285857251` | metro | 10.0 | 11.8 | +1.8 | 421 | 229 | 0 | 0 |
| Mannadi | `metro-n5337658075` | metro | 4.8 | 7.1 | +2.3 | 498 | 269 | 0 | 0 |
| Wimco Nagar | `metro-n8430636713` | metro | 9.7 | 1.4 | -8.3 | 206 | 143 | 0 | 0 |
| Puzhuthivakkam | `rail-n5311755243` | mrts | 9.6 | 13.4 | +3.8 | 477 | 97 | 0 | 0 |
| St Thomas Mount | `rail-g4757d39fb5` | mrts | 15.6 | 3.3 | -12.3 | 377 | 91 | 0 | 0 |
| Thirumayilai | `rail-gc9377c854f` | mrts | 40.8 | 49.6 | +8.8 | 373 | 135 | 0 | 0 |
| Thiruvallikeni | `rail-gbf230a5b2e` | mrts | 20.1 | 21.2 | +1.1 | 344 | 226 | 0 | 0 |
| Velachery | `rail-ga512d772ec` | mrts | 13.6 | 5.8 | -7.8 | 273 | 69 | 0 | 0 |
| Avadi | `rail-g1377af3376` | suburban_rail | 12.0 | 7.4 | -4.6 | 350 | 176 | 0 | 0 |
| Ennore | `rail-g5788c2cf0e` | suburban_rail | 8.2 | 7.8 | -0.4 | 196 | 90 | 0 | 0 |
| Mambalam | `rail-g67f9474187` | suburban_rail | 20.0 | 10.8 | -9.2 | 330 | 93 | 0 | 0 |
| Perambur | `rail-g03c00f7f50` | suburban_rail | 26.9 | 17.3 | -9.6 | 435 | 81 | 0 | 0 |
| Tambaram | `rail-g103b3f1891` | suburban_rail | 10.8 | 9.3 | -1.5 | 297 | 194 | 0 | 0 |
