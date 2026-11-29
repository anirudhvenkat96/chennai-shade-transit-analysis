# Test run compared with April 2026

- New run: `outputs/chennai/run/test-chennai.test_stops/current`
- April results: `baseline/chennai-2026-04`
- New map: pbf southern-zone-260101.osm.pbf, map date 2026-01-01T21:21:30Z; April queried Overpass on 16-17 April 2026
- NDVI raster SHA-256: `2afae10f57b5c684` (April's raster is in the baseline folder: `2afae10f57b5c684`)
- Method: method = bbox, distance_m = 600, undirected = False, missing_segment = zero, score_weighting = segment

Matched by mode and nearest coordinates within 30 m, one to one. April's `mrts` includes suburban rail, so new `suburban_rail` stops are matched against April `mrts`. Differences are new minus April, in percentage points.

## Summary

| Mode | Matched | Mean abs diff | Median abs diff | 95th pct abs diff | Mean signed diff | Within 1 | Within 2 | Within 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 49 | 0.09 | 0.00 | 0.46 | +0.07 | 48 | 49 | 49 |
| bus | 36 | 0.05 | 0.00 | 0.33 | +0.03 | 36 | 36 | 36 |
| metro | 4 | 0.47 | 0.00 | 1.61 | +0.47 | 3 | 4 | 4 |
| mrts | 4 | 0.17 | 0.10 | 0.45 | +0.17 | 4 | 4 | 4 |
| suburban_rail | 5 | 0.02 | 0.00 | 0.08 | -0.02 | 5 | 5 | 5 |

- Stops with exactly the same score: 39 of 49.
- Identical segments: 32,308 of April's 32,556 (99.2%). Largest NDVI difference on an identical segment: 0.0000.
- Largest stop coordinate difference among matches: 0.08 m.
- New segments without NDVI: 0.

## 5 largest differences

The reasons are inferred from the saved segments. They show which segments changed the score, not who edited the map or when. The point values of one stop add up to its difference, apart from rounding and groups under 0.05 points.

### 1. Wimco Nagar (metro, `metro-n8430636713`): +1.9

April 7.8% of 282 segments; new 9.7% of 412; 280 identical.

Stop coordinates differ by 0.06 m, so the 100 m merge did not move the box. Street length found in only one run: 0 m April, 5085 m new. +1.87 points from streets the new run has that April's segments for the stop lack (a map difference or a box edge effect) (132 segments); 80 of 132 reach within 100 m of the box edge. **132 of the segments only the new run has form one cluster that joins the shared streets at a single point (13.1791292, 80.3072152).** Only the largest connected part of a stop's graph is kept, so a missing or changed link beyond that point in April's data would drop the whole cluster.

### 2. பரங்கிமலை ரயில் நிலையம் (bus, `bus-n279150540`): +0.6

April 15.7% of 738 segments; new 16.3% of 738; 712 identical.

Stop coordinates differ by 0.06 m, so the 100 m merge did not move the box. Street length found in only one run: 261 m April, 42 m new. +0.46 points from streets both runs have but divide or draw differently (16 April segments, 20 new ones, as from an added junction or moved vertex); 0 of 36 reach within 100 m of the box edge. +0.14 points from streets the new run has that April's segments for the stop lack (a map difference or a box edge effect) (6 segments); 0 of 6 reach within 100 m of the box edge. -0.06 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (10 segments); 0 of 10 reach within 100 m of the box edge.

### 3. St Thomas Mount (mrts, `rail-g4757d39fb5`): +0.5

April 15.1% of 754 segments; new 15.6% of 754; 728 identical.

Stop coordinates differ by 0.00 m, so the 100 m merge did not move the box. Street length found in only one run: 261 m April, 42 m new. +0.45 points from streets both runs have but divide or draw differently (16 April segments, 20 new ones, as from an added junction or moved vertex); 0 of 36 reach within 100 m of the box edge. +0.14 points from streets the new run has that April's segments for the stop lack (a map difference or a box edge effect) (6 segments); 0 of 6 reach within 100 m of the box edge. -0.06 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (10 segments); 0 of 10 reach within 100 m of the box edge.

### 4. Anna Nagar Tower Station (bus, `bus-n5338656232`): +0.4

April 66.4% of 530 segments; new 66.8% of 530; 486 identical.

Stop coordinates differ by 0.05 m, so the 100 m merge did not move the box. Street length found in only one run: 710 m April, 698 m new. -0.75 points from streets the new run has that April's segments for the stop lack (a map difference or a box edge effect) (18 segments); 0 of 18 reach within 100 m of the box edge. +0.62 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (20 segments); 0 of 20 reach within 100 m of the box edge. +0.50 points from streets both runs have but divide or draw differently (24 April segments, 26 new ones, as from an added junction or moved vertex); 0 of 50 reach within 100 m of the box edge.

### 5. Women's polytechnic (bus, `bus-n1183430572`): +0.3

April 62.6% of 460 segments; new 62.9% of 458; 456 identical.

Stop coordinates differ by 0.04 m, so the 100 m merge did not move the box. Street length found in only one run: 10 m April, 0 m new. +0.27 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (2 segments); 2 of 2 reach within 100 m of the box edge.

## Every matched stop

| Stop | New ID | April ID | Mode | April score | New score | Diff | April segments | New segments | Without NDVI | Identical | Distance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n11468853773` | 973 | bus | 9.4 | 9.5 | +0.1 | 404 | 400 | 0 | 400 | 0.06 |
| (unnamed) | `bus-n9860380970` | 859 | bus | 83.2 | 83.2 | +0.0 | 202 | 202 | 0 | 202 | 0.02 |
| (unnamed) | `bus-n9864935220` | 862 | bus | 11.8 | 11.6 | -0.2 | 1004 | 1000 | 0 | 994 | 0.06 |
| (unnamed) | `bus-n9864935717` | 866 | bus | 9.3 | 9.3 | +0.0 | 302 | 302 | 0 | 302 | 0.02 |
| (unnamed) | `bus-n9865115252` | 870 | bus | 75.0 | 75.0 | +0.0 | 200 | 200 | 0 | 200 | 0.05 |
| (unnamed) | `bus-n9865222174` | 874 | bus | 62.3 | 62.3 | +0.0 | 520 | 520 | 0 | 520 | 0.03 |
| Ambattur Camp | `bus-n11953087600` | 993 | bus | 1.9 | 1.9 | +0.0 | 428 | 428 | 0 | 422 | 0.04 |
| Anna Nagar Roundtana | `bus-n5338612406` | 623 | bus | 57.4 | 57.4 | +0.0 | 672 | 672 | 0 | 660 | 0.04 |
| Anna Nagar Tower Station | `bus-n5338656232` | 627 | bus | 66.4 | 66.8 | +0.4 | 530 | 530 | 0 | 486 | 0.05 |
| Anna Nagar West | `bus-n7796591115` | 716 | bus | 63.5 | 63.5 | +0.0 | 888 | 888 | 0 | 888 | 0.05 |
| Avichi bus stop | `bus-n595735860` | 190 | bus | 27.5 | 27.5 | +0.0 | 896 | 896 | 0 | 896 | 0.06 |
| Canara Bank Bus Stop | `bus-n7796477442` | 708 | bus | 4.9 | 4.9 | +0.0 | 734 | 736 | 0 | 726 | 0.02 |
| ITC Bus Stop | `bus-n12458713956` | 1048 | bus | 9.0 | 9.0 | +0.0 | 802 | 818 | 0 | 770 | 0.06 |
| Jayanagar Bus Stop | `bus-n373156197` | 116 | bus | 31.5 | 31.2 | -0.3 | 882 | 878 | 0 | 878 | 0.04 |
| Karunakaracheri | `bus-n9865807251` | 882 | bus | 38.0 | 38.0 | +0.0 | 158 | 158 | 0 | 158 | 0.05 |
| Loyer Square | `bus-n10115882552` | 924 | bus | 4.6 | 4.6 | +0.0 | 1046 | 1046 | 0 | 1040 | 0.06 |
| Main Road | `bus-n3264834152` | 487 | bus | 20.6 | 20.6 | +0.0 | 398 | 398 | 0 | 398 | 0.04 |
| Nainar Depot | `bus-n3261261651` | 456 | bus | 50.7 | 50.7 | +0.0 | 272 | 272 | 0 | 272 | 0.04 |
| Otteri | `bus-n3216985354` | 411 | bus | 8.4 | 8.4 | +0.0 | 836 | 836 | 0 | 836 | 0.05 |
| Pammal CSI church | `bus-n9331589294` | 738 | bus | 5.5 | 5.5 | +0.0 | 1118 | 1118 | 0 | 1118 | 0.02 |
| Ramarathna | `bus-n1185692895` | 246 | bus | 3.5 | 3.5 | +0.0 | 1152 | 1152 | 0 | 1144 | 0.03 |
| SIDCO Nagar | `bus-n5338328029` | 615 | bus | 19.3 | 19.3 | +0.0 | 982 | 982 | 0 | 982 | 0.05 |
| Saibaba | `bus-n3262960162` | 460 | bus | 13.6 | 13.6 | +0.0 | 988 | 988 | 0 | 988 | 0.08 |
| Sambandam Nagar | `bus-n5631301099` | 648 | bus | 13.8 | 13.8 | +0.0 | 954 | 954 | 0 | 954 | 0.04 |
| Sri Chelliamman Temple | `bus-n10237557280` | 929 | bus | 56.1 | 56.1 | +0.0 | 246 | 246 | 0 | 246 | 0.01 |
| Stella Maris College | `bus-n3216995837` | 426 | bus | 39.9 | 39.9 | +0.0 | 692 | 692 | 0 | 692 | 0.05 |
| Sunnambu Kolathur | `bus-n1883603286` | 280 | bus | 16.1 | 16.1 | +0.0 | 808 | 808 | 0 | 804 | 0.06 |
| Thabal Petti | `bus-n1467456714` | 263 | bus | 20.0 | 20.0 | +0.0 | 790 | 790 | 0 | 790 | 0.06 |
| Vandalur zoo | `bus-n842831419` | 200 | bus | 28.3 | 28.3 | +0.0 | 332 | 332 | 0 | 332 | 0.05 |
| Varadharajapuram-Kishkinda | `bus-n9859553148` | 837 | bus | 36.5 | 36.5 | +0.0 | 170 | 170 | 0 | 170 | 0.03 |
| Women's polytechnic | `bus-n1183430572` | 241 | bus | 62.6 | 62.9 | +0.3 | 460 | 458 | 0 | 456 | 0.04 |
| அய்யப்பன்தாங்கல் | `bus-n370969655` | 104 | bus | 4.7 | 4.7 | +0.0 | 722 | 722 | 0 | 722 | 0.02 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n4763208284` | 571 | bus | 13.1 | 13.1 | +0.0 | 856 | 856 | 0 | 856 | 0.05 |
| சேலையூர் | `bus-n3016138305` | 373 | bus | 11.5 | 11.5 | +0.0 | 768 | 768 | 0 | 768 | 0.05 |
| பதுவஞ்சேரி | `bus-n5259036521` | 596 | bus | 32.3 | 32.3 | +0.0 | 824 | 824 | 0 | 824 | 0.06 |
| பரங்கிமலை ரயில் நிலையம் | `bus-n279150540` | 9 | bus | 15.7 | 16.3 | +0.6 | 738 | 738 | 0 | 712 | 0.06 |
| Alandur | `metro-n5308690568` | 1063 | metro | 18.0 | 18.0 | +0.0 | 712 | 710 | 0 | 708 | 0.06 |
| Chennai Metro Central | `metro-n6285857251` | 1088 | metro | 10.0 | 10.0 | +0.0 | 842 | 842 | 0 | 836 | 0.06 |
| Mannadi | `metro-n5337658075` | 1078 | metro | 4.8 | 4.8 | +0.0 | 996 | 996 | 0 | 990 | 0.04 |
| Wimco Nagar | `metro-n8430636713` | 1093 | metro | 7.8 | 9.7 | +1.9 | 282 | 412 | 0 | 280 | 0.06 |
| St Thomas Mount | `rail-g4757d39fb5` | 1147 | mrts | 15.1 | 15.6 | +0.5 | 754 | 754 | 0 | 728 | 0.00 |
| Thirumayilai | `rail-gc9377c854f` | 1107 | mrts | 40.6 | 40.8 | +0.2 | 748 | 746 | 0 | 744 | 0.00 |
| Thiruvallikeni | `rail-gbf230a5b2e` | 1104 | mrts | 20.1 | 20.1 | +0.0 | 688 | 688 | 0 | 688 | 0.00 |
| Velachery | `rail-ga512d772ec` | 1116 | mrts | 13.6 | 13.6 | +0.0 | 546 | 546 | 0 | 546 | 0.00 |
| Avadi | `rail-g1377af3376` | 1131 | suburban_rail | 12.0 | 12.0 | +0.0 | 700 | 700 | 0 | 694 | 0.00 |
| Ennore | `rail-g5788c2cf0e` | 1161 | suburban_rail | 8.2 | 8.2 | +0.0 | 392 | 392 | 0 | 392 | 0.00 |
| Mambalam | `rail-g67f9474187` | 1144 | suburban_rail | 20.0 | 20.0 | +0.0 | 660 | 660 | 0 | 660 | 0.00 |
| Perambur | `rail-g03c00f7f50` | 1122 | suburban_rail | 27.0 | 26.9 | -0.1 | 868 | 870 | 0 | 842 | 0.00 |
| Tambaram | `rail-g103b3f1891` | 1154 | suburban_rail | 10.8 | 10.8 | +0.0 | 594 | 594 | 0 | 594 | 0.00 |

## New stops without a comparison

| Stop | New ID | Mode | New score | New segments | Why |
| --- | --- | --- | --- | --- | --- |
| Puzhuthivakkam | `rail-n5311755243` | mrts | 9.6 | 954 | nearest April mrts stop is BALAJI NAGAR (ID 1172), 49 m away: beyond the 30 m limit |
