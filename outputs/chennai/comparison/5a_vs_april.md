# Run compared with April 2026

- New run: `outputs/chennai/run/current`
- April results: `baseline/chennai-2026-04`
- New map: pbf southern-zone-260101.osm.pbf, map date 2026-01-01T21:21:30Z; April queried Overpass on 16-17 April 2026
- NDVI raster SHA-256: `2afae10f57b5c684` (April's raster is in the baseline folder: `2afae10f57b5c684`)
- Method: method = bbox, distance_m = 600, undirected = False, missing_segment = zero, score_weighting = segment

Matched by mode and nearest coordinates within 30 m, one to one. April's `mrts` includes suburban rail, so new `suburban_rail` stops are matched against April `mrts`. Differences are new minus April, in percentage points.

## Summary

| Mode | Matched | Mean abs diff | Median abs diff | 95th pct abs diff | Mean signed diff | Within 1 | Within 2 | Within 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 1167 | 0.14 | 0.00 | 0.60 | +0.04 | 1147 | 1163 | 1165 |
| bus | 1058 | 0.13 | 0.00 | 0.60 | +0.04 | 1042 | 1054 | 1056 |
| metro | 36 | 0.20 | 0.00 | 0.93 | +0.02 | 35 | 36 | 36 |
| mrts | 19 | 0.21 | 0.00 | 1.10 | +0.18 | 17 | 19 | 19 |
| suburban_rail | 54 | 0.12 | 0.00 | 0.73 | -0.07 | 53 | 54 | 54 |

- Stops with exactly the same score: 778 of 1167.
- Identical segments: 761,302 of April's 771,326 (98.7%). Largest NDVI difference on an identical segment: 0.0000.
- Largest stop coordinate difference among matches: 0.08 m.
- New segments without NDVI: 0.

## 5 largest differences

The reasons are inferred from the saved segments. They show which segments changed the score, not who edited the map or when. The point values of one stop add up to its difference, apart from rounding and groups under 0.05 points.

### 1. Ragas (bus, `bus-n3258057378`): +8.9

April 39.0% of 118 segments; new 47.9% of 96; 94 identical.

Stop coordinates differ by 0.02 m, so the 100 m merge did not move the box. Street length found in only one run: 426 m April, 0 m new. +7.31 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (18 segments); 0 of 18 reach within 100 m of the box edge. +1.62 points from streets both runs have but divide or draw differently (6 April segments, 2 new ones, as from an added junction or moved vertex); 4 of 8 reach within 100 m of the box edge.

### 2. Ragas (bus, `bus-n3261260258`): +8.9

April 39.0% of 118 segments; new 47.9% of 96; 94 identical.

Stop coordinates differ by 0.06 m, so the 100 m merge did not move the box. Street length found in only one run: 426 m April, 0 m new. +7.31 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (18 segments); 0 of 18 reach within 100 m of the box edge. +1.62 points from streets both runs have but divide or draw differently (6 April segments, 2 new ones, as from an added junction or moved vertex); 4 of 8 reach within 100 m of the box edge.

### 3. Ration Shop (bus, `bus-n11959664549`): -2.9

April 7.2% of 782 segments; new 4.3% of 646; 644 identical.

Stop coordinates differ by 0.05 m, so the 100 m merge did not move the box. Street length found in only one run: 5986 m April, 0 m new. -2.56 points from April segments whose streets are in the new city map but not in this stop's local graph (box edge or connected-part effect) (104 segments); 24 of 104 reach within 100 m of the box edge. -0.29 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (30 segments); 28 of 30 reach within 100 m of the box edge.

### 4. Uthandi (bus, `bus-n3261262160`): +2.3

April 33.7% of 344 segments; new 36.0% of 322; 320 identical.

Stop coordinates differ by 0.06 m, so the 100 m merge did not move the box. Street length found in only one run: 426 m April, 0 m new. +1.89 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (18 segments); 6 of 18 reach within 100 m of the box edge. +0.42 points from streets both runs have but divide or draw differently (6 April segments, 2 new ones, as from an added junction or moved vertex); 6 of 8 reach within 100 m of the box edge.

### 5. Birla planetarium / CLRI (bus, `bus-n7412932331`): -2.0

April 58.8% of 170 segments; new 56.8% of 162; 162 identical.

Stop coordinates differ by 0.02 m, so the 100 m merge did not move the box. Street length found in only one run: 1004 m April, 0 m new. -1.53 points from streets April used that are not in the new city map (a map edit, or a difference in how the two sources were read) (6 segments); 0 of 6 reach within 100 m of the box edge. -0.51 points from April segments whose streets are in the new city map but not in this stop's local graph (box edge or connected-part effect) (2 segments); 0 of 2 reach within 100 m of the box edge.

## Every matched stop

| Stop | New ID | April ID | Mode | April score | New score | Diff | April segments | New segments | Without NDVI | Identical | Distance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n1109183357` | 240 | bus | 11.2 | 11.2 | +0.0 | 1160 | 1162 | 0 | 1136 | 0.03 |
| (unnamed) | `bus-n11228615338` | 970 | bus | 35.0 | 35.0 | +0.0 | 658 | 658 | 0 | 658 | 0.02 |
| (unnamed) | `bus-n11454500629` | 971 | bus | 35.0 | 35.0 | +0.0 | 938 | 938 | 0 | 938 | 0.02 |
| (unnamed) | `bus-n11454501196` | 972 | bus | 15.0 | 15.0 | +0.0 | 628 | 628 | 0 | 628 | 0.06 |
| (unnamed) | `bus-n11468853773` | 973 | bus | 9.4 | 9.5 | +0.1 | 404 | 400 | 0 | 400 | 0.06 |
| (unnamed) | `bus-n11915150830` | 980 | bus | 12.4 | 12.4 | +0.0 | 858 | 858 | 0 | 838 | 0.05 |
| (unnamed) | `bus-n12114421266` | 1019 | bus | 23.9 | 23.9 | +0.0 | 284 | 284 | 0 | 284 | 0.04 |
| (unnamed) | `bus-n12167706507` | 1025 | bus | 36.2 | 36.1 | -0.1 | 1216 | 1212 | 0 | 1210 | 0.03 |
| (unnamed) | `bus-n12169680535` | 1026 | bus | 54.4 | 54.3 | -0.1 | 846 | 844 | 0 | 844 | 0.05 |
| (unnamed) | `bus-n12169680536` | 1027 | bus | 54.3 | 54.3 | +0.0 | 818 | 818 | 0 | 818 | 0.03 |
| (unnamed) | `bus-n12458688674` | 1045 | bus | 9.8 | 9.9 | +0.1 | 854 | 850 | 0 | 824 | 0.02 |
| (unnamed) | `bus-n12581554803` | 1051 | bus | 7.8 | 7.8 | +0.0 | 588 | 588 | 0 | 588 | 0.04 |
| (unnamed) | `bus-n12581635599` | 1052 | bus | 13.5 | 13.6 | +0.1 | 654 | 648 | 0 | 646 | 0.02 |
| (unnamed) | `bus-n12581645338` | 1053 | bus | 7.5 | 7.5 | +0.0 | 644 | 638 | 0 | 626 | 0.06 |
| (unnamed) | `bus-n13414854084` | 1058 | bus | 20.5 | 20.5 | +0.0 | 88 | 88 | 0 | 88 | 0.06 |
| (unnamed) | `bus-n13645694601` | 1062 | bus | 11.6 | 11.6 | +0.0 | 704 | 704 | 0 | 704 | 0.05 |
| (unnamed) | `bus-n1676252666` | 270 | bus | 49.7 | 49.7 | +0.0 | 756 | 756 | 0 | 756 | 0.06 |
| (unnamed) | `bus-n1863536092` | 279 | bus | 20.9 | 21.0 | +0.1 | 930 | 926 | 0 | 924 | 0.01 |
| (unnamed) | `bus-n1899719039` | 282 | bus | 15.9 | 15.9 | +0.0 | 792 | 792 | 0 | 788 | 0.05 |
| (unnamed) | `bus-n2142333096` | 300 | bus | 15.6 | 15.6 | +0.0 | 604 | 604 | 0 | 604 | 0.02 |
| (unnamed) | `bus-n2145429148` | 302 | bus | 20.6 | 20.6 | +0.0 | 912 | 912 | 0 | 910 | 0.05 |
| (unnamed) | `bus-n2241072260` | 309 | bus | 17.4 | 17.1 | -0.3 | 976 | 972 | 0 | 934 | 0.05 |
| (unnamed) | `bus-n2245351858` | 311 | bus | 30.0 | 30.0 | +0.0 | 200 | 200 | 0 | 198 | 0.03 |
| (unnamed) | `bus-n2271085296` | 312 | bus | 23.5 | 23.8 | +0.3 | 706 | 698 | 0 | 692 | 0.06 |
| (unnamed) | `bus-n2482075367` | 337 | bus | 11.8 | 11.8 | +0.0 | 986 | 986 | 0 | 986 | 0.03 |
| (unnamed) | `bus-n2482301305` | 339 | bus | 50.4 | 50.4 | +0.0 | 810 | 810 | 0 | 810 | 0.03 |
| (unnamed) | `bus-n2482301372` | 340 | bus | 45.3 | 45.5 | +0.2 | 716 | 712 | 0 | 710 | 0.04 |
| (unnamed) | `bus-n2485153597` | 342 | bus | 35.1 | 35.2 | +0.1 | 678 | 676 | 0 | 674 | 0.02 |
| (unnamed) | `bus-n2485980398` | 343 | bus | 2.8 | 2.8 | +0.0 | 942 | 942 | 0 | 938 | 0.05 |
| (unnamed) | `bus-n2486085724` | 345 | bus | 11.6 | 11.6 | +0.0 | 928 | 928 | 0 | 926 | 0.06 |
| (unnamed) | `bus-n2486106727` | 346 | bus | 70.6 | 72.4 | +1.8 | 558 | 544 | 0 | 530 | 0.04 |
| (unnamed) | `bus-n2486226652` | 349 | bus | 4.3 | 4.0 | -0.3 | 606 | 598 | 0 | 596 | 0.01 |
| (unnamed) | `bus-n2486226657` | 353 | bus | 12.5 | 12.5 | +0.0 | 1054 | 1054 | 0 | 1048 | 0.02 |
| (unnamed) | `bus-n2486226658` | 354 | bus | 13.6 | 12.8 | -0.8 | 648 | 642 | 0 | 638 | 0.04 |
| (unnamed) | `bus-n2486226659` | 355 | bus | 24.3 | 24.3 | +0.0 | 874 | 874 | 0 | 868 | 0.02 |
| (unnamed) | `bus-n2489157878` | 356 | bus | 15.7 | 15.7 | +0.0 | 586 | 586 | 0 | 586 | 0.03 |
| (unnamed) | `bus-n2515095267` | 358 | bus | 15.4 | 15.4 | +0.0 | 950 | 950 | 0 | 950 | 0.03 |
| (unnamed) | `bus-n262666364` | 3 | bus | 20.8 | 20.8 | +0.0 | 722 | 722 | 0 | 722 | 0.05 |
| (unnamed) | `bus-n303010141` | 22 | bus | 47.5 | 47.3 | -0.2 | 792 | 790 | 0 | 708 | 0.04 |
| (unnamed) | `bus-n303536869` | 27 | bus | 82.5 | 82.9 | +0.4 | 492 | 490 | 0 | 484 | 0.06 |
| (unnamed) | `bus-n303536872` | 28 | bus | 66.4 | 66.1 | -0.3 | 780 | 774 | 0 | 768 | 0.02 |
| (unnamed) | `bus-n303569588` | 29 | bus | 67.0 | 68.9 | +1.9 | 528 | 514 | 0 | 502 | 0.05 |
| (unnamed) | `bus-n303695815` | 32 | bus | 14.9 | 14.2 | -0.7 | 752 | 746 | 0 | 736 | 0.06 |
| (unnamed) | `bus-n304908971` | 33 | bus | 55.6 | 55.7 | +0.1 | 716 | 714 | 0 | 666 | 0.04 |
| (unnamed) | `bus-n304920825` | 35 | bus | 19.1 | 18.8 | -0.3 | 648 | 648 | 0 | 632 | 0.05 |
| (unnamed) | `bus-n309323593` | 50 | bus | 60.1 | 60.3 | +0.2 | 646 | 650 | 0 | 642 | 0.03 |
| (unnamed) | `bus-n313135889` | 61 | bus | 23.9 | 24.3 | +0.4 | 636 | 626 | 0 | 618 | 0.05 |
| (unnamed) | `bus-n316244808` | 67 | bus | 22.6 | 22.6 | +0.0 | 700 | 698 | 0 | 696 | 0.05 |
| (unnamed) | `bus-n319473140` | 74 | bus | 49.7 | 49.7 | +0.0 | 362 | 362 | 0 | 362 | 0.02 |
| (unnamed) | `bus-n3258047142` | 450 | bus | 35.6 | 35.6 | +0.0 | 236 | 236 | 0 | 236 | 0.05 |
| (unnamed) | `bus-n330654132` | 77 | bus | 5.7 | 5.7 | +0.0 | 562 | 562 | 0 | 562 | 0.06 |
| (unnamed) | `bus-n330780587` | 78 | bus | 24.5 | 24.5 | +0.0 | 278 | 278 | 0 | 278 | 0.03 |
| (unnamed) | `bus-n330780591` | 80 | bus | 8.1 | 8.1 | +0.0 | 446 | 446 | 0 | 446 | 0.02 |
| (unnamed) | `bus-n334222809` | 81 | bus | 44.1 | 44.3 | +0.2 | 698 | 696 | 0 | 694 | 0.04 |
| (unnamed) | `bus-n353719171` | 88 | bus | 14.5 | 14.5 | +0.0 | 220 | 220 | 0 | 220 | 0.02 |
| (unnamed) | `bus-n360807238` | 95 | bus | 53.5 | 53.8 | +0.3 | 710 | 718 | 0 | 680 | 0.04 |
| (unnamed) | `bus-n370969652` | 103 | bus | 7.2 | 7.2 | +0.0 | 828 | 828 | 0 | 828 | 0.04 |
| (unnamed) | `bus-n370969661` | 105 | bus | 16.7 | 16.7 | +0.0 | 192 | 192 | 0 | 192 | 0.02 |
| (unnamed) | `bus-n370969668` | 107 | bus | 19.0 | 19.0 | +0.0 | 168 | 168 | 0 | 168 | 0.06 |
| (unnamed) | `bus-n370969686` | 109 | bus | 7.6 | 7.7 | +0.1 | 792 | 778 | 0 | 758 | 0.06 |
| (unnamed) | `bus-n370969689` | 110 | bus | 7.5 | 7.6 | +0.1 | 800 | 786 | 0 | 766 | 0.06 |
| (unnamed) | `bus-n3724408110` | 512 | bus | 42.7 | 42.7 | +0.0 | 604 | 604 | 0 | 604 | 0.04 |
| (unnamed) | `bus-n373156194` | 115 | bus | 16.9 | 16.9 | +0.0 | 356 | 356 | 0 | 356 | 0.06 |
| (unnamed) | `bus-n373156202` | 117 | bus | 10.9 | 10.9 | +0.0 | 898 | 900 | 0 | 898 | 0.04 |
| (unnamed) | `bus-n373169717` | 118 | bus | 2.0 | 2.0 | +0.0 | 592 | 592 | 0 | 592 | 0.02 |
| (unnamed) | `bus-n373169886` | 119 | bus | 2.2 | 2.3 | +0.1 | 824 | 798 | 0 | 796 | 0.02 |
| (unnamed) | `bus-n3732413818` | 516 | bus | 61.2 | 60.9 | -0.3 | 690 | 686 | 0 | 684 | 0.06 |
| (unnamed) | `bus-n3732415367` | 517 | bus | 58.0 | 57.8 | -0.2 | 672 | 668 | 0 | 666 | 0.02 |
| (unnamed) | `bus-n386002530` | 124 | bus | 48.4 | 48.1 | -0.3 | 574 | 570 | 0 | 506 | 0.06 |
| (unnamed) | `bus-n386002531` | 125 | bus | 55.6 | 55.9 | +0.3 | 532 | 522 | 0 | 454 | 0.04 |
| (unnamed) | `bus-n393765035` | 130 | bus | 7.7 | 7.7 | +0.0 | 518 | 518 | 0 | 518 | 0.04 |
| (unnamed) | `bus-n400900464` | 133 | bus | 33.1 | 33.3 | +0.2 | 962 | 954 | 0 | 950 | 0.03 |
| (unnamed) | `bus-n400900776` | 134 | bus | 22.5 | 22.8 | +0.3 | 702 | 694 | 0 | 690 | 0.02 |
| (unnamed) | `bus-n401880700` | 137 | bus | 16.6 | 16.6 | +0.0 | 638 | 638 | 0 | 638 | 0.05 |
| (unnamed) | `bus-n402290952` | 140 | bus | 4.4 | 4.4 | +0.0 | 776 | 776 | 0 | 776 | 0.05 |
| (unnamed) | `bus-n402292545` | 142 | bus | 20.3 | 20.3 | +0.0 | 836 | 836 | 0 | 836 | 0.05 |
| (unnamed) | `bus-n407983130` | 145 | bus | 50.7 | 50.8 | +0.1 | 722 | 720 | 0 | 718 | 0.00 |
| (unnamed) | `bus-n410293823` | 146 | bus | 49.6 | 49.6 | +0.0 | 754 | 754 | 0 | 754 | 0.04 |
| (unnamed) | `bus-n410293824` | 147 | bus | 47.4 | 47.4 | +0.0 | 772 | 772 | 0 | 772 | 0.02 |
| (unnamed) | `bus-n410613378` | 149 | bus | 56.1 | 55.8 | -0.3 | 848 | 842 | 0 | 838 | 0.06 |
| (unnamed) | `bus-n413858335` | 155 | bus | 23.2 | 23.3 | +0.1 | 836 | 834 | 0 | 832 | 0.05 |
| (unnamed) | `bus-n414713529` | 158 | bus | 25.3 | 25.3 | +0.0 | 324 | 324 | 0 | 322 | 0.04 |
| (unnamed) | `bus-n414713705` | 159 | bus | 35.0 | 34.1 | -0.9 | 246 | 246 | 0 | 242 | 0.02 |
| (unnamed) | `bus-n414713706` | 160 | bus | 26.2 | 26.2 | +0.0 | 344 | 344 | 0 | 342 | 0.02 |
| (unnamed) | `bus-n414714010` | 161 | bus | 31.4 | 30.6 | -0.8 | 242 | 242 | 0 | 240 | 0.06 |
| (unnamed) | `bus-n415913900` | 162 | bus | 46.6 | 46.3 | -0.3 | 656 | 652 | 0 | 650 | 0.06 |
| (unnamed) | `bus-n416412351` | 165 | bus | 35.2 | 35.2 | +0.0 | 802 | 800 | 0 | 798 | 0.07 |
| (unnamed) | `bus-n417750649` | 166 | bus | 52.7 | 52.7 | +0.0 | 668 | 668 | 0 | 668 | 0.06 |
| (unnamed) | `bus-n418116041` | 171 | bus | 56.6 | 56.3 | -0.3 | 844 | 838 | 0 | 834 | 0.06 |
| (unnamed) | `bus-n4221545249` | 529 | bus | 44.7 | 44.3 | -0.4 | 488 | 488 | 0 | 470 | 0.03 |
| (unnamed) | `bus-n4221545250` | 530 | bus | 44.8 | 44.4 | -0.4 | 482 | 482 | 0 | 464 | 0.04 |
| (unnamed) | `bus-n4221545251` | 531 | bus | 44.4 | 44.0 | -0.4 | 486 | 486 | 0 | 468 | 0.06 |
| (unnamed) | `bus-n4384940991` | 537 | bus | 29.0 | 29.0 | +0.0 | 124 | 124 | 0 | 124 | 0.05 |
| (unnamed) | `bus-n4384940992` | 538 | bus | 28.1 | 28.1 | +0.0 | 128 | 128 | 0 | 128 | 0.01 |
| (unnamed) | `bus-n4384980791` | 540 | bus | 100.0 | 100.0 | +0.0 | 6 | 6 | 0 | 6 | 0.06 |
| (unnamed) | `bus-n4384985391` | 541 | bus | 100.0 | 100.0 | +0.0 | 6 | 6 | 0 | 6 | 0.06 |
| (unnamed) | `bus-n4384995092` | 543 | bus | 54.8 | 54.4 | -0.4 | 208 | 206 | 0 | 206 | 0.02 |
| (unnamed) | `bus-n4385019891` | 545 | bus | 54.8 | 54.4 | -0.4 | 208 | 206 | 0 | 206 | 0.05 |
| (unnamed) | `bus-n4385019892` | 546 | bus | 48.0 | 47.4 | -0.6 | 196 | 194 | 0 | 194 | 0.02 |
| (unnamed) | `bus-n4385062589` | 548 | bus | 69.2 | 69.2 | +0.0 | 26 | 26 | 0 | 26 | 0.04 |
| (unnamed) | `bus-n4385062689` | 549 | bus | 69.2 | 69.2 | +0.0 | 52 | 52 | 0 | 52 | 0.05 |
| (unnamed) | `bus-n4411849791` | 555 | bus | 30.1 | 30.1 | +0.0 | 386 | 386 | 0 | 386 | 0.02 |
| (unnamed) | `bus-n4411855089` | 556 | bus | 7.6 | 7.6 | +0.0 | 262 | 262 | 0 | 262 | 0.06 |
| (unnamed) | `bus-n4421925892` | 558 | bus | 49.5 | 50.0 | +0.5 | 400 | 404 | 0 | 400 | 0.05 |
| (unnamed) | `bus-n4421948893` | 560 | bus | 29.2 | 29.2 | +0.0 | 240 | 240 | 0 | 240 | 0.07 |
| (unnamed) | `bus-n4524178989` | 562 | bus | 39.5 | 39.5 | +0.0 | 162 | 162 | 0 | 162 | 0.04 |
| (unnamed) | `bus-n459632401` | 179 | bus | 22.9 | 22.9 | +0.0 | 752 | 752 | 0 | 752 | 0.06 |
| (unnamed) | `bus-n459633603` | 180 | bus | 22.9 | 22.9 | +0.0 | 752 | 752 | 0 | 752 | 0.04 |
| (unnamed) | `bus-n459633606` | 181 | bus | 29.2 | 29.2 | +0.0 | 816 | 816 | 0 | 816 | 0.04 |
| (unnamed) | `bus-n4732042730` | 566 | bus | 5.8 | 5.8 | +0.0 | 762 | 758 | 0 | 742 | 0.07 |
| (unnamed) | `bus-n4758897023` | 568 | bus | 34.6 | 34.6 | +0.0 | 104 | 104 | 0 | 104 | 0.06 |
| (unnamed) | `bus-n4758897025` | 569 | bus | 77.8 | 77.8 | +0.0 | 180 | 180 | 0 | 180 | 0.03 |
| (unnamed) | `bus-n4758901321` | 570 | bus | 0.3 | 0.3 | +0.0 | 794 | 794 | 0 | 794 | 0.05 |
| (unnamed) | `bus-n4763212040` | 573 | bus | 35.9 | 35.9 | +0.0 | 714 | 714 | 0 | 714 | 0.03 |
| (unnamed) | `bus-n4763212995` | 574 | bus | 25.5 | 25.5 | +0.0 | 636 | 636 | 0 | 634 | 0.06 |
| (unnamed) | `bus-n4763213172` | 575 | bus | 21.6 | 21.6 | +0.0 | 658 | 658 | 0 | 656 | 0.04 |
| (unnamed) | `bus-n4785434123` | 576 | bus | 7.5 | 7.5 | +0.0 | 1122 | 1122 | 0 | 1122 | 0.05 |
| (unnamed) | `bus-n4788407922` | 577 | bus | 23.4 | 23.4 | +0.0 | 1016 | 1016 | 0 | 1014 | 0.05 |
| (unnamed) | `bus-n4789389223` | 578 | bus | 26.3 | 26.3 | +0.0 | 890 | 890 | 0 | 890 | 0.03 |
| (unnamed) | `bus-n4864012223` | 579 | bus | 26.4 | 26.4 | +0.0 | 880 | 880 | 0 | 878 | 0.04 |
| (unnamed) | `bus-n4948353021` | 581 | bus | 77.0 | 77.6 | +0.6 | 530 | 526 | 0 | 522 | 0.05 |
| (unnamed) | `bus-n5258976322` | 594 | bus | 39.2 | 39.2 | +0.0 | 454 | 454 | 0 | 454 | 0.06 |
| (unnamed) | `bus-n5259114725` | 599 | bus | 26.9 | 26.9 | +0.0 | 750 | 750 | 0 | 750 | 0.04 |
| (unnamed) | `bus-n5259129622` | 600 | bus | 20.0 | 20.0 | +0.0 | 510 | 510 | 0 | 510 | 0.07 |
| (unnamed) | `bus-n5259141322` | 601 | bus | 17.6 | 17.6 | +0.0 | 854 | 854 | 0 | 854 | 0.06 |
| (unnamed) | `bus-n5631301098` | 647 | bus | 23.9 | 24.3 | +0.4 | 636 | 626 | 0 | 618 | 0.05 |
| (unnamed) | `bus-n5631301102` | 651 | bus | 46.6 | 46.3 | -0.3 | 656 | 652 | 0 | 650 | 0.06 |
| (unnamed) | `bus-n5631301109` | 656 | bus | 19.9 | 19.9 | +0.0 | 714 | 714 | 0 | 714 | 0.03 |
| (unnamed) | `bus-n5631301110` | 657 | bus | 15.5 | 15.5 | +0.0 | 606 | 606 | 0 | 606 | 0.02 |
| (unnamed) | `bus-n5631301111` | 658 | bus | 16.0 | 16.0 | +0.0 | 588 | 588 | 0 | 588 | 0.05 |
| (unnamed) | `bus-n5632367706` | 675 | bus | 48.0 | 48.0 | +0.0 | 100 | 100 | 0 | 100 | 0.04 |
| (unnamed) | `bus-n604693344` | 192 | bus | 18.7 | 18.7 | +0.0 | 1104 | 1104 | 0 | 1104 | 0.06 |
| (unnamed) | `bus-n6367914551` | 682 | bus | 32.1 | 32.1 | +0.0 | 280 | 280 | 0 | 280 | 0.04 |
| (unnamed) | `bus-n675752169` | 195 | bus | 21.3 | 21.0 | -0.3 | 770 | 770 | 0 | 744 | 0.06 |
| (unnamed) | `bus-n7056229385` | 686 | bus | 25.0 | 25.2 | +0.2 | 488 | 484 | 0 | 480 | 0.05 |
| (unnamed) | `bus-n9514055804` | 780 | bus | 14.2 | 14.6 | +0.4 | 1026 | 1026 | 0 | 1002 | 0.03 |
| (unnamed) | `bus-n959609084` | 203 | bus | 39.2 | 39.1 | -0.1 | 822 | 804 | 0 | 780 | 0.05 |
| (unnamed) | `bus-n9734428259` | 816 | bus | 33.0 | 33.1 | +0.1 | 746 | 744 | 0 | 742 | 0.06 |
| (unnamed) | `bus-n9849242230` | 820 | bus | 60.0 | 60.0 | +0.0 | 320 | 320 | 0 | 320 | 0.02 |
| (unnamed) | `bus-n9858006769` | 826 | bus | 28.0 | 28.0 | +0.0 | 300 | 300 | 0 | 300 | 0.03 |
| (unnamed) | `bus-n9858006821` | 827 | bus | 26.3 | 26.3 | +0.0 | 342 | 342 | 0 | 342 | 0.05 |
| (unnamed) | `bus-n9858006847` | 828 | bus | 23.2 | 23.2 | +0.0 | 310 | 310 | 0 | 310 | 0.04 |
| (unnamed) | `bus-n9859637919` | 846 | bus | 25.7 | 25.7 | +0.0 | 288 | 288 | 0 | 288 | 0.04 |
| (unnamed) | `bus-n9859638026` | 847 | bus | 19.4 | 19.4 | +0.0 | 320 | 320 | 0 | 320 | 0.03 |
| (unnamed) | `bus-n9859638115` | 848 | bus | 23.6 | 23.6 | +0.0 | 322 | 322 | 0 | 322 | 0.04 |
| (unnamed) | `bus-n9859933228` | 853 | bus | 31.5 | 31.5 | +0.0 | 292 | 292 | 0 | 292 | 0.03 |
| (unnamed) | `bus-n9859933249` | 854 | bus | 29.1 | 29.1 | +0.0 | 392 | 392 | 0 | 392 | 0.02 |
| (unnamed) | `bus-n9859933289` | 855 | bus | 32.2 | 32.2 | +0.0 | 422 | 422 | 0 | 418 | 0.05 |
| (unnamed) | `bus-n9859933387` | 856 | bus | 39.8 | 39.8 | +0.0 | 488 | 488 | 0 | 484 | 0.07 |
| (unnamed) | `bus-n9860073726` | 857 | bus | 49.6 | 49.6 | +0.0 | 266 | 266 | 0 | 266 | 0.04 |
| (unnamed) | `bus-n9860380741` | 858 | bus | 18.8 | 18.8 | +0.0 | 64 | 64 | 0 | 64 | 0.08 |
| (unnamed) | `bus-n9860380970` | 859 | bus | 83.2 | 83.2 | +0.0 | 202 | 202 | 0 | 202 | 0.02 |
| (unnamed) | `bus-n9860380992` | 860 | bus | 73.1 | 73.1 | +0.0 | 134 | 134 | 0 | 134 | 0.06 |
| (unnamed) | `bus-n9864935220` | 862 | bus | 11.8 | 11.6 | -0.2 | 1004 | 1000 | 0 | 994 | 0.06 |
| (unnamed) | `bus-n9864935323` | 863 | bus | 20.0 | 19.8 | -0.2 | 770 | 766 | 0 | 760 | 0.05 |
| (unnamed) | `bus-n9864935447` | 864 | bus | 31.7 | 31.7 | +0.0 | 164 | 164 | 0 | 164 | 0.04 |
| (unnamed) | `bus-n9864935583` | 865 | bus | 31.2 | 31.2 | +0.0 | 224 | 224 | 0 | 224 | 0.04 |
| (unnamed) | `bus-n9864935717` | 866 | bus | 9.3 | 9.3 | +0.0 | 302 | 302 | 0 | 302 | 0.02 |
| (unnamed) | `bus-n9865114872` | 868 | bus | 13.1 | 13.1 | +0.0 | 366 | 366 | 0 | 366 | 0.04 |
| (unnamed) | `bus-n9865114985` | 869 | bus | 47.3 | 47.3 | +0.0 | 414 | 414 | 0 | 414 | 0.03 |
| (unnamed) | `bus-n9865115252` | 870 | bus | 75.0 | 75.0 | +0.0 | 200 | 200 | 0 | 200 | 0.05 |
| (unnamed) | `bus-n9865115352` | 871 | bus | 68.6 | 68.6 | +0.0 | 204 | 204 | 0 | 204 | 0.02 |
| (unnamed) | `bus-n9865115487` | 872 | bus | 50.0 | 50.0 | +0.0 | 36 | 36 | 0 | 36 | 0.04 |
| (unnamed) | `bus-n9865115629` | 873 | bus | 68.9 | 68.9 | +0.0 | 302 | 302 | 0 | 302 | 0.05 |
| (unnamed) | `bus-n9865222174` | 874 | bus | 62.3 | 62.3 | +0.0 | 520 | 520 | 0 | 520 | 0.03 |
| (unnamed) | `bus-n9865222187` | 875 | bus | 58.9 | 58.9 | +0.0 | 638 | 638 | 0 | 638 | 0.07 |
| (unnamed) | `bus-n9865222270` | 876 | bus | 57.9 | 57.9 | +0.0 | 694 | 694 | 0 | 694 | 0.05 |
| (unnamed) | `bus-n9865222354` | 877 | bus | 54.6 | 54.6 | +0.0 | 832 | 832 | 0 | 832 | 0.03 |
| (unnamed) | `bus-n9865806934` | 878 | bus | 33.6 | 33.6 | +0.0 | 946 | 946 | 0 | 946 | 0.02 |
| (unnamed) | `bus-n9865806966` | 879 | bus | 33.7 | 33.7 | +0.0 | 938 | 938 | 0 | 938 | 0.02 |
| (unnamed) | `bus-n9865807040` | 880 | bus | 31.9 | 31.9 | +0.0 | 852 | 852 | 0 | 852 | 0.04 |
| (unnamed) | `bus-n9865807060` | 881 | bus | 31.6 | 31.6 | +0.0 | 790 | 790 | 0 | 790 | 0.06 |
| (unnamed) | `bus-n9865807344` | 883 | bus | 41.8 | 41.8 | +0.0 | 134 | 134 | 0 | 134 | 0.02 |
| (unnamed) | `bus-n9865807745` | 888 | bus | 26.7 | 26.7 | +0.0 | 90 | 90 | 0 | 90 | 0.04 |
| (unnamed) | `bus-n9865807811` | 889 | bus | 31.5 | 31.5 | +0.0 | 108 | 108 | 0 | 108 | 0.03 |
| (unnamed) | `bus-n9865807969` | 890 | bus | 20.0 | 20.0 | +0.0 | 70 | 70 | 0 | 70 | 0.05 |
| (unnamed) | `bus-n9865807970` | 891 | bus | 23.1 | 23.1 | +0.0 | 78 | 78 | 0 | 78 | 0.06 |
| (unnamed) | `bus-n9865808008` | 892 | bus | 2.6 | 2.8 | +0.2 | 78 | 72 | 0 | 70 | 0.06 |
| (unnamed) | `bus-n9865808125` | 893 | bus | 0.0 | 0.0 | +0.0 | 80 | 74 | 0 | 72 | 0.05 |
| (unnamed) | `bus-n9920341481` | 900 | bus | 15.5 | 15.3 | -0.2 | 954 | 954 | 0 | 906 | 0.04 |
| (unnamed) | `bus-n9920341482` | 901 | bus | 18.5 | 18.2 | -0.3 | 832 | 826 | 0 | 820 | 0.06 |
| (unnamed) | `bus-n9932746317` | 912 | bus | 26.1 | 26.1 | +0.0 | 574 | 574 | 0 | 574 | 0.06 |
| (unnamed) | `bus-n9992430694` | 913 | bus | 30.0 | 29.5 | -0.5 | 914 | 908 | 0 | 908 | 0.06 |
| (unnamed) | `bus-n9992430955` | 914 | bus | 18.5 | 18.5 | +0.0 | 1170 | 1170 | 0 | 1170 | 0.03 |
| 14 Shops Stop | `bus-n5338606117` | 621 | bus | 66.7 | 66.7 | +0.0 | 684 | 684 | 0 | 684 | 0.04 |
| AVM Rajeshwari | `bus-n3215471942` | 387 | bus | 50.7 | 50.7 | +0.0 | 678 | 678 | 0 | 676 | 0.07 |
| AVM Rajeshwari Thirumana Mandapam | `bus-n9734386075` | 811 | bus | 50.5 | 50.5 | +0.0 | 662 | 662 | 0 | 660 | 0.05 |
| Aadhi Nagar | `bus-n9402032629` | 771 | bus | 12.3 | 12.3 | +0.0 | 616 | 616 | 0 | 616 | 0.06 |
| Aalaiamman Koil | `bus-n571352244` | 183 | bus | 45.9 | 46.4 | +0.5 | 710 | 694 | 0 | 632 | 0.06 |
| Aalandur Metro | `bus-n304920824` | 34 | bus | 18.1 | 17.8 | -0.3 | 674 | 674 | 0 | 658 | 0.07 |
| Aalandur Metro | `bus-n9514055812` | 783 | bus | 19.5 | 19.4 | -0.1 | 718 | 720 | 0 | 706 | 0.05 |
| Abirami theatre bus stop | `bus-n6185888872` | 680 | bus | 38.6 | 38.6 | +0.0 | 518 | 518 | 0 | 516 | 0.08 |
| Accenture | `bus-n4402620444` | 551 | bus | 8.8 | 9.4 | +0.6 | 546 | 510 | 0 | 504 | 0.01 |
| Adayar Signal | `bus-n3215416374` | 380 | bus | 56.6 | 56.6 | +0.0 | 534 | 534 | 0 | 534 | 0.04 |
| Adyar | `bus-n5631301421` | 667 | bus | 54.0 | 54.0 | +0.0 | 622 | 622 | 0 | 622 | 0.02 |
| Adyar Depot | `bus-n2587520213` | 360 | bus | 63.6 | 64.3 | +0.7 | 840 | 828 | 0 | 824 | 0.03 |
| Adyar Depot | `bus-n2587530808` | 365 | bus | 64.0 | 64.7 | +0.7 | 834 | 822 | 0 | 818 | 0.06 |
| Adyar Depot | `bus-n3217004939` | 435 | bus | 63.0 | 63.7 | +0.7 | 800 | 788 | 0 | 784 | 0.02 |
| Adyar Signal | `bus-n3217004899` | 434 | bus | 57.0 | 57.0 | +0.0 | 572 | 572 | 0 | 572 | 0.04 |
| Ajanta | `bus-n312686129` | 60 | bus | 44.7 | 44.7 | +0.0 | 662 | 662 | 0 | 660 | 0.05 |
| Ajantha | `bus-n1015581126` | 228 | bus | 27.2 | 27.2 | +0.0 | 906 | 906 | 0 | 906 | 0.05 |
| Alamaram Bus Stop | `bus-n9676595400` | 808 | bus | 24.4 | 24.4 | +0.0 | 892 | 892 | 0 | 892 | 0.01 |
| Alwarpet | `bus-n301736149` | 12 | bus | 68.0 | 68.0 | +0.0 | 706 | 706 | 0 | 706 | 0.05 |
| Alwarthirunagar | `bus-n934859082` | 201 | bus | 32.5 | 32.5 | +0.0 | 862 | 862 | 0 | 862 | 0.04 |
| Ambattur Camp | `bus-n11953087600` | 993 | bus | 1.9 | 1.9 | +0.0 | 428 | 428 | 0 | 422 | 0.04 |
| Ambattur Industrial Estate Bus Stop | `bus-n7796477467` | 712 | bus | 9.7 | 9.8 | +0.1 | 414 | 410 | 0 | 394 | 0.02 |
| Ambattur Industrial Estate Bus Stop | `bus-n7796477468` | 713 | bus | 10.4 | 10.5 | +0.1 | 422 | 418 | 0 | 402 | 0.05 |
| Ambattur OT | `bus-n7796211336` | 707 | bus | 12.6 | 12.6 | +0.0 | 762 | 762 | 0 | 762 | 0.02 |
| Ambattur OT | `bus-n7843242892` | 717 | bus | 11.6 | 11.6 | +0.0 | 898 | 898 | 0 | 898 | 0.06 |
| Ambedkar Nagar | `bus-n3264840298` | 491 | bus | 20.8 | 20.8 | +0.0 | 308 | 308 | 0 | 308 | 0.02 |
| Ambedkar nagar | `bus-n11953087580` | 982 | bus | 8.3 | 8.3 | +0.0 | 1342 | 1342 | 0 | 1342 | 0.08 |
| Ambedkar nagar | `bus-n11953087581` | 983 | bus | 8.4 | 8.4 | +0.0 | 1340 | 1340 | 0 | 1340 | 0.04 |
| Amman Koil | `bus-n1015575816` | 223 | bus | 41.1 | 41.1 | +0.0 | 846 | 846 | 0 | 846 | 0.03 |
| Ampa Skywalk | `bus-n941583422` | 202 | bus | 30.1 | 30.2 | +0.1 | 1216 | 1212 | 0 | 1212 | 0.03 |
| Amudurmedu | `bus-n9865807385` | 884 | bus | 45.0 | 45.0 | +0.0 | 80 | 80 | 0 | 80 | 0.02 |
| Amudurmedu | `bus-n9865807392` | 885 | bus | 57.5 | 57.5 | +0.0 | 160 | 160 | 0 | 160 | 0.04 |
| Amutham | `bus-n9084570182` | 733 | bus | 23.2 | 23.2 | +0.0 | 872 | 872 | 0 | 872 | 0.05 |
| Anakaputhur Ambedhkar Silai | `bus-n9331603402` | 739 | bus | 8.0 | 8.0 | +0.0 | 872 | 872 | 0 | 872 | 0.05 |
| Anakaputhur Amman Temple | `bus-n11197039986` | 969 | bus | 7.2 | 7.2 | +0.0 | 998 | 998 | 0 | 998 | 0.05 |
| Anakaputhur Arunmathi Arch | `bus-n9331471612` | 734 | bus | 5.6 | 5.6 | +0.0 | 928 | 928 | 0 | 928 | 0.04 |
| Anakaputhur High School | `bus-n9331504032` | 736 | bus | 7.6 | 7.6 | +0.0 | 974 | 974 | 0 | 974 | 0.06 |
| Anand Theater | `bus-n9920370157` | 905 | bus | 19.7 | 19.8 | +0.1 | 608 | 606 | 0 | 604 | 0.01 |
| Andhra Mahila Sabha | `bus-n3215417205` | 381 | bus | 42.6 | 42.6 | +0.0 | 244 | 244 | 0 | 244 | 0.06 |
| Andhra Mahila Sabha | `bus-n3217004886` | 433 | bus | 47.3 | 47.3 | +0.0 | 258 | 258 | 0 | 258 | 0.02 |
| Anna Arch | `bus-n5336303647` | 610 | bus | 18.3 | 18.3 | +0.0 | 754 | 754 | 0 | 754 | 0.04 |
| Anna Arch | `bus-n7843267874` | 720 | bus | 20.2 | 20.2 | +0.0 | 840 | 840 | 0 | 840 | 0.06 |
| Anna Nagar Roundtana | `bus-n5338612406` | 623 | bus | 57.4 | 57.4 | +0.0 | 672 | 672 | 0 | 660 | 0.04 |
| Anna Nagar Roundtana | `bus-n9894539902` | 897 | bus | 56.9 | 56.9 | +0.0 | 686 | 686 | 0 | 674 | 0.05 |
| Anna Nagar Tower Station | `bus-n5338656232` | 627 | bus | 66.4 | 66.8 | +0.4 | 530 | 530 | 0 | 486 | 0.05 |
| Anna Nagar Tower Station | `bus-n5338658745` | 628 | bus | 66.9 | 67.3 | +0.4 | 532 | 532 | 0 | 488 | 0.05 |
| Anna Nagar West | `bus-n7796591115` | 716 | bus | 63.5 | 63.5 | +0.0 | 888 | 888 | 0 | 888 | 0.05 |
| Anna Peripheral Hospital Stop | `bus-n5336311486` | 613 | bus | 61.8 | 61.8 | +0.0 | 612 | 612 | 0 | 612 | 0.06 |
| Anna Peripheral Hospital Stop | `bus-n5338602064` | 620 | bus | 61.3 | 61.3 | +0.0 | 626 | 626 | 0 | 626 | 0.04 |
| Anna University | `bus-n3263017226` | 470 | bus | 81.1 | 81.1 | +0.0 | 74 | 74 | 0 | 74 | 0.05 |
| Annanagar | `bus-n10291068730` | 934 | bus | 53.9 | 53.9 | +0.0 | 964 | 964 | 0 | 964 | 0.06 |
| Annanagar | `bus-n10291068731` | 935 | bus | 51.8 | 51.8 | +0.0 | 930 | 930 | 0 | 930 | 0.06 |
| Arasamaram Bus Stop | `bus-n1015570222` | 219 | bus | 8.3 | 8.1 | -0.2 | 1040 | 1034 | 0 | 1030 | 0.04 |
| Aringar Anna Arch | `bus-n5336301540` | 609 | bus | 22.5 | 22.5 | +0.0 | 764 | 764 | 0 | 764 | 0.02 |
| Arsasi Mandi | `bus-n1453592060` | 256 | bus | 19.2 | 19.2 | +0.0 | 1002 | 998 | 0 | 996 | 0.04 |
| Ascendas IT park | `bus-n7412932332` | 701 | bus | 8.2 | 8.6 | +0.4 | 294 | 280 | 0 | 280 | 0.02 |
| Ashok Pillar | `bus-n1024560151` | 233 | bus | 40.1 | 40.1 | +0.0 | 912 | 912 | 0 | 912 | 0.01 |
| Ashok Pillar | `bus-n1024562407` | 234 | bus | 54.6 | 54.6 | +0.0 | 832 | 832 | 0 | 832 | 0.06 |
| Ashok Pillar | `bus-n9412862313` | 776 | bus | 53.3 | 53.3 | +0.0 | 826 | 826 | 0 | 826 | 0.04 |
| Ashok Pillar (Towards K.K Nagar & Porur) | `bus-n1024558013` | 232 | bus | 36.0 | 36.0 | +0.0 | 960 | 960 | 0 | 960 | 0.04 |
| Ashoknagar Moffussil | `bus-n5631301108` | 655 | bus | 37.3 | 37.3 | +0.0 | 916 | 916 | 0 | 916 | 0.06 |
| Avadi Market | `bus-n1185703062` | 247 | bus | 11.1 | 11.1 | +0.0 | 884 | 884 | 0 | 882 | 0.04 |
| Avadi Mosque | `bus-n11195612555` | 964 | bus | 12.4 | 12.4 | +0.0 | 888 | 888 | 0 | 888 | 0.04 |
| Avichi bus stop | `bus-n595735860` | 190 | bus | 27.5 | 27.5 | +0.0 | 896 | 896 | 0 | 896 | 0.06 |
| Avvaai Illam | `bus-n3377597538` | 509 | bus | 51.3 | 51.3 | +0.0 | 452 | 452 | 0 | 452 | 0.06 |
| Axis bank | `bus-n310592291` | 54 | bus | 11.9 | 11.9 | +0.0 | 894 | 894 | 0 | 894 | 0.04 |
| Ayathur Chathiram | `bus-n10237564020` | 931 | bus | 64.2 | 64.2 | +0.0 | 318 | 318 | 0 | 314 | 0.04 |
| Ayathur Chathiram | `bus-n10237564021` | 932 | bus | 64.2 | 64.2 | +0.0 | 318 | 318 | 0 | 314 | 0.07 |
| Ayurveda Ashramam | `bus-n12147208813` | 1020 | bus | 10.5 | 10.5 | +0.0 | 210 | 210 | 0 | 210 | 0.05 |
| Ayyapan Koil | `bus-n1015575361` | 222 | bus | 35.6 | 35.6 | +0.0 | 928 | 928 | 0 | 928 | 0.03 |
| Ayyappan Kovil | `bus-n5338614518` | 624 | bus | 57.6 | 57.9 | +0.3 | 656 | 656 | 0 | 612 | 0.05 |
| Ayyappan Kovil | `bus-n5338616524` | 625 | bus | 63.3 | 63.7 | +0.4 | 540 | 540 | 0 | 496 | 0.05 |
| BSNL | `bus-n11959593357` | 1004 | bus | 34.6 | 34.6 | +0.0 | 920 | 920 | 0 | 920 | 0.06 |
| BSNL Office | `bus-n2587530809` | 366 | bus | 64.6 | 65.4 | +0.8 | 826 | 814 | 0 | 810 | 0.06 |
| Baby Nagar | `bus-n3298619178` | 508 | bus | 27.9 | 27.7 | -0.2 | 1018 | 1024 | 0 | 1014 | 0.04 |
| Baby Nagar | `bus-n9849200501` | 818 | bus | 27.5 | 27.4 | -0.1 | 1032 | 1038 | 0 | 1028 | 0.05 |
| Baby Nagar | `bus-n9849253327` | 822 | bus | 28.4 | 28.2 | -0.2 | 910 | 916 | 0 | 906 | 0.05 |
| Baby nagar | `bus-n13439108501` | 1059 | bus | 27.9 | 27.9 | +0.0 | 1024 | 1024 | 0 | 1024 | 0.04 |
| Balaiah Garden | `bus-n310593525` | 56 | bus | 18.2 | 18.2 | +0.0 | 980 | 980 | 0 | 980 | 0.02 |
| Balaiah Garden | `bus-n9412787725` | 773 | bus | 17.2 | 17.2 | +0.0 | 990 | 990 | 0 | 990 | 0.04 |
| Balaji Dental College | `bus-n9400398378` | 757 | bus | 4.8 | 4.6 | -0.2 | 588 | 568 | 0 | 554 | 0.02 |
| Balaji Dental College | `bus-n9402008111` | 765 | bus | 5.3 | 5.2 | -0.1 | 602 | 582 | 0 | 568 | 0.02 |
| Balaji Nagar | `bus-n9400398381` | 759 | bus | 4.5 | 4.5 | +0.0 | 618 | 618 | 0 | 618 | 0.04 |
| Banyan Tree | `bus-n334713155` | 84 | bus | 59.7 | 59.7 | +0.0 | 258 | 258 | 0 | 258 | 0.02 |
| Barathiyar Nagar | `bus-n9853561301` | 823 | bus | 5.0 | 5.0 | +0.0 | 520 | 516 | 0 | 494 | 0.06 |
| Barathiyar Nagar | `bus-n9853561302` | 824 | bus | 4.9 | 4.9 | +0.0 | 534 | 530 | 0 | 508 | 0.04 |
| Bazullah road | `bus-n4763208285` | 572 | bus | 49.1 | 49.1 | +0.0 | 790 | 790 | 0 | 790 | 0.04 |
| Beach Station | `bus-n10102275912` | 920 | bus | 10.4 | 10.4 | +0.0 | 518 | 518 | 0 | 518 | 0.05 |
| Beach Station | `bus-n2486226653` | 350 | bus | 10.8 | 10.8 | +0.0 | 480 | 480 | 0 | 480 | 0.05 |
| Besant Nagar | `bus-n417750654` | 167 | bus | 58.1 | 58.1 | +0.0 | 678 | 678 | 0 | 678 | 0.07 |
| Bhajan Koil | `bus-n3264835785` | 488 | bus | 29.3 | 29.3 | +0.0 | 382 | 382 | 0 | 382 | 0.01 |
| Bharathi Nagar | `bus-n4358666333` | 536 | bus | 17.7 | 17.6 | -0.1 | 846 | 852 | 0 | 844 | 0.02 |
| Bharathi Nagar | `bus-n5631301114` | 661 | bus | 17.3 | 17.2 | -0.1 | 842 | 848 | 0 | 840 | 0.01 |
| Bharathi Nagar Bus Stop | `bus-n4639687854` | 563 | bus | 17.0 | 17.0 | +0.0 | 998 | 998 | 0 | 996 | 0.02 |
| Bharathy Nagar | `bus-n9849246448` | 821 | bus | 14.3 | 14.3 | +0.0 | 842 | 842 | 0 | 842 | 0.03 |
| Binny Mills | `bus-n3216970916` | 410 | bus | 12.5 | 12.5 | +0.0 | 688 | 688 | 0 | 688 | 0.06 |
| Binny Mills | `bus-n5631301103` | 652 | bus | 14.8 | 14.8 | +0.0 | 674 | 674 | 0 | 674 | 0.07 |
| Birla planetarium / CLRI | `bus-n7412932331` | 700 | bus | 58.8 | 56.8 | -2.0 | 170 | 162 | 0 | 162 | 0.02 |
| Blue Star | `bus-n5338617221` | 626 | bus | 63.3 | 63.6 | +0.3 | 550 | 550 | 0 | 504 | 0.03 |
| Brick Kiln | `bus-n3215508149` | 396 | bus | 9.7 | 9.7 | +0.0 | 720 | 720 | 0 | 720 | 0.02 |
| Brittania bus stop | `bus-n8976358611` | 732 | bus | 7.4 | 7.4 | +0.0 | 918 | 918 | 0 | 918 | 0.04 |
| Buhari Hotel Bus Stop | `bus-n5332423915` | 607 | bus | 22.7 | 22.7 | +0.0 | 978 | 978 | 0 | 978 | 0.06 |
| Bus Stop | `bus-n12458756398` | 1049 | bus | 8.5 | 8.5 | +0.0 | 496 | 496 | 0 | 496 | 0.06 |
| Bus Stop | `bus-n12512509201` | 1050 | bus | 22.1 | 21.6 | -0.5 | 578 | 574 | 0 | 572 | 0.06 |
| Bus Stop | `bus-n6057945756` | 678 | bus | 76.3 | 77.2 | +0.9 | 506 | 500 | 0 | 494 | 0.01 |
| Bus Stop | `bus-n6518468529` | 685 | bus | 62.5 | 62.5 | +0.0 | 976 | 976 | 0 | 976 | 0.07 |
| Bus stop | `bus-n7255754030` | 694 | bus | 39.4 | 39.2 | -0.2 | 818 | 800 | 0 | 776 | 0.05 |
| Bus stop 2 | `bus-n12076683371` | 1017 | bus | 58.1 | 58.1 | +0.0 | 62 | 62 | 0 | 62 | 0.04 |
| Butt Road | `bus-n3264719879` | 473 | bus | 29.8 | 29.5 | -0.3 | 638 | 644 | 0 | 634 | 0.07 |
| Butt Road | `bus-n3264883462` | 506 | bus | 26.5 | 26.5 | +0.0 | 724 | 724 | 0 | 720 | 0.02 |
| Butt Road | `bus-n391823888` | 129 | bus | 28.8 | 28.6 | -0.2 | 660 | 664 | 0 | 656 | 0.06 |
| C.I.T. Colony | `bus-n1685049528` | 271 | bus | 55.4 | 55.4 | +0.0 | 690 | 690 | 0 | 684 | 0.06 |
| C.I.T. Colony | `bus-n1685049537` | 272 | bus | 57.1 | 57.1 | +0.0 | 648 | 648 | 0 | 642 | 0.03 |
| CMBT | `bus-n401880999` | 139 | bus | 28.5 | 27.8 | -0.7 | 638 | 618 | 0 | 596 | 0.05 |
| CPWD Quarters Bus Stop | `bus-n5320093328` | 606 | bus | 38.8 | 39.1 | +0.3 | 660 | 654 | 0 | 652 | 0.01 |
| CPWD Quarters Bus Stop | `bus-n5400381038` | 636 | bus | 38.8 | 39.2 | +0.4 | 624 | 618 | 0 | 616 | 0.06 |
| CSI Church Bus Stop | `bus-n2739927426` | 367 | bus | 19.3 | 19.3 | +0.0 | 734 | 734 | 0 | 734 | 0.02 |
| Camp Road | `bus-n3016127769` | 370 | bus | 14.1 | 14.1 | +0.0 | 922 | 922 | 0 | 922 | 0.02 |
| Camp Road | `bus-n3016129434` | 371 | bus | 15.3 | 15.3 | +0.0 | 942 | 942 | 0 | 942 | 0.04 |
| Campus cafe | `bus-n5632367707` | 676 | bus | 51.1 | 51.1 | +0.0 | 94 | 94 | 0 | 94 | 0.06 |
| Canara Bank Bus Stop | `bus-n7796477442` | 708 | bus | 4.9 | 4.9 | +0.0 | 734 | 736 | 0 | 726 | 0.02 |
| Canara Bank Bus Stop | `bus-n7796477443` | 709 | bus | 5.8 | 5.8 | +0.0 | 650 | 652 | 0 | 642 | 0.02 |
| Cement Road | `bus-n9514055813` | 784 | bus | 15.1 | 15.6 | +0.5 | 370 | 358 | 0 | 352 | 0.02 |
| Chataram Bus Stop | `bus-n1069492323` | 239 | bus | 7.9 | 7.9 | +0.0 | 732 | 732 | 0 | 726 | 0.05 |
| Chellammal College | `bus-n9514055815` | 786 | bus | 40.0 | 39.3 | -0.7 | 190 | 178 | 0 | 174 | 0.05 |
| Chennai Central Railway Station | `bus-n2486226649` | 347 | bus | 11.4 | 11.4 | +0.0 | 598 | 598 | 0 | 592 | 0.03 |
| Chetpet | `bus-n3215500283` | 394 | bus | 46.2 | 45.9 | -0.3 | 662 | 658 | 0 | 656 | 0.03 |
| Chetpet | `bus-n3216985475` | 412 | bus | 42.8 | 42.4 | -0.4 | 622 | 618 | 0 | 616 | 0.02 |
| Chetpet | `bus-n415913904` | 163 | bus | 45.0 | 44.7 | -0.3 | 644 | 640 | 0 | 638 | 0.04 |
| Chidambaram Stores | `bus-n278747097` | 8 | bus | 20.4 | 20.4 | +0.0 | 912 | 912 | 0 | 910 | 0.04 |
| Chikkarayapuram | `bus-n9858314115` | 829 | bus | 10.7 | 10.7 | +0.0 | 56 | 56 | 0 | 56 | 0.05 |
| Chikkarayapuram | `bus-n9859637814` | 844 | bus | 10.0 | 10.0 | +0.0 | 80 | 80 | 0 | 80 | 0.04 |
| Chinmaya Nagar | `bus-n401880679` | 136 | bus | 17.3 | 17.3 | +0.0 | 658 | 658 | 0 | 658 | 0.01 |
| Chinna Neelankarai | `bus-n3247406935` | 442 | bus | 48.7 | 48.7 | +0.0 | 558 | 550 | 0 | 532 | 0.06 |
| Chinna Neelankarai | `bus-n3262970161` | 461 | bus | 45.7 | 45.6 | -0.1 | 582 | 574 | 0 | 556 | 0.06 |
| Chintadripet | `bus-n2241832803` | 310 | bus | 16.5 | 16.5 | +0.0 | 666 | 666 | 0 | 666 | 0.02 |
| Chintadripet | `bus-n966556116` | 207 | bus | 16.6 | 16.6 | +0.0 | 662 | 662 | 0 | 662 | 0.03 |
| Chola Hotel | `bus-n3215494190` | 391 | bus | 50.5 | 50.5 | +0.0 | 728 | 728 | 0 | 722 | 0.06 |
| Chola Hotel | `bus-n3216995856` | 427 | bus | 50.0 | 50.0 | +0.0 | 736 | 736 | 0 | 730 | 0.04 |
| Chola Sheraton | `bus-n301736903` | 18 | bus | 50.0 | 50.0 | +0.0 | 732 | 732 | 0 | 726 | 0.06 |
| Chola Sheraton | `bus-n355515114` | 89 | bus | 50.0 | 50.0 | +0.0 | 736 | 736 | 0 | 730 | 0.03 |
| Choolaimedu | `bus-n7869100704` | 724 | bus | 40.0 | 40.0 | +0.0 | 780 | 780 | 0 | 776 | 0.06 |
| Choolaimedu | `bus-n7869148874` | 725 | bus | 39.1 | 39.1 | +0.0 | 798 | 798 | 0 | 794 | 0.04 |
| Christ King Covent | `bus-n3016141194` | 376 | bus | 14.2 | 14.2 | +0.0 | 618 | 618 | 0 | 618 | 0.02 |
| Church | `bus-n10235135128` | 925 | bus | 46.2 | 46.2 | +0.0 | 480 | 480 | 0 | 480 | 0.08 |
| Church | `bus-n10235135129` | 926 | bus | 45.8 | 45.8 | +0.0 | 476 | 476 | 0 | 476 | 0.03 |
| Clive Battery | `bus-n2486226656` | 352 | bus | 11.6 | 11.6 | +0.0 | 550 | 550 | 0 | 550 | 0.06 |
| Collector Nagar | `bus-n5394814347` | 632 | bus | 29.9 | 29.9 | +0.0 | 982 | 982 | 0 | 982 | 0.04 |
| Collector Nagar | `bus-n5394822729` | 633 | bus | 25.5 | 25.5 | +0.0 | 1004 | 1004 | 0 | 1004 | 0.06 |
| College Road | `bus-n3216990971` | 418 | bus | 50.2 | 50.2 | +0.0 | 530 | 530 | 0 | 530 | 0.06 |
| Commissioner Office | `bus-n2482075364` | 336 | bus | 23.1 | 22.5 | -0.6 | 824 | 818 | 0 | 804 | 0.05 |
| Commissioner Office | `bus-n303695784` | 30 | bus | 23.4 | 22.8 | -0.6 | 838 | 832 | 0 | 820 | 0.05 |
| Convent Bus Stop | `bus-n3016141192` | 374 | bus | 11.9 | 11.9 | +0.0 | 722 | 722 | 0 | 722 | 0.06 |
| DMS | `bus-n308301022` | 41 | bus | 44.0 | 44.6 | +0.6 | 654 | 646 | 0 | 634 | 0.03 |
| DMS | `bus-n365279752` | 98 | bus | 41.7 | 42.2 | +0.5 | 652 | 644 | 0 | 632 | 0.03 |
| DPI | `bus-n1001424410` | 211 | bus | 48.5 | 48.5 | +0.0 | 334 | 334 | 0 | 334 | 0.02 |
| DPI | `bus-n366855005` | 101 | bus | 46.4 | 46.4 | +0.0 | 332 | 332 | 0 | 332 | 0.06 |
| DRJ Hospital Bus stop | `bus-n5624538882` | 643 | bus | 12.4 | 12.4 | +0.0 | 950 | 952 | 0 | 928 | 0.04 |
| Dams Road | `bus-n309185794` | 46 | bus | 8.6 | 8.6 | +0.0 | 1146 | 1146 | 0 | 1146 | 0.04 |
| Devanathan Street | `bus-n418116039` | 169 | bus | 53.7 | 53.3 | -0.4 | 846 | 840 | 0 | 836 | 0.02 |
| Dhandeeswaram | `bus-n11959583808` | 1003 | bus | 17.5 | 17.7 | +0.2 | 892 | 892 | 0 | 840 | 0.03 |
| Dhandeeswaram | `bus-n9370267242` | 741 | bus | 17.3 | 17.5 | +0.2 | 880 | 880 | 0 | 828 | 0.06 |
| Doraiswamy Road | `bus-n4417314190` | 557 | bus | 32.3 | 31.9 | -0.4 | 682 | 678 | 0 | 676 | 0.05 |
| Dunlop | `bus-n7869100700` | 721 | bus | 8.2 | 8.2 | +0.0 | 656 | 658 | 0 | 646 | 0.06 |
| Dunlop | `bus-n7869208199` | 726 | bus | 9.6 | 9.5 | -0.1 | 690 | 692 | 0 | 680 | 0.02 |
| ESIC | `bus-n1024570438` | 235 | bus | 47.9 | 47.9 | +0.0 | 818 | 818 | 0 | 818 | 0.05 |
| Eachangadu Junction | `bus-n2039504299` | 297 | bus | 4.6 | 4.6 | +0.0 | 654 | 654 | 0 | 654 | 0.06 |
| Eachankadu junction | `bus-n2039504294` | 296 | bus | 4.7 | 4.7 | +0.0 | 688 | 688 | 0 | 688 | 0.06 |
| East Tambaram | `bus-n3016144952` | 377 | bus | 18.6 | 18.6 | +0.0 | 398 | 398 | 0 | 398 | 0.06 |
| East Tambaram | `bus-n3016144953` | 378 | bus | 18.3 | 18.3 | +0.0 | 404 | 404 | 0 | 404 | 0.05 |
| Egmore Court | `bus-n2482075369` | 338 | bus | 19.1 | 18.6 | -0.5 | 986 | 980 | 0 | 976 | 0.05 |
| Egmore Court | `bus-n303695785` | 31 | bus | 22.7 | 22.2 | -0.5 | 924 | 918 | 0 | 906 | 0.04 |
| Egmore Station | `bus-n304921944` | 36 | bus | 20.4 | 19.6 | -0.8 | 678 | 672 | 0 | 662 | 0.03 |
| Egmore Station | `bus-n355550113` | 90 | bus | 20.1 | 19.4 | -0.7 | 636 | 630 | 0 | 618 | 0.07 |
| Ekkattuthangal | `bus-n5227454884` | 588 | bus | 19.0 | 18.7 | -0.3 | 810 | 804 | 0 | 798 | 0.05 |
| Ekkattuthangal | `bus-n5355818030` | 629 | bus | 19.2 | 18.9 | -0.3 | 842 | 836 | 0 | 830 | 0.06 |
| Elango Nagar | `bus-n595714972` | 189 | bus | 13.9 | 13.8 | -0.1 | 1024 | 1030 | 0 | 960 | 0.04 |
| Eldams Road | `bus-n301736148` | 11 | bus | 50.0 | 50.6 | +0.6 | 736 | 720 | 0 | 656 | 0.04 |
| Erikkarai | `bus-n11959665381` | 1014 | bus | 4.4 | 4.4 | +0.0 | 814 | 816 | 0 | 808 | 0.08 |
| Erikkarai | `bus-n9554102404` | 801 | bus | 13.7 | 13.9 | +0.2 | 820 | 820 | 0 | 770 | 0.07 |
| Erikkarai | `bus-n9554162872` | 807 | bus | 13.7 | 14.0 | +0.3 | 816 | 816 | 0 | 766 | 0.05 |
| Erumaiyur | `bus-n9858405398` | 835 | bus | 36.2 | 36.2 | +0.0 | 94 | 94 | 0 | 94 | 0.06 |
| Erumaiyur | `bus-n9859553235` | 838 | bus | 41.0 | 41.0 | +0.0 | 78 | 78 | 0 | 78 | 0.04 |
| Ethiraj College | `bus-n1001424417` | 212 | bus | 39.6 | 39.6 | +0.0 | 510 | 510 | 0 | 510 | 0.05 |
| Ethiraj College | `bus-n1001424418` | 213 | bus | 38.7 | 38.7 | +0.0 | 512 | 512 | 0 | 512 | 0.05 |
| Five Furlong Road | `bus-n2157590801` | 304 | bus | 19.6 | 19.6 | +0.0 | 460 | 460 | 0 | 460 | 0.02 |
| Five Furlong Road | `bus-n5631301424` | 670 | bus | 20.0 | 20.0 | +0.0 | 450 | 450 | 0 | 450 | 0.04 |
| Five Furlong Road | `bus-n9370267244` | 743 | bus | 18.9 | 18.9 | +0.0 | 466 | 466 | 0 | 466 | 0.07 |
| Flower Bazaar | `bus-n9504474776` | 779 | bus | 4.3 | 4.3 | +0.0 | 788 | 788 | 0 | 782 | 0.05 |
| G. H. | `bus-n3264831529` | 484 | bus | 3.3 | 3.3 | +0.0 | 854 | 850 | 0 | 848 | 0.03 |
| G. H. | `bus-n3264860906` | 494 | bus | 3.1 | 3.1 | +0.0 | 846 | 842 | 0 | 840 | 0.02 |
| GN Chetty Road | `bus-n9554147562` | 805 | bus | 40.1 | 40.3 | +0.2 | 674 | 670 | 0 | 666 | 0.06 |
| Gandhi Mandapam | `bus-n3263003853` | 465 | bus | 72.1 | 72.1 | +0.0 | 122 | 122 | 0 | 122 | 0.02 |
| Gandhi Nagar | `bus-n4640168129` | 564 | bus | 18.3 | 18.3 | +0.0 | 864 | 864 | 0 | 864 | 0.07 |
| Gandhi Road | `bus-n9370267243` | 742 | bus | 22.1 | 22.4 | +0.3 | 732 | 732 | 0 | 690 | 0.04 |
| Gandhi park bus stop | `bus-n4910251723` | 580 | bus | 17.3 | 17.3 | +0.0 | 452 | 452 | 0 | 452 | 0.07 |
| Gandhinagar | `bus-n312031432` | 59 | bus | 54.8 | 56.7 | +1.9 | 482 | 466 | 0 | 452 | 0.05 |
| Gandhinagar | `bus-n3262996627` | 462 | bus | 56.0 | 56.0 | +0.0 | 596 | 596 | 0 | 596 | 0.05 |
| Ganesh Nagar | `bus-n9916421668` | 898 | bus | 12.0 | 12.0 | +0.0 | 818 | 818 | 0 | 812 | 0.04 |
| Gangai Amman Koil | `bus-n11195612540` | 949 | bus | 4.9 | 4.9 | +0.0 | 1024 | 1016 | 0 | 1010 | 0.05 |
| Gemini | `bus-n3215497034` | 393 | bus | 45.1 | 45.2 | +0.1 | 740 | 722 | 0 | 696 | 0.06 |
| Gemini | `bus-n3216995418` | 425 | bus | 43.9 | 43.9 | +0.0 | 742 | 724 | 0 | 700 | 0.07 |
| General Hospital | `bus-n2482072866` | 324 | bus | 13.6 | 13.6 | +0.0 | 660 | 660 | 0 | 654 | 0.04 |
| General Hospital | `bus-n2482072867` | 325 | bus | 13.4 | 13.4 | +0.0 | 658 | 658 | 0 | 652 | 0.05 |
| General Hospital | `bus-n2482072870` | 326 | bus | 13.5 | 13.5 | +0.0 | 652 | 652 | 0 | 646 | 0.04 |
| General Hospital | `bus-n303284240` | 23 | bus | 12.9 | 12.9 | +0.0 | 652 | 652 | 0 | 646 | 0.02 |
| General Hospital (Central) | `bus-n2482072873` | 327 | bus | 14.3 | 14.3 | +0.0 | 658 | 658 | 0 | 652 | 0.05 |
| General Post Office | `bus-n10102264735` | 919 | bus | 11.2 | 11.2 | +0.0 | 588 | 588 | 0 | 588 | 0.06 |
| Gerugambakkam High School | `bus-n11197039985` | 968 | bus | 5.4 | 5.4 | +0.0 | 934 | 934 | 0 | 934 | 0.06 |
| Globus | `bus-n4407799419` | 553 | bus | 45.8 | 46.3 | +0.5 | 698 | 682 | 0 | 620 | 0.05 |
| Golden Flats | `bus-n7869100702` | 722 | bus | 25.3 | 25.3 | +0.0 | 918 | 918 | 0 | 918 | 0.04 |
| Govardanagiri | `bus-n11195610936` | 946 | bus | 27.9 | 27.9 | +0.0 | 480 | 480 | 0 | 480 | 0.06 |
| Govardanagiri | `bus-n11195612552` | 961 | bus | 20.3 | 20.3 | +0.0 | 866 | 866 | 0 | 860 | 0.06 |
| Gowdia Mutt Road | `bus-n1311558794` | 252 | bus | 30.9 | 30.9 | +0.0 | 680 | 680 | 0 | 680 | 0.02 |
| Gowrivakkam | `bus-n9400398345` | 751 | bus | 18.3 | 18.3 | +0.0 | 482 | 482 | 0 | 482 | 0.07 |
| Gowrivakkan | `bus-n9402032624` | 770 | bus | 18.6 | 18.6 | +0.0 | 494 | 494 | 0 | 494 | 0.02 |
| Guindy | `bus-n1007625852` | 215 | bus | 20.4 | 20.5 | +0.1 | 372 | 370 | 0 | 366 | 0.02 |
| Guindy | `bus-n2241055785` | 308 | bus | 28.2 | 28.4 | +0.2 | 220 | 218 | 0 | 214 | 0.03 |
| Guindy | `bus-n256039818` | 2 | bus | 36.4 | 36.5 | +0.1 | 572 | 570 | 0 | 566 | 0.07 |
| Guindy | `bus-n3264712469` | 471 | bus | 18.2 | 18.3 | +0.1 | 418 | 416 | 0 | 412 | 0.04 |
| Guindy | `bus-n5631301427` | 673 | bus | 36.3 | 36.4 | +0.1 | 568 | 566 | 0 | 562 | 0.00 |
| Guindy Race Course | `bus-n9554140669` | 803 | bus | 64.8 | 64.8 | +0.0 | 108 | 108 | 0 | 108 | 0.04 |
| Guindy Railway Station | `bus-n9920341495` | 902 | bus | 45.3 | 45.3 | +0.0 | 446 | 446 | 0 | 446 | 0.06 |
| Guindy Station | `bus-n300316947` | 10 | bus | 45.0 | 45.0 | +0.0 | 440 | 440 | 0 | 440 | 0.07 |
| Guru Nanak | `bus-n11959599075` | 1007 | bus | 12.7 | 13.0 | +0.3 | 550 | 554 | 0 | 528 | 0.07 |
| Guru Nanak College | `bus-n313159416` | 62 | bus | 11.3 | 11.6 | +0.3 | 550 | 550 | 0 | 532 | 0.03 |
| Guru Nanak College | `bus-n5631301118` | 665 | bus | 11.9 | 12.3 | +0.4 | 520 | 520 | 0 | 502 | 0.05 |
| Haddows Road | `bus-n3216991399` | 419 | bus | 60.5 | 60.9 | +0.4 | 334 | 338 | 0 | 334 | 0.04 |
| Halcyon Technologies | `bus-n3263015762` | 467 | bus | 31.1 | 31.1 | +0.0 | 758 | 758 | 0 | 714 | 0.05 |
| Halda | `bus-n9554156480` | 806 | bus | 47.7 | 48.0 | +0.3 | 256 | 246 | 0 | 242 | 0.06 |
| High School | `bus-n9400398372` | 755 | bus | 21.4 | 21.4 | +0.0 | 756 | 756 | 0 | 756 | 0.06 |
| High School | `bus-n9402008115` | 766 | bus | 21.3 | 21.3 | +0.0 | 750 | 750 | 0 | 750 | 0.03 |
| Hindu Colony | `bus-n278746364` | 7 | bus | 21.7 | 21.7 | +0.0 | 1078 | 1078 | 0 | 1078 | 0.04 |
| Holy Angels Convent | `bus-n3725571283` | 513 | bus | 56.0 | 56.1 | +0.1 | 686 | 684 | 0 | 646 | 0.04 |
| ICF | `bus-n5338600702` | 619 | bus | 40.0 | 40.0 | +0.0 | 410 | 410 | 0 | 410 | 0.06 |
| IGP | `bus-n7412854052` | 696 | bus | 3.1 | 3.5 | +0.4 | 636 | 634 | 0 | 630 | 0.05 |
| IIT Gate Bus Stop | `bus-n5631301422` | 668 | bus | 43.3 | 43.6 | +0.3 | 268 | 266 | 0 | 262 | 0.05 |
| IIT/CLRI | `bus-n310100943` | 52 | bus | 52.8 | 52.4 | -0.4 | 212 | 210 | 0 | 210 | 0.03 |
| IIT/CLRI | `bus-n325191941` | 76 | bus | 49.0 | 48.5 | -0.5 | 208 | 206 | 0 | 206 | 0.04 |
| ITC | `bus-n12458688668` | 1044 | bus | 7.5 | 7.7 | +0.2 | 584 | 594 | 0 | 552 | 0.02 |
| ITC Bus Stop | `bus-n12458713956` | 1048 | bus | 9.0 | 9.0 | +0.0 | 802 | 818 | 0 | 770 | 0.06 |
| ITC bus Stop | `bus-n12458713955` | 1047 | bus | 8.5 | 8.7 | +0.2 | 772 | 782 | 0 | 740 | 0.05 |
| Ice House stop | `bus-n356274121` | 91 | bus | 21.2 | 21.2 | +0.0 | 566 | 566 | 0 | 566 | 0.05 |
| Ilankali amman koil | `bus-n12188084882` | 1033 | bus | 15.5 | 15.5 | +0.0 | 1046 | 1046 | 0 | 1046 | 0.06 |
| Ilankali amman koil | `bus-n12188084883` | 1034 | bus | 15.2 | 15.2 | +0.0 | 1038 | 1038 | 0 | 1038 | 0.02 |
| Income Tax Offrice | `bus-n3216991543` | 420 | bus | 44.1 | 44.4 | +0.3 | 758 | 744 | 0 | 712 | 0.02 |
| Independence Day Park | `bus-n3605047768` | 510 | bus | 23.6 | 23.6 | +0.0 | 940 | 940 | 0 | 938 | 0.05 |
| Independence Day Park | `bus-n9524652864` | 795 | bus | 22.6 | 22.6 | +0.0 | 940 | 940 | 0 | 938 | 0.07 |
| Indira Nagar | `bus-n7577454519` | 703 | bus | 9.3 | 9.3 | +0.0 | 712 | 712 | 0 | 712 | 0.03 |
| Indira Nagar | `bus-n7577454520` | 704 | bus | 9.6 | 9.6 | +0.0 | 706 | 706 | 0 | 706 | 0.01 |
| Injambakkam | `bus-n3247419936` | 444 | bus | 27.6 | 27.6 | +0.0 | 550 | 550 | 0 | 550 | 0.06 |
| Injambakkam | `bus-n3247422104` | 447 | bus | 28.2 | 28.2 | +0.0 | 554 | 554 | 0 | 554 | 0.05 |
| Island Grounds | `bus-n10536304466` | 940 | bus | 38.6 | 38.6 | +0.0 | 202 | 202 | 0 | 202 | 0.05 |
| Island Grounds | `bus-n10536304467` | 941 | bus | 39.8 | 39.8 | +0.0 | 196 | 196 | 0 | 196 | 0.02 |
| Iyankulam | `bus-n11195612551` | 960 | bus | 18.9 | 18.9 | +0.0 | 698 | 698 | 0 | 694 | 0.05 |
| JB Estate | `bus-n11195612554` | 963 | bus | 12.1 | 12.1 | +0.0 | 846 | 846 | 0 | 846 | 0.04 |
| JK Mahal | `bus-n9849133813` | 817 | bus | 21.7 | 21.7 | +0.0 | 1098 | 1098 | 0 | 1098 | 0.04 |
| Jai Gopal Garodia School | `bus-n9524625506` | 794 | bus | 17.5 | 17.5 | +0.0 | 798 | 798 | 0 | 796 | 0.07 |
| Jai Nagar Park | `bus-n5400380243` | 634 | bus | 23.1 | 22.4 | -0.7 | 752 | 732 | 0 | 708 | 0.03 |
| Jamalia | `bus-n3215525045` | 403 | bus | 25.3 | 25.1 | -0.2 | 894 | 894 | 0 | 874 | 0.02 |
| Jamalia | `bus-n3216958497` | 408 | bus | 24.4 | 24.4 | +0.0 | 802 | 802 | 0 | 802 | 0.01 |
| Jawaharlal Nehru Road | `bus-n11959617427` | 1008 | bus | 35.4 | 35.7 | +0.3 | 1012 | 1004 | 0 | 1000 | 0.04 |
| Jayanagar Bus Stop | `bus-n373156197` | 116 | bus | 31.5 | 31.2 | -0.3 | 882 | 878 | 0 | 878 | 0.04 |
| Jayanthi Theatre | `bus-n3217006341` | 436 | bus | 34.9 | 35.4 | +0.5 | 876 | 864 | 0 | 838 | 0.06 |
| Jayanti | `bus-n317827746` | 70 | bus | 35.1 | 35.8 | +0.7 | 860 | 844 | 0 | 816 | 0.03 |
| Jayanti | `bus-n317827781` | 71 | bus | 35.4 | 35.9 | +0.5 | 864 | 852 | 0 | 824 | 0.03 |
| Jayanti | `bus-n5486341834` | 641 | bus | 34.0 | 34.7 | +0.7 | 824 | 808 | 0 | 776 | 0.08 |
| Jayanti | `bus-n5631301116` | 663 | bus | 35.5 | 36.0 | +0.5 | 868 | 856 | 0 | 828 | 0.06 |
| Jayanti | `bus-n5631301117` | 664 | bus | 34.9 | 35.5 | +0.6 | 860 | 844 | 0 | 814 | 0.04 |
| Jeyachandran | `bus-n9400398353` | 754 | bus | 16.5 | 16.5 | +0.0 | 802 | 802 | 0 | 802 | 0.06 |
| Jeyachandran stores | `bus-n9402032617` | 767 | bus | 19.2 | 19.2 | +0.0 | 804 | 804 | 0 | 804 | 0.05 |
| K4 Police Station | `bus-n2394698615` | 314 | bus | 65.4 | 65.4 | +0.0 | 602 | 602 | 0 | 602 | 0.02 |
| KK Nagar West MTC Terminus | `bus-n389964617` | 127 | bus | 27.3 | 27.3 | +0.0 | 812 | 812 | 0 | 808 | 0.03 |
| KMC | `bus-n3215509332` | 397 | bus | 52.4 | 52.4 | +0.0 | 550 | 550 | 0 | 538 | 0.04 |
| KMC | `bus-n3216990390` | 417 | bus | 27.6 | 27.6 | +0.0 | 652 | 652 | 0 | 642 | 0.08 |
| Kaiveli | `bus-n1949567462` | 288 | bus | 10.5 | 10.6 | +0.1 | 496 | 490 | 0 | 488 | 0.05 |
| Kaiveli | `bus-n1949567464` | 289 | bus | 10.8 | 10.9 | +0.1 | 482 | 476 | 0 | 474 | 0.04 |
| Kaiveli | `bus-n310593794` | 57 | bus | 10.0 | 10.2 | +0.2 | 458 | 452 | 0 | 450 | 0.03 |
| Kalaimagal Nagar | `bus-n5228340704` | 589 | bus | 20.3 | 20.0 | -0.3 | 790 | 790 | 0 | 784 | 0.04 |
| Kalaimagal Nagar | `bus-n5228342635` | 590 | bus | 18.7 | 18.5 | -0.2 | 822 | 822 | 0 | 816 | 0.05 |
| Kallarai | `bus-n3264830986` | 483 | bus | 11.3 | 11.3 | +0.0 | 746 | 746 | 0 | 746 | 0.06 |
| Kallarai | `bus-n3264861262` | 495 | bus | 11.1 | 11.1 | +0.0 | 738 | 738 | 0 | 738 | 0.05 |
| Kallikuppam | `bus-n12202926833` | 1036 | bus | 12.1 | 12.1 | +0.0 | 962 | 962 | 0 | 962 | 0.03 |
| Kallikuppam | `bus-n12202926834` | 1037 | bus | 12.2 | 12.2 | +0.0 | 920 | 920 | 0 | 916 | 0.04 |
| Kallikuppam koil | `bus-n12202926835` | 1038 | bus | 11.5 | 11.5 | +0.0 | 802 | 802 | 0 | 798 | 0.06 |
| Kallukadai Stop | `bus-n5338598421` | 618 | bus | 15.7 | 15.7 | +0.0 | 676 | 676 | 0 | 676 | 0.02 |
| Kalpana Hotel Stop | `bus-n5336393773` | 614 | bus | 13.4 | 13.4 | +0.0 | 686 | 686 | 0 | 686 | 0.06 |
| Kalyani Hospital | `bus-n9734424821` | 815 | bus | 32.4 | 32.5 | +0.1 | 722 | 720 | 0 | 718 | 0.06 |
| Kamarajapuram | `bus-n5090924222` | 582 | bus | 15.4 | 15.4 | +0.0 | 960 | 960 | 0 | 958 | 0.04 |
| Kamarajapuram | `bus-n614009832` | 193 | bus | 14.2 | 14.2 | +0.0 | 946 | 946 | 0 | 944 | 0.03 |
| Kamatchi Memorial Hospital | `bus-n9400398379` | 758 | bus | 5.6 | 5.8 | +0.2 | 396 | 380 | 0 | 374 | 0.03 |
| Kamatchi Memorial Hospital | `bus-n9402008109` | 764 | bus | 7.3 | 7.6 | +0.3 | 410 | 394 | 0 | 388 | 0.05 |
| Kanathur | `bus-n3258057379` | 454 | bus | 11.2 | 11.2 | +0.0 | 356 | 356 | 0 | 342 | 0.05 |
| Kandanchavadi | `bus-n1453592062` | 257 | bus | 7.8 | 7.8 | +0.0 | 744 | 744 | 0 | 744 | 0.03 |
| Kandanchavadi | `bus-n1457114931` | 258 | bus | 5.0 | 5.0 | +0.0 | 760 | 760 | 0 | 760 | 0.05 |
| Kandasamy College | `bus-n5338606922` | 622 | bus | 62.6 | 62.6 | +0.0 | 716 | 716 | 0 | 716 | 0.03 |
| Kandaswamy College | `bus-n12169834258` | 1028 | bus | 61.9 | 61.9 | +0.0 | 704 | 704 | 0 | 704 | 0.03 |
| Kandaswamy College | `bus-n12169834259` | 1029 | bus | 61.4 | 61.4 | +0.0 | 684 | 684 | 0 | 682 | 0.04 |
| Kandhasamy College | `bus-n5336309421` | 611 | bus | 60.3 | 60.3 | +0.0 | 680 | 680 | 0 | 680 | 0.06 |
| Kannagi Statue | `bus-n357233537` | 93 | bus | 20.1 | 20.1 | +0.0 | 556 | 556 | 0 | 556 | 0.03 |
| Kannagi Statue | `bus-n357233543` | 94 | bus | 21.0 | 21.0 | +0.0 | 514 | 514 | 0 | 514 | 0.05 |
| Kannigapuram | `bus-n11195612556` | 965 | bus | 5.3 | 5.3 | +0.0 | 1010 | 1010 | 0 | 1002 | 0.05 |
| Kannigapuram | `bus-n11195612557` | 966 | bus | 5.6 | 5.6 | +0.0 | 1002 | 1002 | 0 | 994 | 0.06 |
| Kanthanchavadi | `bus-n10016012917` | 915 | bus | 7.9 | 7.9 | +0.0 | 810 | 810 | 0 | 810 | 0.03 |
| Kanthanchavadi | `bus-n10016030270` | 916 | bus | 5.9 | 5.9 | +0.0 | 744 | 744 | 0 | 744 | 0.04 |
| Kapaleeshwar Temple | `bus-n3215471511` | 385 | bus | 33.9 | 34.0 | +0.1 | 820 | 818 | 0 | 816 | 0.05 |
| Kapaleeshwar Temple | `bus-n3216997832` | 428 | bus | 32.4 | 32.5 | +0.1 | 826 | 824 | 0 | 822 | 0.06 |
| Karappakkam | `bus-n12986091907` | 1054 | bus | 9.2 | 9.2 | +0.0 | 630 | 630 | 0 | 630 | 0.04 |
| Karayan Savadi | `bus-n11195612543` | 952 | bus | 7.8 | 7.9 | +0.1 | 842 | 836 | 0 | 830 | 0.06 |
| Karayan Savadi | `bus-n3264830297` | 482 | bus | 8.8 | 8.9 | +0.1 | 814 | 808 | 0 | 804 | 0.04 |
| Karayan Savadi | `bus-n3264861573` | 496 | bus | 9.0 | 9.0 | +0.0 | 826 | 820 | 0 | 818 | 0.06 |
| Karunakaracheri | `bus-n9865807251` | 882 | bus | 38.0 | 38.0 | +0.0 | 158 | 158 | 0 | 158 | 0.05 |
| Kathipara | `bus-n3264719874` | 472 | bus | 21.0 | 21.0 | +0.0 | 770 | 770 | 0 | 764 | 0.02 |
| Kathipara | `bus-n391823865` | 128 | bus | 20.2 | 20.1 | -0.1 | 734 | 736 | 0 | 726 | 0.06 |
| Kathirvedu Bypas | `bus-n11953087588` | 990 | bus | 4.8 | 4.8 | +0.0 | 668 | 668 | 0 | 668 | 0.03 |
| Kathirvedu Bypass | `bus-n11953087589` | 991 | bus | 4.1 | 4.1 | +0.0 | 688 | 688 | 0 | 688 | 0.02 |
| Kavankarai | `bus-n11953087603` | 996 | bus | 13.1 | 13.1 | +0.0 | 686 | 686 | 0 | 686 | 0.03 |
| Kavankarai | `bus-n11953087604` | 997 | bus | 12.3 | 12.3 | +0.0 | 700 | 700 | 0 | 700 | 0.05 |
| Kesavardhini bus stop | `bus-n597593840` | 191 | bus | 24.8 | 24.8 | +0.0 | 998 | 998 | 0 | 998 | 0.04 |
| Kolathur Metro Water | `bus-n11953087582` | 984 | bus | 2.8 | 2.8 | +0.0 | 1010 | 1010 | 0 | 1006 | 0.04 |
| Kolathur Metro Water | `bus-n11953087583` | 985 | bus | 4.1 | 4.1 | +0.0 | 1016 | 1016 | 0 | 1012 | 0.04 |
| Korattur 41D Bus Stand | `bus-n2739929645` | 368 | bus | 20.6 | 20.6 | +0.0 | 768 | 768 | 0 | 768 | 0.02 |
| Korattur Aerikarai Bus Stop | `bus-n2739938120` | 369 | bus | 14.9 | 14.9 | +0.0 | 604 | 604 | 0 | 604 | 0.04 |
| Korattur Water Canal Road | `bus-n12155348708` | 1021 | bus | 8.6 | 8.6 | +0.0 | 748 | 748 | 0 | 734 | 0.04 |
| Korattur Water Canal Road | `bus-n12155348709` | 1022 | bus | 8.5 | 8.5 | +0.0 | 754 | 754 | 0 | 740 | 0.04 |
| Kotivakkam | `bus-n3247394198` | 441 | bus | 26.7 | 27.0 | +0.3 | 922 | 920 | 0 | 916 | 0.01 |
| Kottivakkam | `bus-n1457114934` | 259 | bus | 26.3 | 26.6 | +0.3 | 964 | 962 | 0 | 958 | 0.01 |
| Kottivakkam | `bus-n1457114942` | 260 | bus | 26.4 | 26.7 | +0.3 | 946 | 944 | 0 | 940 | 0.06 |
| Kottivakkam | `bus-n3247388390` | 440 | bus | 27.7 | 28.0 | +0.3 | 932 | 930 | 0 | 926 | 0.01 |
| Kottur | `bus-n7412932330` | 699 | bus | 51.8 | 51.0 | -0.8 | 398 | 392 | 0 | 390 | 0.02 |
| Kotturpuram | `bus-n7412932329` | 698 | bus | 60.3 | 60.3 | +0.0 | 418 | 418 | 0 | 416 | 0.06 |
| Kotturpuram Bridge | `bus-n9920387338` | 910 | bus | 52.8 | 53.7 | +0.9 | 580 | 570 | 0 | 536 | 0.03 |
| Koyambedu | `bus-n11959664546` | 1009 | bus | 6.0 | 6.3 | +0.3 | 666 | 636 | 0 | 634 | 0.07 |
| Koyambedu Market | `bus-n401880712` | 138 | bus | 7.0 | 7.1 | +0.1 | 598 | 594 | 0 | 578 | 0.03 |
| Krishna Nagar | `bus-n3729730986` | 514 | bus | 5.1 | 5.1 | +0.0 | 1088 | 1088 | 0 | 1088 | 0.05 |
| Krishna Nagar | `bus-n3729730987` | 515 | bus | 5.6 | 5.6 | +0.0 | 1108 | 1108 | 0 | 1108 | 0.03 |
| Kumanan Savadi | `bus-n11195612542` | 951 | bus | 3.5 | 3.5 | +0.0 | 920 | 912 | 0 | 906 | 0.05 |
| Kumanan Savadi | `bus-n3264829569` | 481 | bus | 7.9 | 8.0 | +0.1 | 910 | 902 | 0 | 896 | 0.02 |
| Kumanan Savadi | `bus-n3264865893` | 497 | bus | 8.8 | 8.8 | +0.0 | 914 | 906 | 0 | 900 | 0.03 |
| Kumaran Nagar | `bus-n12986110401` | 1056 | bus | 33.9 | 33.9 | +0.0 | 496 | 496 | 0 | 496 | 0.04 |
| Kumaran Theater | `bus-n9368655291` | 740 | bus | 13.0 | 13.0 | +0.0 | 1060 | 1060 | 0 | 1060 | 0.04 |
| Kumaran Theater | `bus-n9417619429` | 777 | bus | 12.5 | 12.5 | +0.0 | 1070 | 1070 | 0 | 1070 | 0.05 |
| KumaranKundram | `bus-n2376817233` | 313 | bus | 16.0 | 16.0 | +0.0 | 826 | 826 | 0 | 826 | 0.04 |
| Kundrathur | `bus-n9858326388` | 831 | bus | 10.3 | 10.3 | +0.0 | 350 | 350 | 0 | 350 | 0.02 |
| Kundrathur | `bus-n9859554219` | 842 | bus | 8.2 | 8.2 | +0.0 | 388 | 388 | 0 | 388 | 0.03 |
| Kundrathur - Lake View Road | `bus-n9859637767` | 843 | bus | 14.8 | 14.8 | +0.0 | 216 | 216 | 0 | 216 | 0.04 |
| Kundrathur-Natham-Murugan Temple | `bus-n9858326510` | 832 | bus | 41.8 | 41.8 | +0.0 | 134 | 134 | 0 | 134 | 0.02 |
| Kundrathur-Natham-Murugan Temple | `bus-n9859554104` | 841 | bus | 60.2 | 60.2 | +0.0 | 186 | 186 | 0 | 186 | 0.05 |
| L&T | `bus-n3264882061` | 504 | bus | 8.6 | 8.6 | +0.0 | 348 | 348 | 0 | 348 | 0.05 |
| L&T Bus Stop | `bus-n3264721594` | 474 | bus | 8.7 | 8.7 | +0.0 | 346 | 346 | 0 | 346 | 0.06 |
| L.I.C | `bus-n1311558792` | 250 | bus | 9.5 | 9.5 | +0.0 | 884 | 880 | 0 | 878 | 0.04 |
| L.I.C | `bus-n2481989471` | 315 | bus | 9.5 | 9.6 | +0.1 | 882 | 878 | 0 | 876 | 0.02 |
| L.I.C | `bus-n2481989472` | 316 | bus | 9.5 | 9.5 | +0.0 | 884 | 880 | 0 | 878 | 0.02 |
| L.I.C | `bus-n2481989473` | 317 | bus | 9.3 | 9.3 | +0.0 | 906 | 902 | 0 | 900 | 0.05 |
| L.I.C | `bus-n2482072878` | 330 | bus | 6.5 | 6.5 | +0.0 | 892 | 888 | 0 | 888 | 0.02 |
| LIC | `bus-n2482072875` | 328 | bus | 16.8 | 16.9 | +0.1 | 560 | 556 | 0 | 552 | 0.05 |
| LIC | `bus-n2482072877` | 329 | bus | 16.1 | 16.3 | +0.2 | 570 | 566 | 0 | 562 | 0.06 |
| LIC | `bus-n2482072879` | 331 | bus | 11.7 | 11.7 | +0.0 | 960 | 956 | 0 | 956 | 0.04 |
| LIC | `bus-n309185812` | 47 | bus | 17.0 | 17.1 | +0.1 | 554 | 550 | 0 | 546 | 0.06 |
| LIC | `bus-n356277093` | 92 | bus | 7.8 | 7.8 | +0.0 | 1172 | 1172 | 0 | 1172 | 0.03 |
| LIC | `bus-n9920387333` | 907 | bus | 15.8 | 15.9 | +0.1 | 632 | 628 | 0 | 624 | 0.03 |
| Lakshmi Nagar | `bus-n2072482089` | 298 | bus | 5.9 | 5.9 | +0.0 | 984 | 984 | 0 | 980 | 0.04 |
| Larsen & Toubro | `bus-n691189595` | 196 | bus | 8.5 | 8.5 | +0.0 | 378 | 378 | 0 | 378 | 0.05 |
| Law College | `bus-n393765044` | 131 | bus | 7.4 | 7.4 | +0.0 | 676 | 676 | 0 | 676 | 0.06 |
| Little Mount | `bus-n3263015892` | 469 | bus | 45.4 | 45.5 | +0.1 | 454 | 440 | 0 | 432 | 0.05 |
| Loane Square | `bus-n2486226651` | 348 | bus | 4.3 | 4.3 | +0.0 | 882 | 882 | 0 | 882 | 0.01 |
| Loyer Square | `bus-n10115882552` | 924 | bus | 4.6 | 4.6 | +0.0 | 1046 | 1046 | 0 | 1040 | 0.06 |
| Loyola College | `bus-n4421948892` | 559 | bus | 49.4 | 49.4 | +0.0 | 628 | 628 | 0 | 624 | 0.03 |
| Loyola College | `bus-n4421967489` | 561 | bus | 47.6 | 47.6 | +0.0 | 622 | 622 | 0 | 618 | 0.01 |
| Lucas TVS Bus stop | `bus-n7794498887` | 705 | bus | 23.1 | 23.1 | +0.0 | 700 | 700 | 0 | 700 | 0.05 |
| Lucas TVS Bus stop | `bus-n7794498890` | 706 | bus | 22.8 | 22.8 | +0.0 | 668 | 668 | 0 | 668 | 0.06 |
| Luz Corner | `bus-n3215469782` | 384 | bus | 40.6 | 40.7 | +0.1 | 768 | 766 | 0 | 764 | 0.04 |
| Luz Corner | `bus-n3216998713` | 430 | bus | 33.9 | 34.0 | +0.1 | 808 | 806 | 0 | 804 | 0.05 |
| Luz Corner | `bus-n407981751` | 144 | bus | 37.8 | 37.9 | +0.1 | 772 | 770 | 0 | 768 | 0.07 |
| Luz Corner | `bus-n410615353` | 152 | bus | 40.3 | 40.4 | +0.1 | 764 | 762 | 0 | 760 | 0.05 |
| Luz Corner | `bus-n416412294` | 164 | bus | 34.3 | 34.4 | +0.1 | 810 | 808 | 0 | 806 | 0.04 |
| MGR Market | `bus-n5207918374` | 584 | bus | 41.8 | 41.8 | +0.0 | 990 | 990 | 0 | 990 | 0.04 |
| MGR Nagar | `bus-n1015583032` | 229 | bus | 42.4 | 42.4 | +0.0 | 972 | 972 | 0 | 972 | 0.05 |
| MIOT Hospital | `bus-n1015562222` | 217 | bus | 7.6 | 7.6 | +0.0 | 262 | 262 | 0 | 262 | 0.04 |
| MMDA | `bus-n5318537692` | 605 | bus | 20.9 | 20.7 | -0.2 | 1150 | 1138 | 0 | 1130 | 0.05 |
| MMDA | `bus-n5400382522` | 640 | bus | 23.5 | 23.1 | -0.4 | 1150 | 1132 | 0 | 1122 | 0.03 |
| MMDA Colony | `bus-n9849235452` | 819 | bus | 18.5 | 18.5 | +0.0 | 1008 | 1008 | 0 | 1008 | 0.05 |
| MRC Nagar | `bus-n362227770` | 97 | bus | 70.3 | 70.3 | +0.0 | 418 | 418 | 0 | 418 | 0.05 |
| Maangadu | `bus-n11195612538` | 947 | bus | 9.3 | 9.3 | +0.0 | 900 | 900 | 0 | 900 | 0.02 |
| Maangadu Depot | `bus-n11195612539` | 948 | bus | 7.2 | 7.2 | +0.0 | 1004 | 1004 | 0 | 1004 | 0.06 |
| Madanandhapuram | `bus-n1024673452` | 236 | bus | 8.8 | 8.8 | +0.0 | 770 | 770 | 0 | 770 | 0.06 |
| Madanankuppam | `bus-n12155348710` | 1023 | bus | 20.6 | 20.6 | +0.0 | 804 | 804 | 0 | 804 | 0.03 |
| Madanankuppam | `bus-n12155348711` | 1024 | bus | 21.2 | 21.2 | +0.0 | 802 | 802 | 0 | 802 | 0.05 |
| Madhavaram Rountana | `bus-n11953087586` | 988 | bus | 15.0 | 15.6 | +0.6 | 160 | 154 | 0 | 152 | 0.04 |
| Madhavaram Rountana | `bus-n11953087587` | 989 | bus | 16.7 | 17.1 | +0.4 | 240 | 234 | 0 | 232 | 0.06 |
| Madhya Kailash | `bus-n325191477` | 75 | bus | 41.4 | 42.5 | +1.1 | 444 | 428 | 0 | 412 | 0.06 |
| Madhya Kailash | `bus-n3262998735` | 464 | bus | 41.1 | 42.2 | +1.1 | 414 | 398 | 0 | 382 | 0.02 |
| Maduvankarai | `bus-n4221572806` | 532 | bus | 17.4 | 17.6 | +0.2 | 484 | 476 | 0 | 474 | 0.04 |
| Madya Kailash | `bus-n577376043` | 184 | bus | 39.1 | 40.2 | +1.1 | 394 | 378 | 0 | 362 | 0.04 |
| Mahalakshmi Apartments | `bus-n9514055811` | 782 | bus | 9.3 | 9.3 | +0.0 | 688 | 688 | 0 | 688 | 0.06 |
| Mahalakshmi Colony | `bus-n9514055810` | 781 | bus | 9.2 | 9.2 | +0.0 | 696 | 696 | 0 | 696 | 0.07 |
| Mahalakshmi Nagar | `bus-n9400398342` | 750 | bus | 19.6 | 19.6 | +0.0 | 940 | 940 | 0 | 940 | 0.03 |
| Main Road | `bus-n3264834152` | 487 | bus | 20.6 | 20.6 | +0.0 | 398 | 398 | 0 | 398 | 0.04 |
| Main Road | `bus-n3264839775` | 490 | bus | 18.7 | 18.7 | +0.0 | 396 | 396 | 0 | 396 | 0.04 |
| Malar Hospital | `bus-n334713159` | 85 | bus | 57.3 | 57.3 | +0.0 | 510 | 510 | 0 | 510 | 0.03 |
| Malar Hospital | `bus-n5631301100` | 649 | bus | 56.9 | 56.9 | +0.0 | 580 | 580 | 0 | 580 | 0.05 |
| Malar Hospital | `bus-n5631301101` | 650 | bus | 57.5 | 57.5 | +0.0 | 504 | 504 | 0 | 504 | 0.03 |
| Malayambakkam-Stalin Nagar | `bus-n9858006724` | 825 | bus | 28.3 | 28.3 | +0.0 | 374 | 374 | 0 | 374 | 0.04 |
| Malayambakkam-Stalin Nagar | `bus-n9859637877` | 845 | bus | 25.7 | 25.7 | +0.0 | 366 | 366 | 0 | 366 | 0.06 |
| Mandaveli | `bus-n3215426872` | 383 | bus | 55.1 | 54.8 | -0.3 | 896 | 890 | 0 | 886 | 0.06 |
| Mandaveli | `bus-n410613113` | 148 | bus | 55.4 | 55.1 | -0.3 | 896 | 890 | 0 | 886 | 0.03 |
| Mandaveli | `bus-n418116040` | 170 | bus | 54.9 | 54.5 | -0.4 | 864 | 858 | 0 | 854 | 0.00 |
| Mandaveli Market | `bus-n3216999998` | 431 | bus | 48.2 | 48.2 | +0.0 | 776 | 776 | 0 | 776 | 0.05 |
| Mandaveli Post Office | `bus-n418116038` | 168 | bus | 50.1 | 49.8 | -0.3 | 854 | 848 | 0 | 844 | 0.04 |
| Mangalapuram | `bus-n3215525963` | 404 | bus | 24.7 | 24.5 | -0.2 | 900 | 898 | 0 | 870 | 0.05 |
| Mangalapuram | `bus-n3216957362` | 407 | bus | 22.9 | 22.8 | -0.1 | 936 | 938 | 0 | 910 | 0.06 |
| Mannadi | `bus-n10115882544` | 923 | bus | 5.9 | 5.9 | +0.0 | 1016 | 1016 | 0 | 1010 | 0.02 |
| Mannadi | `bus-n2486226655` | 351 | bus | 5.4 | 5.4 | +0.0 | 1002 | 1002 | 0 | 996 | 0.01 |
| Market | `bus-n11959665380` | 1013 | bus | 11.8 | 11.8 | +0.0 | 712 | 714 | 0 | 708 | 0.06 |
| Marriage Hall Bus Stop | `bus-n4739613829` | 567 | bus | 6.1 | 6.4 | +0.3 | 686 | 652 | 0 | 634 | 0.02 |
| Marudeeswarar Temple | `bus-n318066696` | 72 | bus | 39.0 | 38.9 | -0.1 | 646 | 648 | 0 | 632 | 0.03 |
| Marudeeswarar Temple | `bus-n5631301095` | 645 | bus | 38.6 | 38.5 | -0.1 | 642 | 644 | 0 | 628 | 0.06 |
| Marundeeswarar Temple | `bus-n3247310921` | 439 | bus | 41.0 | 40.9 | -0.1 | 658 | 660 | 0 | 644 | 0.04 |
| Mathur Gate | `bus-n978213017` | 208 | bus | 11.4 | 11.4 | +0.0 | 1088 | 1088 | 0 | 1088 | 0.02 |
| Medavakkam | `bus-n9400398352` | 753 | bus | 7.1 | 7.1 | +0.0 | 990 | 990 | 0 | 990 | 0.02 |
| Medavakkam | `bus-n9402032619` | 768 | bus | 10.7 | 10.7 | +0.0 | 748 | 748 | 0 | 748 | 0.04 |
| Medavakkam Junction | `bus-n694064191` | 197 | bus | 15.5 | 15.5 | +0.0 | 708 | 708 | 0 | 708 | 0.03 |
| Medavakkam Junction | `bus-n9402032621` | 769 | bus | 17.5 | 17.6 | +0.1 | 594 | 590 | 0 | 588 | 0.05 |
| Meenambakkam Metro | `bus-n9529333083` | 797 | bus | 21.5 | 21.8 | +0.3 | 158 | 156 | 0 | 152 | 0.04 |
| Mehtha Nagar | `bus-n7869100703` | 723 | bus | 30.8 | 30.9 | +0.1 | 884 | 880 | 0 | 876 | 0.05 |
| Mehtha Nagar | `bus-n7869208200` | 727 | bus | 30.9 | 31.1 | +0.2 | 854 | 850 | 0 | 846 | 0.05 |
| Mekala Theatre | `bus-n3215513434` | 399 | bus | 16.8 | 16.8 | +0.0 | 608 | 608 | 0 | 608 | 0.02 |
| Mekala Theatre | `bus-n3216986940` | 415 | bus | 17.0 | 17.0 | +0.0 | 612 | 612 | 0 | 612 | 0.03 |
| Melpakkam | `bus-n11195612549` | 958 | bus | 40.2 | 40.2 | +0.0 | 214 | 214 | 0 | 214 | 0.06 |
| Mettupalayam | `bus-n3215524962` | 402 | bus | 29.1 | 29.1 | +0.0 | 556 | 556 | 0 | 556 | 0.03 |
| Mettupalayam | `bus-n3216970886` | 409 | bus | 29.0 | 29.0 | +0.0 | 544 | 544 | 0 | 544 | 0.02 |
| Military Quarters | `bus-n7169395980` | 687 | bus | 26.0 | 25.9 | -0.1 | 692 | 686 | 0 | 684 | 0.04 |
| Millers Road | `bus-n3215513362` | 398 | bus | 23.8 | 23.8 | +0.0 | 562 | 562 | 0 | 562 | 0.04 |
| Millers Road | `bus-n3216986967` | 416 | bus | 18.8 | 18.8 | +0.0 | 628 | 628 | 0 | 620 | 0.02 |
| Mint New Bus Stop | `bus-n11502813606` | 974 | bus | 23.2 | 22.7 | -0.5 | 852 | 846 | 0 | 842 | 0.04 |
| Mofussil Bus Stop | `bus-n7252487207` | 692 | bus | 43.6 | 43.6 | +0.0 | 866 | 866 | 0 | 866 | 0.03 |
| Mogaipair Junction | `bus-n9370309976` | 745 | bus | 16.4 | 16.4 | +0.0 | 440 | 440 | 0 | 440 | 0.05 |
| Moolakkothanam | `bus-n10893145245` | 944 | bus | 29.1 | 28.4 | -0.7 | 584 | 578 | 0 | 574 | 0.02 |
| Moolakothalam | `bus-n10115681436` | 921 | bus | 25.7 | 25.2 | -0.5 | 808 | 802 | 0 | 798 | 0.06 |
| Moolakothalam | `bus-n10115681437` | 922 | bus | 25.2 | 24.6 | -0.6 | 826 | 820 | 0 | 816 | 0.02 |
| Moon lite | `bus-n3264878136` | 502 | bus | 9.8 | 9.8 | +0.0 | 368 | 368 | 0 | 368 | 0.05 |
| Moon lite | `bus-n370969700` | 112 | bus | 10.1 | 10.1 | +0.0 | 356 | 356 | 0 | 356 | 0.04 |
| Moon lite | `bus-n370969702` | 113 | bus | 10.4 | 10.4 | +0.0 | 308 | 308 | 0 | 308 | 0.07 |
| Moorthy Nagar | `bus-n11195612553` | 962 | bus | 22.5 | 22.5 | +0.0 | 782 | 782 | 0 | 776 | 0.04 |
| Moulivakkam (Bai kadai) | `bus-n1024674757` | 237 | bus | 9.5 | 9.5 | +0.0 | 908 | 908 | 0 | 908 | 0.06 |
| Mugalivakkam | `bus-n3264823358` | 475 | bus | 6.4 | 6.5 | +0.1 | 684 | 676 | 0 | 666 | 0.03 |
| Mugalivakkam | `bus-n3264873477` | 501 | bus | 6.0 | 6.1 | +0.1 | 666 | 658 | 0 | 646 | 0.04 |
| Mugalivakkam | `bus-n370969697` | 111 | bus | 6.4 | 6.5 | +0.1 | 654 | 646 | 0 | 634 | 0.06 |
| Music Academy | `bus-n1311558793` | 251 | bus | 42.7 | 42.7 | +0.0 | 708 | 708 | 0 | 702 | 0.02 |
| Music Academy | `bus-n301736912` | 19 | bus | 47.4 | 47.4 | +0.0 | 692 | 692 | 0 | 686 | 0.05 |
| Music Academy | `bus-n7416129840` | 702 | bus | 43.9 | 43.9 | +0.0 | 710 | 710 | 0 | 704 | 0.02 |
| Muthamizh Nagar | `bus-n3742401976` | 518 | bus | 5.3 | 5.3 | +0.0 | 1064 | 1064 | 0 | 1064 | 0.04 |
| Muthamizh Nagar | `bus-n3742401984` | 519 | bus | 5.2 | 5.2 | +0.0 | 1074 | 1074 | 0 | 1074 | 0.04 |
| Mylapore Tank | `bus-n410614381` | 150 | bus | 36.1 | 36.4 | +0.3 | 808 | 814 | 0 | 806 | 0.05 |
| Mylapore Tank | `bus-n410614397` | 151 | bus | 34.1 | 34.3 | +0.2 | 822 | 828 | 0 | 820 | 0.03 |
| NGO Colony | `bus-n401769773` | 135 | bus | 7.0 | 7.0 | +0.0 | 938 | 938 | 0 | 938 | 0.01 |
| Nagesh Theatre stop | `bus-n4407799377` | 552 | bus | 46.6 | 47.1 | +0.5 | 700 | 684 | 0 | 624 | 0.03 |
| Nainar Depot | `bus-n3258047153` | 451 | bus | 51.1 | 51.1 | +0.0 | 262 | 262 | 0 | 262 | 0.02 |
| Nainar Depot | `bus-n3261261651` | 456 | bus | 50.7 | 50.7 | +0.0 | 272 | 272 | 0 | 272 | 0.04 |
| Nandambakkam | `bus-n3264882332` | 505 | bus | 25.8 | 25.8 | +0.0 | 318 | 318 | 0 | 318 | 0.05 |
| Nandambakkam | `bus-n365957307` | 99 | bus | 26.1 | 26.1 | +0.0 | 330 | 330 | 0 | 330 | 0.02 |
| Nandanam | `bus-n9514067017` | 788 | bus | 48.2 | 47.8 | -0.4 | 502 | 502 | 0 | 444 | 0.04 |
| Nandanam Officers Enclave | `bus-n10036499425` | 917 | bus | 50.3 | 49.7 | -0.6 | 736 | 736 | 0 | 644 | 0.05 |
| Nandanam Officers Enclave | `bus-n10036499426` | 918 | bus | 50.0 | 49.3 | -0.7 | 696 | 698 | 0 | 618 | 0.00 |
| Nandanam YMCA | `bus-n303510894` | 25 | bus | 48.5 | 48.5 | +0.0 | 528 | 524 | 0 | 470 | 0.03 |
| Nandanam YMCA | `bus-n9918041829` | 899 | bus | 47.9 | 47.4 | -0.5 | 468 | 468 | 0 | 408 | 0.05 |
| Nanganallur Market | `bus-n2151931377` | 303 | bus | 18.6 | 18.6 | +0.0 | 808 | 808 | 0 | 806 | 0.05 |
| Nanganallur Metro Station | `bus-n9554140671` | 804 | bus | 46.7 | 47.1 | +0.4 | 390 | 382 | 0 | 366 | 0.03 |
| Narada Gana Sabha | `bus-n418116043` | 172 | bus | 67.5 | 67.5 | +0.0 | 566 | 566 | 0 | 560 | 0.08 |
| Narada Gana Sabha | `bus-n418116044` | 173 | bus | 64.4 | 64.4 | +0.0 | 562 | 562 | 0 | 556 | 0.02 |
| Narayana puram | `bus-n1899720980` | 285 | bus | 12.2 | 12.6 | +0.4 | 654 | 556 | 0 | 544 | 0.04 |
| Narayana puram | `bus-n1899720981` | 286 | bus | 11.7 | 11.9 | +0.2 | 668 | 572 | 0 | 560 | 0.02 |
| Narayanapuram | `bus-n978588586` | 209 | bus | 12.7 | 12.7 | +0.0 | 754 | 758 | 0 | 752 | 0.02 |
| Narayanasamy Thottam | `bus-n1334303173` | 255 | bus | 52.6 | 52.2 | -0.4 | 650 | 644 | 0 | 640 | 0.06 |
| Natesa Nagar | `bus-n595702075` | 185 | bus | 20.6 | 20.4 | -0.2 | 854 | 862 | 0 | 818 | 0.02 |
| Natesa Nagar | `bus-n595702076` | 186 | bus | 21.3 | 21.1 | -0.2 | 816 | 824 | 0 | 784 | 0.04 |
| Nathamuni Theatre Stop | `bus-n5338328041` | 616 | bus | 15.1 | 15.1 | +0.0 | 1156 | 1156 | 0 | 1156 | 0.05 |
| National Institute of Fashion Technology (N.I.F.T) | `bus-n1676204804` | 265 | bus | 32.9 | 33.5 | +0.6 | 566 | 556 | 0 | 530 | 0.08 |
| National Institute of Fashion Technology (N.I.F.T) | `bus-n9370524481` | 747 | bus | 31.4 | 31.9 | +0.5 | 618 | 608 | 0 | 582 | 0.04 |
| Nazarpet | `bus-n3264834128` | 486 | bus | 15.6 | 15.6 | +0.0 | 500 | 500 | 0 | 500 | 0.06 |
| Nazarpet | `bus-n3264851616` | 492 | bus | 15.5 | 15.5 | +0.0 | 502 | 502 | 0 | 502 | 0.04 |
| Nedungundram bus stop | `bus-n13254368531` | 1057 | bus | 57.3 | 57.3 | +0.0 | 482 | 482 | 0 | 482 | 0.05 |
| Nehru nagar | `bus-n560212201` | 182 | bus | 13.6 | 13.6 | +0.0 | 708 | 708 | 0 | 708 | 0.02 |
| Nerkundram | `bus-n11959664547` | 1010 | bus | 7.9 | 6.9 | -1.0 | 532 | 524 | 0 | 514 | 0.04 |
| Nesapakkam | `bus-n1015580858` | 227 | bus | 15.9 | 15.9 | +0.0 | 954 | 954 | 0 | 954 | 0.02 |
| Nest Apartment | `bus-n12108836587` | 1018 | bus | 53.9 | 53.9 | +0.0 | 438 | 438 | 0 | 438 | 0.02 |
| Nethaji Nagar Bus Stop | `bus-n12458643768` | 1043 | bus | 7.2 | 7.2 | +0.0 | 670 | 666 | 0 | 644 | 0.02 |
| New Woodlands | `bus-n9734354380` | 809 | bus | 48.8 | 48.8 | +0.0 | 692 | 692 | 0 | 686 | 0.04 |
| New Woodlands | `bus-n9734368257` | 810 | bus | 48.4 | 48.4 | +0.0 | 686 | 686 | 0 | 680 | 0.04 |
| New Woodlands Hotel | `bus-n334222896` | 82 | bus | 48.8 | 48.8 | +0.0 | 684 | 684 | 0 | 678 | 0.03 |
| Nungambakkam Police Station | `bus-n7255708042` | 693 | bus | 52.9 | 53.1 | +0.2 | 946 | 950 | 0 | 942 | 0.04 |
| Oil Mill | `bus-n1330414243` | 254 | bus | 16.7 | 16.6 | -0.1 | 802 | 806 | 0 | 800 | 0.06 |
| Oil Mill | `bus-n1666841444` | 264 | bus | 15.6 | 15.6 | +0.0 | 818 | 822 | 0 | 816 | 0.03 |
| Olympia Tech Park | `bus-n4221779489` | 533 | bus | 28.9 | 28.8 | -0.1 | 852 | 846 | 0 | 842 | 0.04 |
| Olympia Tech Park | `bus-n9370267245` | 744 | bus | 25.9 | 25.8 | -0.1 | 920 | 914 | 0 | 910 | 0.04 |
| Otteri | `bus-n3215523791` | 401 | bus | 8.6 | 8.6 | +0.0 | 840 | 840 | 0 | 840 | 0.02 |
| Otteri | `bus-n3216985354` | 411 | bus | 8.4 | 8.4 | +0.0 | 836 | 836 | 0 | 836 | 0.05 |
| Otteri | `bus-n812316994` | 199 | bus | 26.9 | 26.9 | +0.0 | 334 | 334 | 0 | 334 | 0.05 |
| Oxford School | `bus-n4153840390` | 523 | bus | 22.9 | 22.9 | +0.0 | 874 | 874 | 0 | 856 | 0.02 |
| Oxford School | `bus-n4153840689` | 526 | bus | 22.3 | 22.3 | +0.0 | 870 | 870 | 0 | 854 | 0.06 |
| P.Orr & Sons | `bus-n309062094` | 45 | bus | 12.3 | 12.3 | +0.0 | 666 | 666 | 0 | 664 | 0.07 |
| PSBB | `bus-n1015576952` | 224 | bus | 36.8 | 36.8 | +0.0 | 972 | 972 | 0 | 962 | 0.05 |
| PSBB School | `bus-n1015577154` | 225 | bus | 42.2 | 42.2 | +0.0 | 872 | 872 | 0 | 860 | 0.00 |
| Padi | `bus-n10291068732` | 936 | bus | 29.5 | 29.5 | +0.0 | 584 | 584 | 0 | 584 | 0.05 |
| Padi | `bus-n10291068733` | 937 | bus | 28.9 | 28.9 | +0.0 | 610 | 610 | 0 | 610 | 0.05 |
| Pallavakkam | `bus-n3262998692` | 463 | bus | 24.2 | 24.4 | +0.2 | 858 | 854 | 0 | 852 | 0.02 |
| Pallavan Salai | `bus-n2482072921` | 333 | bus | 22.3 | 22.3 | +0.0 | 466 | 466 | 0 | 466 | 0.04 |
| Pallavan Salai | `bus-n2482072922` | 334 | bus | 19.1 | 19.1 | +0.0 | 564 | 564 | 0 | 564 | 0.02 |
| Pallavaram | `bus-n3969967347` | 521 | bus | 5.0 | 5.0 | +0.0 | 756 | 756 | 0 | 756 | 0.05 |
| Pallikaranai | `bus-n2077234674` | 299 | bus | 11.3 | 11.2 | -0.1 | 744 | 752 | 0 | 742 | 0.05 |
| Pallikkaranai | `bus-n9400398374` | 756 | bus | 11.6 | 11.5 | -0.1 | 776 | 784 | 0 | 774 | 0.05 |
| Pammal | `bus-n11197039984` | 967 | bus | 6.8 | 6.8 | +0.0 | 1036 | 1036 | 0 | 1036 | 0.04 |
| Pammal | `bus-n9331571508` | 737 | bus | 6.5 | 6.5 | +0.0 | 1042 | 1042 | 0 | 1042 | 0.03 |
| Pammal CSI church | `bus-n9331589294` | 738 | bus | 5.5 | 5.5 | +0.0 | 1118 | 1118 | 0 | 1118 | 0.02 |
| Pammal Retta Pillayar | `bus-n9331499322` | 735 | bus | 5.8 | 5.8 | +0.0 | 1076 | 1076 | 0 | 1076 | 0.05 |
| Panaiyur | `bus-n7170102954` | 689 | bus | 45.5 | 45.5 | +0.0 | 620 | 620 | 0 | 620 | 0.05 |
| Panchayat | `bus-n11195612548` | 957 | bus | 17.6 | 17.6 | +0.0 | 454 | 454 | 0 | 454 | 0.04 |
| Paruthipattu | `bus-n11195612550` | 959 | bus | 24.7 | 24.7 | +0.0 | 308 | 308 | 0 | 308 | 0.07 |
| Patabiram Bridge Stop | `bus-n5229998568` | 592 | bus | 30.8 | 30.8 | +0.0 | 642 | 642 | 0 | 642 | 0.04 |
| Payaigada | `bus-n10798124380` | 943 | bus | 8.1 | 8.1 | +0.0 | 740 | 740 | 0 | 734 | 0.05 |
| Pazhanthandalam | `bus-n9858405332` | 834 | bus | 25.5 | 25.5 | +0.0 | 220 | 220 | 0 | 220 | 0.06 |
| Pazhanthandalam | `bus-n9859553499` | 839 | bus | 22.9 | 22.9 | +0.0 | 218 | 218 | 0 | 218 | 0.02 |
| Pazhavanthangal | `bus-n2145422466` | 301 | bus | 15.3 | 15.3 | +0.0 | 600 | 600 | 0 | 600 | 0.04 |
| Pazhavanthangal Station | `bus-n308917111` | 43 | bus | 16.2 | 16.2 | +0.0 | 630 | 630 | 0 | 628 | 0.07 |
| Pennalur EB | `bus-n454190280` | 177 | bus | 28.2 | 28.2 | +0.0 | 78 | 78 | 0 | 78 | 0.05 |
| Pennalur EB | `bus-n454190489` | 178 | bus | 29.4 | 29.4 | +0.0 | 68 | 68 | 0 | 68 | 0.05 |
| Perambur Railway Station | `bus-n3215525982` | 405 | bus | 22.8 | 22.6 | -0.2 | 868 | 868 | 0 | 842 | 0.05 |
| Perambur Railway Station Bus Stand | `bus-n3216954757` | 406 | bus | 23.1 | 22.9 | -0.2 | 874 | 874 | 0 | 848 | 0.05 |
| Periyakasi Temple Stop | `bus-n12458710742` | 1046 | bus | 8.2 | 8.2 | +0.0 | 512 | 512 | 0 | 512 | 0.06 |
| Perungalathur railway station | `bus-n3016148044` | 379 | bus | 10.4 | 10.4 | +0.0 | 830 | 830 | 0 | 830 | 0.03 |
| Phoenix Mall | `bus-n9554098006` | 800 | bus | 11.0 | 11.3 | +0.3 | 584 | 584 | 0 | 570 | 0.03 |
| Pillayar Koil | `bus-n3264836166` | 489 | bus | 16.4 | 16.4 | +0.0 | 110 | 110 | 0 | 110 | 0.02 |
| Pillayar Koil | `bus-n9514055814` | 785 | bus | 17.1 | 17.1 | +0.0 | 972 | 972 | 0 | 970 | 0.05 |
| Pillayar Koil | `bus-n9536043083` | 798 | bus | 3.5 | 3.5 | +0.0 | 966 | 970 | 0 | 962 | 0.05 |
| Pillayar Koil | `bus-n9536047321` | 799 | bus | 3.7 | 3.7 | +0.0 | 986 | 986 | 0 | 982 | 0.05 |
| Pilliayar Koil | `bus-n1015583945` | 230 | bus | 50.3 | 50.3 | +0.0 | 906 | 906 | 0 | 896 | 0.05 |
| Pondicherry Buses Only | `bus-n5400381616` | 637 | bus | 37.6 | 37.6 | +0.0 | 920 | 920 | 0 | 920 | 0.05 |
| Pondicherry Guest house | `bus-n1015578911` | 226 | bus | 28.6 | 28.6 | +0.0 | 796 | 796 | 0 | 796 | 0.04 |
| Ponniamman Koil | `bus-n310592748` | 55 | bus | 14.7 | 14.7 | +0.0 | 938 | 938 | 0 | 938 | 0.06 |
| Ponniamman Koil | `bus-n9412787724` | 772 | bus | 15.2 | 15.2 | +0.0 | 922 | 922 | 0 | 922 | 0.02 |
| Ponniyamman Koyil | `bus-n12986110301` | 1055 | bus | 19.5 | 19.5 | +0.0 | 502 | 502 | 0 | 502 | 0.05 |
| Poonamallee | `bus-n3264832443` | 485 | bus | 4.4 | 4.4 | +0.0 | 734 | 730 | 0 | 728 | 0.05 |
| Poonamallee | `bus-n3264852764` | 493 | bus | 5.8 | 5.9 | +0.1 | 720 | 716 | 0 | 714 | 0.06 |
| Poonamallee | `bus-n384723341` | 123 | bus | 5.8 | 5.8 | +0.0 | 724 | 720 | 0 | 718 | 0.05 |
| Poonamallee | `bus-n5631301105` | 653 | bus | 5.8 | 5.8 | +0.0 | 728 | 724 | 0 | 722 | 0.07 |
| Porur Flyover | `bus-n370969671` | 108 | bus | 2.3 | 2.3 | +0.0 | 872 | 872 | 0 | 872 | 0.02 |
| Postal Colony | `bus-n1952553763` | 290 | bus | 47.4 | 47.4 | +0.0 | 764 | 764 | 0 | 764 | 0.04 |
| Postal Colony | `bus-n1952555473` | 291 | bus | 47.3 | 47.3 | +0.0 | 702 | 702 | 0 | 702 | 0.04 |
| Pudhur High School Bus Stop | `bus-n1955951298` | 293 | bus | 54.3 | 54.3 | +0.0 | 920 | 920 | 0 | 918 | 0.06 |
| Pudhur High School Bus Stop | `bus-n1955951301` | 294 | bus | 54.4 | 54.4 | +0.0 | 922 | 922 | 0 | 920 | 0.02 |
| Pudur | `bus-n12202926837` | 1040 | bus | 10.0 | 10.0 | +0.0 | 1082 | 1082 | 0 | 1082 | 0.07 |
| Purasawalkam | `bus-n384486247` | 122 | bus | 21.3 | 21.3 | +0.0 | 516 | 516 | 0 | 506 | 0.03 |
| Pushpa nagar | `bus-n13513843701` | 1061 | bus | 53.5 | 53.6 | +0.1 | 864 | 862 | 0 | 862 | 0.04 |
| Puzhal Camp | `bus-n11930865099` | 981 | bus | 1.7 | 1.7 | +0.0 | 458 | 458 | 0 | 452 | 0.06 |
| Puzhal Camp | `bus-n11953087593` | 992 | bus | 2.8 | 2.8 | +0.0 | 500 | 500 | 0 | 494 | 0.03 |
| Puzhal Jail | `bus-n11953087601` | 994 | bus | 12.9 | 12.9 | +0.0 | 448 | 448 | 0 | 442 | 0.02 |
| Puzhal Jail | `bus-n11953087602` | 995 | bus | 13.2 | 13.2 | +0.0 | 532 | 532 | 0 | 526 | 0.05 |
| Puzhithivakkam | `bus-n402292542` | 141 | bus | 13.3 | 13.3 | +0.0 | 888 | 888 | 0 | 888 | 0.06 |
| Puzhuthivakkam Railway Station (Temporary) | `bus-n11898326816` | 975 | bus | 11.9 | 11.9 | +0.0 | 994 | 994 | 0 | 994 | 0.05 |
| R.A. Puram | `bus-n1067520553` | 238 | bus | 77.0 | 77.6 | +0.6 | 460 | 456 | 0 | 452 | 0.03 |
| R.K. Road | `bus-n3216986939` | 414 | bus | 10.6 | 10.6 | +0.0 | 810 | 810 | 0 | 810 | 0.02 |
| Race Course (Guindy) | `bus-n5486499215` | 642 | bus | 45.0 | 45.0 | +0.0 | 444 | 444 | 0 | 444 | 0.00 |
| Radha Krishnan Salai Kalyani Hospital | `bus-n9734416560` | 813 | bus | 33.2 | 33.2 | +0.0 | 754 | 752 | 0 | 750 | 0.02 |
| Ragas | `bus-n3258057378` | 453 | bus | 39.0 | 47.9 | +8.9 | 118 | 96 | 0 | 94 | 0.02 |
| Ragas | `bus-n3261260258` | 455 | bus | 39.0 | 47.9 | +8.9 | 118 | 96 | 0 | 94 | 0.06 |
| Rajakadai | `bus-n2583555195` | 359 | bus | 3.0 | 3.0 | +0.0 | 804 | 804 | 0 | 804 | 0.02 |
| Rajalakshmi Nagar | `bus-n9554116143` | 802 | bus | 9.6 | 9.8 | +0.2 | 858 | 858 | 0 | 802 | 0.02 |
| Ram Colony | `bus-n1955951295` | 292 | bus | 55.1 | 55.1 | +0.0 | 856 | 856 | 0 | 856 | 0.08 |
| Ram Colony | `bus-n1955951303` | 295 | bus | 55.3 | 55.3 | +0.0 | 864 | 864 | 0 | 864 | 0.06 |
| Ram Nagar | `bus-n442506948` | 176 | bus | 7.3 | 7.4 | +0.1 | 766 | 760 | 0 | 758 | 0.06 |
| Ram Nagar | `bus-n9412787727` | 774 | bus | 7.3 | 7.4 | +0.1 | 766 | 760 | 0 | 758 | 0.02 |
| Ramachandra Hospital | `bus-n3264826261` | 478 | bus | 19.8 | 19.8 | +0.0 | 162 | 162 | 0 | 162 | 0.03 |
| Ramachandra Hospital | `bus-n3264869925` | 499 | bus | 14.2 | 14.2 | +0.0 | 212 | 212 | 0 | 212 | 0.05 |
| Ramapuram | `bus-n3264878737` | 503 | bus | 6.6 | 6.6 | +0.0 | 272 | 272 | 0 | 272 | 0.05 |
| Ramarathna | `bus-n1185692895` | 246 | bus | 3.5 | 3.5 | +0.0 | 1152 | 1152 | 0 | 1144 | 0.03 |
| Rampuram MIOT Hospital | `bus-n1015556637` | 216 | bus | 6.6 | 6.6 | +0.0 | 272 | 272 | 0 | 272 | 0.05 |
| Rani Meiyammai School | `bus-n3217000237` | 432 | bus | 55.4 | 55.0 | -0.4 | 722 | 716 | 0 | 712 | 0.06 |
| Rani Meyammai School | `bus-n3215420255` | 382 | bus | 52.9 | 52.5 | -0.4 | 654 | 648 | 0 | 644 | 0.06 |
| Ration Shop | `bus-n11959664549` | 1012 | bus | 7.2 | 4.3 | -2.9 | 782 | 646 | 0 | 644 | 0.05 |
| Rayala Nagar Bus Stop | `bus-n1015570839` | 220 | bus | 8.8 | 8.6 | -0.2 | 820 | 814 | 0 | 808 | 0.04 |
| Redhills Market | `bus-n11953087611` | 1000 | bus | 1.1 | 1.1 | +0.0 | 552 | 552 | 0 | 552 | 0.02 |
| Redhills Market | `bus-n11953087612` | 1001 | bus | 1.4 | 1.4 | +0.0 | 576 | 576 | 0 | 576 | 0.07 |
| Ripon Building | `bus-n303284248` | 24 | bus | 8.7 | 8.7 | +0.0 | 896 | 896 | 0 | 892 | 0.05 |
| Ripon Building | `bus-n966544114` | 206 | bus | 9.0 | 9.0 | +0.0 | 862 | 862 | 0 | 856 | 0.07 |
| Roja Medicals | `bus-n1920364154` | 287 | bus | 22.1 | 22.1 | +0.0 | 988 | 988 | 0 | 986 | 0.04 |
| Royapettah High Road Police Station | `bus-n1311558795` | 253 | bus | 24.3 | 24.3 | +0.0 | 666 | 666 | 0 | 666 | 0.02 |
| Royapettah High Road Police Station | `bus-n315888034` | 65 | bus | 24.0 | 24.0 | +0.0 | 634 | 634 | 0 | 632 | 0.06 |
| Royapettah Hospital | `bus-n414712723` | 156 | bus | 17.4 | 17.5 | +0.1 | 632 | 628 | 0 | 628 | 0.04 |
| Royapettah Hospital | `bus-n414712727` | 157 | bus | 15.2 | 15.3 | +0.1 | 618 | 614 | 0 | 614 | 0.02 |
| S. S. Super Market Bus Stop | `bus-n5336309429` | 612 | bus | 71.9 | 71.9 | +0.0 | 626 | 626 | 0 | 626 | 0.02 |
| S.Kolathur Vinayagapuram Stop | `bus-n1899719037` | 281 | bus | 14.0 | 14.0 | +0.0 | 684 | 684 | 0 | 680 | 0.03 |
| SA Engineering College | `bus-n11195612547` | 956 | bus | 25.3 | 25.3 | +0.0 | 364 | 364 | 0 | 364 | 0.05 |
| SIDCO Nagar | `bus-n5338328029` | 615 | bus | 19.3 | 19.3 | +0.0 | 982 | 982 | 0 | 982 | 0.05 |
| SIET | `bus-n301736898` | 16 | bus | 45.5 | 45.9 | +0.4 | 818 | 798 | 0 | 710 | 0.06 |
| SIET | `bus-n306551396` | 40 | bus | 43.9 | 43.8 | -0.1 | 806 | 794 | 0 | 692 | 0.04 |
| SIET | `bus-n389516314` | 126 | bus | 45.3 | 45.0 | -0.3 | 808 | 800 | 0 | 702 | 0.03 |
| SRM College Bus Stop | `bus-n1015569839` | 218 | bus | 8.3 | 8.3 | +0.0 | 964 | 960 | 0 | 952 | 0.06 |
| SRP Tools | `bus-n1457114953` | 261 | bus | 23.2 | 23.2 | +0.0 | 560 | 560 | 0 | 560 | 0.05 |
| SRP Tools | `bus-n1457114954` | 262 | bus | 27.1 | 27.5 | +0.4 | 546 | 538 | 0 | 538 | 0.06 |
| SRP Tools Bus Stand | `bus-n5225963092` | 586 | bus | 34.2 | 35.1 | +0.9 | 462 | 450 | 0 | 420 | 0.07 |
| ST Thomas Hospital | `bus-n7169419214` | 688 | bus | 26.1 | 26.0 | -0.1 | 698 | 692 | 0 | 690 | 0.05 |
| Sadasiva Nagar | `bus-n305478863` | 37 | bus | 13.7 | 13.7 | +0.0 | 950 | 950 | 0 | 950 | 0.06 |
| Sadasiva Nagar | `bus-n9412787729` | 775 | bus | 15.3 | 15.3 | +0.0 | 928 | 928 | 0 | 928 | 0.05 |
| Sai Nagar | `bus-n595704144` | 187 | bus | 22.8 | 22.6 | -0.2 | 772 | 780 | 0 | 764 | 0.06 |
| Saibaba | `bus-n3247421162` | 445 | bus | 14.7 | 14.7 | +0.0 | 980 | 980 | 0 | 980 | 0.04 |
| Saibaba | `bus-n3262960162` | 460 | bus | 13.6 | 13.6 | +0.0 | 988 | 988 | 0 | 988 | 0.08 |
| Saidapet Court | `bus-n365983874` | 100 | bus | 55.2 | 55.7 | +0.5 | 366 | 352 | 0 | 344 | 0.04 |
| Saint Michaels Polytechnic College | `bus-n9864935802` | 867 | bus | 11.3 | 11.3 | +0.0 | 142 | 142 | 0 | 142 | 0.05 |
| Sakthi Nagar | `bus-n3264825519` | 476 | bus | 7.3 | 7.5 | +0.2 | 846 | 832 | 0 | 812 | 0.06 |
| Sakthi Nagar | `bus-n3264871280` | 500 | bus | 8.2 | 8.3 | +0.1 | 784 | 770 | 0 | 750 | 0.03 |
| Sambandam Nagar | `bus-n277375984` | 4 | bus | 14.0 | 14.0 | +0.0 | 956 | 956 | 0 | 956 | 0.02 |
| Sambandam Nagar | `bus-n5631301099` | 648 | bus | 13.8 | 13.8 | +0.0 | 954 | 954 | 0 | 954 | 0.04 |
| Santhoshpuram | `bus-n1693491914` | 273 | bus | 13.2 | 13.2 | +0.0 | 468 | 468 | 0 | 468 | 0.01 |
| Santhoshpuram | `bus-n1693497698` | 274 | bus | 13.3 | 13.3 | +0.0 | 496 | 496 | 0 | 496 | 0.04 |
| Saravana Theatre | `bus-n3215523368` | 400 | bus | 7.4 | 7.4 | +0.0 | 886 | 886 | 0 | 886 | 0.04 |
| Saravana Theatre | `bus-n3216986182` | 413 | bus | 7.3 | 7.3 | +0.0 | 878 | 878 | 0 | 878 | 0.07 |
| Sathya Studio | `bus-n249497892` | 1 | bus | 36.5 | 36.5 | +0.0 | 192 | 192 | 0 | 192 | 0.03 |
| Sathya Studio | `bus-n2587520244` | 361 | bus | 47.3 | 47.3 | +0.0 | 258 | 258 | 0 | 258 | 0.02 |
| Sathya Studio | `bus-n2587520245` | 362 | bus | 48.1 | 48.1 | +0.0 | 262 | 262 | 0 | 262 | 0.04 |
| Sathya Studio | `bus-n2587520246` | 363 | bus | 48.9 | 48.9 | +0.0 | 266 | 266 | 0 | 266 | 0.01 |
| Sathya Studio | `bus-n2587520247` | 364 | bus | 49.6 | 49.6 | +0.0 | 270 | 270 | 0 | 270 | 0.02 |
| Sathya Studio | `bus-n5631301097` | 646 | bus | 36.8 | 36.8 | +0.0 | 190 | 190 | 0 | 190 | 0.03 |
| Saveetha Hospital | `bus-n11195612541` | 950 | bus | 4.5 | 4.6 | +0.1 | 880 | 872 | 0 | 866 | 0.02 |
| Sayani | `bus-n618609725` | 194 | bus | 31.9 | 31.2 | -0.7 | 822 | 808 | 0 | 800 | 0.02 |
| Secretariat | `bus-n2482072880` | 332 | bus | 13.3 | 13.3 | +0.0 | 120 | 120 | 0 | 120 | 0.08 |
| Secretariat | `bus-n316066248` | 66 | bus | 14.0 | 14.0 | +0.0 | 114 | 114 | 0 | 114 | 0.05 |
| Selayur | `bus-n3016141193` | 375 | bus | 13.5 | 13.5 | +0.0 | 668 | 668 | 0 | 668 | 0.07 |
| Sembakkam | `bus-n7966811036` | 729 | bus | 14.9 | 14.9 | +0.0 | 928 | 928 | 0 | 926 | 0.06 |
| Sembakkam | `bus-n7966811037` | 730 | bus | 17.1 | 17.1 | +0.0 | 924 | 924 | 0 | 922 | 0.02 |
| Semozhi Poonga | `bus-n3215497011` | 392 | bus | 32.0 | 32.1 | +0.1 | 732 | 728 | 0 | 712 | 0.06 |
| Semozhi Poonga | `bus-n3216994236` | 424 | bus | 32.6 | 33.0 | +0.4 | 718 | 710 | 0 | 698 | 0.05 |
| Senneerkuppam | `bus-n11195612545` | 954 | bus | 13.6 | 13.6 | +0.0 | 690 | 690 | 0 | 690 | 0.05 |
| Senneerkuppam Electricity Board | `bus-n11195612544` | 953 | bus | 8.5 | 8.5 | +0.0 | 846 | 846 | 0 | 846 | 0.04 |
| Senthil nagar | `bus-n11915150827` | 977 | bus | 8.6 | 8.6 | +0.0 | 1296 | 1298 | 0 | 1274 | 0.03 |
| Senthil nagar | `bus-n11915150828` | 978 | bus | 8.7 | 8.7 | +0.0 | 1308 | 1310 | 0 | 1288 | 0.02 |
| Senthil nagar | `bus-n11915150829` | 979 | bus | 8.7 | 8.7 | +0.0 | 1332 | 1334 | 0 | 1312 | 0.05 |
| Senthil nagar | `bus-n12188084879` | 1030 | bus | 9.3 | 9.3 | +0.0 | 1264 | 1266 | 0 | 1240 | 0.02 |
| Shanti Theatre | `bus-n316244809` | 68 | bus | 5.4 | 5.4 | +0.0 | 1066 | 1066 | 0 | 1064 | 0.04 |
| Shastri Nagar | `bus-n11953087584` | 986 | bus | 9.6 | 9.6 | +0.0 | 730 | 730 | 0 | 718 | 0.05 |
| Shastri Nagar | `bus-n11953087585` | 987 | bus | 9.9 | 9.9 | +0.0 | 710 | 710 | 0 | 698 | 0.07 |
| Sholinganallur | `bus-n5093966251` | 583 | bus | 16.1 | 16.0 | -0.1 | 510 | 514 | 0 | 498 | 0.07 |
| Sholinganallur bus stand | `bus-n12361399925` | 1041 | bus | 14.3 | 14.5 | +0.2 | 518 | 510 | 0 | 494 | 0.05 |
| Simson | `bus-n309062093` | 44 | bus | 10.3 | 10.3 | +0.0 | 678 | 678 | 0 | 676 | 0.06 |
| Sivan Kovil | `bus-n5400381618` | 638 | bus | 29.6 | 29.8 | +0.2 | 960 | 952 | 0 | 948 | 0.05 |
| Sivan Park | `bus-n1015584175` | 231 | bus | 52.2 | 52.2 | +0.0 | 878 | 878 | 0 | 866 | 0.02 |
| Skywalk | `bus-n7843267872` | 718 | bus | 22.6 | 22.7 | +0.1 | 948 | 944 | 0 | 942 | 0.05 |
| Skywalk | `bus-n7843267873` | 719 | bus | 29.3 | 29.4 | +0.1 | 1182 | 1178 | 0 | 1176 | 0.03 |
| South Malayambakkam | `bus-n9858326268` | 830 | bus | 16.1 | 16.1 | +0.0 | 186 | 186 | 0 | 186 | 0.02 |
| South Redhills Road Market | `bus-n12188084884` | 1035 | bus | 12.1 | 12.1 | +0.0 | 1010 | 1010 | 0 | 1010 | 0.06 |
| South Redhills Road Market | `bus-n5338516190` | 617 | bus | 11.6 | 11.6 | +0.0 | 1048 | 1048 | 0 | 1048 | 0.05 |
| Spastic Society | `bus-n1676204841` | 266 | bus | 30.5 | 31.5 | +1.0 | 406 | 394 | 0 | 370 | 0.05 |
| Spastic Society | `bus-n1676204850` | 268 | bus | 32.0 | 33.0 | +1.0 | 394 | 382 | 0 | 364 | 0.05 |
| Spencer Plaza | `bus-n9920370158` | 906 | bus | 21.0 | 21.2 | +0.2 | 362 | 358 | 0 | 352 | 0.05 |
| Spencers | `bus-n334267136` | 83 | bus | 58.9 | 58.9 | +0.0 | 682 | 682 | 0 | 682 | 0.04 |
| Sri Chelliamman Temple | `bus-n10237557280` | 929 | bus | 56.1 | 56.1 | +0.0 | 246 | 246 | 0 | 246 | 0.01 |
| Sri Chelliamman Temple | `bus-n10237557281` | 930 | bus | 56.7 | 56.7 | +0.0 | 254 | 254 | 0 | 254 | 0.05 |
| Sri Nallagu Nadar Polytechnic College | `bus-n11953087606` | 999 | bus | 16.5 | 16.5 | +0.0 | 194 | 194 | 0 | 194 | 0.06 |
| Sri Nallagu Polytechnic college | `bus-n11953087605` | 998 | bus | 19.6 | 19.6 | +0.0 | 214 | 214 | 0 | 214 | 0.06 |
| Sridevi Kuppam main road bus stop | `bus-n10606088293` | 942 | bus | 15.9 | 15.9 | +0.0 | 944 | 944 | 0 | 944 | 0.06 |
| Srinivasa Theatre | `bus-n4153840489` | 524 | bus | 25.9 | 25.9 | +0.0 | 820 | 820 | 0 | 820 | 0.03 |
| Srinivasa Theatre | `bus-n4153840589` | 525 | bus | 24.7 | 24.7 | +0.0 | 810 | 810 | 0 | 810 | 0.02 |
| Srinivasa nagar | `bus-n12188084880` | 1031 | bus | 17.7 | 17.7 | +0.0 | 1128 | 1128 | 0 | 1128 | 0.03 |
| Srinivasa nagar | `bus-n12188084881` | 1032 | bus | 17.8 | 17.8 | +0.0 | 1146 | 1146 | 0 | 1146 | 0.05 |
| St Mary’s Road | `bus-n3215471512` | 386 | bus | 49.5 | 49.2 | -0.3 | 872 | 866 | 0 | 862 | 0.02 |
| St. Johns School Bus stop | `bus-n1015572322` | 221 | bus | 9.2 | 9.3 | +0.1 | 952 | 948 | 0 | 940 | 0.06 |
| Stella Maris | `bus-n301736902` | 17 | bus | 41.0 | 41.0 | +0.0 | 678 | 678 | 0 | 678 | 0.05 |
| Stella Maris | `bus-n405508932` | 143 | bus | 41.2 | 41.2 | +0.0 | 684 | 684 | 0 | 682 | 0.05 |
| Stella Maris College | `bus-n3215488159` | 390 | bus | 42.2 | 42.2 | +0.0 | 692 | 692 | 0 | 688 | 0.04 |
| Stella Maris College | `bus-n3216995837` | 426 | bus | 39.9 | 39.9 | +0.0 | 692 | 692 | 0 | 692 | 0.05 |
| Sterling | `bus-n3216993078` | 423 | bus | 52.6 | 52.4 | -0.2 | 662 | 656 | 0 | 638 | 0.01 |
| Sterling Road | `bus-n3215503639` | 395 | bus | 58.8 | 59.1 | +0.3 | 656 | 660 | 0 | 652 | 0.03 |
| Sterling Road | `bus-n344411089` | 87 | bus | 57.0 | 57.2 | +0.2 | 618 | 622 | 0 | 616 | 0.05 |
| Subbaraya nagar | `bus-n3872358350` | 520 | bus | 9.5 | 9.5 | +0.0 | 442 | 442 | 0 | 442 | 0.02 |
| Sunnambu Kolathur | `bus-n1883603286` | 280 | bus | 16.1 | 16.1 | +0.0 | 808 | 808 | 0 | 804 | 0.06 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n1899719797` | 283 | bus | 12.7 | 12.7 | +0.0 | 852 | 834 | 0 | 824 | 0.02 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n1899719800` | 284 | bus | 12.5 | 12.6 | +0.1 | 862 | 844 | 0 | 834 | 0.02 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n964604586` | 205 | bus | 12.6 | 12.6 | +0.0 | 856 | 838 | 0 | 828 | 0.03 |
| T I Miller Bus Stop | `bus-n7185777641` | 690 | bus | 13.2 | 13.2 | +0.0 | 620 | 622 | 0 | 610 | 0.02 |
| T I Miller Bus Stop | `bus-n7185834751` | 691 | bus | 13.1 | 13.1 | +0.0 | 640 | 642 | 0 | 630 | 0.06 |
| TTK Road | `bus-n303010139` | 21 | bus | 67.5 | 68.2 | +0.7 | 604 | 598 | 0 | 594 | 0.06 |
| TTK Road | `bus-n9920387336` | 909 | bus | 68.6 | 69.3 | +0.7 | 598 | 592 | 0 | 588 | 0.05 |
| TTK Road Adyar Gate | `bus-n9920387335` | 908 | bus | 75.2 | 77.1 | +1.9 | 556 | 542 | 0 | 526 | 0.06 |
| TVS | `bus-n2482014614` | 318 | bus | 20.4 | 20.5 | +0.1 | 392 | 390 | 0 | 386 | 0.05 |
| TVS | `bus-n2482014616` | 319 | bus | 19.8 | 19.9 | +0.1 | 384 | 382 | 0 | 378 | 0.07 |
| TVS | `bus-n2482014617` | 320 | bus | 22.7 | 22.8 | +0.1 | 484 | 482 | 0 | 478 | 0.05 |
| TVS | `bus-n2482014618` | 321 | bus | 15.6 | 15.8 | +0.2 | 422 | 418 | 0 | 412 | 0.02 |
| TVS | `bus-n2482014620` | 322 | bus | 22.1 | 22.2 | +0.1 | 480 | 478 | 0 | 474 | 0.02 |
| TVS | `bus-n2482014623` | 323 | bus | 22.3 | 22.4 | +0.1 | 458 | 456 | 0 | 452 | 0.07 |
| TVS | `bus-n309185820` | 48 | bus | 21.3 | 21.4 | +0.1 | 470 | 468 | 0 | 464 | 0.05 |
| TVS | `bus-n309185827` | 49 | bus | 22.8 | 22.9 | +0.1 | 500 | 498 | 0 | 494 | 0.04 |
| Taj Connemara | `bus-n9920362744` | 903 | bus | 28.5 | 28.8 | +0.3 | 428 | 424 | 0 | 422 | 0.05 |
| Taj Hotel | `bus-n360807295` | 96 | bus | 50.4 | 50.7 | +0.3 | 690 | 698 | 0 | 660 | 0.04 |
| Tambaram Kulam Bus stop | `bus-n5304399879` | 602 | bus | 9.5 | 9.6 | +0.1 | 906 | 896 | 0 | 886 | 0.05 |
| Tambaram Railway Station | `bus-n442131985` | 175 | bus | 10.0 | 10.0 | +0.0 | 640 | 640 | 0 | 640 | 0.06 |
| Tambaram Railway Station | `bus-n9400398391` | 760 | bus | 4.0 | 4.0 | +0.0 | 550 | 550 | 0 | 550 | 0.04 |
| Tambaram Railway Station | `bus-n9400398392` | 761 | bus | 4.0 | 4.0 | +0.0 | 556 | 556 | 0 | 556 | 0.05 |
| Taramani 100 Feet Road | `bus-n9399815493` | 748 | bus | 5.4 | 5.3 | -0.1 | 784 | 788 | 0 | 780 | 0.03 |
| Taramani 100 Feet Road | `bus-n9399815494` | 749 | bus | 5.4 | 5.3 | -0.1 | 784 | 788 | 0 | 780 | 0.06 |
| Taramani Guest House | `bus-n330780590` | 79 | bus | 17.9 | 17.9 | +0.0 | 480 | 480 | 0 | 480 | 0.05 |
| Taramani Guest House | `bus-n5628388498` | 644 | bus | 17.2 | 17.2 | +0.0 | 488 | 488 | 0 | 488 | 0.02 |
| Tcs bus stop | `bus-n10297987466` | 938 | bus | 16.5 | 16.5 | +0.0 | 328 | 328 | 0 | 328 | 0.03 |
| Tcs bus stop | `bus-n9932032471` | 911 | bus | 16.3 | 16.3 | +0.0 | 356 | 356 | 0 | 356 | 0.06 |
| Tea Kadai | `bus-n4158845697` | 528 | bus | 19.7 | 19.7 | +0.0 | 792 | 792 | 0 | 792 | 0.07 |
| Tech Park | `bus-n1676204843` | 267 | bus | 9.2 | 9.2 | +0.0 | 370 | 370 | 0 | 370 | 0.02 |
| Tech Park | `bus-n1676204856` | 269 | bus | 9.5 | 9.5 | +0.0 | 358 | 358 | 0 | 358 | 0.05 |
| Telephone Exchange Bus Stop | `bus-n7796477452` | 710 | bus | 18.6 | 18.6 | +0.0 | 366 | 366 | 0 | 364 | 0.04 |
| Telephone Exchange Bus Stop | `bus-n7796477453` | 711 | bus | 18.0 | 18.0 | +0.0 | 366 | 366 | 0 | 364 | 0.04 |
| Thabal Petti | `bus-n1467456714` | 263 | bus | 20.0 | 20.0 | +0.0 | 790 | 790 | 0 | 790 | 0.06 |
| Thalankuppam | `bus-n371720100` | 114 | bus | 6.0 | 6.0 | +0.0 | 530 | 530 | 0 | 530 | 0.02 |
| Thambiah Road | `bus-n3724408109` | 511 | bus | 40.9 | 40.9 | +0.0 | 592 | 592 | 0 | 592 | 0.05 |
| Thandurai Bus Stop | `bus-n5225868729` | 585 | bus | 44.7 | 44.7 | +0.0 | 412 | 412 | 0 | 412 | 0.01 |
| The Esplanade | `bus-n9872392719` | 896 | bus | 11.0 | 11.0 | +0.0 | 598 | 598 | 0 | 598 | 0.03 |
| Thirumalai Pillai Road | `bus-n729821770` | 198 | bus | 56.7 | 56.7 | +0.0 | 660 | 660 | 0 | 660 | 0.03 |
| Thirumanam Chithukkadu | `bus-n9865807493` | 886 | bus | 39.2 | 39.2 | +0.0 | 204 | 204 | 0 | 204 | 0.06 |
| Thirumanam Chithukkadu | `bus-n9865807510` | 887 | bus | 44.2 | 44.2 | +0.0 | 190 | 190 | 0 | 190 | 0.02 |
| Thirumangalam EB Office | `bus-n11953087613` | 1002 | bus | 26.0 | 27.3 | +1.3 | 584 | 556 | 0 | 554 | 0.02 |
| Thirumangalam EB Office | `bus-n5373987234` | 631 | bus | 54.0 | 54.0 | +0.0 | 1034 | 1034 | 0 | 1034 | 0.03 |
| Thirumangalam EB Office Bus Stop | `bus-n5239594891` | 593 | bus | 53.5 | 53.5 | +0.0 | 976 | 976 | 0 | 976 | 0.02 |
| Thirumangalam Metro | `bus-n5227401703` | 587 | bus | 58.4 | 58.4 | +0.0 | 822 | 822 | 0 | 822 | 0.06 |
| Thirumanglam | `bus-n10291068729` | 933 | bus | 58.5 | 58.5 | +0.0 | 968 | 968 | 0 | 968 | 0.02 |
| Thirumudivakkam-SIDCO | `bus-n9858326583` | 833 | bus | 18.7 | 18.7 | +0.0 | 342 | 342 | 0 | 340 | 0.02 |
| Thirumudivakkam-SIDCO | `bus-n9859553722` | 840 | bus | 21.2 | 21.2 | +0.0 | 330 | 330 | 0 | 328 | 0.06 |
| Thirunagar | `bus-n5400382521` | 639 | bus | 9.1 | 9.1 | +0.0 | 792 | 790 | 0 | 786 | 0.06 |
| Thiruvanmiyur | `bus-n3247299914` | 437 | bus | 37.4 | 37.3 | -0.1 | 802 | 804 | 0 | 778 | 0.04 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n318069500` | 73 | bus | 38.9 | 38.8 | -0.1 | 658 | 660 | 0 | 640 | 0.06 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n5631301423` | 669 | bus | 38.4 | 38.3 | -0.1 | 656 | 658 | 0 | 638 | 0.06 |
| Thiruvanmiyur Moffusil bus stop | `bus-n246866326` | 0 | bus | 37.8 | 37.6 | -0.2 | 694 | 696 | 0 | 676 | 0.05 |
| Thiruvanmiyur Moffusil bus stop | `bus-n5631301107` | 654 | bus | 38.0 | 37.9 | -0.1 | 706 | 708 | 0 | 688 | 0.04 |
| Thiruvanmiyur RTO | `bus-n3247310920` | 438 | bus | 38.6 | 38.7 | +0.1 | 850 | 852 | 0 | 850 | 0.06 |
| Thiruvanmiyur RTO | `bus-n5332440110` | 608 | bus | 38.9 | 39.0 | +0.1 | 844 | 846 | 0 | 844 | 0.01 |
| Thousand Lights | `bus-n316244810` | 69 | bus | 20.2 | 20.3 | +0.1 | 624 | 622 | 0 | 620 | 0.04 |
| Thyagaraya Nagar | `bus-n10308012376` | 939 | bus | 43.2 | 42.9 | -0.3 | 690 | 686 | 0 | 684 | 0.03 |
| Tidel Park | `bus-n1183430887` | 244 | bus | 41.2 | 41.5 | +0.3 | 544 | 540 | 0 | 512 | 0.05 |
| Tidel park | `bus-n1183430763` | 243 | bus | 36.5 | 37.5 | +1.0 | 554 | 538 | 0 | 510 | 0.02 |
| Todhunter Nagar | `bus-n9514055816` | 787 | bus | 26.8 | 26.6 | -0.2 | 828 | 828 | 0 | 762 | 0.06 |
| Trisulam Airport | `bus-n1703352021` | 275 | bus | 36.9 | 36.9 | +0.0 | 336 | 336 | 0 | 336 | 0.06 |
| Trisulam Airport | `bus-n1703352022` | 276 | bus | 16.4 | 16.4 | +0.0 | 220 | 220 | 0 | 218 | 0.04 |
| US Embassy | `bus-n9920370156` | 904 | bus | 30.8 | 30.6 | -0.2 | 818 | 798 | 0 | 776 | 0.05 |
| UTI Bank | `bus-n9522345424` | 791 | bus | 11.0 | 11.0 | +0.0 | 876 | 876 | 0 | 876 | 0.04 |
| UTI Bank | `bus-n9522345425` | 792 | bus | 11.6 | 11.6 | +0.0 | 864 | 864 | 0 | 864 | 0.02 |
| UTI Bank | `bus-n9522345426` | 793 | bus | 11.0 | 11.0 | +0.0 | 858 | 858 | 0 | 858 | 0.04 |
| Udhayam Theatre | `bus-n11959593359` | 1005 | bus | 54.8 | 54.8 | +0.0 | 850 | 850 | 0 | 850 | 0.05 |
| Udhayam Theatre | `bus-n11959593360` | 1006 | bus | 54.0 | 54.0 | +0.0 | 848 | 848 | 0 | 848 | 0.02 |
| Urapakkam School | `bus-n4158510090` | 527 | bus | 24.6 | 24.6 | +0.0 | 788 | 788 | 0 | 788 | 0.07 |
| Urapakkam school stop | `bus-n12404453182` | 1042 | bus | 30.1 | 30.1 | +0.0 | 710 | 710 | 0 | 710 | 0.07 |
| Uthandi | `bus-n3258049393` | 452 | bus | 35.8 | 37.3 | +1.5 | 352 | 338 | 0 | 338 | 0.06 |
| Uthandi | `bus-n3261262160` | 457 | bus | 33.7 | 36.0 | +2.3 | 344 | 322 | 0 | 320 | 0.06 |
| VGP | `bus-n3258044670` | 449 | bus | 29.7 | 29.7 | +0.0 | 680 | 680 | 0 | 680 | 0.02 |
| VGP | `bus-n3261262339` | 458 | bus | 28.6 | 28.6 | +0.0 | 678 | 678 | 0 | 678 | 0.04 |
| VHS Hospital | `bus-n1183431007` | 245 | bus | 38.7 | 39.6 | +0.9 | 470 | 454 | 0 | 438 | 0.03 |
| VHS Hospital | `bus-n5631301119` | 666 | bus | 40.1 | 41.0 | +0.9 | 484 | 468 | 0 | 452 | 0.03 |
| VM Street | `bus-n3216992158` | 422 | bus | 40.1 | 40.1 | +0.0 | 748 | 748 | 0 | 748 | 0.01 |
| VOC Nagar Bus Stop | `bus-n6117608083` | 679 | bus | 30.2 | 30.2 | +0.0 | 848 | 848 | 0 | 848 | 0.02 |
| Vaanagaram | `bus-n11959665382` | 1015 | bus | 10.3 | 10.3 | +0.0 | 542 | 542 | 0 | 542 | 0.05 |
| Vadapalani | `bus-n5318529343` | 603 | bus | 33.9 | 34.2 | +0.3 | 986 | 978 | 0 | 974 | 0.06 |
| Vadapalani (Nerkundram Pathai) | `bus-n5318530216` | 604 | bus | 10.1 | 10.2 | +0.1 | 828 | 820 | 0 | 816 | 0.02 |
| Vadapalani Junction | `bus-n1007625832` | 214 | bus | 24.7 | 24.9 | +0.2 | 898 | 890 | 0 | 886 | 0.03 |
| Vadapalani Koil bus stop | `bus-n595706156` | 188 | bus | 24.5 | 24.6 | +0.1 | 1036 | 1032 | 0 | 1030 | 0.06 |
| Valluvar Kottam | `bus-n7871877992` | 728 | bus | 50.4 | 50.4 | +0.0 | 790 | 790 | 0 | 788 | 0.03 |
| Valluvar Statue | `bus-n2485153591` | 341 | bus | 34.6 | 34.7 | +0.1 | 694 | 692 | 0 | 690 | 0.02 |
| Valluvar Statue | `bus-n3215474364` | 388 | bus | 34.7 | 34.8 | +0.1 | 704 | 702 | 0 | 700 | 0.07 |
| Valluvar Statue | `bus-n3216992157` | 421 | bus | 33.7 | 33.8 | +0.1 | 742 | 740 | 0 | 738 | 0.02 |
| Valluvar kottam | `bus-n13513843601` | 1060 | bus | 50.1 | 50.1 | +0.0 | 806 | 806 | 0 | 804 | 0.02 |
| Vanavil | `bus-n301736187` | 15 | bus | 45.0 | 45.5 | +0.5 | 702 | 686 | 0 | 634 | 0.03 |
| Vanavil | `bus-n306551395` | 39 | bus | 47.4 | 47.9 | +0.5 | 696 | 680 | 0 | 622 | 0.05 |
| Vandalur zoo | `bus-n842831419` | 200 | bus | 28.3 | 28.3 | +0.0 | 332 | 332 | 0 | 332 | 0.05 |
| Vani Mahal | `bus-n9514067018` | 789 | bus | 48.5 | 48.8 | +0.3 | 676 | 664 | 0 | 650 | 0.05 |
| Vani Mahal | `bus-n9514067019` | 790 | bus | 47.9 | 48.5 | +0.6 | 614 | 606 | 0 | 594 | 0.03 |
| Vannanthurai | `bus-n313783576` | 64 | bus | 58.4 | 58.4 | +0.0 | 750 | 750 | 0 | 750 | 0.06 |
| Vannanthurai | `bus-n6394588658` | 683 | bus | 59.1 | 59.1 | +0.0 | 748 | 748 | 0 | 748 | 0.03 |
| Vanuvampet | `bus-n308811912` | 42 | bus | 12.6 | 12.6 | +0.0 | 988 | 988 | 0 | 986 | 0.03 |
| Varadharajapuram | `bus-n9865864093` | 894 | bus | 2.1 | 2.1 | +0.0 | 94 | 94 | 0 | 94 | 0.06 |
| Varadharajapuram | `bus-n9865864106` | 895 | bus | 18.9 | 18.9 | +0.0 | 190 | 190 | 0 | 190 | 0.01 |
| Varadharajapuram - Rayappa Nagar | `bus-n9859932681` | 849 | bus | 32.8 | 32.8 | +0.0 | 354 | 354 | 0 | 354 | 0.06 |
| Varadharajapuram - Rayappa Nagar | `bus-n9859932706` | 850 | bus | 70.0 | 70.0 | +0.0 | 300 | 300 | 0 | 300 | 0.01 |
| Varadharajapuram-Kishkinda | `bus-n9858405464` | 836 | bus | 41.5 | 41.5 | +0.0 | 188 | 188 | 0 | 188 | 0.05 |
| Varadharajapuram-Kishkinda | `bus-n9859553148` | 837 | bus | 36.5 | 36.5 | +0.0 | 170 | 170 | 0 | 170 | 0.03 |
| Velachery Check Post | `bus-n2158620128` | 305 | bus | 19.4 | 19.4 | +0.0 | 434 | 434 | 0 | 434 | 0.05 |
| Velachery Check Post | `bus-n2158620129` | 306 | bus | 19.9 | 19.9 | +0.0 | 442 | 442 | 0 | 442 | 0.04 |
| Velachery Check Post | `bus-n5631301425` | 671 | bus | 19.7 | 19.7 | +0.0 | 426 | 426 | 0 | 426 | 0.06 |
| Velachery Check Post | `bus-n5631301426` | 672 | bus | 20.3 | 20.3 | +0.0 | 434 | 434 | 0 | 434 | 0.02 |
| Velachery Railway Station | `bus-n1764308008` | 278 | bus | 17.6 | 17.6 | +0.0 | 782 | 782 | 0 | 782 | 0.02 |
| Velachery Railway Station | `bus-n9402008106` | 763 | bus | 17.0 | 17.0 | +0.0 | 728 | 728 | 0 | 728 | 0.05 |
| Velachery Vijaya Nagar | `bus-n9401706170` | 762 | bus | 19.3 | 19.3 | +0.0 | 976 | 976 | 0 | 976 | 0.05 |
| Velachery Vijayanagar Bus Terminus | `bus-n278744710` | 5 | bus | 19.4 | 19.4 | +0.0 | 1002 | 1002 | 0 | 1002 | 0.04 |
| Velachery Vijaynagar | `bus-n9370524480` | 746 | bus | 20.3 | 20.3 | +0.0 | 1016 | 1016 | 0 | 1012 | 0.01 |
| Velappanchavadi | `bus-n11959665383` | 1016 | bus | 21.7 | 22.8 | +1.1 | 258 | 246 | 0 | 244 | 0.04 |
| Vengaya Mandi | `bus-n11959664548` | 1011 | bus | 8.1 | 7.9 | -0.2 | 786 | 784 | 0 | 776 | 0.06 |
| Veppampattu (Madha Koil) | `bus-n10235135130` | 927 | bus | 52.6 | 52.6 | +0.0 | 654 | 654 | 0 | 654 | 0.04 |
| Veppampattu (Madha Koil) | `bus-n10235135131` | 928 | bus | 53.2 | 53.2 | +0.0 | 666 | 666 | 0 | 666 | 0.02 |
| Vetrilai Thottam | `bus-n11195612546` | 955 | bus | 22.7 | 22.7 | +0.0 | 502 | 502 | 0 | 502 | 0.04 |
| Vetrivel Theatre | `bus-n313442701` | 63 | bus | 24.2 | 24.2 | +0.0 | 926 | 926 | 0 | 926 | 0.06 |
| Vetrivel Theatre | `bus-n9524666195` | 796 | bus | 24.3 | 24.3 | +0.0 | 906 | 906 | 0 | 906 | 0.05 |
| Vettuvankeni | `bus-n3247410861` | 443 | bus | 49.0 | 48.9 | -0.1 | 670 | 662 | 0 | 644 | 0.02 |
| Vettuvankeni | `bus-n3247421163` | 446 | bus | 43.7 | 43.7 | +0.0 | 654 | 646 | 0 | 628 | 0.03 |
| Vijayakanth Kalyana Mandapam | `bus-n5400380933` | 635 | bus | 5.7 | 6.0 | +0.3 | 702 | 668 | 0 | 652 | 0.04 |
| Vijayanagaram | `bus-n9400398348` | 752 | bus | 15.2 | 15.4 | +0.2 | 538 | 534 | 0 | 532 | 0.05 |
| Vijayanallur | `bus-n9864935094` | 861 | bus | 18.0 | 18.0 | +0.0 | 1058 | 1058 | 0 | 1058 | 0.03 |
| Virugambakkam | `bus-n3990598049` | 522 | bus | 13.6 | 13.6 | +0.0 | 850 | 850 | 0 | 826 | 0.01 |
| Virugambakkam | `bus-n411316688` | 153 | bus | 13.5 | 13.5 | +0.0 | 904 | 904 | 0 | 852 | 0.07 |
| Virugambakkam | `bus-n996517630` | 210 | bus | 13.3 | 13.3 | +0.0 | 824 | 824 | 0 | 800 | 0.03 |
| Vivekananda College | `bus-n412728360` | 154 | bus | 56.2 | 56.1 | -0.1 | 662 | 660 | 0 | 654 | 0.04 |
| Water Tank | `bus-n3258044158` | 448 | bus | 50.0 | 50.0 | +0.0 | 276 | 276 | 0 | 276 | 0.05 |
| Water Tank | `bus-n3261264219` | 459 | bus | 45.8 | 45.8 | +0.0 | 336 | 336 | 0 | 336 | 0.06 |
| Wavin | `bus-n7796505766` | 714 | bus | 16.2 | 16.2 | +0.0 | 606 | 606 | 0 | 606 | 0.02 |
| Wavin | `bus-n7796505767` | 715 | bus | 15.6 | 15.6 | +0.0 | 678 | 678 | 0 | 678 | 0.04 |
| West Saidapet | `bus-n2239237792` | 307 | bus | 16.6 | 16.6 | +0.0 | 1074 | 1074 | 0 | 1074 | 0.04 |
| West Saidapet | `bus-n4308329989` | 534 | bus | 15.6 | 15.6 | +0.0 | 848 | 848 | 0 | 848 | 0.02 |
| West balaji nagar | `bus-n12202926836` | 1039 | bus | 11.3 | 11.3 | +0.0 | 706 | 706 | 0 | 706 | 0.05 |
| Women's polytechnic | `bus-n1183430572` | 241 | bus | 62.6 | 62.9 | +0.3 | 460 | 458 | 0 | 456 | 0.04 |
| Women's polytechnic | `bus-n1183430650` | 242 | bus | 63.4 | 63.4 | +0.0 | 454 | 454 | 0 | 454 | 0.05 |
| Woodlands | `bus-n3215478754` | 389 | bus | 47.5 | 47.5 | +0.0 | 686 | 686 | 0 | 680 | 0.01 |
| Woodlands | `bus-n3216998093` | 429 | bus | 50.6 | 50.6 | +0.0 | 676 | 676 | 0 | 670 | 0.04 |
| Woodlands | `bus-n378688565` | 120 | bus | 29.3 | 29.0 | -0.3 | 778 | 758 | 0 | 738 | 0.06 |
| Woodlands | `bus-n378688568` | 121 | bus | 28.8 | 28.5 | -0.3 | 778 | 758 | 0 | 738 | 0.05 |
| Woodlands Theatre | `bus-n1311558790` | 248 | bus | 8.9 | 8.9 | +0.0 | 654 | 650 | 0 | 646 | 0.06 |
| Woodlands Theatre / Wesley school | `bus-n1311558791` | 249 | bus | 8.0 | 8.1 | +0.1 | 698 | 694 | 0 | 690 | 0.01 |
| YBM Koyambedu | `bus-n6253855210` | 681 | bus | 9.2 | 9.8 | +0.6 | 566 | 530 | 0 | 526 | 0.06 |
| Yellow Pages | `bus-n310729808` | 58 | bus | 45.4 | 45.4 | +0.0 | 710 | 710 | 0 | 710 | 0.05 |
| Yellow Pages | `bus-n5631301115` | 662 | bus | 45.2 | 45.2 | +0.0 | 712 | 712 | 0 | 712 | 0.04 |
| Yellow Pages | `bus-n9734398142` | 812 | bus | 41.1 | 41.1 | +0.0 | 750 | 750 | 0 | 750 | 0.06 |
| Yellow Pages | `bus-n9734417426` | 814 | bus | 41.6 | 41.6 | +0.0 | 754 | 754 | 0 | 754 | 0.04 |
| kumananchavadi | `bus-n4311241791` | 535 | bus | 8.5 | 8.6 | +0.1 | 914 | 906 | 0 | 900 | 0.05 |
| pattabiram bus stop | `bus-n5229995717` | 591 | bus | 13.4 | 13.4 | +0.0 | 790 | 790 | 0 | 790 | 0.06 |
| அகரம்தென் | `bus-n5259088435` | 598 | bus | 26.4 | 26.4 | +0.0 | 326 | 326 | 0 | 326 | 0.05 |
| அய்யப்பன்தாங்கல் | `bus-n3264828694` | 480 | bus | 4.7 | 4.7 | +0.0 | 724 | 724 | 0 | 724 | 0.04 |
| அய்யப்பன்தாங்கல் | `bus-n370969655` | 104 | bus | 4.7 | 4.7 | +0.0 | 722 | 722 | 0 | 722 | 0.02 |
| அரசு போக்குவரத்து கழகம் விழுப்புரம்,காஞ்சிபுரம் மண்டலம்,தாம்பரம் பேரூந்து நிலையம் | `bus-n6031412486` | 677 | bus | 9.0 | 9.0 | +0.0 | 670 | 670 | 0 | 670 | 0.03 |
| ஆயிரம் விளக்கு | `bus-n5356742026` | 630 | bus | 31.4 | 31.1 | -0.3 | 752 | 732 | 0 | 712 | 0.00 |
| ஆழ்வார் பேட்டை | `bus-n301736152` | 13 | bus | 63.6 | 63.6 | +0.0 | 720 | 720 | 0 | 720 | 0.01 |
| ஆழ்வார் பேட்டை | `bus-n301736165` | 14 | bus | 72.9 | 72.9 | +0.0 | 590 | 590 | 0 | 586 | 0.06 |
| ஆழ்வார் பேட்டை | `bus-n301736913` | 20 | bus | 68.7 | 68.7 | +0.0 | 678 | 678 | 0 | 678 | 0.04 |
| ஆழ்வார் பேட்டை | `bus-n343721497` | 86 | bus | 73.7 | 73.7 | +0.0 | 608 | 608 | 0 | 604 | 0.06 |
| ஆழ்வார் பேட்டை | `bus-n418116045` | 174 | bus | 66.7 | 66.7 | +0.0 | 660 | 660 | 0 | 660 | 0.02 |
| ஆழ்வார் பேட்டை | `bus-n5631301112` | 659 | bus | 74.1 | 74.1 | +0.0 | 610 | 610 | 0 | 606 | 0.06 |
| ஆழ்வார் பேட்டை | `bus-n5631301113` | 660 | bus | 72.9 | 72.9 | +0.0 | 568 | 568 | 0 | 564 | 0.04 |
| ஆழ்வார் பேட்டை | `bus-n7412932328` | 697 | bus | 61.4 | 61.4 | +0.0 | 746 | 746 | 0 | 746 | 0.03 |
| உயர் நீதிமன்றம் | `bus-n2482072933` | 335 | bus | 8.7 | 8.7 | +0.0 | 528 | 528 | 0 | 528 | 0.03 |
| உயர் நீதிமன்றம் | `bus-n393765046` | 132 | bus | 12.0 | 12.0 | +0.0 | 598 | 598 | 0 | 598 | 0.04 |
| கவுல் பஜார் | `bus-n4666745989` | 565 | bus | 17.1 | 17.1 | +0.0 | 560 | 560 | 0 | 560 | 0.05 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n2486085722` | 344 | bus | 12.8 | 12.8 | +0.0 | 878 | 878 | 0 | 878 | 0.07 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n4763208284` | 571 | bus | 13.1 | 13.1 | +0.0 | 856 | 856 | 0 | 856 | 0.05 |
| கஸ்பாபுரம் | `bus-n5258977225` | 595 | bus | 30.9 | 30.9 | +0.0 | 978 | 978 | 0 | 978 | 0.04 |
| காட்டுப்பாக்கம் | `bus-n3264827350` | 479 | bus | 8.3 | 8.3 | +0.0 | 888 | 888 | 0 | 888 | 0.03 |
| காட்டுப்பாக்கம் | `bus-n370969649` | 102 | bus | 7.1 | 7.1 | +0.0 | 814 | 814 | 0 | 814 | 0.05 |
| கிண்டி | `bus-n5631301429` | 674 | bus | 25.9 | 26.1 | +0.2 | 278 | 276 | 0 | 272 | 0.05 |
| கோவிலாம்பாக்கம் | `bus-n1711224934` | 277 | bus | 4.8 | 4.8 | +0.0 | 1008 | 1008 | 0 | 1008 | 0.04 |
| சக்தி நகர் | `bus-n3264869197` | 498 | bus | 3.7 | 3.7 | +0.0 | 858 | 858 | 0 | 858 | 0.04 |
| சடையப்பர் கோவில் | `bus-n5259058521` | 597 | bus | 36.5 | 36.5 | +0.0 | 576 | 576 | 0 | 576 | 0.03 |
| சின்ன மலை Little Mount Metro | `bus-n3264883515` | 507 | bus | 36.8 | 36.7 | -0.1 | 516 | 502 | 0 | 494 | 0.02 |
| சேலையூர் | `bus-n3016138304` | 372 | bus | 10.8 | 10.8 | +0.0 | 760 | 760 | 0 | 760 | 0.04 |
| சேலையூர் | `bus-n3016138305` | 373 | bus | 11.5 | 11.5 | +0.0 | 768 | 768 | 0 | 768 | 0.05 |
| சைதாப்பேட்டை | `bus-n3263015885` | 468 | bus | 19.8 | 19.6 | -0.2 | 878 | 878 | 0 | 820 | 0.03 |
| சைதாப்பேட்டை காவல் நிலையம் | `bus-n3263010049` | 466 | bus | 15.8 | 15.6 | -0.2 | 934 | 934 | 0 | 886 | 0.02 |
| சைதாப்பேட்டை பாலம் | `bus-n303512414` | 26 | bus | 18.9 | 18.3 | -0.6 | 866 | 852 | 0 | 808 | 0.06 |
| சைதாப்பேட்டை பாலம் | `bus-n306551393` | 38 | bus | 17.9 | 16.1 | -1.8 | 860 | 834 | 0 | 794 | 0.06 |
| சோழிங்கநல்லூர் | `bus-n4402620433` | 550 | bus | 9.3 | 9.8 | +0.5 | 602 | 570 | 0 | 548 | 0.07 |
| ஜெமினி | `bus-n309323867` | 51 | bus | 44.2 | 44.2 | +0.0 | 746 | 728 | 0 | 704 | 0.01 |
| டோல் கேட் | `bus-n964604284` | 204 | bus | 0.0 | 0.0 | +0.0 | 50 | 50 | 0 | 50 | 0.05 |
| திருமங்கலம் | `bus-n6518463385` | 684 | bus | 58.2 | 58.2 | +0.0 | 990 | 990 | 0 | 990 | 0.05 |
| பதுவஞ்சேரி | `bus-n5259036521` | 596 | bus | 32.3 | 32.3 | +0.0 | 824 | 824 | 0 | 824 | 0.06 |
| பரங்கிமலை ரயில் நிலையம் | `bus-n279150540` | 9 | bus | 15.7 | 16.3 | +0.6 | 738 | 738 | 0 | 712 | 0.06 |
| பீர்க்கன்கரணை | `bus-n7281748789` | 695 | bus | 13.9 | 13.9 | +0.0 | 994 | 994 | 0 | 994 | 0.03 |
| புதுப்பேர் | `bus-n11032338300` | 945 | bus | 34.4 | 34.4 | +0.0 | 308 | 308 | 0 | 308 | 0.04 |
| பேசின் பிரிட்ஜ் | `bus-n2495414567` | 357 | bus | 25.3 | 24.7 | -0.6 | 736 | 730 | 0 | 728 | 0.03 |
| போரூர் | `bus-n3264825906` | 477 | bus | 2.9 | 2.9 | +0.0 | 912 | 912 | 0 | 908 | 0.02 |
| போரூர் | `bus-n370969664` | 106 | bus | 3.6 | 3.6 | +0.0 | 842 | 842 | 0 | 842 | 0.06 |
| மியாட் மருத்துவமனை | `bus-n4411798690` | 554 | bus | 9.4 | 9.4 | +0.0 | 234 | 234 | 0 | 234 | 0.01 |
| முடிச்சூர் | `bus-n9859933034` | 851 | bus | 26.5 | 26.5 | +0.0 | 582 | 582 | 0 | 582 | 0.01 |
| முடிச்சூர் | `bus-n9859933039` | 852 | bus | 31.8 | 31.8 | +0.0 | 654 | 654 | 0 | 654 | 0.03 |
| மூவரசம்பட்டு | `bus-n8064696884` | 731 | bus | 12.6 | 12.6 | +0.0 | 1034 | 1034 | 0 | 1034 | 0.06 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n278745849` | 6 | bus | 12.1 | 12.1 | +0.0 | 942 | 942 | 0 | 942 | 0.01 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n9417619443` | 778 | bus | 11.0 | 11.0 | +0.0 | 912 | 912 | 0 | 912 | 0.04 |
| மூவரசம்பேட்டை | `bus-n310591980` | 53 | bus | 11.8 | 11.8 | +0.0 | 1052 | 1052 | 0 | 1052 | 0.02 |
| AG-DMS | `metro-n6285857249` | 1087 | metro | 45.4 | 45.6 | +0.2 | 696 | 684 | 0 | 666 | 0.05 |
| Alandur | `metro-n5308690568` | 1063 | metro | 18.0 | 18.0 | +0.0 | 712 | 710 | 0 | 708 | 0.06 |
| Arumbakkam | `metro-n5319972799` | 1068 | metro | 9.4 | 9.5 | +0.1 | 980 | 972 | 0 | 966 | 0.06 |
| Ashok Nagar | `metro-n5319972796` | 1066 | metro | 56.5 | 56.5 | +0.0 | 804 | 804 | 0 | 804 | 0.06 |
| CMBT | `metro-n5321248890` | 1069 | metro | 27.4 | 26.4 | -1.0 | 650 | 636 | 0 | 614 | 0.07 |
| Chennai International Airport | `metro-n6285857241` | 1082 | metro | 12.1 | 12.1 | +0.0 | 198 | 198 | 0 | 196 | 0.05 |
| Chennai Metro Central | `metro-n6285857251` | 1088 | metro | 10.0 | 10.0 | +0.0 | 842 | 842 | 0 | 836 | 0.06 |
| Egmore | `metro-n5329907499` | 1074 | metro | 18.0 | 18.0 | +0.0 | 678 | 678 | 0 | 672 | 0.05 |
| Ekkattuthangal | `metro-n5319207378` | 1065 | metro | 20.6 | 20.3 | -0.3 | 904 | 898 | 0 | 890 | 0.05 |
| Government Estate | `metro-n5337407354` | 1077 | metro | 8.9 | 8.9 | +0.0 | 810 | 810 | 0 | 808 | 0.06 |
| Guindy | `metro-n6285857248` | 1086 | metro | 52.3 | 52.3 | +0.0 | 394 | 394 | 0 | 392 | 0.06 |
| High Court | `metro-n6397600718` | 1089 | metro | 7.3 | 7.3 | +0.0 | 656 | 656 | 0 | 656 | 0.06 |
| Kaladipet | `metro-n8430636715` | 1095 | metro | 3.3 | 3.3 | +0.0 | 838 | 838 | 0 | 838 | 0.03 |
| Kilpauk | `metro-n5329907487` | 1072 | metro | 48.9 | 48.9 | +0.0 | 736 | 736 | 0 | 726 | 0.02 |
| Koyambedu | `metro-n5321248896` | 1070 | metro | 7.4 | 7.1 | -0.3 | 430 | 394 | 0 | 388 | 0.06 |
| LIC | `metro-n5337407350` | 1076 | metro | 9.5 | 9.5 | +0.0 | 888 | 884 | 0 | 882 | 0.07 |
| Little Mount | `metro-n6285857246` | 1085 | metro | 39.6 | 39.5 | -0.1 | 414 | 400 | 0 | 392 | 0.05 |
| Mannadi | `metro-n5337658075` | 1078 | metro | 4.8 | 4.8 | +0.0 | 996 | 996 | 0 | 990 | 0.04 |
| Meenambakkam | `metro-n6285857239` | 1081 | metro | 21.1 | 21.3 | +0.2 | 152 | 150 | 0 | 146 | 0.04 |
| Nandanam | `metro-n6285857243` | 1084 | metro | 47.8 | 46.9 | -0.9 | 678 | 682 | 0 | 604 | 0.04 |
| Nanganallur Road | `metro-n6285857237` | 1080 | metro | 45.7 | 46.1 | +0.4 | 394 | 386 | 0 | 370 | 0.02 |
| Nehru Park | `metro-n5329907490` | 1073 | metro | 30.4 | 30.4 | +0.0 | 644 | 644 | 0 | 636 | 0.01 |
| New Washermanpet | `metro-n8430636817` | 1097 | metro | 9.8 | 9.8 | +0.0 | 880 | 880 | 0 | 880 | 0.06 |
| Pachaiyappa's College | `metro-n5329907482` | 1071 | metro | 36.0 | 36.0 | +0.0 | 622 | 622 | 0 | 622 | 0.05 |
| Saidapet | `metro-n5337407333` | 1075 | metro | 21.9 | 21.7 | -0.2 | 912 | 912 | 0 | 846 | 0.06 |
| St. Thomas Mount | `metro-n5319202812` | 1064 | metro | 15.5 | 16.3 | +0.8 | 748 | 736 | 0 | 704 | 0.00 |
| Teynampet | `metro-n6285857242` | 1083 | metro | 43.8 | 43.5 | -0.3 | 780 | 772 | 0 | 674 | 0.05 |
| Thiruvottiyur | `metro-n8430636714` | 1094 | metro | 5.8 | 5.8 | +0.0 | 452 | 452 | 0 | 450 | 0.02 |
| Thiruvottiyur Theradi | `metro-n9580013601` | 1098 | metro | 1.9 | 2.0 | +0.1 | 832 | 806 | 0 | 804 | 0.04 |
| Thousand Lights | `metro-n6397600723` | 1090 | metro | 20.1 | 20.2 | +0.1 | 518 | 516 | 0 | 512 | 0.04 |
| Thyagaraya College | `metro-n8430632406` | 1091 | metro | 9.7 | 9.7 | +0.0 | 1014 | 1012 | 0 | 1012 | 0.06 |
| Tollgate | `metro-n8430636716` | 1096 | metro | 13.3 | 13.1 | -0.2 | 798 | 810 | 0 | 796 | 0.05 |
| Tondiarpet | `metro-n8430632416` | 1092 | metro | 13.6 | 13.6 | +0.0 | 900 | 900 | 0 | 900 | 0.06 |
| Vadapalani | `metro-n5319972798` | 1067 | metro | 18.2 | 18.3 | +0.1 | 826 | 818 | 0 | 814 | 0.05 |
| Washermanpet | `metro-n5337658099` | 1079 | metro | 24.5 | 24.5 | +0.0 | 1022 | 1022 | 0 | 1022 | 0.01 |
| Wimco Nagar | `metro-n8430636713` | 1093 | metro | 7.8 | 9.7 | +1.9 | 282 | 412 | 0 | 280 | 0.06 |
| Chennai Beach | `rail-g05adcb6f18` | 1099 | mrts | 11.8 | 11.8 | +0.0 | 492 | 492 | 0 | 492 | 0.00 |
| Chennai Fort | `rail-g97d715686f` | 1100 | mrts | 21.0 | 21.0 | +0.0 | 542 | 542 | 0 | 540 | 0.00 |
| Chepauk | `rail-g8af90664c7` | 1103 | mrts | 19.6 | 19.6 | +0.0 | 550 | 550 | 0 | 548 | 0.00 |
| Chintadripet | `rail-gd6106223eb` | 1102 | mrts | 19.1 | 19.1 | +0.0 | 606 | 606 | 0 | 606 | 0.00 |
| Greenways Road | `rail-g345c0df9dd` | 1109 | mrts | 57.9 | 57.9 | +0.0 | 290 | 290 | 0 | 288 | 0.00 |
| Indira Nagar | `rail-gc154e68e9d` | 1112 | mrts | 62.5 | 63.3 | +0.8 | 480 | 474 | 0 | 472 | 0.00 |
| Kasturba Nagar | `rail-g61643e5381` | 1111 | mrts | 43.7 | 44.8 | +1.1 | 458 | 442 | 0 | 426 | 0.00 |
| Kotturpuram | `rail-g668f16d728` | 1110 | mrts | 40.9 | 40.9 | +0.0 | 406 | 406 | 0 | 406 | 0.00 |
| Light House | `rail-geb6691e58c` | 1105 | mrts | 25.1 | 25.1 | +0.0 | 702 | 694 | 0 | 694 | 0.00 |
| Mandaveli | `rail-gf7c0af1477` | 1108 | mrts | 59.8 | 59.5 | -0.3 | 806 | 800 | 0 | 796 | 0.00 |
| Mundakakanni Amman Koil | `rail-gc002506b41` | 1106 | mrts | 25.1 | 25.1 | +0.0 | 830 | 828 | 0 | 826 | 0.00 |
| Park Town | `rail-gee131fa273` | 1101 | mrts | 15.0 | 15.0 | +0.0 | 546 | 546 | 0 | 546 | 0.00 |
| Perungudi | `rail-gc211c0aec7` | 1115 | mrts | 15.2 | 15.2 | +0.0 | 988 | 988 | 0 | 988 | 0.00 |
| St Thomas Mount | `rail-g4757d39fb5` | 1147 | mrts | 15.1 | 15.6 | +0.5 | 754 | 754 | 0 | 728 | 0.00 |
| Taramani | `rail-gf207975506` | 1114 | mrts | 4.1 | 4.1 | +0.0 | 1018 | 1020 | 0 | 1008 | 0.00 |
| Thirumayilai | `rail-gc9377c854f` | 1107 | mrts | 40.6 | 40.8 | +0.2 | 748 | 746 | 0 | 744 | 0.00 |
| Thiruvallikeni | `rail-gbf230a5b2e` | 1104 | mrts | 20.1 | 20.1 | +0.0 | 688 | 688 | 0 | 688 | 0.00 |
| Thiruvanmiyur | `rail-g5ccc15f0da` | 1113 | mrts | 39.5 | 40.6 | +1.1 | 602 | 586 | 0 | 556 | 0.00 |
| Velachery | `rail-ga512d772ec` | 1116 | mrts | 13.6 | 13.6 | +0.0 | 546 | 546 | 0 | 546 | 0.00 |
| Ambattur | `rail-g0be383fc9d` | 1128 | suburban_rail | 6.5 | 6.5 | +0.0 | 646 | 646 | 0 | 646 | 0.00 |
| Annanur | `rail-g80a3e58c81` | 1130 | suburban_rail | 33.4 | 33.4 | +0.0 | 694 | 694 | 0 | 694 | 0.00 |
| Attipattu | `rail-gde70c6548b` | 1163 | suburban_rail | 64.3 | 64.3 | +0.0 | 650 | 650 | 0 | 650 | 0.00 |
| Attipattu Pudunagar | `rail-g410d58a181` | 1162 | suburban_rail | 31.2 | 31.2 | +0.0 | 532 | 532 | 0 | 532 | 0.00 |
| Avadi | `rail-g1377af3376` | 1131 | suburban_rail | 12.0 | 12.0 | +0.0 | 700 | 700 | 0 | 694 | 0.00 |
| Basin Bridge | `rail-gb6dfc692ed` | 1120 | suburban_rail | 32.4 | 31.6 | -0.8 | 518 | 512 | 0 | 510 | 0.00 |
| Carriage Works | `rail-g3dfba2c4c5` | 1123 | suburban_rail | 28.1 | 28.3 | +0.2 | 570 | 572 | 0 | 570 | 0.00 |
| Chennai Central | `rail-gae26d96af8` | 1119 | suburban_rail | 8.3 | 8.3 | +0.0 | 770 | 770 | 0 | 764 | 0.00 |
| Chennai Egmore | `rail-g9fa6322d8b` | 1140 | suburban_rail | 20.1 | 19.4 | -0.7 | 626 | 620 | 0 | 608 | 0.00 |
| Chennai Park | `rail-g5a8668bc75` | 1139 | suburban_rail | 9.6 | 9.6 | +0.0 | 852 | 852 | 0 | 846 | 0.00 |
| Chetpet | `rail-g83fd4e11c9` | 1141 | suburban_rail | 37.7 | 37.3 | -0.4 | 786 | 782 | 0 | 780 | 0.00 |
| Chromepet | `rail-g672dc57e1d` | 1152 | suburban_rail | 14.1 | 14.1 | +0.0 | 612 | 612 | 0 | 612 | 0.00 |
| Ennore | `rail-g5788c2cf0e` | 1161 | suburban_rail | 8.2 | 8.2 | +0.0 | 392 | 392 | 0 | 392 | 0.00 |
| Guduvancheri | `rail-g037c49b125` | 1169 | suburban_rail | 10.5 | 10.5 | +0.0 | 532 | 532 | 0 | 532 | 0.00 |
| Guindy | `rail-g5c0fa32d18` | 1146 | suburban_rail | 45.5 | 45.5 | +0.0 | 426 | 426 | 0 | 426 | 0.00 |
| Hindu College | `rail-g7138b805a4` | 1132 | suburban_rail | 30.1 | 29.3 | -0.8 | 744 | 736 | 0 | 732 | 0.00 |
| Kathikivakkam | `rail-gecd2ce11a0` | 1160 | suburban_rail | 47.1 | 47.1 | +0.0 | 174 | 174 | 0 | 174 | 0.00 |
| Kattangulathur | `rail-g8d5bad3e53` | 1171 | suburban_rail | 17.7 | 17.9 | +0.2 | 474 | 470 | 0 | 456 | 0.00 |
| Kodambakkam | `rail-g073d3e5620` | 1143 | suburban_rail | 41.9 | 42.1 | +0.2 | 764 | 760 | 0 | 758 | 0.00 |
| Korattur | `rail-gef8e0e900c` | 1126 | suburban_rail | 10.0 | 10.0 | +0.0 | 662 | 662 | 0 | 662 | 0.00 |
| Korukkupet | `rail-g5e417a4c94` | 1155 | suburban_rail | 3.6 | 3.6 | +0.0 | 1114 | 1112 | 0 | 1112 | 0.00 |
| Loco Works | `rail-g74efa4c143` | 1124 | suburban_rail | 49.8 | 49.8 | +0.0 | 474 | 474 | 0 | 474 | 0.00 |
| Mambalam | `rail-g67f9474187` | 1144 | suburban_rail | 20.0 | 20.0 | +0.0 | 660 | 660 | 0 | 660 | 0.00 |
| Meenambakkam | `rail-ge1532d8df3` | 1149 | suburban_rail | 31.3 | 31.6 | +0.3 | 268 | 266 | 0 | 262 | 0.00 |
| Minijur | `rail-g164189d95e` | 1165 | suburban_rail | 34.5 | 34.5 | +0.0 | 446 | 446 | 0 | 446 | 0.00 |
| Nandiambakkam | `rail-gaaa3066347` | 1164 | suburban_rail | 74.6 | 74.6 | +0.0 | 418 | 418 | 0 | 418 | 0.00 |
| Nungambakkam | `rail-g88755f54aa` | 1142 | suburban_rail | 39.9 | 39.9 | +0.0 | 672 | 672 | 0 | 668 | 0.00 |
| Pallavaram | `rail-ga44ed19abb` | 1151 | suburban_rail | 9.3 | 9.3 | +0.0 | 706 | 706 | 0 | 706 | 0.00 |
| Pattabiram | `rail-g89cbd09e70` | 1133 | suburban_rail | 14.7 | 14.7 | +0.0 | 910 | 910 | 0 | 910 | 0.00 |
| Pattaravakkam | `rail-g1fae57168f` | 1127 | suburban_rail | 6.8 | 6.8 | +0.0 | 588 | 588 | 0 | 588 | 0.00 |
| Pazhavanthangal | `rail-g3bd7127bf8` | 1148 | suburban_rail | 10.5 | 10.5 | +0.0 | 610 | 610 | 0 | 610 | 0.00 |
| Perambur | `rail-g03c00f7f50` | 1122 | suburban_rail | 27.0 | 26.9 | -0.1 | 868 | 870 | 0 | 842 | 0.00 |
| Perungalathur | `rail-gf32d603dbc` | 1166 | suburban_rail | 9.2 | 9.2 | +0.0 | 782 | 782 | 0 | 782 | 0.00 |
| Potheri | `rail-g798ec5a0c5` | 1170 | suburban_rail | 41.5 | 40.9 | -0.6 | 496 | 504 | 0 | 492 | 0.00 |
| Putlur | `rail-g7f18e01ddd` | 1137 | suburban_rail | 55.7 | 55.7 | +0.0 | 574 | 574 | 0 | 574 | 0.00 |
| Royapuram | `rail-gaa53615e72` | 1117 | suburban_rail | 25.6 | 25.6 | +0.0 | 618 | 618 | 0 | 618 | 0.00 |
| Saidapet | `rail-g16175bd72f` | 1145 | suburban_rail | 14.4 | 14.2 | -0.2 | 956 | 956 | 0 | 922 | 0.00 |
| Sevvapet Road | `rail-gcd41141ffb` | 1136 | suburban_rail | 68.1 | 68.1 | +0.0 | 722 | 722 | 0 | 722 | 0.00 |
| Tambaram | `rail-g103b3f1891` | 1154 | suburban_rail | 10.8 | 10.8 | +0.0 | 594 | 594 | 0 | 594 | 0.00 |
| Tambaram Sanatorium | `rail-ga78037f4b3` | 1153 | suburban_rail | 11.9 | 12.1 | +0.2 | 436 | 430 | 0 | 406 | 0.00 |
| Thirumullaivoil | `rail-gc197637e61` | 1129 | suburban_rail | 22.6 | 22.6 | +0.0 | 726 | 726 | 0 | 726 | 0.00 |
| Thiruvallur | `rail-gcde3a887e2` | 1138 | suburban_rail | 8.4 | 8.4 | +0.0 | 524 | 522 | 0 | 510 | 0.00 |
| Thiruvottiyur | `rail-ge1410ee009` | 1158 | suburban_rail | 4.2 | 4.2 | +0.0 | 478 | 478 | 0 | 478 | 0.00 |
| Tiruninravur | `rail-g8bae676875` | 1134 | suburban_rail | 25.7 | 25.7 | +0.0 | 948 | 948 | 0 | 948 | 0.00 |
| Tirusulam | `rail-ga6c8e4dabc` | 1150 | suburban_rail | 17.4 | 17.4 | +0.0 | 184 | 184 | 0 | 182 | 0.00 |
| Tondiarpet | `rail-g5cd217dab1` | 1156 | suburban_rail | 12.2 | 12.2 | +0.0 | 722 | 722 | 0 | 722 | 0.00 |
| Urappakkam | `rail-g182fff4729` | 1168 | suburban_rail | 33.1 | 33.1 | +0.0 | 688 | 688 | 0 | 688 | 0.00 |
| V.O.C. Nagar | `rail-g084de88028` | 1157 | suburban_rail | 34.0 | 34.0 | +0.0 | 200 | 200 | 0 | 200 | 0.00 |
| Vandalur | `rail-gb282916411` | 1167 | suburban_rail | 27.7 | 27.7 | +0.0 | 528 | 528 | 0 | 528 | 0.00 |
| Veppambattu | `rail-gca939c9cc5` | 1135 | suburban_rail | 58.9 | 58.9 | +0.0 | 360 | 360 | 0 | 360 | 0.00 |
| Villivakkam | `rail-ge6f92fffee` | 1125 | suburban_rail | 6.1 | 6.1 | +0.0 | 1016 | 1016 | 0 | 1016 | 0.00 |
| Vyasarpadi Jeeva | `rail-gcee5f41b09` | 1121 | suburban_rail | 20.6 | 20.7 | +0.1 | 884 | 880 | 0 | 876 | 0.00 |
| Washermanpet | `rail-g616e5460bc` | 1118 | suburban_rail | 22.4 | 22.4 | +0.0 | 1036 | 1036 | 0 | 1036 | 0.00 |
| Wimco Nagar | `rail-g859510010f` | 1159 | suburban_rail | 8.6 | 7.1 | -1.5 | 256 | 532 | 0 | 254 | 0.00 |

## New stops without a comparison

| Stop | New ID | Mode | New score | New segments | Why |
| --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n4384979890` | bus | failed |  | not scored: ValueError: Found no graph nodes within the requested polygon. |
| (unnamed) | `bus-n4384995091` | bus | failed |  | not scored: ValueError: Graph contains no edges. |
| (unnamed) | `bus-n4384996591` | bus | failed |  | not scored: ValueError: Found no graph nodes within the requested polygon. |
| (unnamed) | `bus-n4385029489` | bus | failed |  | not scored: ValueError: Found no graph nodes within the requested polygon. |
| Puzhuthivakkam | `rail-n5311755243` | mrts | 9.6 | 954 | nearest April mrts stop is BALAJI NAGAR (ID 1172), 49 m away: beyond the 30 m limit |

## April stops with no new stop

| April stop | April ID | Mode | April score |
| --- | --- | --- | --- |
| BALAJI NAGAR | 1172 | mrts | 10.7 |
| ADAMBAKKAM | 1173 | mrts | 13.5 |
| THILAI GANGA NAGAR | 1174 | mrts | 16.0 |
