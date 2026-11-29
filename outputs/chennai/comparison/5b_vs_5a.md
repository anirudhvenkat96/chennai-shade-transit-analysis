# Run compared with an earlier run

- New run: `outputs/chennai/run/current`
- Earlier run: `outputs/chennai/run/archive/20261127125525-5c36e31c`
- New run: 1,179 stops, 1,179 complete, 0 failed, 0 pending
- Earlier run: 1,187 stops, 1,183 complete, 4 failed, 0 pending

Matched by `stop_id`; matched stops have the same mode and coordinates. Differences are new minus earlier, in percentage points.

## Settings that differ

| Setting | Earlier | New |
| --- | --- | --- |
| missing_segment | zero | exclude |
| undirected | False | True |

## Summary (stops scored in both runs)

| Group | Stops | Same score | Mean abs diff | Median abs diff | 95th pct abs diff | Mean signed diff | Within 1 | Within 2 | Within 5 | Largest abs diff | Mean score, earlier | Mean score, new |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 1179 | 1179 | 0.00 | 0.00 | 0.00 | +0.00 | 1179 | 1179 | 1179 | 0.0 | 27.26 | 27.26 |
| bus | 1054 | 1054 | 0.00 | 0.00 | 0.00 | +0.00 | 1054 | 1054 | 1054 | 0.0 | 27.61 | 27.61 |
| metro | 51 | 51 | 0.00 | 0.00 | 0.00 | +0.00 | 51 | 51 | 51 | 0.0 | 21.79 | 21.79 |
| mrts | 20 | 20 | 0.00 | 0.00 | 0.00 | +0.00 | 20 | 20 | 20 | 0.0 | 28.13 | 28.13 |
| suburban_rail | 54 | 54 | 0.00 | 0.00 | 0.00 | +0.00 | 54 | 54 | 54 | 0.0 | 25.29 | 25.29 |

## Segments and streets

A street is a segment's geometry, ignoring direction. These totals add up the compared stops, so a street near two stops counts twice.

| Measure | Earlier | New |
| --- | --- | --- |
| Segments | 780,470 | 390,235 |
| Streets | 390,235 | 390,235 |
| Streets saved as more than one segment | 390,235 | 0 |

| Check | Streets | Stops affected |
| --- | --- | --- |
| Only in the earlier run | 0 | 0 |
| Only in the new run | 0 | 0 |
| In both, NDVI differs by more than 0.0001 or only one has a value | 0 | 0 |
| In both, shaded status differs | 0 | 0 |

Largest NDVI difference on a street both runs have: 0.0000.

## Missing NDVI

| Measure (compared stops) | Earlier | New |
| --- | --- | --- |
| Stops with any segment without NDVI | 0 | 0 |
| Segments without NDVI | 0 | 0 |

Stops are split by whether either run found a segment without NDVI. Without one, the missing-segment rule cannot have changed the score.

| Group | Stops | Same score | Mean abs diff | Median abs diff | 95th pct abs diff | Mean signed diff | Within 1 | Within 2 | Within 5 | Largest abs diff | Mean score, earlier | Mean score, new |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| With missing NDVI | 0 |  |  |  |  |  |  |  |  |  |  |
| Without | 1179 | 1179 | 0.00 | 0.00 | 0.00 | +0.00 | 1179 | 1179 | 1179 | 0.0 | 27.26 | 27.26 |

## 5 largest differences

Every compared stop has the same score.

## Removed stops (in the earlier run only; not in any summary)

| ID | Mode | Earlier result | Earlier segments | Why removed |
| --- | --- | --- | --- | --- |
| `bus-n4384940991` | bus | 29.0% | 124 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4384940992` | bus | 28.1% | 128 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4384979890` | bus | failed: ValueError: Found no graph nodes within the requested polygon. |  | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4384980791` | bus | 100.0% | 6 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4384985391` | bus | 100.0% | 6 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4384995091` | bus | failed: ValueError: Graph contains no edges. |  | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4384996591` | bus | failed: ValueError: Found no graph nodes within the requested polygon. |  | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| `bus-n4385029489` | bus | failed: ValueError: Found no graph nodes within the requested polygon. |  | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |

## Added stops (in the new run only; not in any summary)

None.

## In both runs but not compared

None.

## Every compared stop

| Stop | ID | Mode | Earlier score | New score | Diff | Earlier segments | New segments | Earlier without NDVI | New without NDVI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n1109183357` | bus | 11.2 | 11.2 | +0.0 | 1162 | 581 | 0 | 0 |
| (unnamed) | `bus-n11228615338` | bus | 35.0 | 35.0 | +0.0 | 658 | 329 | 0 | 0 |
| (unnamed) | `bus-n11454500629` | bus | 35.0 | 35.0 | +0.0 | 938 | 469 | 0 | 0 |
| (unnamed) | `bus-n11454501196` | bus | 15.0 | 15.0 | +0.0 | 628 | 314 | 0 | 0 |
| (unnamed) | `bus-n11468853773` | bus | 9.5 | 9.5 | +0.0 | 400 | 200 | 0 | 0 |
| (unnamed) | `bus-n11915150830` | bus | 12.4 | 12.4 | +0.0 | 858 | 429 | 0 | 0 |
| (unnamed) | `bus-n12114421266` | bus | 23.9 | 23.9 | +0.0 | 284 | 142 | 0 | 0 |
| (unnamed) | `bus-n12167706507` | bus | 36.1 | 36.1 | +0.0 | 1212 | 606 | 0 | 0 |
| (unnamed) | `bus-n12169680535` | bus | 54.3 | 54.3 | +0.0 | 844 | 422 | 0 | 0 |
| (unnamed) | `bus-n12169680536` | bus | 54.3 | 54.3 | +0.0 | 818 | 409 | 0 | 0 |
| (unnamed) | `bus-n12458688674` | bus | 9.9 | 9.9 | +0.0 | 850 | 425 | 0 | 0 |
| (unnamed) | `bus-n12581554803` | bus | 7.8 | 7.8 | +0.0 | 588 | 294 | 0 | 0 |
| (unnamed) | `bus-n12581635599` | bus | 13.6 | 13.6 | +0.0 | 648 | 324 | 0 | 0 |
| (unnamed) | `bus-n12581645338` | bus | 7.5 | 7.5 | +0.0 | 638 | 319 | 0 | 0 |
| (unnamed) | `bus-n13414854084` | bus | 20.5 | 20.5 | +0.0 | 88 | 44 | 0 | 0 |
| (unnamed) | `bus-n13645694601` | bus | 11.6 | 11.6 | +0.0 | 704 | 352 | 0 | 0 |
| (unnamed) | `bus-n1676252666` | bus | 49.7 | 49.7 | +0.0 | 756 | 378 | 0 | 0 |
| (unnamed) | `bus-n1863536092` | bus | 21.0 | 21.0 | +0.0 | 926 | 463 | 0 | 0 |
| (unnamed) | `bus-n1899719039` | bus | 15.9 | 15.9 | +0.0 | 792 | 396 | 0 | 0 |
| (unnamed) | `bus-n2142333096` | bus | 15.6 | 15.6 | +0.0 | 604 | 302 | 0 | 0 |
| (unnamed) | `bus-n2145429148` | bus | 20.6 | 20.6 | +0.0 | 912 | 456 | 0 | 0 |
| (unnamed) | `bus-n2241072260` | bus | 17.1 | 17.1 | +0.0 | 972 | 486 | 0 | 0 |
| (unnamed) | `bus-n2245351858` | bus | 30.0 | 30.0 | +0.0 | 200 | 100 | 0 | 0 |
| (unnamed) | `bus-n2271085296` | bus | 23.8 | 23.8 | +0.0 | 698 | 349 | 0 | 0 |
| (unnamed) | `bus-n2482075367` | bus | 11.8 | 11.8 | +0.0 | 986 | 493 | 0 | 0 |
| (unnamed) | `bus-n2482301305` | bus | 50.4 | 50.4 | +0.0 | 810 | 405 | 0 | 0 |
| (unnamed) | `bus-n2482301372` | bus | 45.5 | 45.5 | +0.0 | 712 | 356 | 0 | 0 |
| (unnamed) | `bus-n2485153597` | bus | 35.2 | 35.2 | +0.0 | 676 | 338 | 0 | 0 |
| (unnamed) | `bus-n2485980398` | bus | 2.8 | 2.8 | +0.0 | 942 | 471 | 0 | 0 |
| (unnamed) | `bus-n2486085724` | bus | 11.6 | 11.6 | +0.0 | 928 | 464 | 0 | 0 |
| (unnamed) | `bus-n2486106727` | bus | 72.4 | 72.4 | +0.0 | 544 | 272 | 0 | 0 |
| (unnamed) | `bus-n2486226652` | bus | 4.0 | 4.0 | +0.0 | 598 | 299 | 0 | 0 |
| (unnamed) | `bus-n2486226657` | bus | 12.5 | 12.5 | +0.0 | 1054 | 527 | 0 | 0 |
| (unnamed) | `bus-n2486226658` | bus | 12.8 | 12.8 | +0.0 | 642 | 321 | 0 | 0 |
| (unnamed) | `bus-n2486226659` | bus | 24.3 | 24.3 | +0.0 | 874 | 437 | 0 | 0 |
| (unnamed) | `bus-n2489157878` | bus | 15.7 | 15.7 | +0.0 | 586 | 293 | 0 | 0 |
| (unnamed) | `bus-n2515095267` | bus | 15.4 | 15.4 | +0.0 | 950 | 475 | 0 | 0 |
| (unnamed) | `bus-n262666364` | bus | 20.8 | 20.8 | +0.0 | 722 | 361 | 0 | 0 |
| (unnamed) | `bus-n303010141` | bus | 47.3 | 47.3 | +0.0 | 790 | 395 | 0 | 0 |
| (unnamed) | `bus-n303536869` | bus | 82.9 | 82.9 | +0.0 | 490 | 245 | 0 | 0 |
| (unnamed) | `bus-n303536872` | bus | 66.1 | 66.1 | +0.0 | 774 | 387 | 0 | 0 |
| (unnamed) | `bus-n303569588` | bus | 68.9 | 68.9 | +0.0 | 514 | 257 | 0 | 0 |
| (unnamed) | `bus-n303695815` | bus | 14.2 | 14.2 | +0.0 | 746 | 373 | 0 | 0 |
| (unnamed) | `bus-n304908971` | bus | 55.7 | 55.7 | +0.0 | 714 | 357 | 0 | 0 |
| (unnamed) | `bus-n304920825` | bus | 18.8 | 18.8 | +0.0 | 648 | 324 | 0 | 0 |
| (unnamed) | `bus-n309323593` | bus | 60.3 | 60.3 | +0.0 | 650 | 325 | 0 | 0 |
| (unnamed) | `bus-n313135889` | bus | 24.3 | 24.3 | +0.0 | 626 | 313 | 0 | 0 |
| (unnamed) | `bus-n316244808` | bus | 22.6 | 22.6 | +0.0 | 698 | 349 | 0 | 0 |
| (unnamed) | `bus-n319473140` | bus | 49.7 | 49.7 | +0.0 | 362 | 181 | 0 | 0 |
| (unnamed) | `bus-n3258047142` | bus | 35.6 | 35.6 | +0.0 | 236 | 118 | 0 | 0 |
| (unnamed) | `bus-n330654132` | bus | 5.7 | 5.7 | +0.0 | 562 | 281 | 0 | 0 |
| (unnamed) | `bus-n330780587` | bus | 24.5 | 24.5 | +0.0 | 278 | 139 | 0 | 0 |
| (unnamed) | `bus-n330780591` | bus | 8.1 | 8.1 | +0.0 | 446 | 223 | 0 | 0 |
| (unnamed) | `bus-n334222809` | bus | 44.3 | 44.3 | +0.0 | 696 | 348 | 0 | 0 |
| (unnamed) | `bus-n353719171` | bus | 14.5 | 14.5 | +0.0 | 220 | 110 | 0 | 0 |
| (unnamed) | `bus-n360807238` | bus | 53.8 | 53.8 | +0.0 | 718 | 359 | 0 | 0 |
| (unnamed) | `bus-n370969652` | bus | 7.2 | 7.2 | +0.0 | 828 | 414 | 0 | 0 |
| (unnamed) | `bus-n370969661` | bus | 16.7 | 16.7 | +0.0 | 192 | 96 | 0 | 0 |
| (unnamed) | `bus-n370969668` | bus | 19.0 | 19.0 | +0.0 | 168 | 84 | 0 | 0 |
| (unnamed) | `bus-n370969686` | bus | 7.7 | 7.7 | +0.0 | 778 | 389 | 0 | 0 |
| (unnamed) | `bus-n370969689` | bus | 7.6 | 7.6 | +0.0 | 786 | 393 | 0 | 0 |
| (unnamed) | `bus-n3724408110` | bus | 42.7 | 42.7 | +0.0 | 604 | 302 | 0 | 0 |
| (unnamed) | `bus-n373156194` | bus | 16.9 | 16.9 | +0.0 | 356 | 178 | 0 | 0 |
| (unnamed) | `bus-n373156202` | bus | 10.9 | 10.9 | +0.0 | 900 | 450 | 0 | 0 |
| (unnamed) | `bus-n373169717` | bus | 2.0 | 2.0 | +0.0 | 592 | 296 | 0 | 0 |
| (unnamed) | `bus-n373169886` | bus | 2.3 | 2.3 | +0.0 | 798 | 399 | 0 | 0 |
| (unnamed) | `bus-n3732413818` | bus | 60.9 | 60.9 | +0.0 | 686 | 343 | 0 | 0 |
| (unnamed) | `bus-n3732415367` | bus | 57.8 | 57.8 | +0.0 | 668 | 334 | 0 | 0 |
| (unnamed) | `bus-n386002530` | bus | 48.1 | 48.1 | +0.0 | 570 | 285 | 0 | 0 |
| (unnamed) | `bus-n386002531` | bus | 55.9 | 55.9 | +0.0 | 522 | 261 | 0 | 0 |
| (unnamed) | `bus-n393765035` | bus | 7.7 | 7.7 | +0.0 | 518 | 259 | 0 | 0 |
| (unnamed) | `bus-n400900464` | bus | 33.3 | 33.3 | +0.0 | 954 | 477 | 0 | 0 |
| (unnamed) | `bus-n400900776` | bus | 22.8 | 22.8 | +0.0 | 694 | 347 | 0 | 0 |
| (unnamed) | `bus-n401880700` | bus | 16.6 | 16.6 | +0.0 | 638 | 319 | 0 | 0 |
| (unnamed) | `bus-n402290952` | bus | 4.4 | 4.4 | +0.0 | 776 | 388 | 0 | 0 |
| (unnamed) | `bus-n402292545` | bus | 20.3 | 20.3 | +0.0 | 836 | 418 | 0 | 0 |
| (unnamed) | `bus-n407983130` | bus | 50.8 | 50.8 | +0.0 | 720 | 360 | 0 | 0 |
| (unnamed) | `bus-n410293823` | bus | 49.6 | 49.6 | +0.0 | 754 | 377 | 0 | 0 |
| (unnamed) | `bus-n410293824` | bus | 47.4 | 47.4 | +0.0 | 772 | 386 | 0 | 0 |
| (unnamed) | `bus-n410613378` | bus | 55.8 | 55.8 | +0.0 | 842 | 421 | 0 | 0 |
| (unnamed) | `bus-n413858335` | bus | 23.3 | 23.3 | +0.0 | 834 | 417 | 0 | 0 |
| (unnamed) | `bus-n414713529` | bus | 25.3 | 25.3 | +0.0 | 324 | 162 | 0 | 0 |
| (unnamed) | `bus-n414713705` | bus | 34.1 | 34.1 | +0.0 | 246 | 123 | 0 | 0 |
| (unnamed) | `bus-n414713706` | bus | 26.2 | 26.2 | +0.0 | 344 | 172 | 0 | 0 |
| (unnamed) | `bus-n414714010` | bus | 30.6 | 30.6 | +0.0 | 242 | 121 | 0 | 0 |
| (unnamed) | `bus-n415913900` | bus | 46.3 | 46.3 | +0.0 | 652 | 326 | 0 | 0 |
| (unnamed) | `bus-n416412351` | bus | 35.2 | 35.2 | +0.0 | 800 | 400 | 0 | 0 |
| (unnamed) | `bus-n417750649` | bus | 52.7 | 52.7 | +0.0 | 668 | 334 | 0 | 0 |
| (unnamed) | `bus-n418116041` | bus | 56.3 | 56.3 | +0.0 | 838 | 419 | 0 | 0 |
| (unnamed) | `bus-n4221545249` | bus | 44.3 | 44.3 | +0.0 | 488 | 244 | 0 | 0 |
| (unnamed) | `bus-n4221545250` | bus | 44.4 | 44.4 | +0.0 | 482 | 241 | 0 | 0 |
| (unnamed) | `bus-n4221545251` | bus | 44.0 | 44.0 | +0.0 | 486 | 243 | 0 | 0 |
| (unnamed) | `bus-n4384995092` | bus | 54.4 | 54.4 | +0.0 | 206 | 103 | 0 | 0 |
| (unnamed) | `bus-n4385019891` | bus | 54.4 | 54.4 | +0.0 | 206 | 103 | 0 | 0 |
| (unnamed) | `bus-n4385019892` | bus | 47.4 | 47.4 | +0.0 | 194 | 97 | 0 | 0 |
| (unnamed) | `bus-n4385062589` | bus | 69.2 | 69.2 | +0.0 | 26 | 13 | 0 | 0 |
| (unnamed) | `bus-n4385062689` | bus | 69.2 | 69.2 | +0.0 | 52 | 26 | 0 | 0 |
| (unnamed) | `bus-n4411849791` | bus | 30.1 | 30.1 | +0.0 | 386 | 193 | 0 | 0 |
| (unnamed) | `bus-n4411855089` | bus | 7.6 | 7.6 | +0.0 | 262 | 131 | 0 | 0 |
| (unnamed) | `bus-n4421925892` | bus | 50.0 | 50.0 | +0.0 | 404 | 202 | 0 | 0 |
| (unnamed) | `bus-n4421948893` | bus | 29.2 | 29.2 | +0.0 | 240 | 120 | 0 | 0 |
| (unnamed) | `bus-n4524178989` | bus | 39.5 | 39.5 | +0.0 | 162 | 81 | 0 | 0 |
| (unnamed) | `bus-n459632401` | bus | 22.9 | 22.9 | +0.0 | 752 | 376 | 0 | 0 |
| (unnamed) | `bus-n459633603` | bus | 22.9 | 22.9 | +0.0 | 752 | 376 | 0 | 0 |
| (unnamed) | `bus-n459633606` | bus | 29.2 | 29.2 | +0.0 | 816 | 408 | 0 | 0 |
| (unnamed) | `bus-n4732042730` | bus | 5.8 | 5.8 | +0.0 | 758 | 379 | 0 | 0 |
| (unnamed) | `bus-n4758897023` | bus | 34.6 | 34.6 | +0.0 | 104 | 52 | 0 | 0 |
| (unnamed) | `bus-n4758897025` | bus | 77.8 | 77.8 | +0.0 | 180 | 90 | 0 | 0 |
| (unnamed) | `bus-n4758901321` | bus | 0.3 | 0.3 | +0.0 | 794 | 397 | 0 | 0 |
| (unnamed) | `bus-n4763212040` | bus | 35.9 | 35.9 | +0.0 | 714 | 357 | 0 | 0 |
| (unnamed) | `bus-n4763212995` | bus | 25.5 | 25.5 | +0.0 | 636 | 318 | 0 | 0 |
| (unnamed) | `bus-n4763213172` | bus | 21.6 | 21.6 | +0.0 | 658 | 329 | 0 | 0 |
| (unnamed) | `bus-n4785434123` | bus | 7.5 | 7.5 | +0.0 | 1122 | 561 | 0 | 0 |
| (unnamed) | `bus-n4788407922` | bus | 23.4 | 23.4 | +0.0 | 1016 | 508 | 0 | 0 |
| (unnamed) | `bus-n4789389223` | bus | 26.3 | 26.3 | +0.0 | 890 | 445 | 0 | 0 |
| (unnamed) | `bus-n4864012223` | bus | 26.4 | 26.4 | +0.0 | 880 | 440 | 0 | 0 |
| (unnamed) | `bus-n4948353021` | bus | 77.6 | 77.6 | +0.0 | 526 | 263 | 0 | 0 |
| (unnamed) | `bus-n5258976322` | bus | 39.2 | 39.2 | +0.0 | 454 | 227 | 0 | 0 |
| (unnamed) | `bus-n5259114725` | bus | 26.9 | 26.9 | +0.0 | 750 | 375 | 0 | 0 |
| (unnamed) | `bus-n5259129622` | bus | 20.0 | 20.0 | +0.0 | 510 | 255 | 0 | 0 |
| (unnamed) | `bus-n5259141322` | bus | 17.6 | 17.6 | +0.0 | 854 | 427 | 0 | 0 |
| (unnamed) | `bus-n5631301098` | bus | 24.3 | 24.3 | +0.0 | 626 | 313 | 0 | 0 |
| (unnamed) | `bus-n5631301102` | bus | 46.3 | 46.3 | +0.0 | 652 | 326 | 0 | 0 |
| (unnamed) | `bus-n5631301109` | bus | 19.9 | 19.9 | +0.0 | 714 | 357 | 0 | 0 |
| (unnamed) | `bus-n5631301110` | bus | 15.5 | 15.5 | +0.0 | 606 | 303 | 0 | 0 |
| (unnamed) | `bus-n5631301111` | bus | 16.0 | 16.0 | +0.0 | 588 | 294 | 0 | 0 |
| (unnamed) | `bus-n5632367706` | bus | 48.0 | 48.0 | +0.0 | 100 | 50 | 0 | 0 |
| (unnamed) | `bus-n604693344` | bus | 18.7 | 18.7 | +0.0 | 1104 | 552 | 0 | 0 |
| (unnamed) | `bus-n6367914551` | bus | 32.1 | 32.1 | +0.0 | 280 | 140 | 0 | 0 |
| (unnamed) | `bus-n675752169` | bus | 21.0 | 21.0 | +0.0 | 770 | 385 | 0 | 0 |
| (unnamed) | `bus-n7056229385` | bus | 25.2 | 25.2 | +0.0 | 484 | 242 | 0 | 0 |
| (unnamed) | `bus-n9514055804` | bus | 14.6 | 14.6 | +0.0 | 1026 | 513 | 0 | 0 |
| (unnamed) | `bus-n959609084` | bus | 39.1 | 39.1 | +0.0 | 804 | 402 | 0 | 0 |
| (unnamed) | `bus-n9734428259` | bus | 33.1 | 33.1 | +0.0 | 744 | 372 | 0 | 0 |
| (unnamed) | `bus-n9849242230` | bus | 60.0 | 60.0 | +0.0 | 320 | 160 | 0 | 0 |
| (unnamed) | `bus-n9858006769` | bus | 28.0 | 28.0 | +0.0 | 300 | 150 | 0 | 0 |
| (unnamed) | `bus-n9858006821` | bus | 26.3 | 26.3 | +0.0 | 342 | 171 | 0 | 0 |
| (unnamed) | `bus-n9858006847` | bus | 23.2 | 23.2 | +0.0 | 310 | 155 | 0 | 0 |
| (unnamed) | `bus-n9859637919` | bus | 25.7 | 25.7 | +0.0 | 288 | 144 | 0 | 0 |
| (unnamed) | `bus-n9859638026` | bus | 19.4 | 19.4 | +0.0 | 320 | 160 | 0 | 0 |
| (unnamed) | `bus-n9859638115` | bus | 23.6 | 23.6 | +0.0 | 322 | 161 | 0 | 0 |
| (unnamed) | `bus-n9859933228` | bus | 31.5 | 31.5 | +0.0 | 292 | 146 | 0 | 0 |
| (unnamed) | `bus-n9859933249` | bus | 29.1 | 29.1 | +0.0 | 392 | 196 | 0 | 0 |
| (unnamed) | `bus-n9859933289` | bus | 32.2 | 32.2 | +0.0 | 422 | 211 | 0 | 0 |
| (unnamed) | `bus-n9859933387` | bus | 39.8 | 39.8 | +0.0 | 488 | 244 | 0 | 0 |
| (unnamed) | `bus-n9860073726` | bus | 49.6 | 49.6 | +0.0 | 266 | 133 | 0 | 0 |
| (unnamed) | `bus-n9860380741` | bus | 18.8 | 18.8 | +0.0 | 64 | 32 | 0 | 0 |
| (unnamed) | `bus-n9860380970` | bus | 83.2 | 83.2 | +0.0 | 202 | 101 | 0 | 0 |
| (unnamed) | `bus-n9860380992` | bus | 73.1 | 73.1 | +0.0 | 134 | 67 | 0 | 0 |
| (unnamed) | `bus-n9864935220` | bus | 11.6 | 11.6 | +0.0 | 1000 | 500 | 0 | 0 |
| (unnamed) | `bus-n9864935323` | bus | 19.8 | 19.8 | +0.0 | 766 | 383 | 0 | 0 |
| (unnamed) | `bus-n9864935447` | bus | 31.7 | 31.7 | +0.0 | 164 | 82 | 0 | 0 |
| (unnamed) | `bus-n9864935583` | bus | 31.2 | 31.2 | +0.0 | 224 | 112 | 0 | 0 |
| (unnamed) | `bus-n9864935717` | bus | 9.3 | 9.3 | +0.0 | 302 | 151 | 0 | 0 |
| (unnamed) | `bus-n9865114872` | bus | 13.1 | 13.1 | +0.0 | 366 | 183 | 0 | 0 |
| (unnamed) | `bus-n9865114985` | bus | 47.3 | 47.3 | +0.0 | 414 | 207 | 0 | 0 |
| (unnamed) | `bus-n9865115252` | bus | 75.0 | 75.0 | +0.0 | 200 | 100 | 0 | 0 |
| (unnamed) | `bus-n9865115352` | bus | 68.6 | 68.6 | +0.0 | 204 | 102 | 0 | 0 |
| (unnamed) | `bus-n9865115487` | bus | 50.0 | 50.0 | +0.0 | 36 | 18 | 0 | 0 |
| (unnamed) | `bus-n9865115629` | bus | 68.9 | 68.9 | +0.0 | 302 | 151 | 0 | 0 |
| (unnamed) | `bus-n9865222174` | bus | 62.3 | 62.3 | +0.0 | 520 | 260 | 0 | 0 |
| (unnamed) | `bus-n9865222187` | bus | 58.9 | 58.9 | +0.0 | 638 | 319 | 0 | 0 |
| (unnamed) | `bus-n9865222270` | bus | 57.9 | 57.9 | +0.0 | 694 | 347 | 0 | 0 |
| (unnamed) | `bus-n9865222354` | bus | 54.6 | 54.6 | +0.0 | 832 | 416 | 0 | 0 |
| (unnamed) | `bus-n9865806934` | bus | 33.6 | 33.6 | +0.0 | 946 | 473 | 0 | 0 |
| (unnamed) | `bus-n9865806966` | bus | 33.7 | 33.7 | +0.0 | 938 | 469 | 0 | 0 |
| (unnamed) | `bus-n9865807040` | bus | 31.9 | 31.9 | +0.0 | 852 | 426 | 0 | 0 |
| (unnamed) | `bus-n9865807060` | bus | 31.6 | 31.6 | +0.0 | 790 | 395 | 0 | 0 |
| (unnamed) | `bus-n9865807344` | bus | 41.8 | 41.8 | +0.0 | 134 | 67 | 0 | 0 |
| (unnamed) | `bus-n9865807745` | bus | 26.7 | 26.7 | +0.0 | 90 | 45 | 0 | 0 |
| (unnamed) | `bus-n9865807811` | bus | 31.5 | 31.5 | +0.0 | 108 | 54 | 0 | 0 |
| (unnamed) | `bus-n9865807969` | bus | 20.0 | 20.0 | +0.0 | 70 | 35 | 0 | 0 |
| (unnamed) | `bus-n9865807970` | bus | 23.1 | 23.1 | +0.0 | 78 | 39 | 0 | 0 |
| (unnamed) | `bus-n9865808008` | bus | 2.8 | 2.8 | +0.0 | 72 | 36 | 0 | 0 |
| (unnamed) | `bus-n9865808125` | bus | 0.0 | 0.0 | +0.0 | 74 | 37 | 0 | 0 |
| (unnamed) | `bus-n9920341481` | bus | 15.3 | 15.3 | +0.0 | 954 | 477 | 0 | 0 |
| (unnamed) | `bus-n9920341482` | bus | 18.2 | 18.2 | +0.0 | 826 | 413 | 0 | 0 |
| (unnamed) | `bus-n9932746317` | bus | 26.1 | 26.1 | +0.0 | 574 | 287 | 0 | 0 |
| (unnamed) | `bus-n9992430694` | bus | 29.5 | 29.5 | +0.0 | 908 | 454 | 0 | 0 |
| (unnamed) | `bus-n9992430955` | bus | 18.5 | 18.5 | +0.0 | 1170 | 585 | 0 | 0 |
| 14 Shops Stop | `bus-n5338606117` | bus | 66.7 | 66.7 | +0.0 | 684 | 342 | 0 | 0 |
| AVM Rajeshwari | `bus-n3215471942` | bus | 50.7 | 50.7 | +0.0 | 678 | 339 | 0 | 0 |
| AVM Rajeshwari Thirumana Mandapam | `bus-n9734386075` | bus | 50.5 | 50.5 | +0.0 | 662 | 331 | 0 | 0 |
| Aadhi Nagar | `bus-n9402032629` | bus | 12.3 | 12.3 | +0.0 | 616 | 308 | 0 | 0 |
| Aalaiamman Koil | `bus-n571352244` | bus | 46.4 | 46.4 | +0.0 | 694 | 347 | 0 | 0 |
| Aalandur Metro | `bus-n304920824` | bus | 17.8 | 17.8 | +0.0 | 674 | 337 | 0 | 0 |
| Aalandur Metro | `bus-n9514055812` | bus | 19.4 | 19.4 | +0.0 | 720 | 360 | 0 | 0 |
| Abirami theatre bus stop | `bus-n6185888872` | bus | 38.6 | 38.6 | +0.0 | 518 | 259 | 0 | 0 |
| Accenture | `bus-n4402620444` | bus | 9.4 | 9.4 | +0.0 | 510 | 255 | 0 | 0 |
| Adayar Signal | `bus-n3215416374` | bus | 56.6 | 56.6 | +0.0 | 534 | 267 | 0 | 0 |
| Adyar | `bus-n5631301421` | bus | 54.0 | 54.0 | +0.0 | 622 | 311 | 0 | 0 |
| Adyar Depot | `bus-n2587520213` | bus | 64.3 | 64.3 | +0.0 | 828 | 414 | 0 | 0 |
| Adyar Depot | `bus-n2587530808` | bus | 64.7 | 64.7 | +0.0 | 822 | 411 | 0 | 0 |
| Adyar Depot | `bus-n3217004939` | bus | 63.7 | 63.7 | +0.0 | 788 | 394 | 0 | 0 |
| Adyar Signal | `bus-n3217004899` | bus | 57.0 | 57.0 | +0.0 | 572 | 286 | 0 | 0 |
| Ajanta | `bus-n312686129` | bus | 44.7 | 44.7 | +0.0 | 662 | 331 | 0 | 0 |
| Ajantha | `bus-n1015581126` | bus | 27.2 | 27.2 | +0.0 | 906 | 453 | 0 | 0 |
| Alamaram Bus Stop | `bus-n9676595400` | bus | 24.4 | 24.4 | +0.0 | 892 | 446 | 0 | 0 |
| Alwarpet | `bus-n301736149` | bus | 68.0 | 68.0 | +0.0 | 706 | 353 | 0 | 0 |
| Alwarthirunagar | `bus-n934859082` | bus | 32.5 | 32.5 | +0.0 | 862 | 431 | 0 | 0 |
| Ambattur Camp | `bus-n11953087600` | bus | 1.9 | 1.9 | +0.0 | 428 | 214 | 0 | 0 |
| Ambattur Industrial Estate Bus Stop | `bus-n7796477467` | bus | 9.8 | 9.8 | +0.0 | 410 | 205 | 0 | 0 |
| Ambattur Industrial Estate Bus Stop | `bus-n7796477468` | bus | 10.5 | 10.5 | +0.0 | 418 | 209 | 0 | 0 |
| Ambattur OT | `bus-n7796211336` | bus | 12.6 | 12.6 | +0.0 | 762 | 381 | 0 | 0 |
| Ambattur OT | `bus-n7843242892` | bus | 11.6 | 11.6 | +0.0 | 898 | 449 | 0 | 0 |
| Ambedkar Nagar | `bus-n3264840298` | bus | 20.8 | 20.8 | +0.0 | 308 | 154 | 0 | 0 |
| Ambedkar nagar | `bus-n11953087580` | bus | 8.3 | 8.3 | +0.0 | 1342 | 671 | 0 | 0 |
| Ambedkar nagar | `bus-n11953087581` | bus | 8.4 | 8.4 | +0.0 | 1340 | 670 | 0 | 0 |
| Amman Koil | `bus-n1015575816` | bus | 41.1 | 41.1 | +0.0 | 846 | 423 | 0 | 0 |
| Ampa Skywalk | `bus-n941583422` | bus | 30.2 | 30.2 | +0.0 | 1212 | 606 | 0 | 0 |
| Amudurmedu | `bus-n9865807385` | bus | 45.0 | 45.0 | +0.0 | 80 | 40 | 0 | 0 |
| Amudurmedu | `bus-n9865807392` | bus | 57.5 | 57.5 | +0.0 | 160 | 80 | 0 | 0 |
| Amutham | `bus-n9084570182` | bus | 23.2 | 23.2 | +0.0 | 872 | 436 | 0 | 0 |
| Anakaputhur Ambedhkar Silai | `bus-n9331603402` | bus | 8.0 | 8.0 | +0.0 | 872 | 436 | 0 | 0 |
| Anakaputhur Amman Temple | `bus-n11197039986` | bus | 7.2 | 7.2 | +0.0 | 998 | 499 | 0 | 0 |
| Anakaputhur Arunmathi Arch | `bus-n9331471612` | bus | 5.6 | 5.6 | +0.0 | 928 | 464 | 0 | 0 |
| Anakaputhur High School | `bus-n9331504032` | bus | 7.6 | 7.6 | +0.0 | 974 | 487 | 0 | 0 |
| Anand Theater | `bus-n9920370157` | bus | 19.8 | 19.8 | +0.0 | 606 | 303 | 0 | 0 |
| Andhra Mahila Sabha | `bus-n3215417205` | bus | 42.6 | 42.6 | +0.0 | 244 | 122 | 0 | 0 |
| Andhra Mahila Sabha | `bus-n3217004886` | bus | 47.3 | 47.3 | +0.0 | 258 | 129 | 0 | 0 |
| Anna Arch | `bus-n5336303647` | bus | 18.3 | 18.3 | +0.0 | 754 | 377 | 0 | 0 |
| Anna Arch | `bus-n7843267874` | bus | 20.2 | 20.2 | +0.0 | 840 | 420 | 0 | 0 |
| Anna Nagar Roundtana | `bus-n5338612406` | bus | 57.4 | 57.4 | +0.0 | 672 | 336 | 0 | 0 |
| Anna Nagar Roundtana | `bus-n9894539902` | bus | 56.9 | 56.9 | +0.0 | 686 | 343 | 0 | 0 |
| Anna Nagar Tower Station | `bus-n5338656232` | bus | 66.8 | 66.8 | +0.0 | 530 | 265 | 0 | 0 |
| Anna Nagar Tower Station | `bus-n5338658745` | bus | 67.3 | 67.3 | +0.0 | 532 | 266 | 0 | 0 |
| Anna Nagar West | `bus-n7796591115` | bus | 63.5 | 63.5 | +0.0 | 888 | 444 | 0 | 0 |
| Anna Peripheral Hospital Stop | `bus-n5336311486` | bus | 61.8 | 61.8 | +0.0 | 612 | 306 | 0 | 0 |
| Anna Peripheral Hospital Stop | `bus-n5338602064` | bus | 61.3 | 61.3 | +0.0 | 626 | 313 | 0 | 0 |
| Anna University | `bus-n3263017226` | bus | 81.1 | 81.1 | +0.0 | 74 | 37 | 0 | 0 |
| Annanagar | `bus-n10291068730` | bus | 53.9 | 53.9 | +0.0 | 964 | 482 | 0 | 0 |
| Annanagar | `bus-n10291068731` | bus | 51.8 | 51.8 | +0.0 | 930 | 465 | 0 | 0 |
| Arasamaram Bus Stop | `bus-n1015570222` | bus | 8.1 | 8.1 | +0.0 | 1034 | 517 | 0 | 0 |
| Aringar Anna Arch | `bus-n5336301540` | bus | 22.5 | 22.5 | +0.0 | 764 | 382 | 0 | 0 |
| Arsasi Mandi | `bus-n1453592060` | bus | 19.2 | 19.2 | +0.0 | 998 | 499 | 0 | 0 |
| Ascendas IT park | `bus-n7412932332` | bus | 8.6 | 8.6 | +0.0 | 280 | 140 | 0 | 0 |
| Ashok Pillar | `bus-n1024560151` | bus | 40.1 | 40.1 | +0.0 | 912 | 456 | 0 | 0 |
| Ashok Pillar | `bus-n1024562407` | bus | 54.6 | 54.6 | +0.0 | 832 | 416 | 0 | 0 |
| Ashok Pillar | `bus-n9412862313` | bus | 53.3 | 53.3 | +0.0 | 826 | 413 | 0 | 0 |
| Ashok Pillar (Towards K.K Nagar & Porur) | `bus-n1024558013` | bus | 36.0 | 36.0 | +0.0 | 960 | 480 | 0 | 0 |
| Ashoknagar Moffussil | `bus-n5631301108` | bus | 37.3 | 37.3 | +0.0 | 916 | 458 | 0 | 0 |
| Avadi Market | `bus-n1185703062` | bus | 11.1 | 11.1 | +0.0 | 884 | 442 | 0 | 0 |
| Avadi Mosque | `bus-n11195612555` | bus | 12.4 | 12.4 | +0.0 | 888 | 444 | 0 | 0 |
| Avichi bus stop | `bus-n595735860` | bus | 27.5 | 27.5 | +0.0 | 896 | 448 | 0 | 0 |
| Avvaai Illam | `bus-n3377597538` | bus | 51.3 | 51.3 | +0.0 | 452 | 226 | 0 | 0 |
| Axis bank | `bus-n310592291` | bus | 11.9 | 11.9 | +0.0 | 894 | 447 | 0 | 0 |
| Ayathur Chathiram | `bus-n10237564020` | bus | 64.2 | 64.2 | +0.0 | 318 | 159 | 0 | 0 |
| Ayathur Chathiram | `bus-n10237564021` | bus | 64.2 | 64.2 | +0.0 | 318 | 159 | 0 | 0 |
| Ayurveda Ashramam | `bus-n12147208813` | bus | 10.5 | 10.5 | +0.0 | 210 | 105 | 0 | 0 |
| Ayyapan Koil | `bus-n1015575361` | bus | 35.6 | 35.6 | +0.0 | 928 | 464 | 0 | 0 |
| Ayyappan Kovil | `bus-n5338614518` | bus | 57.9 | 57.9 | +0.0 | 656 | 328 | 0 | 0 |
| Ayyappan Kovil | `bus-n5338616524` | bus | 63.7 | 63.7 | +0.0 | 540 | 270 | 0 | 0 |
| BSNL | `bus-n11959593357` | bus | 34.6 | 34.6 | +0.0 | 920 | 460 | 0 | 0 |
| BSNL Office | `bus-n2587530809` | bus | 65.4 | 65.4 | +0.0 | 814 | 407 | 0 | 0 |
| Baby Nagar | `bus-n3298619178` | bus | 27.7 | 27.7 | +0.0 | 1024 | 512 | 0 | 0 |
| Baby Nagar | `bus-n9849200501` | bus | 27.4 | 27.4 | +0.0 | 1038 | 519 | 0 | 0 |
| Baby Nagar | `bus-n9849253327` | bus | 28.2 | 28.2 | +0.0 | 916 | 458 | 0 | 0 |
| Baby nagar | `bus-n13439108501` | bus | 27.9 | 27.9 | +0.0 | 1024 | 512 | 0 | 0 |
| Balaiah Garden | `bus-n310593525` | bus | 18.2 | 18.2 | +0.0 | 980 | 490 | 0 | 0 |
| Balaiah Garden | `bus-n9412787725` | bus | 17.2 | 17.2 | +0.0 | 990 | 495 | 0 | 0 |
| Balaji Dental College | `bus-n9400398378` | bus | 4.6 | 4.6 | +0.0 | 568 | 284 | 0 | 0 |
| Balaji Dental College | `bus-n9402008111` | bus | 5.2 | 5.2 | +0.0 | 582 | 291 | 0 | 0 |
| Balaji Nagar | `bus-n9400398381` | bus | 4.5 | 4.5 | +0.0 | 618 | 309 | 0 | 0 |
| Banyan Tree | `bus-n334713155` | bus | 59.7 | 59.7 | +0.0 | 258 | 129 | 0 | 0 |
| Barathiyar Nagar | `bus-n9853561301` | bus | 5.0 | 5.0 | +0.0 | 516 | 258 | 0 | 0 |
| Barathiyar Nagar | `bus-n9853561302` | bus | 4.9 | 4.9 | +0.0 | 530 | 265 | 0 | 0 |
| Bazullah road | `bus-n4763208285` | bus | 49.1 | 49.1 | +0.0 | 790 | 395 | 0 | 0 |
| Beach Station | `bus-n10102275912` | bus | 10.4 | 10.4 | +0.0 | 518 | 259 | 0 | 0 |
| Beach Station | `bus-n2486226653` | bus | 10.8 | 10.8 | +0.0 | 480 | 240 | 0 | 0 |
| Besant Nagar | `bus-n417750654` | bus | 58.1 | 58.1 | +0.0 | 678 | 339 | 0 | 0 |
| Bhajan Koil | `bus-n3264835785` | bus | 29.3 | 29.3 | +0.0 | 382 | 191 | 0 | 0 |
| Bharathi Nagar | `bus-n4358666333` | bus | 17.6 | 17.6 | +0.0 | 852 | 426 | 0 | 0 |
| Bharathi Nagar | `bus-n5631301114` | bus | 17.2 | 17.2 | +0.0 | 848 | 424 | 0 | 0 |
| Bharathi Nagar Bus Stop | `bus-n4639687854` | bus | 17.0 | 17.0 | +0.0 | 998 | 499 | 0 | 0 |
| Bharathy Nagar | `bus-n9849246448` | bus | 14.3 | 14.3 | +0.0 | 842 | 421 | 0 | 0 |
| Binny Mills | `bus-n3216970916` | bus | 12.5 | 12.5 | +0.0 | 688 | 344 | 0 | 0 |
| Binny Mills | `bus-n5631301103` | bus | 14.8 | 14.8 | +0.0 | 674 | 337 | 0 | 0 |
| Birla planetarium / CLRI | `bus-n7412932331` | bus | 56.8 | 56.8 | +0.0 | 162 | 81 | 0 | 0 |
| Blue Star | `bus-n5338617221` | bus | 63.6 | 63.6 | +0.0 | 550 | 275 | 0 | 0 |
| Brick Kiln | `bus-n3215508149` | bus | 9.7 | 9.7 | +0.0 | 720 | 360 | 0 | 0 |
| Brittania bus stop | `bus-n8976358611` | bus | 7.4 | 7.4 | +0.0 | 918 | 459 | 0 | 0 |
| Buhari Hotel Bus Stop | `bus-n5332423915` | bus | 22.7 | 22.7 | +0.0 | 978 | 489 | 0 | 0 |
| Bus Stop | `bus-n12458756398` | bus | 8.5 | 8.5 | +0.0 | 496 | 248 | 0 | 0 |
| Bus Stop | `bus-n12512509201` | bus | 21.6 | 21.6 | +0.0 | 574 | 287 | 0 | 0 |
| Bus Stop | `bus-n6057945756` | bus | 77.2 | 77.2 | +0.0 | 500 | 250 | 0 | 0 |
| Bus Stop | `bus-n6518468529` | bus | 62.5 | 62.5 | +0.0 | 976 | 488 | 0 | 0 |
| Bus stop | `bus-n7255754030` | bus | 39.2 | 39.2 | +0.0 | 800 | 400 | 0 | 0 |
| Bus stop 2 | `bus-n12076683371` | bus | 58.1 | 58.1 | +0.0 | 62 | 31 | 0 | 0 |
| Butt Road | `bus-n3264719879` | bus | 29.5 | 29.5 | +0.0 | 644 | 322 | 0 | 0 |
| Butt Road | `bus-n3264883462` | bus | 26.5 | 26.5 | +0.0 | 724 | 362 | 0 | 0 |
| Butt Road | `bus-n391823888` | bus | 28.6 | 28.6 | +0.0 | 664 | 332 | 0 | 0 |
| C.I.T. Colony | `bus-n1685049528` | bus | 55.4 | 55.4 | +0.0 | 690 | 345 | 0 | 0 |
| C.I.T. Colony | `bus-n1685049537` | bus | 57.1 | 57.1 | +0.0 | 648 | 324 | 0 | 0 |
| CMBT | `bus-n401880999` | bus | 27.8 | 27.8 | +0.0 | 618 | 309 | 0 | 0 |
| CPWD Quarters Bus Stop | `bus-n5320093328` | bus | 39.1 | 39.1 | +0.0 | 654 | 327 | 0 | 0 |
| CPWD Quarters Bus Stop | `bus-n5400381038` | bus | 39.2 | 39.2 | +0.0 | 618 | 309 | 0 | 0 |
| CSI Church Bus Stop | `bus-n2739927426` | bus | 19.3 | 19.3 | +0.0 | 734 | 367 | 0 | 0 |
| Camp Road | `bus-n3016127769` | bus | 14.1 | 14.1 | +0.0 | 922 | 461 | 0 | 0 |
| Camp Road | `bus-n3016129434` | bus | 15.3 | 15.3 | +0.0 | 942 | 471 | 0 | 0 |
| Campus cafe | `bus-n5632367707` | bus | 51.1 | 51.1 | +0.0 | 94 | 47 | 0 | 0 |
| Canara Bank Bus Stop | `bus-n7796477442` | bus | 4.9 | 4.9 | +0.0 | 736 | 368 | 0 | 0 |
| Canara Bank Bus Stop | `bus-n7796477443` | bus | 5.8 | 5.8 | +0.0 | 652 | 326 | 0 | 0 |
| Cement Road | `bus-n9514055813` | bus | 15.6 | 15.6 | +0.0 | 358 | 179 | 0 | 0 |
| Chataram Bus Stop | `bus-n1069492323` | bus | 7.9 | 7.9 | +0.0 | 732 | 366 | 0 | 0 |
| Chellammal College | `bus-n9514055815` | bus | 39.3 | 39.3 | +0.0 | 178 | 89 | 0 | 0 |
| Chennai Central Railway Station | `bus-n2486226649` | bus | 11.4 | 11.4 | +0.0 | 598 | 299 | 0 | 0 |
| Chetpet | `bus-n3215500283` | bus | 45.9 | 45.9 | +0.0 | 658 | 329 | 0 | 0 |
| Chetpet | `bus-n3216985475` | bus | 42.4 | 42.4 | +0.0 | 618 | 309 | 0 | 0 |
| Chetpet | `bus-n415913904` | bus | 44.7 | 44.7 | +0.0 | 640 | 320 | 0 | 0 |
| Chidambaram Stores | `bus-n278747097` | bus | 20.4 | 20.4 | +0.0 | 912 | 456 | 0 | 0 |
| Chikkarayapuram | `bus-n9858314115` | bus | 10.7 | 10.7 | +0.0 | 56 | 28 | 0 | 0 |
| Chikkarayapuram | `bus-n9859637814` | bus | 10.0 | 10.0 | +0.0 | 80 | 40 | 0 | 0 |
| Chinmaya Nagar | `bus-n401880679` | bus | 17.3 | 17.3 | +0.0 | 658 | 329 | 0 | 0 |
| Chinna Neelankarai | `bus-n3247406935` | bus | 48.7 | 48.7 | +0.0 | 550 | 275 | 0 | 0 |
| Chinna Neelankarai | `bus-n3262970161` | bus | 45.6 | 45.6 | +0.0 | 574 | 287 | 0 | 0 |
| Chintadripet | `bus-n2241832803` | bus | 16.5 | 16.5 | +0.0 | 666 | 333 | 0 | 0 |
| Chintadripet | `bus-n966556116` | bus | 16.6 | 16.6 | +0.0 | 662 | 331 | 0 | 0 |
| Chola Hotel | `bus-n3215494190` | bus | 50.5 | 50.5 | +0.0 | 728 | 364 | 0 | 0 |
| Chola Hotel | `bus-n3216995856` | bus | 50.0 | 50.0 | +0.0 | 736 | 368 | 0 | 0 |
| Chola Sheraton | `bus-n301736903` | bus | 50.0 | 50.0 | +0.0 | 732 | 366 | 0 | 0 |
| Chola Sheraton | `bus-n355515114` | bus | 50.0 | 50.0 | +0.0 | 736 | 368 | 0 | 0 |
| Choolaimedu | `bus-n7869100704` | bus | 40.0 | 40.0 | +0.0 | 780 | 390 | 0 | 0 |
| Choolaimedu | `bus-n7869148874` | bus | 39.1 | 39.1 | +0.0 | 798 | 399 | 0 | 0 |
| Christ King Covent | `bus-n3016141194` | bus | 14.2 | 14.2 | +0.0 | 618 | 309 | 0 | 0 |
| Church | `bus-n10235135128` | bus | 46.2 | 46.2 | +0.0 | 480 | 240 | 0 | 0 |
| Church | `bus-n10235135129` | bus | 45.8 | 45.8 | +0.0 | 476 | 238 | 0 | 0 |
| Clive Battery | `bus-n2486226656` | bus | 11.6 | 11.6 | +0.0 | 550 | 275 | 0 | 0 |
| Collector Nagar | `bus-n5394814347` | bus | 29.9 | 29.9 | +0.0 | 982 | 491 | 0 | 0 |
| Collector Nagar | `bus-n5394822729` | bus | 25.5 | 25.5 | +0.0 | 1004 | 502 | 0 | 0 |
| College Road | `bus-n3216990971` | bus | 50.2 | 50.2 | +0.0 | 530 | 265 | 0 | 0 |
| Commissioner Office | `bus-n2482075364` | bus | 22.5 | 22.5 | +0.0 | 818 | 409 | 0 | 0 |
| Commissioner Office | `bus-n303695784` | bus | 22.8 | 22.8 | +0.0 | 832 | 416 | 0 | 0 |
| Convent Bus Stop | `bus-n3016141192` | bus | 11.9 | 11.9 | +0.0 | 722 | 361 | 0 | 0 |
| DMS | `bus-n308301022` | bus | 44.6 | 44.6 | +0.0 | 646 | 323 | 0 | 0 |
| DMS | `bus-n365279752` | bus | 42.2 | 42.2 | +0.0 | 644 | 322 | 0 | 0 |
| DPI | `bus-n1001424410` | bus | 48.5 | 48.5 | +0.0 | 334 | 167 | 0 | 0 |
| DPI | `bus-n366855005` | bus | 46.4 | 46.4 | +0.0 | 332 | 166 | 0 | 0 |
| DRJ Hospital Bus stop | `bus-n5624538882` | bus | 12.4 | 12.4 | +0.0 | 952 | 476 | 0 | 0 |
| Dams Road | `bus-n309185794` | bus | 8.6 | 8.6 | +0.0 | 1146 | 573 | 0 | 0 |
| Devanathan Street | `bus-n418116039` | bus | 53.3 | 53.3 | +0.0 | 840 | 420 | 0 | 0 |
| Dhandeeswaram | `bus-n11959583808` | bus | 17.7 | 17.7 | +0.0 | 892 | 446 | 0 | 0 |
| Dhandeeswaram | `bus-n9370267242` | bus | 17.5 | 17.5 | +0.0 | 880 | 440 | 0 | 0 |
| Doraiswamy Road | `bus-n4417314190` | bus | 31.9 | 31.9 | +0.0 | 678 | 339 | 0 | 0 |
| Dunlop | `bus-n7869100700` | bus | 8.2 | 8.2 | +0.0 | 658 | 329 | 0 | 0 |
| Dunlop | `bus-n7869208199` | bus | 9.5 | 9.5 | +0.0 | 692 | 346 | 0 | 0 |
| ESIC | `bus-n1024570438` | bus | 47.9 | 47.9 | +0.0 | 818 | 409 | 0 | 0 |
| Eachangadu Junction | `bus-n2039504299` | bus | 4.6 | 4.6 | +0.0 | 654 | 327 | 0 | 0 |
| Eachankadu junction | `bus-n2039504294` | bus | 4.7 | 4.7 | +0.0 | 688 | 344 | 0 | 0 |
| East Tambaram | `bus-n3016144952` | bus | 18.6 | 18.6 | +0.0 | 398 | 199 | 0 | 0 |
| East Tambaram | `bus-n3016144953` | bus | 18.3 | 18.3 | +0.0 | 404 | 202 | 0 | 0 |
| Egmore Court | `bus-n2482075369` | bus | 18.6 | 18.6 | +0.0 | 980 | 490 | 0 | 0 |
| Egmore Court | `bus-n303695785` | bus | 22.2 | 22.2 | +0.0 | 918 | 459 | 0 | 0 |
| Egmore Station | `bus-n304921944` | bus | 19.6 | 19.6 | +0.0 | 672 | 336 | 0 | 0 |
| Egmore Station | `bus-n355550113` | bus | 19.4 | 19.4 | +0.0 | 630 | 315 | 0 | 0 |
| Ekkattuthangal | `bus-n5227454884` | bus | 18.7 | 18.7 | +0.0 | 804 | 402 | 0 | 0 |
| Ekkattuthangal | `bus-n5355818030` | bus | 18.9 | 18.9 | +0.0 | 836 | 418 | 0 | 0 |
| Elango Nagar | `bus-n595714972` | bus | 13.8 | 13.8 | +0.0 | 1030 | 515 | 0 | 0 |
| Eldams Road | `bus-n301736148` | bus | 50.6 | 50.6 | +0.0 | 720 | 360 | 0 | 0 |
| Erikkarai | `bus-n11959665381` | bus | 4.4 | 4.4 | +0.0 | 816 | 408 | 0 | 0 |
| Erikkarai | `bus-n9554102404` | bus | 13.9 | 13.9 | +0.0 | 820 | 410 | 0 | 0 |
| Erikkarai | `bus-n9554162872` | bus | 14.0 | 14.0 | +0.0 | 816 | 408 | 0 | 0 |
| Erumaiyur | `bus-n9858405398` | bus | 36.2 | 36.2 | +0.0 | 94 | 47 | 0 | 0 |
| Erumaiyur | `bus-n9859553235` | bus | 41.0 | 41.0 | +0.0 | 78 | 39 | 0 | 0 |
| Ethiraj College | `bus-n1001424417` | bus | 39.6 | 39.6 | +0.0 | 510 | 255 | 0 | 0 |
| Ethiraj College | `bus-n1001424418` | bus | 38.7 | 38.7 | +0.0 | 512 | 256 | 0 | 0 |
| Five Furlong Road | `bus-n2157590801` | bus | 19.6 | 19.6 | +0.0 | 460 | 230 | 0 | 0 |
| Five Furlong Road | `bus-n5631301424` | bus | 20.0 | 20.0 | +0.0 | 450 | 225 | 0 | 0 |
| Five Furlong Road | `bus-n9370267244` | bus | 18.9 | 18.9 | +0.0 | 466 | 233 | 0 | 0 |
| Flower Bazaar | `bus-n9504474776` | bus | 4.3 | 4.3 | +0.0 | 788 | 394 | 0 | 0 |
| G. H. | `bus-n3264831529` | bus | 3.3 | 3.3 | +0.0 | 850 | 425 | 0 | 0 |
| G. H. | `bus-n3264860906` | bus | 3.1 | 3.1 | +0.0 | 842 | 421 | 0 | 0 |
| GN Chetty Road | `bus-n9554147562` | bus | 40.3 | 40.3 | +0.0 | 670 | 335 | 0 | 0 |
| Gandhi Mandapam | `bus-n3263003853` | bus | 72.1 | 72.1 | +0.0 | 122 | 61 | 0 | 0 |
| Gandhi Nagar | `bus-n4640168129` | bus | 18.3 | 18.3 | +0.0 | 864 | 432 | 0 | 0 |
| Gandhi Road | `bus-n9370267243` | bus | 22.4 | 22.4 | +0.0 | 732 | 366 | 0 | 0 |
| Gandhi park bus stop | `bus-n4910251723` | bus | 17.3 | 17.3 | +0.0 | 452 | 226 | 0 | 0 |
| Gandhinagar | `bus-n312031432` | bus | 56.7 | 56.7 | +0.0 | 466 | 233 | 0 | 0 |
| Gandhinagar | `bus-n3262996627` | bus | 56.0 | 56.0 | +0.0 | 596 | 298 | 0 | 0 |
| Ganesh Nagar | `bus-n9916421668` | bus | 12.0 | 12.0 | +0.0 | 818 | 409 | 0 | 0 |
| Gangai Amman Koil | `bus-n11195612540` | bus | 4.9 | 4.9 | +0.0 | 1016 | 508 | 0 | 0 |
| Gemini | `bus-n3215497034` | bus | 45.2 | 45.2 | +0.0 | 722 | 361 | 0 | 0 |
| Gemini | `bus-n3216995418` | bus | 43.9 | 43.9 | +0.0 | 724 | 362 | 0 | 0 |
| General Hospital | `bus-n2482072866` | bus | 13.6 | 13.6 | +0.0 | 660 | 330 | 0 | 0 |
| General Hospital | `bus-n2482072867` | bus | 13.4 | 13.4 | +0.0 | 658 | 329 | 0 | 0 |
| General Hospital | `bus-n2482072870` | bus | 13.5 | 13.5 | +0.0 | 652 | 326 | 0 | 0 |
| General Hospital | `bus-n303284240` | bus | 12.9 | 12.9 | +0.0 | 652 | 326 | 0 | 0 |
| General Hospital (Central) | `bus-n2482072873` | bus | 14.3 | 14.3 | +0.0 | 658 | 329 | 0 | 0 |
| General Post Office | `bus-n10102264735` | bus | 11.2 | 11.2 | +0.0 | 588 | 294 | 0 | 0 |
| Gerugambakkam High School | `bus-n11197039985` | bus | 5.4 | 5.4 | +0.0 | 934 | 467 | 0 | 0 |
| Globus | `bus-n4407799419` | bus | 46.3 | 46.3 | +0.0 | 682 | 341 | 0 | 0 |
| Golden Flats | `bus-n7869100702` | bus | 25.3 | 25.3 | +0.0 | 918 | 459 | 0 | 0 |
| Govardanagiri | `bus-n11195610936` | bus | 27.9 | 27.9 | +0.0 | 480 | 240 | 0 | 0 |
| Govardanagiri | `bus-n11195612552` | bus | 20.3 | 20.3 | +0.0 | 866 | 433 | 0 | 0 |
| Gowdia Mutt Road | `bus-n1311558794` | bus | 30.9 | 30.9 | +0.0 | 680 | 340 | 0 | 0 |
| Gowrivakkam | `bus-n9400398345` | bus | 18.3 | 18.3 | +0.0 | 482 | 241 | 0 | 0 |
| Gowrivakkan | `bus-n9402032624` | bus | 18.6 | 18.6 | +0.0 | 494 | 247 | 0 | 0 |
| Guindy | `bus-n1007625852` | bus | 20.5 | 20.5 | +0.0 | 370 | 185 | 0 | 0 |
| Guindy | `bus-n2241055785` | bus | 28.4 | 28.4 | +0.0 | 218 | 109 | 0 | 0 |
| Guindy | `bus-n256039818` | bus | 36.5 | 36.5 | +0.0 | 570 | 285 | 0 | 0 |
| Guindy | `bus-n3264712469` | bus | 18.3 | 18.3 | +0.0 | 416 | 208 | 0 | 0 |
| Guindy | `bus-n5631301427` | bus | 36.4 | 36.4 | +0.0 | 566 | 283 | 0 | 0 |
| Guindy Race Course | `bus-n9554140669` | bus | 64.8 | 64.8 | +0.0 | 108 | 54 | 0 | 0 |
| Guindy Railway Station | `bus-n9920341495` | bus | 45.3 | 45.3 | +0.0 | 446 | 223 | 0 | 0 |
| Guindy Station | `bus-n300316947` | bus | 45.0 | 45.0 | +0.0 | 440 | 220 | 0 | 0 |
| Guru Nanak | `bus-n11959599075` | bus | 13.0 | 13.0 | +0.0 | 554 | 277 | 0 | 0 |
| Guru Nanak College | `bus-n313159416` | bus | 11.6 | 11.6 | +0.0 | 550 | 275 | 0 | 0 |
| Guru Nanak College | `bus-n5631301118` | bus | 12.3 | 12.3 | +0.0 | 520 | 260 | 0 | 0 |
| Haddows Road | `bus-n3216991399` | bus | 60.9 | 60.9 | +0.0 | 338 | 169 | 0 | 0 |
| Halcyon Technologies | `bus-n3263015762` | bus | 31.1 | 31.1 | +0.0 | 758 | 379 | 0 | 0 |
| Halda | `bus-n9554156480` | bus | 48.0 | 48.0 | +0.0 | 246 | 123 | 0 | 0 |
| High School | `bus-n9400398372` | bus | 21.4 | 21.4 | +0.0 | 756 | 378 | 0 | 0 |
| High School | `bus-n9402008115` | bus | 21.3 | 21.3 | +0.0 | 750 | 375 | 0 | 0 |
| Hindu Colony | `bus-n278746364` | bus | 21.7 | 21.7 | +0.0 | 1078 | 539 | 0 | 0 |
| Holy Angels Convent | `bus-n3725571283` | bus | 56.1 | 56.1 | +0.0 | 684 | 342 | 0 | 0 |
| ICF | `bus-n5338600702` | bus | 40.0 | 40.0 | +0.0 | 410 | 205 | 0 | 0 |
| IGP | `bus-n7412854052` | bus | 3.5 | 3.5 | +0.0 | 634 | 317 | 0 | 0 |
| IIT Gate Bus Stop | `bus-n5631301422` | bus | 43.6 | 43.6 | +0.0 | 266 | 133 | 0 | 0 |
| IIT/CLRI | `bus-n310100943` | bus | 52.4 | 52.4 | +0.0 | 210 | 105 | 0 | 0 |
| IIT/CLRI | `bus-n325191941` | bus | 48.5 | 48.5 | +0.0 | 206 | 103 | 0 | 0 |
| ITC | `bus-n12458688668` | bus | 7.7 | 7.7 | +0.0 | 594 | 297 | 0 | 0 |
| ITC Bus Stop | `bus-n12458713956` | bus | 9.0 | 9.0 | +0.0 | 818 | 409 | 0 | 0 |
| ITC bus Stop | `bus-n12458713955` | bus | 8.7 | 8.7 | +0.0 | 782 | 391 | 0 | 0 |
| Ice House stop | `bus-n356274121` | bus | 21.2 | 21.2 | +0.0 | 566 | 283 | 0 | 0 |
| Ilankali amman koil | `bus-n12188084882` | bus | 15.5 | 15.5 | +0.0 | 1046 | 523 | 0 | 0 |
| Ilankali amman koil | `bus-n12188084883` | bus | 15.2 | 15.2 | +0.0 | 1038 | 519 | 0 | 0 |
| Income Tax Offrice | `bus-n3216991543` | bus | 44.4 | 44.4 | +0.0 | 744 | 372 | 0 | 0 |
| Independence Day Park | `bus-n3605047768` | bus | 23.6 | 23.6 | +0.0 | 940 | 470 | 0 | 0 |
| Independence Day Park | `bus-n9524652864` | bus | 22.6 | 22.6 | +0.0 | 940 | 470 | 0 | 0 |
| Indira Nagar | `bus-n7577454519` | bus | 9.3 | 9.3 | +0.0 | 712 | 356 | 0 | 0 |
| Indira Nagar | `bus-n7577454520` | bus | 9.6 | 9.6 | +0.0 | 706 | 353 | 0 | 0 |
| Injambakkam | `bus-n3247419936` | bus | 27.6 | 27.6 | +0.0 | 550 | 275 | 0 | 0 |
| Injambakkam | `bus-n3247422104` | bus | 28.2 | 28.2 | +0.0 | 554 | 277 | 0 | 0 |
| Island Grounds | `bus-n10536304466` | bus | 38.6 | 38.6 | +0.0 | 202 | 101 | 0 | 0 |
| Island Grounds | `bus-n10536304467` | bus | 39.8 | 39.8 | +0.0 | 196 | 98 | 0 | 0 |
| Iyankulam | `bus-n11195612551` | bus | 18.9 | 18.9 | +0.0 | 698 | 349 | 0 | 0 |
| JB Estate | `bus-n11195612554` | bus | 12.1 | 12.1 | +0.0 | 846 | 423 | 0 | 0 |
| JK Mahal | `bus-n9849133813` | bus | 21.7 | 21.7 | +0.0 | 1098 | 549 | 0 | 0 |
| Jai Gopal Garodia School | `bus-n9524625506` | bus | 17.5 | 17.5 | +0.0 | 798 | 399 | 0 | 0 |
| Jai Nagar Park | `bus-n5400380243` | bus | 22.4 | 22.4 | +0.0 | 732 | 366 | 0 | 0 |
| Jamalia | `bus-n3215525045` | bus | 25.1 | 25.1 | +0.0 | 894 | 447 | 0 | 0 |
| Jamalia | `bus-n3216958497` | bus | 24.4 | 24.4 | +0.0 | 802 | 401 | 0 | 0 |
| Jawaharlal Nehru Road | `bus-n11959617427` | bus | 35.7 | 35.7 | +0.0 | 1004 | 502 | 0 | 0 |
| Jayanagar Bus Stop | `bus-n373156197` | bus | 31.2 | 31.2 | +0.0 | 878 | 439 | 0 | 0 |
| Jayanthi Theatre | `bus-n3217006341` | bus | 35.4 | 35.4 | +0.0 | 864 | 432 | 0 | 0 |
| Jayanti | `bus-n317827746` | bus | 35.8 | 35.8 | +0.0 | 844 | 422 | 0 | 0 |
| Jayanti | `bus-n317827781` | bus | 35.9 | 35.9 | +0.0 | 852 | 426 | 0 | 0 |
| Jayanti | `bus-n5486341834` | bus | 34.7 | 34.7 | +0.0 | 808 | 404 | 0 | 0 |
| Jayanti | `bus-n5631301116` | bus | 36.0 | 36.0 | +0.0 | 856 | 428 | 0 | 0 |
| Jayanti | `bus-n5631301117` | bus | 35.5 | 35.5 | +0.0 | 844 | 422 | 0 | 0 |
| Jeyachandran | `bus-n9400398353` | bus | 16.5 | 16.5 | +0.0 | 802 | 401 | 0 | 0 |
| Jeyachandran stores | `bus-n9402032617` | bus | 19.2 | 19.2 | +0.0 | 804 | 402 | 0 | 0 |
| K4 Police Station | `bus-n2394698615` | bus | 65.4 | 65.4 | +0.0 | 602 | 301 | 0 | 0 |
| KK Nagar West MTC Terminus | `bus-n389964617` | bus | 27.3 | 27.3 | +0.0 | 812 | 406 | 0 | 0 |
| KMC | `bus-n3215509332` | bus | 52.4 | 52.4 | +0.0 | 550 | 275 | 0 | 0 |
| KMC | `bus-n3216990390` | bus | 27.6 | 27.6 | +0.0 | 652 | 326 | 0 | 0 |
| Kaiveli | `bus-n1949567462` | bus | 10.6 | 10.6 | +0.0 | 490 | 245 | 0 | 0 |
| Kaiveli | `bus-n1949567464` | bus | 10.9 | 10.9 | +0.0 | 476 | 238 | 0 | 0 |
| Kaiveli | `bus-n310593794` | bus | 10.2 | 10.2 | +0.0 | 452 | 226 | 0 | 0 |
| Kalaimagal Nagar | `bus-n5228340704` | bus | 20.0 | 20.0 | +0.0 | 790 | 395 | 0 | 0 |
| Kalaimagal Nagar | `bus-n5228342635` | bus | 18.5 | 18.5 | +0.0 | 822 | 411 | 0 | 0 |
| Kallarai | `bus-n3264830986` | bus | 11.3 | 11.3 | +0.0 | 746 | 373 | 0 | 0 |
| Kallarai | `bus-n3264861262` | bus | 11.1 | 11.1 | +0.0 | 738 | 369 | 0 | 0 |
| Kallikuppam | `bus-n12202926833` | bus | 12.1 | 12.1 | +0.0 | 962 | 481 | 0 | 0 |
| Kallikuppam | `bus-n12202926834` | bus | 12.2 | 12.2 | +0.0 | 920 | 460 | 0 | 0 |
| Kallikuppam koil | `bus-n12202926835` | bus | 11.5 | 11.5 | +0.0 | 802 | 401 | 0 | 0 |
| Kallukadai Stop | `bus-n5338598421` | bus | 15.7 | 15.7 | +0.0 | 676 | 338 | 0 | 0 |
| Kalpana Hotel Stop | `bus-n5336393773` | bus | 13.4 | 13.4 | +0.0 | 686 | 343 | 0 | 0 |
| Kalyani Hospital | `bus-n9734424821` | bus | 32.5 | 32.5 | +0.0 | 720 | 360 | 0 | 0 |
| Kamarajapuram | `bus-n5090924222` | bus | 15.4 | 15.4 | +0.0 | 960 | 480 | 0 | 0 |
| Kamarajapuram | `bus-n614009832` | bus | 14.2 | 14.2 | +0.0 | 946 | 473 | 0 | 0 |
| Kamatchi Memorial Hospital | `bus-n9400398379` | bus | 5.8 | 5.8 | +0.0 | 380 | 190 | 0 | 0 |
| Kamatchi Memorial Hospital | `bus-n9402008109` | bus | 7.6 | 7.6 | +0.0 | 394 | 197 | 0 | 0 |
| Kanathur | `bus-n3258057379` | bus | 11.2 | 11.2 | +0.0 | 356 | 178 | 0 | 0 |
| Kandanchavadi | `bus-n1453592062` | bus | 7.8 | 7.8 | +0.0 | 744 | 372 | 0 | 0 |
| Kandanchavadi | `bus-n1457114931` | bus | 5.0 | 5.0 | +0.0 | 760 | 380 | 0 | 0 |
| Kandasamy College | `bus-n5338606922` | bus | 62.6 | 62.6 | +0.0 | 716 | 358 | 0 | 0 |
| Kandaswamy College | `bus-n12169834258` | bus | 61.9 | 61.9 | +0.0 | 704 | 352 | 0 | 0 |
| Kandaswamy College | `bus-n12169834259` | bus | 61.4 | 61.4 | +0.0 | 684 | 342 | 0 | 0 |
| Kandhasamy College | `bus-n5336309421` | bus | 60.3 | 60.3 | +0.0 | 680 | 340 | 0 | 0 |
| Kannagi Statue | `bus-n357233537` | bus | 20.1 | 20.1 | +0.0 | 556 | 278 | 0 | 0 |
| Kannagi Statue | `bus-n357233543` | bus | 21.0 | 21.0 | +0.0 | 514 | 257 | 0 | 0 |
| Kannigapuram | `bus-n11195612556` | bus | 5.3 | 5.3 | +0.0 | 1010 | 505 | 0 | 0 |
| Kannigapuram | `bus-n11195612557` | bus | 5.6 | 5.6 | +0.0 | 1002 | 501 | 0 | 0 |
| Kanthanchavadi | `bus-n10016012917` | bus | 7.9 | 7.9 | +0.0 | 810 | 405 | 0 | 0 |
| Kanthanchavadi | `bus-n10016030270` | bus | 5.9 | 5.9 | +0.0 | 744 | 372 | 0 | 0 |
| Kapaleeshwar Temple | `bus-n3215471511` | bus | 34.0 | 34.0 | +0.0 | 818 | 409 | 0 | 0 |
| Kapaleeshwar Temple | `bus-n3216997832` | bus | 32.5 | 32.5 | +0.0 | 824 | 412 | 0 | 0 |
| Karappakkam | `bus-n12986091907` | bus | 9.2 | 9.2 | +0.0 | 630 | 315 | 0 | 0 |
| Karayan Savadi | `bus-n11195612543` | bus | 7.9 | 7.9 | +0.0 | 836 | 418 | 0 | 0 |
| Karayan Savadi | `bus-n3264830297` | bus | 8.9 | 8.9 | +0.0 | 808 | 404 | 0 | 0 |
| Karayan Savadi | `bus-n3264861573` | bus | 9.0 | 9.0 | +0.0 | 820 | 410 | 0 | 0 |
| Karunakaracheri | `bus-n9865807251` | bus | 38.0 | 38.0 | +0.0 | 158 | 79 | 0 | 0 |
| Kathipara | `bus-n3264719874` | bus | 21.0 | 21.0 | +0.0 | 770 | 385 | 0 | 0 |
| Kathipara | `bus-n391823865` | bus | 20.1 | 20.1 | +0.0 | 736 | 368 | 0 | 0 |
| Kathirvedu Bypas | `bus-n11953087588` | bus | 4.8 | 4.8 | +0.0 | 668 | 334 | 0 | 0 |
| Kathirvedu Bypass | `bus-n11953087589` | bus | 4.1 | 4.1 | +0.0 | 688 | 344 | 0 | 0 |
| Kavankarai | `bus-n11953087603` | bus | 13.1 | 13.1 | +0.0 | 686 | 343 | 0 | 0 |
| Kavankarai | `bus-n11953087604` | bus | 12.3 | 12.3 | +0.0 | 700 | 350 | 0 | 0 |
| Kesavardhini bus stop | `bus-n597593840` | bus | 24.8 | 24.8 | +0.0 | 998 | 499 | 0 | 0 |
| Kolathur Metro Water | `bus-n11953087582` | bus | 2.8 | 2.8 | +0.0 | 1010 | 505 | 0 | 0 |
| Kolathur Metro Water | `bus-n11953087583` | bus | 4.1 | 4.1 | +0.0 | 1016 | 508 | 0 | 0 |
| Korattur 41D Bus Stand | `bus-n2739929645` | bus | 20.6 | 20.6 | +0.0 | 768 | 384 | 0 | 0 |
| Korattur Aerikarai Bus Stop | `bus-n2739938120` | bus | 14.9 | 14.9 | +0.0 | 604 | 302 | 0 | 0 |
| Korattur Water Canal Road | `bus-n12155348708` | bus | 8.6 | 8.6 | +0.0 | 748 | 374 | 0 | 0 |
| Korattur Water Canal Road | `bus-n12155348709` | bus | 8.5 | 8.5 | +0.0 | 754 | 377 | 0 | 0 |
| Kotivakkam | `bus-n3247394198` | bus | 27.0 | 27.0 | +0.0 | 920 | 460 | 0 | 0 |
| Kottivakkam | `bus-n1457114934` | bus | 26.6 | 26.6 | +0.0 | 962 | 481 | 0 | 0 |
| Kottivakkam | `bus-n1457114942` | bus | 26.7 | 26.7 | +0.0 | 944 | 472 | 0 | 0 |
| Kottivakkam | `bus-n3247388390` | bus | 28.0 | 28.0 | +0.0 | 930 | 465 | 0 | 0 |
| Kottur | `bus-n7412932330` | bus | 51.0 | 51.0 | +0.0 | 392 | 196 | 0 | 0 |
| Kotturpuram | `bus-n7412932329` | bus | 60.3 | 60.3 | +0.0 | 418 | 209 | 0 | 0 |
| Kotturpuram Bridge | `bus-n9920387338` | bus | 53.7 | 53.7 | +0.0 | 570 | 285 | 0 | 0 |
| Koyambedu | `bus-n11959664546` | bus | 6.3 | 6.3 | +0.0 | 636 | 318 | 0 | 0 |
| Koyambedu Market | `bus-n401880712` | bus | 7.1 | 7.1 | +0.0 | 594 | 297 | 0 | 0 |
| Krishna Nagar | `bus-n3729730986` | bus | 5.1 | 5.1 | +0.0 | 1088 | 544 | 0 | 0 |
| Krishna Nagar | `bus-n3729730987` | bus | 5.6 | 5.6 | +0.0 | 1108 | 554 | 0 | 0 |
| Kumanan Savadi | `bus-n11195612542` | bus | 3.5 | 3.5 | +0.0 | 912 | 456 | 0 | 0 |
| Kumanan Savadi | `bus-n3264829569` | bus | 8.0 | 8.0 | +0.0 | 902 | 451 | 0 | 0 |
| Kumanan Savadi | `bus-n3264865893` | bus | 8.8 | 8.8 | +0.0 | 906 | 453 | 0 | 0 |
| Kumaran Nagar | `bus-n12986110401` | bus | 33.9 | 33.9 | +0.0 | 496 | 248 | 0 | 0 |
| Kumaran Theater | `bus-n9368655291` | bus | 13.0 | 13.0 | +0.0 | 1060 | 530 | 0 | 0 |
| Kumaran Theater | `bus-n9417619429` | bus | 12.5 | 12.5 | +0.0 | 1070 | 535 | 0 | 0 |
| KumaranKundram | `bus-n2376817233` | bus | 16.0 | 16.0 | +0.0 | 826 | 413 | 0 | 0 |
| Kundrathur | `bus-n9858326388` | bus | 10.3 | 10.3 | +0.0 | 350 | 175 | 0 | 0 |
| Kundrathur | `bus-n9859554219` | bus | 8.2 | 8.2 | +0.0 | 388 | 194 | 0 | 0 |
| Kundrathur - Lake View Road | `bus-n9859637767` | bus | 14.8 | 14.8 | +0.0 | 216 | 108 | 0 | 0 |
| Kundrathur-Natham-Murugan Temple | `bus-n9858326510` | bus | 41.8 | 41.8 | +0.0 | 134 | 67 | 0 | 0 |
| Kundrathur-Natham-Murugan Temple | `bus-n9859554104` | bus | 60.2 | 60.2 | +0.0 | 186 | 93 | 0 | 0 |
| L&T | `bus-n3264882061` | bus | 8.6 | 8.6 | +0.0 | 348 | 174 | 0 | 0 |
| L&T Bus Stop | `bus-n3264721594` | bus | 8.7 | 8.7 | +0.0 | 346 | 173 | 0 | 0 |
| L.I.C | `bus-n1311558792` | bus | 9.5 | 9.5 | +0.0 | 880 | 440 | 0 | 0 |
| L.I.C | `bus-n2481989471` | bus | 9.6 | 9.6 | +0.0 | 878 | 439 | 0 | 0 |
| L.I.C | `bus-n2481989472` | bus | 9.5 | 9.5 | +0.0 | 880 | 440 | 0 | 0 |
| L.I.C | `bus-n2481989473` | bus | 9.3 | 9.3 | +0.0 | 902 | 451 | 0 | 0 |
| L.I.C | `bus-n2482072878` | bus | 6.5 | 6.5 | +0.0 | 888 | 444 | 0 | 0 |
| LIC | `bus-n2482072875` | bus | 16.9 | 16.9 | +0.0 | 556 | 278 | 0 | 0 |
| LIC | `bus-n2482072877` | bus | 16.3 | 16.3 | +0.0 | 566 | 283 | 0 | 0 |
| LIC | `bus-n2482072879` | bus | 11.7 | 11.7 | +0.0 | 956 | 478 | 0 | 0 |
| LIC | `bus-n309185812` | bus | 17.1 | 17.1 | +0.0 | 550 | 275 | 0 | 0 |
| LIC | `bus-n356277093` | bus | 7.8 | 7.8 | +0.0 | 1172 | 586 | 0 | 0 |
| LIC | `bus-n9920387333` | bus | 15.9 | 15.9 | +0.0 | 628 | 314 | 0 | 0 |
| Lakshmi Nagar | `bus-n2072482089` | bus | 5.9 | 5.9 | +0.0 | 984 | 492 | 0 | 0 |
| Larsen & Toubro | `bus-n691189595` | bus | 8.5 | 8.5 | +0.0 | 378 | 189 | 0 | 0 |
| Law College | `bus-n393765044` | bus | 7.4 | 7.4 | +0.0 | 676 | 338 | 0 | 0 |
| Little Mount | `bus-n3263015892` | bus | 45.5 | 45.5 | +0.0 | 440 | 220 | 0 | 0 |
| Loane Square | `bus-n2486226651` | bus | 4.3 | 4.3 | +0.0 | 882 | 441 | 0 | 0 |
| Loyer Square | `bus-n10115882552` | bus | 4.6 | 4.6 | +0.0 | 1046 | 523 | 0 | 0 |
| Loyola College | `bus-n4421948892` | bus | 49.4 | 49.4 | +0.0 | 628 | 314 | 0 | 0 |
| Loyola College | `bus-n4421967489` | bus | 47.6 | 47.6 | +0.0 | 622 | 311 | 0 | 0 |
| Lucas TVS Bus stop | `bus-n7794498887` | bus | 23.1 | 23.1 | +0.0 | 700 | 350 | 0 | 0 |
| Lucas TVS Bus stop | `bus-n7794498890` | bus | 22.8 | 22.8 | +0.0 | 668 | 334 | 0 | 0 |
| Luz Corner | `bus-n3215469782` | bus | 40.7 | 40.7 | +0.0 | 766 | 383 | 0 | 0 |
| Luz Corner | `bus-n3216998713` | bus | 34.0 | 34.0 | +0.0 | 806 | 403 | 0 | 0 |
| Luz Corner | `bus-n407981751` | bus | 37.9 | 37.9 | +0.0 | 770 | 385 | 0 | 0 |
| Luz Corner | `bus-n410615353` | bus | 40.4 | 40.4 | +0.0 | 762 | 381 | 0 | 0 |
| Luz Corner | `bus-n416412294` | bus | 34.4 | 34.4 | +0.0 | 808 | 404 | 0 | 0 |
| MGR Market | `bus-n5207918374` | bus | 41.8 | 41.8 | +0.0 | 990 | 495 | 0 | 0 |
| MGR Nagar | `bus-n1015583032` | bus | 42.4 | 42.4 | +0.0 | 972 | 486 | 0 | 0 |
| MIOT Hospital | `bus-n1015562222` | bus | 7.6 | 7.6 | +0.0 | 262 | 131 | 0 | 0 |
| MMDA | `bus-n5318537692` | bus | 20.7 | 20.7 | +0.0 | 1138 | 569 | 0 | 0 |
| MMDA | `bus-n5400382522` | bus | 23.1 | 23.1 | +0.0 | 1132 | 566 | 0 | 0 |
| MMDA Colony | `bus-n9849235452` | bus | 18.5 | 18.5 | +0.0 | 1008 | 504 | 0 | 0 |
| MRC Nagar | `bus-n362227770` | bus | 70.3 | 70.3 | +0.0 | 418 | 209 | 0 | 0 |
| Maangadu | `bus-n11195612538` | bus | 9.3 | 9.3 | +0.0 | 900 | 450 | 0 | 0 |
| Maangadu Depot | `bus-n11195612539` | bus | 7.2 | 7.2 | +0.0 | 1004 | 502 | 0 | 0 |
| Madanandhapuram | `bus-n1024673452` | bus | 8.8 | 8.8 | +0.0 | 770 | 385 | 0 | 0 |
| Madanankuppam | `bus-n12155348710` | bus | 20.6 | 20.6 | +0.0 | 804 | 402 | 0 | 0 |
| Madanankuppam | `bus-n12155348711` | bus | 21.2 | 21.2 | +0.0 | 802 | 401 | 0 | 0 |
| Madhavaram Rountana | `bus-n11953087586` | bus | 15.6 | 15.6 | +0.0 | 154 | 77 | 0 | 0 |
| Madhavaram Rountana | `bus-n11953087587` | bus | 17.1 | 17.1 | +0.0 | 234 | 117 | 0 | 0 |
| Madhya Kailash | `bus-n325191477` | bus | 42.5 | 42.5 | +0.0 | 428 | 214 | 0 | 0 |
| Madhya Kailash | `bus-n3262998735` | bus | 42.2 | 42.2 | +0.0 | 398 | 199 | 0 | 0 |
| Maduvankarai | `bus-n4221572806` | bus | 17.6 | 17.6 | +0.0 | 476 | 238 | 0 | 0 |
| Madya Kailash | `bus-n577376043` | bus | 40.2 | 40.2 | +0.0 | 378 | 189 | 0 | 0 |
| Mahalakshmi Apartments | `bus-n9514055811` | bus | 9.3 | 9.3 | +0.0 | 688 | 344 | 0 | 0 |
| Mahalakshmi Colony | `bus-n9514055810` | bus | 9.2 | 9.2 | +0.0 | 696 | 348 | 0 | 0 |
| Mahalakshmi Nagar | `bus-n9400398342` | bus | 19.6 | 19.6 | +0.0 | 940 | 470 | 0 | 0 |
| Main Road | `bus-n3264834152` | bus | 20.6 | 20.6 | +0.0 | 398 | 199 | 0 | 0 |
| Main Road | `bus-n3264839775` | bus | 18.7 | 18.7 | +0.0 | 396 | 198 | 0 | 0 |
| Malar Hospital | `bus-n334713159` | bus | 57.3 | 57.3 | +0.0 | 510 | 255 | 0 | 0 |
| Malar Hospital | `bus-n5631301100` | bus | 56.9 | 56.9 | +0.0 | 580 | 290 | 0 | 0 |
| Malar Hospital | `bus-n5631301101` | bus | 57.5 | 57.5 | +0.0 | 504 | 252 | 0 | 0 |
| Malayambakkam-Stalin Nagar | `bus-n9858006724` | bus | 28.3 | 28.3 | +0.0 | 374 | 187 | 0 | 0 |
| Malayambakkam-Stalin Nagar | `bus-n9859637877` | bus | 25.7 | 25.7 | +0.0 | 366 | 183 | 0 | 0 |
| Mandaveli | `bus-n3215426872` | bus | 54.8 | 54.8 | +0.0 | 890 | 445 | 0 | 0 |
| Mandaveli | `bus-n410613113` | bus | 55.1 | 55.1 | +0.0 | 890 | 445 | 0 | 0 |
| Mandaveli | `bus-n418116040` | bus | 54.5 | 54.5 | +0.0 | 858 | 429 | 0 | 0 |
| Mandaveli Market | `bus-n3216999998` | bus | 48.2 | 48.2 | +0.0 | 776 | 388 | 0 | 0 |
| Mandaveli Post Office | `bus-n418116038` | bus | 49.8 | 49.8 | +0.0 | 848 | 424 | 0 | 0 |
| Mangalapuram | `bus-n3215525963` | bus | 24.5 | 24.5 | +0.0 | 898 | 449 | 0 | 0 |
| Mangalapuram | `bus-n3216957362` | bus | 22.8 | 22.8 | +0.0 | 938 | 469 | 0 | 0 |
| Mannadi | `bus-n10115882544` | bus | 5.9 | 5.9 | +0.0 | 1016 | 508 | 0 | 0 |
| Mannadi | `bus-n2486226655` | bus | 5.4 | 5.4 | +0.0 | 1002 | 501 | 0 | 0 |
| Market | `bus-n11959665380` | bus | 11.8 | 11.8 | +0.0 | 714 | 357 | 0 | 0 |
| Marriage Hall Bus Stop | `bus-n4739613829` | bus | 6.4 | 6.4 | +0.0 | 652 | 326 | 0 | 0 |
| Marudeeswarar Temple | `bus-n318066696` | bus | 38.9 | 38.9 | +0.0 | 648 | 324 | 0 | 0 |
| Marudeeswarar Temple | `bus-n5631301095` | bus | 38.5 | 38.5 | +0.0 | 644 | 322 | 0 | 0 |
| Marundeeswarar Temple | `bus-n3247310921` | bus | 40.9 | 40.9 | +0.0 | 660 | 330 | 0 | 0 |
| Mathur Gate | `bus-n978213017` | bus | 11.4 | 11.4 | +0.0 | 1088 | 544 | 0 | 0 |
| Medavakkam | `bus-n9400398352` | bus | 7.1 | 7.1 | +0.0 | 990 | 495 | 0 | 0 |
| Medavakkam | `bus-n9402032619` | bus | 10.7 | 10.7 | +0.0 | 748 | 374 | 0 | 0 |
| Medavakkam Junction | `bus-n694064191` | bus | 15.5 | 15.5 | +0.0 | 708 | 354 | 0 | 0 |
| Medavakkam Junction | `bus-n9402032621` | bus | 17.6 | 17.6 | +0.0 | 590 | 295 | 0 | 0 |
| Meenambakkam Metro | `bus-n9529333083` | bus | 21.8 | 21.8 | +0.0 | 156 | 78 | 0 | 0 |
| Mehtha Nagar | `bus-n7869100703` | bus | 30.9 | 30.9 | +0.0 | 880 | 440 | 0 | 0 |
| Mehtha Nagar | `bus-n7869208200` | bus | 31.1 | 31.1 | +0.0 | 850 | 425 | 0 | 0 |
| Mekala Theatre | `bus-n3215513434` | bus | 16.8 | 16.8 | +0.0 | 608 | 304 | 0 | 0 |
| Mekala Theatre | `bus-n3216986940` | bus | 17.0 | 17.0 | +0.0 | 612 | 306 | 0 | 0 |
| Melpakkam | `bus-n11195612549` | bus | 40.2 | 40.2 | +0.0 | 214 | 107 | 0 | 0 |
| Mettupalayam | `bus-n3215524962` | bus | 29.1 | 29.1 | +0.0 | 556 | 278 | 0 | 0 |
| Mettupalayam | `bus-n3216970886` | bus | 29.0 | 29.0 | +0.0 | 544 | 272 | 0 | 0 |
| Military Quarters | `bus-n7169395980` | bus | 25.9 | 25.9 | +0.0 | 686 | 343 | 0 | 0 |
| Millers Road | `bus-n3215513362` | bus | 23.8 | 23.8 | +0.0 | 562 | 281 | 0 | 0 |
| Millers Road | `bus-n3216986967` | bus | 18.8 | 18.8 | +0.0 | 628 | 314 | 0 | 0 |
| Mint New Bus Stop | `bus-n11502813606` | bus | 22.7 | 22.7 | +0.0 | 846 | 423 | 0 | 0 |
| Mofussil Bus Stop | `bus-n7252487207` | bus | 43.6 | 43.6 | +0.0 | 866 | 433 | 0 | 0 |
| Mogaipair Junction | `bus-n9370309976` | bus | 16.4 | 16.4 | +0.0 | 440 | 220 | 0 | 0 |
| Moolakkothanam | `bus-n10893145245` | bus | 28.4 | 28.4 | +0.0 | 578 | 289 | 0 | 0 |
| Moolakothalam | `bus-n10115681436` | bus | 25.2 | 25.2 | +0.0 | 802 | 401 | 0 | 0 |
| Moolakothalam | `bus-n10115681437` | bus | 24.6 | 24.6 | +0.0 | 820 | 410 | 0 | 0 |
| Moon lite | `bus-n3264878136` | bus | 9.8 | 9.8 | +0.0 | 368 | 184 | 0 | 0 |
| Moon lite | `bus-n370969700` | bus | 10.1 | 10.1 | +0.0 | 356 | 178 | 0 | 0 |
| Moon lite | `bus-n370969702` | bus | 10.4 | 10.4 | +0.0 | 308 | 154 | 0 | 0 |
| Moorthy Nagar | `bus-n11195612553` | bus | 22.5 | 22.5 | +0.0 | 782 | 391 | 0 | 0 |
| Moulivakkam (Bai kadai) | `bus-n1024674757` | bus | 9.5 | 9.5 | +0.0 | 908 | 454 | 0 | 0 |
| Mugalivakkam | `bus-n3264823358` | bus | 6.5 | 6.5 | +0.0 | 676 | 338 | 0 | 0 |
| Mugalivakkam | `bus-n3264873477` | bus | 6.1 | 6.1 | +0.0 | 658 | 329 | 0 | 0 |
| Mugalivakkam | `bus-n370969697` | bus | 6.5 | 6.5 | +0.0 | 646 | 323 | 0 | 0 |
| Music Academy | `bus-n1311558793` | bus | 42.7 | 42.7 | +0.0 | 708 | 354 | 0 | 0 |
| Music Academy | `bus-n301736912` | bus | 47.4 | 47.4 | +0.0 | 692 | 346 | 0 | 0 |
| Music Academy | `bus-n7416129840` | bus | 43.9 | 43.9 | +0.0 | 710 | 355 | 0 | 0 |
| Muthamizh Nagar | `bus-n3742401976` | bus | 5.3 | 5.3 | +0.0 | 1064 | 532 | 0 | 0 |
| Muthamizh Nagar | `bus-n3742401984` | bus | 5.2 | 5.2 | +0.0 | 1074 | 537 | 0 | 0 |
| Mylapore Tank | `bus-n410614381` | bus | 36.4 | 36.4 | +0.0 | 814 | 407 | 0 | 0 |
| Mylapore Tank | `bus-n410614397` | bus | 34.3 | 34.3 | +0.0 | 828 | 414 | 0 | 0 |
| NGO Colony | `bus-n401769773` | bus | 7.0 | 7.0 | +0.0 | 938 | 469 | 0 | 0 |
| Nagesh Theatre stop | `bus-n4407799377` | bus | 47.1 | 47.1 | +0.0 | 684 | 342 | 0 | 0 |
| Nainar Depot | `bus-n3258047153` | bus | 51.1 | 51.1 | +0.0 | 262 | 131 | 0 | 0 |
| Nainar Depot | `bus-n3261261651` | bus | 50.7 | 50.7 | +0.0 | 272 | 136 | 0 | 0 |
| Nandambakkam | `bus-n3264882332` | bus | 25.8 | 25.8 | +0.0 | 318 | 159 | 0 | 0 |
| Nandambakkam | `bus-n365957307` | bus | 26.1 | 26.1 | +0.0 | 330 | 165 | 0 | 0 |
| Nandanam | `bus-n9514067017` | bus | 47.8 | 47.8 | +0.0 | 502 | 251 | 0 | 0 |
| Nandanam Officers Enclave | `bus-n10036499425` | bus | 49.7 | 49.7 | +0.0 | 736 | 368 | 0 | 0 |
| Nandanam Officers Enclave | `bus-n10036499426` | bus | 49.3 | 49.3 | +0.0 | 698 | 349 | 0 | 0 |
| Nandanam YMCA | `bus-n303510894` | bus | 48.5 | 48.5 | +0.0 | 524 | 262 | 0 | 0 |
| Nandanam YMCA | `bus-n9918041829` | bus | 47.4 | 47.4 | +0.0 | 468 | 234 | 0 | 0 |
| Nanganallur Market | `bus-n2151931377` | bus | 18.6 | 18.6 | +0.0 | 808 | 404 | 0 | 0 |
| Nanganallur Metro Station | `bus-n9554140671` | bus | 47.1 | 47.1 | +0.0 | 382 | 191 | 0 | 0 |
| Narada Gana Sabha | `bus-n418116043` | bus | 67.5 | 67.5 | +0.0 | 566 | 283 | 0 | 0 |
| Narada Gana Sabha | `bus-n418116044` | bus | 64.4 | 64.4 | +0.0 | 562 | 281 | 0 | 0 |
| Narayana puram | `bus-n1899720980` | bus | 12.6 | 12.6 | +0.0 | 556 | 278 | 0 | 0 |
| Narayana puram | `bus-n1899720981` | bus | 11.9 | 11.9 | +0.0 | 572 | 286 | 0 | 0 |
| Narayanapuram | `bus-n978588586` | bus | 12.7 | 12.7 | +0.0 | 758 | 379 | 0 | 0 |
| Narayanasamy Thottam | `bus-n1334303173` | bus | 52.2 | 52.2 | +0.0 | 644 | 322 | 0 | 0 |
| Natesa Nagar | `bus-n595702075` | bus | 20.4 | 20.4 | +0.0 | 862 | 431 | 0 | 0 |
| Natesa Nagar | `bus-n595702076` | bus | 21.1 | 21.1 | +0.0 | 824 | 412 | 0 | 0 |
| Nathamuni Theatre Stop | `bus-n5338328041` | bus | 15.1 | 15.1 | +0.0 | 1156 | 578 | 0 | 0 |
| National Institute of Fashion Technology (N.I.F.T) | `bus-n1676204804` | bus | 33.5 | 33.5 | +0.0 | 556 | 278 | 0 | 0 |
| National Institute of Fashion Technology (N.I.F.T) | `bus-n9370524481` | bus | 31.9 | 31.9 | +0.0 | 608 | 304 | 0 | 0 |
| Nazarpet | `bus-n3264834128` | bus | 15.6 | 15.6 | +0.0 | 500 | 250 | 0 | 0 |
| Nazarpet | `bus-n3264851616` | bus | 15.5 | 15.5 | +0.0 | 502 | 251 | 0 | 0 |
| Nedungundram bus stop | `bus-n13254368531` | bus | 57.3 | 57.3 | +0.0 | 482 | 241 | 0 | 0 |
| Nehru nagar | `bus-n560212201` | bus | 13.6 | 13.6 | +0.0 | 708 | 354 | 0 | 0 |
| Nerkundram | `bus-n11959664547` | bus | 6.9 | 6.9 | +0.0 | 524 | 262 | 0 | 0 |
| Nesapakkam | `bus-n1015580858` | bus | 15.9 | 15.9 | +0.0 | 954 | 477 | 0 | 0 |
| Nest Apartment | `bus-n12108836587` | bus | 53.9 | 53.9 | +0.0 | 438 | 219 | 0 | 0 |
| Nethaji Nagar Bus Stop | `bus-n12458643768` | bus | 7.2 | 7.2 | +0.0 | 666 | 333 | 0 | 0 |
| New Woodlands | `bus-n9734354380` | bus | 48.8 | 48.8 | +0.0 | 692 | 346 | 0 | 0 |
| New Woodlands | `bus-n9734368257` | bus | 48.4 | 48.4 | +0.0 | 686 | 343 | 0 | 0 |
| New Woodlands Hotel | `bus-n334222896` | bus | 48.8 | 48.8 | +0.0 | 684 | 342 | 0 | 0 |
| Nungambakkam Police Station | `bus-n7255708042` | bus | 53.1 | 53.1 | +0.0 | 950 | 475 | 0 | 0 |
| Oil Mill | `bus-n1330414243` | bus | 16.6 | 16.6 | +0.0 | 806 | 403 | 0 | 0 |
| Oil Mill | `bus-n1666841444` | bus | 15.6 | 15.6 | +0.0 | 822 | 411 | 0 | 0 |
| Olympia Tech Park | `bus-n4221779489` | bus | 28.8 | 28.8 | +0.0 | 846 | 423 | 0 | 0 |
| Olympia Tech Park | `bus-n9370267245` | bus | 25.8 | 25.8 | +0.0 | 914 | 457 | 0 | 0 |
| Otteri | `bus-n3215523791` | bus | 8.6 | 8.6 | +0.0 | 840 | 420 | 0 | 0 |
| Otteri | `bus-n3216985354` | bus | 8.4 | 8.4 | +0.0 | 836 | 418 | 0 | 0 |
| Otteri | `bus-n812316994` | bus | 26.9 | 26.9 | +0.0 | 334 | 167 | 0 | 0 |
| Oxford School | `bus-n4153840390` | bus | 22.9 | 22.9 | +0.0 | 874 | 437 | 0 | 0 |
| Oxford School | `bus-n4153840689` | bus | 22.3 | 22.3 | +0.0 | 870 | 435 | 0 | 0 |
| P.Orr & Sons | `bus-n309062094` | bus | 12.3 | 12.3 | +0.0 | 666 | 333 | 0 | 0 |
| PSBB | `bus-n1015576952` | bus | 36.8 | 36.8 | +0.0 | 972 | 486 | 0 | 0 |
| PSBB School | `bus-n1015577154` | bus | 42.2 | 42.2 | +0.0 | 872 | 436 | 0 | 0 |
| Padi | `bus-n10291068732` | bus | 29.5 | 29.5 | +0.0 | 584 | 292 | 0 | 0 |
| Padi | `bus-n10291068733` | bus | 28.9 | 28.9 | +0.0 | 610 | 305 | 0 | 0 |
| Pallavakkam | `bus-n3262998692` | bus | 24.4 | 24.4 | +0.0 | 854 | 427 | 0 | 0 |
| Pallavan Salai | `bus-n2482072921` | bus | 22.3 | 22.3 | +0.0 | 466 | 233 | 0 | 0 |
| Pallavan Salai | `bus-n2482072922` | bus | 19.1 | 19.1 | +0.0 | 564 | 282 | 0 | 0 |
| Pallavaram | `bus-n3969967347` | bus | 5.0 | 5.0 | +0.0 | 756 | 378 | 0 | 0 |
| Pallikaranai | `bus-n2077234674` | bus | 11.2 | 11.2 | +0.0 | 752 | 376 | 0 | 0 |
| Pallikkaranai | `bus-n9400398374` | bus | 11.5 | 11.5 | +0.0 | 784 | 392 | 0 | 0 |
| Pammal | `bus-n11197039984` | bus | 6.8 | 6.8 | +0.0 | 1036 | 518 | 0 | 0 |
| Pammal | `bus-n9331571508` | bus | 6.5 | 6.5 | +0.0 | 1042 | 521 | 0 | 0 |
| Pammal CSI church | `bus-n9331589294` | bus | 5.5 | 5.5 | +0.0 | 1118 | 559 | 0 | 0 |
| Pammal Retta Pillayar | `bus-n9331499322` | bus | 5.8 | 5.8 | +0.0 | 1076 | 538 | 0 | 0 |
| Panaiyur | `bus-n7170102954` | bus | 45.5 | 45.5 | +0.0 | 620 | 310 | 0 | 0 |
| Panchayat | `bus-n11195612548` | bus | 17.6 | 17.6 | +0.0 | 454 | 227 | 0 | 0 |
| Paruthipattu | `bus-n11195612550` | bus | 24.7 | 24.7 | +0.0 | 308 | 154 | 0 | 0 |
| Patabiram Bridge Stop | `bus-n5229998568` | bus | 30.8 | 30.8 | +0.0 | 642 | 321 | 0 | 0 |
| Payaigada | `bus-n10798124380` | bus | 8.1 | 8.1 | +0.0 | 740 | 370 | 0 | 0 |
| Pazhanthandalam | `bus-n9858405332` | bus | 25.5 | 25.5 | +0.0 | 220 | 110 | 0 | 0 |
| Pazhanthandalam | `bus-n9859553499` | bus | 22.9 | 22.9 | +0.0 | 218 | 109 | 0 | 0 |
| Pazhavanthangal | `bus-n2145422466` | bus | 15.3 | 15.3 | +0.0 | 600 | 300 | 0 | 0 |
| Pazhavanthangal Station | `bus-n308917111` | bus | 16.2 | 16.2 | +0.0 | 630 | 315 | 0 | 0 |
| Pennalur EB | `bus-n454190280` | bus | 28.2 | 28.2 | +0.0 | 78 | 39 | 0 | 0 |
| Pennalur EB | `bus-n454190489` | bus | 29.4 | 29.4 | +0.0 | 68 | 34 | 0 | 0 |
| Perambur Railway Station | `bus-n3215525982` | bus | 22.6 | 22.6 | +0.0 | 868 | 434 | 0 | 0 |
| Perambur Railway Station Bus Stand | `bus-n3216954757` | bus | 22.9 | 22.9 | +0.0 | 874 | 437 | 0 | 0 |
| Periyakasi Temple Stop | `bus-n12458710742` | bus | 8.2 | 8.2 | +0.0 | 512 | 256 | 0 | 0 |
| Perungalathur railway station | `bus-n3016148044` | bus | 10.4 | 10.4 | +0.0 | 830 | 415 | 0 | 0 |
| Phoenix Mall | `bus-n9554098006` | bus | 11.3 | 11.3 | +0.0 | 584 | 292 | 0 | 0 |
| Pillayar Koil | `bus-n3264836166` | bus | 16.4 | 16.4 | +0.0 | 110 | 55 | 0 | 0 |
| Pillayar Koil | `bus-n9514055814` | bus | 17.1 | 17.1 | +0.0 | 972 | 486 | 0 | 0 |
| Pillayar Koil | `bus-n9536043083` | bus | 3.5 | 3.5 | +0.0 | 970 | 485 | 0 | 0 |
| Pillayar Koil | `bus-n9536047321` | bus | 3.7 | 3.7 | +0.0 | 986 | 493 | 0 | 0 |
| Pilliayar Koil | `bus-n1015583945` | bus | 50.3 | 50.3 | +0.0 | 906 | 453 | 0 | 0 |
| Pondicherry Buses Only | `bus-n5400381616` | bus | 37.6 | 37.6 | +0.0 | 920 | 460 | 0 | 0 |
| Pondicherry Guest house | `bus-n1015578911` | bus | 28.6 | 28.6 | +0.0 | 796 | 398 | 0 | 0 |
| Ponniamman Koil | `bus-n310592748` | bus | 14.7 | 14.7 | +0.0 | 938 | 469 | 0 | 0 |
| Ponniamman Koil | `bus-n9412787724` | bus | 15.2 | 15.2 | +0.0 | 922 | 461 | 0 | 0 |
| Ponniyamman Koyil | `bus-n12986110301` | bus | 19.5 | 19.5 | +0.0 | 502 | 251 | 0 | 0 |
| Poonamallee | `bus-n3264832443` | bus | 4.4 | 4.4 | +0.0 | 730 | 365 | 0 | 0 |
| Poonamallee | `bus-n3264852764` | bus | 5.9 | 5.9 | +0.0 | 716 | 358 | 0 | 0 |
| Poonamallee | `bus-n384723341` | bus | 5.8 | 5.8 | +0.0 | 720 | 360 | 0 | 0 |
| Poonamallee | `bus-n5631301105` | bus | 5.8 | 5.8 | +0.0 | 724 | 362 | 0 | 0 |
| Porur Flyover | `bus-n370969671` | bus | 2.3 | 2.3 | +0.0 | 872 | 436 | 0 | 0 |
| Postal Colony | `bus-n1952553763` | bus | 47.4 | 47.4 | +0.0 | 764 | 382 | 0 | 0 |
| Postal Colony | `bus-n1952555473` | bus | 47.3 | 47.3 | +0.0 | 702 | 351 | 0 | 0 |
| Pudhur High School Bus Stop | `bus-n1955951298` | bus | 54.3 | 54.3 | +0.0 | 920 | 460 | 0 | 0 |
| Pudhur High School Bus Stop | `bus-n1955951301` | bus | 54.4 | 54.4 | +0.0 | 922 | 461 | 0 | 0 |
| Pudur | `bus-n12202926837` | bus | 10.0 | 10.0 | +0.0 | 1082 | 541 | 0 | 0 |
| Purasawalkam | `bus-n384486247` | bus | 21.3 | 21.3 | +0.0 | 516 | 258 | 0 | 0 |
| Pushpa nagar | `bus-n13513843701` | bus | 53.6 | 53.6 | +0.0 | 862 | 431 | 0 | 0 |
| Puzhal Camp | `bus-n11930865099` | bus | 1.7 | 1.7 | +0.0 | 458 | 229 | 0 | 0 |
| Puzhal Camp | `bus-n11953087593` | bus | 2.8 | 2.8 | +0.0 | 500 | 250 | 0 | 0 |
| Puzhal Jail | `bus-n11953087601` | bus | 12.9 | 12.9 | +0.0 | 448 | 224 | 0 | 0 |
| Puzhal Jail | `bus-n11953087602` | bus | 13.2 | 13.2 | +0.0 | 532 | 266 | 0 | 0 |
| Puzhithivakkam | `bus-n402292542` | bus | 13.3 | 13.3 | +0.0 | 888 | 444 | 0 | 0 |
| Puzhuthivakkam Railway Station (Temporary) | `bus-n11898326816` | bus | 11.9 | 11.9 | +0.0 | 994 | 497 | 0 | 0 |
| R.A. Puram | `bus-n1067520553` | bus | 77.6 | 77.6 | +0.0 | 456 | 228 | 0 | 0 |
| R.K. Road | `bus-n3216986939` | bus | 10.6 | 10.6 | +0.0 | 810 | 405 | 0 | 0 |
| Race Course (Guindy) | `bus-n5486499215` | bus | 45.0 | 45.0 | +0.0 | 444 | 222 | 0 | 0 |
| Radha Krishnan Salai Kalyani Hospital | `bus-n9734416560` | bus | 33.2 | 33.2 | +0.0 | 752 | 376 | 0 | 0 |
| Ragas | `bus-n3258057378` | bus | 47.9 | 47.9 | +0.0 | 96 | 48 | 0 | 0 |
| Ragas | `bus-n3261260258` | bus | 47.9 | 47.9 | +0.0 | 96 | 48 | 0 | 0 |
| Rajakadai | `bus-n2583555195` | bus | 3.0 | 3.0 | +0.0 | 804 | 402 | 0 | 0 |
| Rajalakshmi Nagar | `bus-n9554116143` | bus | 9.8 | 9.8 | +0.0 | 858 | 429 | 0 | 0 |
| Ram Colony | `bus-n1955951295` | bus | 55.1 | 55.1 | +0.0 | 856 | 428 | 0 | 0 |
| Ram Colony | `bus-n1955951303` | bus | 55.3 | 55.3 | +0.0 | 864 | 432 | 0 | 0 |
| Ram Nagar | `bus-n442506948` | bus | 7.4 | 7.4 | +0.0 | 760 | 380 | 0 | 0 |
| Ram Nagar | `bus-n9412787727` | bus | 7.4 | 7.4 | +0.0 | 760 | 380 | 0 | 0 |
| Ramachandra Hospital | `bus-n3264826261` | bus | 19.8 | 19.8 | +0.0 | 162 | 81 | 0 | 0 |
| Ramachandra Hospital | `bus-n3264869925` | bus | 14.2 | 14.2 | +0.0 | 212 | 106 | 0 | 0 |
| Ramapuram | `bus-n3264878737` | bus | 6.6 | 6.6 | +0.0 | 272 | 136 | 0 | 0 |
| Ramarathna | `bus-n1185692895` | bus | 3.5 | 3.5 | +0.0 | 1152 | 576 | 0 | 0 |
| Rampuram MIOT Hospital | `bus-n1015556637` | bus | 6.6 | 6.6 | +0.0 | 272 | 136 | 0 | 0 |
| Rani Meiyammai School | `bus-n3217000237` | bus | 55.0 | 55.0 | +0.0 | 716 | 358 | 0 | 0 |
| Rani Meyammai School | `bus-n3215420255` | bus | 52.5 | 52.5 | +0.0 | 648 | 324 | 0 | 0 |
| Ration Shop | `bus-n11959664549` | bus | 4.3 | 4.3 | +0.0 | 646 | 323 | 0 | 0 |
| Rayala Nagar Bus Stop | `bus-n1015570839` | bus | 8.6 | 8.6 | +0.0 | 814 | 407 | 0 | 0 |
| Redhills Market | `bus-n11953087611` | bus | 1.1 | 1.1 | +0.0 | 552 | 276 | 0 | 0 |
| Redhills Market | `bus-n11953087612` | bus | 1.4 | 1.4 | +0.0 | 576 | 288 | 0 | 0 |
| Ripon Building | `bus-n303284248` | bus | 8.7 | 8.7 | +0.0 | 896 | 448 | 0 | 0 |
| Ripon Building | `bus-n966544114` | bus | 9.0 | 9.0 | +0.0 | 862 | 431 | 0 | 0 |
| Roja Medicals | `bus-n1920364154` | bus | 22.1 | 22.1 | +0.0 | 988 | 494 | 0 | 0 |
| Royapettah High Road Police Station | `bus-n1311558795` | bus | 24.3 | 24.3 | +0.0 | 666 | 333 | 0 | 0 |
| Royapettah High Road Police Station | `bus-n315888034` | bus | 24.0 | 24.0 | +0.0 | 634 | 317 | 0 | 0 |
| Royapettah Hospital | `bus-n414712723` | bus | 17.5 | 17.5 | +0.0 | 628 | 314 | 0 | 0 |
| Royapettah Hospital | `bus-n414712727` | bus | 15.3 | 15.3 | +0.0 | 614 | 307 | 0 | 0 |
| S. S. Super Market Bus Stop | `bus-n5336309429` | bus | 71.9 | 71.9 | +0.0 | 626 | 313 | 0 | 0 |
| S.Kolathur Vinayagapuram Stop | `bus-n1899719037` | bus | 14.0 | 14.0 | +0.0 | 684 | 342 | 0 | 0 |
| SA Engineering College | `bus-n11195612547` | bus | 25.3 | 25.3 | +0.0 | 364 | 182 | 0 | 0 |
| SIDCO Nagar | `bus-n5338328029` | bus | 19.3 | 19.3 | +0.0 | 982 | 491 | 0 | 0 |
| SIET | `bus-n301736898` | bus | 45.9 | 45.9 | +0.0 | 798 | 399 | 0 | 0 |
| SIET | `bus-n306551396` | bus | 43.8 | 43.8 | +0.0 | 794 | 397 | 0 | 0 |
| SIET | `bus-n389516314` | bus | 45.0 | 45.0 | +0.0 | 800 | 400 | 0 | 0 |
| SRM College Bus Stop | `bus-n1015569839` | bus | 8.3 | 8.3 | +0.0 | 960 | 480 | 0 | 0 |
| SRP Tools | `bus-n1457114953` | bus | 23.2 | 23.2 | +0.0 | 560 | 280 | 0 | 0 |
| SRP Tools | `bus-n1457114954` | bus | 27.5 | 27.5 | +0.0 | 538 | 269 | 0 | 0 |
| SRP Tools Bus Stand | `bus-n5225963092` | bus | 35.1 | 35.1 | +0.0 | 450 | 225 | 0 | 0 |
| ST Thomas Hospital | `bus-n7169419214` | bus | 26.0 | 26.0 | +0.0 | 692 | 346 | 0 | 0 |
| Sadasiva Nagar | `bus-n305478863` | bus | 13.7 | 13.7 | +0.0 | 950 | 475 | 0 | 0 |
| Sadasiva Nagar | `bus-n9412787729` | bus | 15.3 | 15.3 | +0.0 | 928 | 464 | 0 | 0 |
| Sai Nagar | `bus-n595704144` | bus | 22.6 | 22.6 | +0.0 | 780 | 390 | 0 | 0 |
| Saibaba | `bus-n3247421162` | bus | 14.7 | 14.7 | +0.0 | 980 | 490 | 0 | 0 |
| Saibaba | `bus-n3262960162` | bus | 13.6 | 13.6 | +0.0 | 988 | 494 | 0 | 0 |
| Saidapet Court | `bus-n365983874` | bus | 55.7 | 55.7 | +0.0 | 352 | 176 | 0 | 0 |
| Saint Michaels Polytechnic College | `bus-n9864935802` | bus | 11.3 | 11.3 | +0.0 | 142 | 71 | 0 | 0 |
| Sakthi Nagar | `bus-n3264825519` | bus | 7.5 | 7.5 | +0.0 | 832 | 416 | 0 | 0 |
| Sakthi Nagar | `bus-n3264871280` | bus | 8.3 | 8.3 | +0.0 | 770 | 385 | 0 | 0 |
| Sambandam Nagar | `bus-n277375984` | bus | 14.0 | 14.0 | +0.0 | 956 | 478 | 0 | 0 |
| Sambandam Nagar | `bus-n5631301099` | bus | 13.8 | 13.8 | +0.0 | 954 | 477 | 0 | 0 |
| Santhoshpuram | `bus-n1693491914` | bus | 13.2 | 13.2 | +0.0 | 468 | 234 | 0 | 0 |
| Santhoshpuram | `bus-n1693497698` | bus | 13.3 | 13.3 | +0.0 | 496 | 248 | 0 | 0 |
| Saravana Theatre | `bus-n3215523368` | bus | 7.4 | 7.4 | +0.0 | 886 | 443 | 0 | 0 |
| Saravana Theatre | `bus-n3216986182` | bus | 7.3 | 7.3 | +0.0 | 878 | 439 | 0 | 0 |
| Sathya Studio | `bus-n249497892` | bus | 36.5 | 36.5 | +0.0 | 192 | 96 | 0 | 0 |
| Sathya Studio | `bus-n2587520244` | bus | 47.3 | 47.3 | +0.0 | 258 | 129 | 0 | 0 |
| Sathya Studio | `bus-n2587520245` | bus | 48.1 | 48.1 | +0.0 | 262 | 131 | 0 | 0 |
| Sathya Studio | `bus-n2587520246` | bus | 48.9 | 48.9 | +0.0 | 266 | 133 | 0 | 0 |
| Sathya Studio | `bus-n2587520247` | bus | 49.6 | 49.6 | +0.0 | 270 | 135 | 0 | 0 |
| Sathya Studio | `bus-n5631301097` | bus | 36.8 | 36.8 | +0.0 | 190 | 95 | 0 | 0 |
| Saveetha Hospital | `bus-n11195612541` | bus | 4.6 | 4.6 | +0.0 | 872 | 436 | 0 | 0 |
| Sayani | `bus-n618609725` | bus | 31.2 | 31.2 | +0.0 | 808 | 404 | 0 | 0 |
| Secretariat | `bus-n2482072880` | bus | 13.3 | 13.3 | +0.0 | 120 | 60 | 0 | 0 |
| Secretariat | `bus-n316066248` | bus | 14.0 | 14.0 | +0.0 | 114 | 57 | 0 | 0 |
| Selayur | `bus-n3016141193` | bus | 13.5 | 13.5 | +0.0 | 668 | 334 | 0 | 0 |
| Sembakkam | `bus-n7966811036` | bus | 14.9 | 14.9 | +0.0 | 928 | 464 | 0 | 0 |
| Sembakkam | `bus-n7966811037` | bus | 17.1 | 17.1 | +0.0 | 924 | 462 | 0 | 0 |
| Semozhi Poonga | `bus-n3215497011` | bus | 32.1 | 32.1 | +0.0 | 728 | 364 | 0 | 0 |
| Semozhi Poonga | `bus-n3216994236` | bus | 33.0 | 33.0 | +0.0 | 710 | 355 | 0 | 0 |
| Senneerkuppam | `bus-n11195612545` | bus | 13.6 | 13.6 | +0.0 | 690 | 345 | 0 | 0 |
| Senneerkuppam Electricity Board | `bus-n11195612544` | bus | 8.5 | 8.5 | +0.0 | 846 | 423 | 0 | 0 |
| Senthil nagar | `bus-n11915150827` | bus | 8.6 | 8.6 | +0.0 | 1298 | 649 | 0 | 0 |
| Senthil nagar | `bus-n11915150828` | bus | 8.7 | 8.7 | +0.0 | 1310 | 655 | 0 | 0 |
| Senthil nagar | `bus-n11915150829` | bus | 8.7 | 8.7 | +0.0 | 1334 | 667 | 0 | 0 |
| Senthil nagar | `bus-n12188084879` | bus | 9.3 | 9.3 | +0.0 | 1266 | 633 | 0 | 0 |
| Shanti Theatre | `bus-n316244809` | bus | 5.4 | 5.4 | +0.0 | 1066 | 533 | 0 | 0 |
| Shastri Nagar | `bus-n11953087584` | bus | 9.6 | 9.6 | +0.0 | 730 | 365 | 0 | 0 |
| Shastri Nagar | `bus-n11953087585` | bus | 9.9 | 9.9 | +0.0 | 710 | 355 | 0 | 0 |
| Sholinganallur | `bus-n5093966251` | bus | 16.0 | 16.0 | +0.0 | 514 | 257 | 0 | 0 |
| Sholinganallur bus stand | `bus-n12361399925` | bus | 14.5 | 14.5 | +0.0 | 510 | 255 | 0 | 0 |
| Simson | `bus-n309062093` | bus | 10.3 | 10.3 | +0.0 | 678 | 339 | 0 | 0 |
| Sivan Kovil | `bus-n5400381618` | bus | 29.8 | 29.8 | +0.0 | 952 | 476 | 0 | 0 |
| Sivan Park | `bus-n1015584175` | bus | 52.2 | 52.2 | +0.0 | 878 | 439 | 0 | 0 |
| Skywalk | `bus-n7843267872` | bus | 22.7 | 22.7 | +0.0 | 944 | 472 | 0 | 0 |
| Skywalk | `bus-n7843267873` | bus | 29.4 | 29.4 | +0.0 | 1178 | 589 | 0 | 0 |
| South Malayambakkam | `bus-n9858326268` | bus | 16.1 | 16.1 | +0.0 | 186 | 93 | 0 | 0 |
| South Redhills Road Market | `bus-n12188084884` | bus | 12.1 | 12.1 | +0.0 | 1010 | 505 | 0 | 0 |
| South Redhills Road Market | `bus-n5338516190` | bus | 11.6 | 11.6 | +0.0 | 1048 | 524 | 0 | 0 |
| Spastic Society | `bus-n1676204841` | bus | 31.5 | 31.5 | +0.0 | 394 | 197 | 0 | 0 |
| Spastic Society | `bus-n1676204850` | bus | 33.0 | 33.0 | +0.0 | 382 | 191 | 0 | 0 |
| Spencer Plaza | `bus-n9920370158` | bus | 21.2 | 21.2 | +0.0 | 358 | 179 | 0 | 0 |
| Spencers | `bus-n334267136` | bus | 58.9 | 58.9 | +0.0 | 682 | 341 | 0 | 0 |
| Sri Chelliamman Temple | `bus-n10237557280` | bus | 56.1 | 56.1 | +0.0 | 246 | 123 | 0 | 0 |
| Sri Chelliamman Temple | `bus-n10237557281` | bus | 56.7 | 56.7 | +0.0 | 254 | 127 | 0 | 0 |
| Sri Nallagu Nadar Polytechnic College | `bus-n11953087606` | bus | 16.5 | 16.5 | +0.0 | 194 | 97 | 0 | 0 |
| Sri Nallagu Polytechnic college | `bus-n11953087605` | bus | 19.6 | 19.6 | +0.0 | 214 | 107 | 0 | 0 |
| Sridevi Kuppam main road bus stop | `bus-n10606088293` | bus | 15.9 | 15.9 | +0.0 | 944 | 472 | 0 | 0 |
| Srinivasa Theatre | `bus-n4153840489` | bus | 25.9 | 25.9 | +0.0 | 820 | 410 | 0 | 0 |
| Srinivasa Theatre | `bus-n4153840589` | bus | 24.7 | 24.7 | +0.0 | 810 | 405 | 0 | 0 |
| Srinivasa nagar | `bus-n12188084880` | bus | 17.7 | 17.7 | +0.0 | 1128 | 564 | 0 | 0 |
| Srinivasa nagar | `bus-n12188084881` | bus | 17.8 | 17.8 | +0.0 | 1146 | 573 | 0 | 0 |
| St Mary’s Road | `bus-n3215471512` | bus | 49.2 | 49.2 | +0.0 | 866 | 433 | 0 | 0 |
| St. Johns School Bus stop | `bus-n1015572322` | bus | 9.3 | 9.3 | +0.0 | 948 | 474 | 0 | 0 |
| Stella Maris | `bus-n301736902` | bus | 41.0 | 41.0 | +0.0 | 678 | 339 | 0 | 0 |
| Stella Maris | `bus-n405508932` | bus | 41.2 | 41.2 | +0.0 | 684 | 342 | 0 | 0 |
| Stella Maris College | `bus-n3215488159` | bus | 42.2 | 42.2 | +0.0 | 692 | 346 | 0 | 0 |
| Stella Maris College | `bus-n3216995837` | bus | 39.9 | 39.9 | +0.0 | 692 | 346 | 0 | 0 |
| Sterling | `bus-n3216993078` | bus | 52.4 | 52.4 | +0.0 | 656 | 328 | 0 | 0 |
| Sterling Road | `bus-n3215503639` | bus | 59.1 | 59.1 | +0.0 | 660 | 330 | 0 | 0 |
| Sterling Road | `bus-n344411089` | bus | 57.2 | 57.2 | +0.0 | 622 | 311 | 0 | 0 |
| Subbaraya nagar | `bus-n3872358350` | bus | 9.5 | 9.5 | +0.0 | 442 | 221 | 0 | 0 |
| Sunnambu Kolathur | `bus-n1883603286` | bus | 16.1 | 16.1 | +0.0 | 808 | 404 | 0 | 0 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n1899719797` | bus | 12.7 | 12.7 | +0.0 | 834 | 417 | 0 | 0 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n1899719800` | bus | 12.6 | 12.6 | +0.0 | 844 | 422 | 0 | 0 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n964604586` | bus | 12.6 | 12.6 | +0.0 | 838 | 419 | 0 | 0 |
| T I Miller Bus Stop | `bus-n7185777641` | bus | 13.2 | 13.2 | +0.0 | 622 | 311 | 0 | 0 |
| T I Miller Bus Stop | `bus-n7185834751` | bus | 13.1 | 13.1 | +0.0 | 642 | 321 | 0 | 0 |
| TTK Road | `bus-n303010139` | bus | 68.2 | 68.2 | +0.0 | 598 | 299 | 0 | 0 |
| TTK Road | `bus-n9920387336` | bus | 69.3 | 69.3 | +0.0 | 592 | 296 | 0 | 0 |
| TTK Road Adyar Gate | `bus-n9920387335` | bus | 77.1 | 77.1 | +0.0 | 542 | 271 | 0 | 0 |
| TVS | `bus-n2482014614` | bus | 20.5 | 20.5 | +0.0 | 390 | 195 | 0 | 0 |
| TVS | `bus-n2482014616` | bus | 19.9 | 19.9 | +0.0 | 382 | 191 | 0 | 0 |
| TVS | `bus-n2482014617` | bus | 22.8 | 22.8 | +0.0 | 482 | 241 | 0 | 0 |
| TVS | `bus-n2482014618` | bus | 15.8 | 15.8 | +0.0 | 418 | 209 | 0 | 0 |
| TVS | `bus-n2482014620` | bus | 22.2 | 22.2 | +0.0 | 478 | 239 | 0 | 0 |
| TVS | `bus-n2482014623` | bus | 22.4 | 22.4 | +0.0 | 456 | 228 | 0 | 0 |
| TVS | `bus-n309185820` | bus | 21.4 | 21.4 | +0.0 | 468 | 234 | 0 | 0 |
| TVS | `bus-n309185827` | bus | 22.9 | 22.9 | +0.0 | 498 | 249 | 0 | 0 |
| Taj Connemara | `bus-n9920362744` | bus | 28.8 | 28.8 | +0.0 | 424 | 212 | 0 | 0 |
| Taj Hotel | `bus-n360807295` | bus | 50.7 | 50.7 | +0.0 | 698 | 349 | 0 | 0 |
| Tambaram Kulam Bus stop | `bus-n5304399879` | bus | 9.6 | 9.6 | +0.0 | 896 | 448 | 0 | 0 |
| Tambaram Railway Station | `bus-n442131985` | bus | 10.0 | 10.0 | +0.0 | 640 | 320 | 0 | 0 |
| Tambaram Railway Station | `bus-n9400398391` | bus | 4.0 | 4.0 | +0.0 | 550 | 275 | 0 | 0 |
| Tambaram Railway Station | `bus-n9400398392` | bus | 4.0 | 4.0 | +0.0 | 556 | 278 | 0 | 0 |
| Taramani 100 Feet Road | `bus-n9399815493` | bus | 5.3 | 5.3 | +0.0 | 788 | 394 | 0 | 0 |
| Taramani 100 Feet Road | `bus-n9399815494` | bus | 5.3 | 5.3 | +0.0 | 788 | 394 | 0 | 0 |
| Taramani Guest House | `bus-n330780590` | bus | 17.9 | 17.9 | +0.0 | 480 | 240 | 0 | 0 |
| Taramani Guest House | `bus-n5628388498` | bus | 17.2 | 17.2 | +0.0 | 488 | 244 | 0 | 0 |
| Tcs bus stop | `bus-n10297987466` | bus | 16.5 | 16.5 | +0.0 | 328 | 164 | 0 | 0 |
| Tcs bus stop | `bus-n9932032471` | bus | 16.3 | 16.3 | +0.0 | 356 | 178 | 0 | 0 |
| Tea Kadai | `bus-n4158845697` | bus | 19.7 | 19.7 | +0.0 | 792 | 396 | 0 | 0 |
| Tech Park | `bus-n1676204843` | bus | 9.2 | 9.2 | +0.0 | 370 | 185 | 0 | 0 |
| Tech Park | `bus-n1676204856` | bus | 9.5 | 9.5 | +0.0 | 358 | 179 | 0 | 0 |
| Telephone Exchange Bus Stop | `bus-n7796477452` | bus | 18.6 | 18.6 | +0.0 | 366 | 183 | 0 | 0 |
| Telephone Exchange Bus Stop | `bus-n7796477453` | bus | 18.0 | 18.0 | +0.0 | 366 | 183 | 0 | 0 |
| Thabal Petti | `bus-n1467456714` | bus | 20.0 | 20.0 | +0.0 | 790 | 395 | 0 | 0 |
| Thalankuppam | `bus-n371720100` | bus | 6.0 | 6.0 | +0.0 | 530 | 265 | 0 | 0 |
| Thambiah Road | `bus-n3724408109` | bus | 40.9 | 40.9 | +0.0 | 592 | 296 | 0 | 0 |
| Thandurai Bus Stop | `bus-n5225868729` | bus | 44.7 | 44.7 | +0.0 | 412 | 206 | 0 | 0 |
| The Esplanade | `bus-n9872392719` | bus | 11.0 | 11.0 | +0.0 | 598 | 299 | 0 | 0 |
| Thirumalai Pillai Road | `bus-n729821770` | bus | 56.7 | 56.7 | +0.0 | 660 | 330 | 0 | 0 |
| Thirumanam Chithukkadu | `bus-n9865807493` | bus | 39.2 | 39.2 | +0.0 | 204 | 102 | 0 | 0 |
| Thirumanam Chithukkadu | `bus-n9865807510` | bus | 44.2 | 44.2 | +0.0 | 190 | 95 | 0 | 0 |
| Thirumangalam EB Office | `bus-n11953087613` | bus | 27.3 | 27.3 | +0.0 | 556 | 278 | 0 | 0 |
| Thirumangalam EB Office | `bus-n5373987234` | bus | 54.0 | 54.0 | +0.0 | 1034 | 517 | 0 | 0 |
| Thirumangalam EB Office Bus Stop | `bus-n5239594891` | bus | 53.5 | 53.5 | +0.0 | 976 | 488 | 0 | 0 |
| Thirumangalam Metro | `bus-n5227401703` | bus | 58.4 | 58.4 | +0.0 | 822 | 411 | 0 | 0 |
| Thirumanglam | `bus-n10291068729` | bus | 58.5 | 58.5 | +0.0 | 968 | 484 | 0 | 0 |
| Thirumudivakkam-SIDCO | `bus-n9858326583` | bus | 18.7 | 18.7 | +0.0 | 342 | 171 | 0 | 0 |
| Thirumudivakkam-SIDCO | `bus-n9859553722` | bus | 21.2 | 21.2 | +0.0 | 330 | 165 | 0 | 0 |
| Thirunagar | `bus-n5400382521` | bus | 9.1 | 9.1 | +0.0 | 790 | 395 | 0 | 0 |
| Thiruvanmiyur | `bus-n3247299914` | bus | 37.3 | 37.3 | +0.0 | 804 | 402 | 0 | 0 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n318069500` | bus | 38.8 | 38.8 | +0.0 | 660 | 330 | 0 | 0 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n5631301423` | bus | 38.3 | 38.3 | +0.0 | 658 | 329 | 0 | 0 |
| Thiruvanmiyur Moffusil bus stop | `bus-n246866326` | bus | 37.6 | 37.6 | +0.0 | 696 | 348 | 0 | 0 |
| Thiruvanmiyur Moffusil bus stop | `bus-n5631301107` | bus | 37.9 | 37.9 | +0.0 | 708 | 354 | 0 | 0 |
| Thiruvanmiyur RTO | `bus-n3247310920` | bus | 38.7 | 38.7 | +0.0 | 852 | 426 | 0 | 0 |
| Thiruvanmiyur RTO | `bus-n5332440110` | bus | 39.0 | 39.0 | +0.0 | 846 | 423 | 0 | 0 |
| Thousand Lights | `bus-n316244810` | bus | 20.3 | 20.3 | +0.0 | 622 | 311 | 0 | 0 |
| Thyagaraya Nagar | `bus-n10308012376` | bus | 42.9 | 42.9 | +0.0 | 686 | 343 | 0 | 0 |
| Tidel Park | `bus-n1183430887` | bus | 41.5 | 41.5 | +0.0 | 540 | 270 | 0 | 0 |
| Tidel park | `bus-n1183430763` | bus | 37.5 | 37.5 | +0.0 | 538 | 269 | 0 | 0 |
| Todhunter Nagar | `bus-n9514055816` | bus | 26.6 | 26.6 | +0.0 | 828 | 414 | 0 | 0 |
| Trisulam Airport | `bus-n1703352021` | bus | 36.9 | 36.9 | +0.0 | 336 | 168 | 0 | 0 |
| Trisulam Airport | `bus-n1703352022` | bus | 16.4 | 16.4 | +0.0 | 220 | 110 | 0 | 0 |
| US Embassy | `bus-n9920370156` | bus | 30.6 | 30.6 | +0.0 | 798 | 399 | 0 | 0 |
| UTI Bank | `bus-n9522345424` | bus | 11.0 | 11.0 | +0.0 | 876 | 438 | 0 | 0 |
| UTI Bank | `bus-n9522345425` | bus | 11.6 | 11.6 | +0.0 | 864 | 432 | 0 | 0 |
| UTI Bank | `bus-n9522345426` | bus | 11.0 | 11.0 | +0.0 | 858 | 429 | 0 | 0 |
| Udhayam Theatre | `bus-n11959593359` | bus | 54.8 | 54.8 | +0.0 | 850 | 425 | 0 | 0 |
| Udhayam Theatre | `bus-n11959593360` | bus | 54.0 | 54.0 | +0.0 | 848 | 424 | 0 | 0 |
| Urapakkam School | `bus-n4158510090` | bus | 24.6 | 24.6 | +0.0 | 788 | 394 | 0 | 0 |
| Urapakkam school stop | `bus-n12404453182` | bus | 30.1 | 30.1 | +0.0 | 710 | 355 | 0 | 0 |
| Uthandi | `bus-n3258049393` | bus | 37.3 | 37.3 | +0.0 | 338 | 169 | 0 | 0 |
| Uthandi | `bus-n3261262160` | bus | 36.0 | 36.0 | +0.0 | 322 | 161 | 0 | 0 |
| VGP | `bus-n3258044670` | bus | 29.7 | 29.7 | +0.0 | 680 | 340 | 0 | 0 |
| VGP | `bus-n3261262339` | bus | 28.6 | 28.6 | +0.0 | 678 | 339 | 0 | 0 |
| VHS Hospital | `bus-n1183431007` | bus | 39.6 | 39.6 | +0.0 | 454 | 227 | 0 | 0 |
| VHS Hospital | `bus-n5631301119` | bus | 41.0 | 41.0 | +0.0 | 468 | 234 | 0 | 0 |
| VM Street | `bus-n3216992158` | bus | 40.1 | 40.1 | +0.0 | 748 | 374 | 0 | 0 |
| VOC Nagar Bus Stop | `bus-n6117608083` | bus | 30.2 | 30.2 | +0.0 | 848 | 424 | 0 | 0 |
| Vaanagaram | `bus-n11959665382` | bus | 10.3 | 10.3 | +0.0 | 542 | 271 | 0 | 0 |
| Vadapalani | `bus-n5318529343` | bus | 34.2 | 34.2 | +0.0 | 978 | 489 | 0 | 0 |
| Vadapalani (Nerkundram Pathai) | `bus-n5318530216` | bus | 10.2 | 10.2 | +0.0 | 820 | 410 | 0 | 0 |
| Vadapalani Junction | `bus-n1007625832` | bus | 24.9 | 24.9 | +0.0 | 890 | 445 | 0 | 0 |
| Vadapalani Koil bus stop | `bus-n595706156` | bus | 24.6 | 24.6 | +0.0 | 1032 | 516 | 0 | 0 |
| Valluvar Kottam | `bus-n7871877992` | bus | 50.4 | 50.4 | +0.0 | 790 | 395 | 0 | 0 |
| Valluvar Statue | `bus-n2485153591` | bus | 34.7 | 34.7 | +0.0 | 692 | 346 | 0 | 0 |
| Valluvar Statue | `bus-n3215474364` | bus | 34.8 | 34.8 | +0.0 | 702 | 351 | 0 | 0 |
| Valluvar Statue | `bus-n3216992157` | bus | 33.8 | 33.8 | +0.0 | 740 | 370 | 0 | 0 |
| Valluvar kottam | `bus-n13513843601` | bus | 50.1 | 50.1 | +0.0 | 806 | 403 | 0 | 0 |
| Vanavil | `bus-n301736187` | bus | 45.5 | 45.5 | +0.0 | 686 | 343 | 0 | 0 |
| Vanavil | `bus-n306551395` | bus | 47.9 | 47.9 | +0.0 | 680 | 340 | 0 | 0 |
| Vandalur zoo | `bus-n842831419` | bus | 28.3 | 28.3 | +0.0 | 332 | 166 | 0 | 0 |
| Vani Mahal | `bus-n9514067018` | bus | 48.8 | 48.8 | +0.0 | 664 | 332 | 0 | 0 |
| Vani Mahal | `bus-n9514067019` | bus | 48.5 | 48.5 | +0.0 | 606 | 303 | 0 | 0 |
| Vannanthurai | `bus-n313783576` | bus | 58.4 | 58.4 | +0.0 | 750 | 375 | 0 | 0 |
| Vannanthurai | `bus-n6394588658` | bus | 59.1 | 59.1 | +0.0 | 748 | 374 | 0 | 0 |
| Vanuvampet | `bus-n308811912` | bus | 12.6 | 12.6 | +0.0 | 988 | 494 | 0 | 0 |
| Varadharajapuram | `bus-n9865864093` | bus | 2.1 | 2.1 | +0.0 | 94 | 47 | 0 | 0 |
| Varadharajapuram | `bus-n9865864106` | bus | 18.9 | 18.9 | +0.0 | 190 | 95 | 0 | 0 |
| Varadharajapuram - Rayappa Nagar | `bus-n9859932681` | bus | 32.8 | 32.8 | +0.0 | 354 | 177 | 0 | 0 |
| Varadharajapuram - Rayappa Nagar | `bus-n9859932706` | bus | 70.0 | 70.0 | +0.0 | 300 | 150 | 0 | 0 |
| Varadharajapuram-Kishkinda | `bus-n9858405464` | bus | 41.5 | 41.5 | +0.0 | 188 | 94 | 0 | 0 |
| Varadharajapuram-Kishkinda | `bus-n9859553148` | bus | 36.5 | 36.5 | +0.0 | 170 | 85 | 0 | 0 |
| Velachery Check Post | `bus-n2158620128` | bus | 19.4 | 19.4 | +0.0 | 434 | 217 | 0 | 0 |
| Velachery Check Post | `bus-n2158620129` | bus | 19.9 | 19.9 | +0.0 | 442 | 221 | 0 | 0 |
| Velachery Check Post | `bus-n5631301425` | bus | 19.7 | 19.7 | +0.0 | 426 | 213 | 0 | 0 |
| Velachery Check Post | `bus-n5631301426` | bus | 20.3 | 20.3 | +0.0 | 434 | 217 | 0 | 0 |
| Velachery Railway Station | `bus-n1764308008` | bus | 17.6 | 17.6 | +0.0 | 782 | 391 | 0 | 0 |
| Velachery Railway Station | `bus-n9402008106` | bus | 17.0 | 17.0 | +0.0 | 728 | 364 | 0 | 0 |
| Velachery Vijaya Nagar | `bus-n9401706170` | bus | 19.3 | 19.3 | +0.0 | 976 | 488 | 0 | 0 |
| Velachery Vijayanagar Bus Terminus | `bus-n278744710` | bus | 19.4 | 19.4 | +0.0 | 1002 | 501 | 0 | 0 |
| Velachery Vijaynagar | `bus-n9370524480` | bus | 20.3 | 20.3 | +0.0 | 1016 | 508 | 0 | 0 |
| Velappanchavadi | `bus-n11959665383` | bus | 22.8 | 22.8 | +0.0 | 246 | 123 | 0 | 0 |
| Vengaya Mandi | `bus-n11959664548` | bus | 7.9 | 7.9 | +0.0 | 784 | 392 | 0 | 0 |
| Veppampattu (Madha Koil) | `bus-n10235135130` | bus | 52.6 | 52.6 | +0.0 | 654 | 327 | 0 | 0 |
| Veppampattu (Madha Koil) | `bus-n10235135131` | bus | 53.2 | 53.2 | +0.0 | 666 | 333 | 0 | 0 |
| Vetrilai Thottam | `bus-n11195612546` | bus | 22.7 | 22.7 | +0.0 | 502 | 251 | 0 | 0 |
| Vetrivel Theatre | `bus-n313442701` | bus | 24.2 | 24.2 | +0.0 | 926 | 463 | 0 | 0 |
| Vetrivel Theatre | `bus-n9524666195` | bus | 24.3 | 24.3 | +0.0 | 906 | 453 | 0 | 0 |
| Vettuvankeni | `bus-n3247410861` | bus | 48.9 | 48.9 | +0.0 | 662 | 331 | 0 | 0 |
| Vettuvankeni | `bus-n3247421163` | bus | 43.7 | 43.7 | +0.0 | 646 | 323 | 0 | 0 |
| Vijayakanth Kalyana Mandapam | `bus-n5400380933` | bus | 6.0 | 6.0 | +0.0 | 668 | 334 | 0 | 0 |
| Vijayanagaram | `bus-n9400398348` | bus | 15.4 | 15.4 | +0.0 | 534 | 267 | 0 | 0 |
| Vijayanallur | `bus-n9864935094` | bus | 18.0 | 18.0 | +0.0 | 1058 | 529 | 0 | 0 |
| Virugambakkam | `bus-n3990598049` | bus | 13.6 | 13.6 | +0.0 | 850 | 425 | 0 | 0 |
| Virugambakkam | `bus-n411316688` | bus | 13.5 | 13.5 | +0.0 | 904 | 452 | 0 | 0 |
| Virugambakkam | `bus-n996517630` | bus | 13.3 | 13.3 | +0.0 | 824 | 412 | 0 | 0 |
| Vivekananda College | `bus-n412728360` | bus | 56.1 | 56.1 | +0.0 | 660 | 330 | 0 | 0 |
| Water Tank | `bus-n3258044158` | bus | 50.0 | 50.0 | +0.0 | 276 | 138 | 0 | 0 |
| Water Tank | `bus-n3261264219` | bus | 45.8 | 45.8 | +0.0 | 336 | 168 | 0 | 0 |
| Wavin | `bus-n7796505766` | bus | 16.2 | 16.2 | +0.0 | 606 | 303 | 0 | 0 |
| Wavin | `bus-n7796505767` | bus | 15.6 | 15.6 | +0.0 | 678 | 339 | 0 | 0 |
| West Saidapet | `bus-n2239237792` | bus | 16.6 | 16.6 | +0.0 | 1074 | 537 | 0 | 0 |
| West Saidapet | `bus-n4308329989` | bus | 15.6 | 15.6 | +0.0 | 848 | 424 | 0 | 0 |
| West balaji nagar | `bus-n12202926836` | bus | 11.3 | 11.3 | +0.0 | 706 | 353 | 0 | 0 |
| Women's polytechnic | `bus-n1183430572` | bus | 62.9 | 62.9 | +0.0 | 458 | 229 | 0 | 0 |
| Women's polytechnic | `bus-n1183430650` | bus | 63.4 | 63.4 | +0.0 | 454 | 227 | 0 | 0 |
| Woodlands | `bus-n3215478754` | bus | 47.5 | 47.5 | +0.0 | 686 | 343 | 0 | 0 |
| Woodlands | `bus-n3216998093` | bus | 50.6 | 50.6 | +0.0 | 676 | 338 | 0 | 0 |
| Woodlands | `bus-n378688565` | bus | 29.0 | 29.0 | +0.0 | 758 | 379 | 0 | 0 |
| Woodlands | `bus-n378688568` | bus | 28.5 | 28.5 | +0.0 | 758 | 379 | 0 | 0 |
| Woodlands Theatre | `bus-n1311558790` | bus | 8.9 | 8.9 | +0.0 | 650 | 325 | 0 | 0 |
| Woodlands Theatre / Wesley school | `bus-n1311558791` | bus | 8.1 | 8.1 | +0.0 | 694 | 347 | 0 | 0 |
| YBM Koyambedu | `bus-n6253855210` | bus | 9.8 | 9.8 | +0.0 | 530 | 265 | 0 | 0 |
| Yellow Pages | `bus-n310729808` | bus | 45.4 | 45.4 | +0.0 | 710 | 355 | 0 | 0 |
| Yellow Pages | `bus-n5631301115` | bus | 45.2 | 45.2 | +0.0 | 712 | 356 | 0 | 0 |
| Yellow Pages | `bus-n9734398142` | bus | 41.1 | 41.1 | +0.0 | 750 | 375 | 0 | 0 |
| Yellow Pages | `bus-n9734417426` | bus | 41.6 | 41.6 | +0.0 | 754 | 377 | 0 | 0 |
| kumananchavadi | `bus-n4311241791` | bus | 8.6 | 8.6 | +0.0 | 906 | 453 | 0 | 0 |
| pattabiram bus stop | `bus-n5229995717` | bus | 13.4 | 13.4 | +0.0 | 790 | 395 | 0 | 0 |
| அகரம்தென் | `bus-n5259088435` | bus | 26.4 | 26.4 | +0.0 | 326 | 163 | 0 | 0 |
| அய்யப்பன்தாங்கல் | `bus-n3264828694` | bus | 4.7 | 4.7 | +0.0 | 724 | 362 | 0 | 0 |
| அய்யப்பன்தாங்கல் | `bus-n370969655` | bus | 4.7 | 4.7 | +0.0 | 722 | 361 | 0 | 0 |
| அரசு போக்குவரத்து கழகம் விழுப்புரம்,காஞ்சிபுரம் மண்டலம்,தாம்பரம் பேரூந்து நிலையம் | `bus-n6031412486` | bus | 9.0 | 9.0 | +0.0 | 670 | 335 | 0 | 0 |
| ஆயிரம் விளக்கு | `bus-n5356742026` | bus | 31.1 | 31.1 | +0.0 | 732 | 366 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n301736152` | bus | 63.6 | 63.6 | +0.0 | 720 | 360 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n301736165` | bus | 72.9 | 72.9 | +0.0 | 590 | 295 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n301736913` | bus | 68.7 | 68.7 | +0.0 | 678 | 339 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n343721497` | bus | 73.7 | 73.7 | +0.0 | 608 | 304 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n418116045` | bus | 66.7 | 66.7 | +0.0 | 660 | 330 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n5631301112` | bus | 74.1 | 74.1 | +0.0 | 610 | 305 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n5631301113` | bus | 72.9 | 72.9 | +0.0 | 568 | 284 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n7412932328` | bus | 61.4 | 61.4 | +0.0 | 746 | 373 | 0 | 0 |
| உயர் நீதிமன்றம் | `bus-n2482072933` | bus | 8.7 | 8.7 | +0.0 | 528 | 264 | 0 | 0 |
| உயர் நீதிமன்றம் | `bus-n393765046` | bus | 12.0 | 12.0 | +0.0 | 598 | 299 | 0 | 0 |
| கவுல் பஜார் | `bus-n4666745989` | bus | 17.1 | 17.1 | +0.0 | 560 | 280 | 0 | 0 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n2486085722` | bus | 12.8 | 12.8 | +0.0 | 878 | 439 | 0 | 0 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n4763208284` | bus | 13.1 | 13.1 | +0.0 | 856 | 428 | 0 | 0 |
| கஸ்பாபுரம் | `bus-n5258977225` | bus | 30.9 | 30.9 | +0.0 | 978 | 489 | 0 | 0 |
| காட்டுப்பாக்கம் | `bus-n3264827350` | bus | 8.3 | 8.3 | +0.0 | 888 | 444 | 0 | 0 |
| காட்டுப்பாக்கம் | `bus-n370969649` | bus | 7.1 | 7.1 | +0.0 | 814 | 407 | 0 | 0 |
| கிண்டி | `bus-n5631301429` | bus | 26.1 | 26.1 | +0.0 | 276 | 138 | 0 | 0 |
| கோவிலாம்பாக்கம் | `bus-n1711224934` | bus | 4.8 | 4.8 | +0.0 | 1008 | 504 | 0 | 0 |
| சக்தி நகர் | `bus-n3264869197` | bus | 3.7 | 3.7 | +0.0 | 858 | 429 | 0 | 0 |
| சடையப்பர் கோவில் | `bus-n5259058521` | bus | 36.5 | 36.5 | +0.0 | 576 | 288 | 0 | 0 |
| சின்ன மலை Little Mount Metro | `bus-n3264883515` | bus | 36.7 | 36.7 | +0.0 | 502 | 251 | 0 | 0 |
| சேலையூர் | `bus-n3016138304` | bus | 10.8 | 10.8 | +0.0 | 760 | 380 | 0 | 0 |
| சேலையூர் | `bus-n3016138305` | bus | 11.5 | 11.5 | +0.0 | 768 | 384 | 0 | 0 |
| சைதாப்பேட்டை | `bus-n3263015885` | bus | 19.6 | 19.6 | +0.0 | 878 | 439 | 0 | 0 |
| சைதாப்பேட்டை காவல் நிலையம் | `bus-n3263010049` | bus | 15.6 | 15.6 | +0.0 | 934 | 467 | 0 | 0 |
| சைதாப்பேட்டை பாலம் | `bus-n303512414` | bus | 18.3 | 18.3 | +0.0 | 852 | 426 | 0 | 0 |
| சைதாப்பேட்டை பாலம் | `bus-n306551393` | bus | 16.1 | 16.1 | +0.0 | 834 | 417 | 0 | 0 |
| சோழிங்கநல்லூர் | `bus-n4402620433` | bus | 9.8 | 9.8 | +0.0 | 570 | 285 | 0 | 0 |
| ஜெமினி | `bus-n309323867` | bus | 44.2 | 44.2 | +0.0 | 728 | 364 | 0 | 0 |
| டோல் கேட் | `bus-n964604284` | bus | 0.0 | 0.0 | +0.0 | 50 | 25 | 0 | 0 |
| திருமங்கலம் | `bus-n6518463385` | bus | 58.2 | 58.2 | +0.0 | 990 | 495 | 0 | 0 |
| பதுவஞ்சேரி | `bus-n5259036521` | bus | 32.3 | 32.3 | +0.0 | 824 | 412 | 0 | 0 |
| பரங்கிமலை ரயில் நிலையம் | `bus-n279150540` | bus | 16.3 | 16.3 | +0.0 | 738 | 369 | 0 | 0 |
| பீர்க்கன்கரணை | `bus-n7281748789` | bus | 13.9 | 13.9 | +0.0 | 994 | 497 | 0 | 0 |
| புதுப்பேர் | `bus-n11032338300` | bus | 34.4 | 34.4 | +0.0 | 308 | 154 | 0 | 0 |
| பேசின் பிரிட்ஜ் | `bus-n2495414567` | bus | 24.7 | 24.7 | +0.0 | 730 | 365 | 0 | 0 |
| போரூர் | `bus-n3264825906` | bus | 2.9 | 2.9 | +0.0 | 912 | 456 | 0 | 0 |
| போரூர் | `bus-n370969664` | bus | 3.6 | 3.6 | +0.0 | 842 | 421 | 0 | 0 |
| மியாட் மருத்துவமனை | `bus-n4411798690` | bus | 9.4 | 9.4 | +0.0 | 234 | 117 | 0 | 0 |
| முடிச்சூர் | `bus-n9859933034` | bus | 26.5 | 26.5 | +0.0 | 582 | 291 | 0 | 0 |
| முடிச்சூர் | `bus-n9859933039` | bus | 31.8 | 31.8 | +0.0 | 654 | 327 | 0 | 0 |
| மூவரசம்பட்டு | `bus-n8064696884` | bus | 12.6 | 12.6 | +0.0 | 1034 | 517 | 0 | 0 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n278745849` | bus | 12.1 | 12.1 | +0.0 | 942 | 471 | 0 | 0 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n9417619443` | bus | 11.0 | 11.0 | +0.0 | 912 | 456 | 0 | 0 |
| மூவரசம்பேட்டை | `bus-n310591980` | bus | 11.8 | 11.8 | +0.0 | 1052 | 526 | 0 | 0 |
| AG-DMS | `metro-n6285857249` | metro | 45.6 | 45.6 | +0.0 | 684 | 342 | 0 | 0 |
| Alandur | `metro-n5308690568` | metro | 18.0 | 18.0 | +0.0 | 710 | 355 | 0 | 0 |
| Anna Nagar East | `metro-w1314817097` | metro | 58.2 | 58.2 | +0.0 | 704 | 352 | 0 | 0 |
| Anna Nagar Tower | `metro-w1314817095` | metro | 66.3 | 66.3 | +0.0 | 510 | 255 | 0 | 0 |
| Arumbakkam | `metro-n5319972799` | metro | 9.5 | 9.5 | +0.0 | 972 | 486 | 0 | 0 |
| Ashok Nagar | `metro-n5319972796` | metro | 56.5 | 56.5 | +0.0 | 804 | 402 | 0 | 0 |
| CMBT | `metro-n5321248890` | metro | 26.4 | 26.4 | +0.0 | 636 | 318 | 0 | 0 |
| Chennai International Airport | `metro-n6285857241` | metro | 12.1 | 12.1 | +0.0 | 198 | 99 | 0 | 0 |
| Chennai Metro Central | `metro-n6285857251` | metro | 10.0 | 10.0 | +0.0 | 842 | 421 | 0 | 0 |
| Egmore | `metro-n5329907499` | metro | 18.0 | 18.0 | +0.0 | 678 | 339 | 0 | 0 |
| Ekkattuthangal | `metro-n5319207378` | metro | 20.3 | 20.3 | +0.0 | 898 | 449 | 0 | 0 |
| Government Estate | `metro-n5337407354` | metro | 8.9 | 8.9 | +0.0 | 810 | 405 | 0 | 0 |
| Guindy | `metro-n6285857248` | metro | 52.3 | 52.3 | +0.0 | 394 | 197 | 0 | 0 |
| High Court | `metro-n6397600718` | metro | 7.3 | 7.3 | +0.0 | 656 | 328 | 0 | 0 |
| Iyappanthangal | `metro-n13972514096` | metro | 4.6 | 4.6 | +0.0 | 742 | 371 | 0 | 0 |
| Kaladipet | `metro-n8430636715` | metro | 3.3 | 3.3 | +0.0 | 838 | 419 | 0 | 0 |
| Karayanchavadi | `metro-n13972502091` | metro | 10.3 | 10.3 | +0.0 | 794 | 397 | 0 | 0 |
| Kattupakkam | `metro-n13972497043` | metro | 10.8 | 10.8 | +0.0 | 924 | 462 | 0 | 0 |
| Kilpauk | `metro-n5329907487` | metro | 48.9 | 48.9 | +0.0 | 736 | 368 | 0 | 0 |
| Koyambedu | `metro-n5321248896` | metro | 7.1 | 7.1 | +0.0 | 394 | 197 | 0 | 0 |
| Kumananchavadi | `metro-n13972457964` | metro | 10.8 | 10.8 | +0.0 | 834 | 417 | 0 | 0 |
| LIC | `metro-n5337407350` | metro | 9.5 | 9.5 | +0.0 | 884 | 442 | 0 | 0 |
| Little Mount | `metro-n6285857246` | metro | 39.5 | 39.5 | +0.0 | 400 | 200 | 0 | 0 |
| Mannadi | `metro-n5337658075` | metro | 4.8 | 4.8 | +0.0 | 996 | 498 | 0 | 0 |
| Meenambakkam | `metro-n6285857239` | metro | 21.3 | 21.3 | +0.0 | 150 | 75 | 0 | 0 |
| Nandanam | `metro-n6285857243` | metro | 46.9 | 46.9 | +0.0 | 682 | 341 | 0 | 0 |
| Nanganallur Road | `metro-n6285857237` | metro | 46.1 | 46.1 | +0.0 | 386 | 193 | 0 | 0 |
| Nehru Park | `metro-n5329907490` | metro | 30.4 | 30.4 | +0.0 | 644 | 322 | 0 | 0 |
| New Washermenpet | `metro-n8430636817` | metro | 9.8 | 9.8 | +0.0 | 880 | 440 | 0 | 0 |
| Pachaiyappa's College | `metro-n5329907482` | metro | 36.0 | 36.0 | +0.0 | 622 | 311 | 0 | 0 |
| Poonamallee Bus Stand | `metro-n13972488427` | metro | 5.8 | 5.8 | +0.0 | 718 | 359 | 0 | 0 |
| Poonamallee Bypass | `metro-n13972050953` | metro | 16.2 | 16.2 | +0.0 | 444 | 222 | 0 | 0 |
| Poonamallee Government Hospital | `metro-n13972487793` | metro | 7.7 | 7.7 | +0.0 | 826 | 413 | 0 | 0 |
| Porur Bypass | `metro-n13972063969` | metro | 11.6 | 11.6 | +0.0 | 414 | 207 | 0 | 0 |
| Porur Junction | `metro-n13971965462` | metro | 2.7 | 2.7 | +0.0 | 968 | 484 | 0 | 0 |
| Saidapet | `metro-n5337407333` | metro | 21.7 | 21.7 | +0.0 | 912 | 456 | 0 | 0 |
| Shenoy Nagar | `metro-w393560244` | metro | 40.5 | 40.5 | +0.0 | 1274 | 637 | 0 | 0 |
| Sir Thiyagaraya College | `metro-n8430632406` | metro | 9.7 | 9.7 | +0.0 | 1012 | 506 | 0 | 0 |
| St. Thomas Mount | `metro-n5319202812` | metro | 16.3 | 16.3 | +0.0 | 736 | 368 | 0 | 0 |
| Teynampet | `metro-n6285857242` | metro | 43.5 | 43.5 | +0.0 | 772 | 386 | 0 | 0 |
| Thelliyaragaram | `metro-n13972061019` | metro | 13.6 | 13.6 | +0.0 | 220 | 110 | 0 | 0 |
| Thirumangalam | `metro-w1314817096` | metro | 57.8 | 57.8 | +0.0 | 810 | 405 | 0 | 0 |
| Thiruvotriyur | `metro-n8430636714` | metro | 5.8 | 5.8 | +0.0 | 452 | 226 | 0 | 0 |
| Thiruvottriyur Theradi | `metro-n9580013601` | metro | 2.0 | 2.0 | +0.0 | 806 | 403 | 0 | 0 |
| Thousand Lights | `metro-n6397600723` | metro | 20.2 | 20.2 | +0.0 | 516 | 258 | 0 | 0 |
| Tollgate | `metro-n8430636716` | metro | 13.1 | 13.1 | +0.0 | 810 | 405 | 0 | 0 |
| Tondiarpet | `metro-n8430632416` | metro | 13.6 | 13.6 | +0.0 | 900 | 450 | 0 | 0 |
| Vadapalani | `metro-n5319972798` | metro | 18.3 | 18.3 | +0.0 | 818 | 409 | 0 | 0 |
| Washermenpet | `metro-n5337658099` | metro | 24.5 | 24.5 | +0.0 | 1022 | 511 | 0 | 0 |
| Wimco Nagar | `metro-n8430636713` | metro | 9.7 | 9.7 | +0.0 | 412 | 206 | 0 | 0 |
| Wimco Nagar Depot | `metro-n9857416360` | metro | 7.7 | 7.7 | +0.0 | 620 | 310 | 0 | 0 |
| Chennai Beach | `rail-g05adcb6f18` | mrts | 11.8 | 11.8 | +0.0 | 492 | 246 | 0 | 0 |
| Chennai Fort | `rail-g97d715686f` | mrts | 21.0 | 21.0 | +0.0 | 542 | 271 | 0 | 0 |
| Chepauk | `rail-g8af90664c7` | mrts | 19.6 | 19.6 | +0.0 | 550 | 275 | 0 | 0 |
| Chintadripet | `rail-gd6106223eb` | mrts | 19.1 | 19.1 | +0.0 | 606 | 303 | 0 | 0 |
| Greenways Road | `rail-g345c0df9dd` | mrts | 57.9 | 57.9 | +0.0 | 290 | 145 | 0 | 0 |
| Indira Nagar | `rail-gc154e68e9d` | mrts | 63.3 | 63.3 | +0.0 | 474 | 237 | 0 | 0 |
| Kasturba Nagar | `rail-g61643e5381` | mrts | 44.8 | 44.8 | +0.0 | 442 | 221 | 0 | 0 |
| Kotturpuram | `rail-g668f16d728` | mrts | 40.9 | 40.9 | +0.0 | 406 | 203 | 0 | 0 |
| Light House | `rail-geb6691e58c` | mrts | 25.1 | 25.1 | +0.0 | 694 | 347 | 0 | 0 |
| Mandaveli | `rail-gf7c0af1477` | mrts | 59.5 | 59.5 | +0.0 | 800 | 400 | 0 | 0 |
| Mundakakanni Amman Koil | `rail-gc002506b41` | mrts | 25.1 | 25.1 | +0.0 | 828 | 414 | 0 | 0 |
| Park Town | `rail-gee131fa273` | mrts | 15.0 | 15.0 | +0.0 | 546 | 273 | 0 | 0 |
| Perungudi | `rail-gc211c0aec7` | mrts | 15.2 | 15.2 | +0.0 | 988 | 494 | 0 | 0 |
| Puzhuthivakkam | `rail-n5311755243` | mrts | 9.6 | 9.6 | +0.0 | 954 | 477 | 0 | 0 |
| St Thomas Mount | `rail-g4757d39fb5` | mrts | 15.6 | 15.6 | +0.0 | 754 | 377 | 0 | 0 |
| Taramani | `rail-gf207975506` | mrts | 4.1 | 4.1 | +0.0 | 1020 | 510 | 0 | 0 |
| Thirumayilai | `rail-gc9377c854f` | mrts | 40.8 | 40.8 | +0.0 | 746 | 373 | 0 | 0 |
| Thiruvallikeni | `rail-gbf230a5b2e` | mrts | 20.1 | 20.1 | +0.0 | 688 | 344 | 0 | 0 |
| Thiruvanmiyur | `rail-g5ccc15f0da` | mrts | 40.6 | 40.6 | +0.0 | 586 | 293 | 0 | 0 |
| Velachery | `rail-ga512d772ec` | mrts | 13.6 | 13.6 | +0.0 | 546 | 273 | 0 | 0 |
| Ambattur | `rail-g0be383fc9d` | suburban_rail | 6.5 | 6.5 | +0.0 | 646 | 323 | 0 | 0 |
| Annanur | `rail-g80a3e58c81` | suburban_rail | 33.4 | 33.4 | +0.0 | 694 | 347 | 0 | 0 |
| Attipattu | `rail-gde70c6548b` | suburban_rail | 64.3 | 64.3 | +0.0 | 650 | 325 | 0 | 0 |
| Attipattu Pudunagar | `rail-g410d58a181` | suburban_rail | 31.2 | 31.2 | +0.0 | 532 | 266 | 0 | 0 |
| Avadi | `rail-g1377af3376` | suburban_rail | 12.0 | 12.0 | +0.0 | 700 | 350 | 0 | 0 |
| Basin Bridge | `rail-gb6dfc692ed` | suburban_rail | 31.6 | 31.6 | +0.0 | 512 | 256 | 0 | 0 |
| Carriage Works | `rail-g3dfba2c4c5` | suburban_rail | 28.3 | 28.3 | +0.0 | 572 | 286 | 0 | 0 |
| Chennai Central | `rail-gae26d96af8` | suburban_rail | 8.3 | 8.3 | +0.0 | 770 | 385 | 0 | 0 |
| Chennai Egmore | `rail-g9fa6322d8b` | suburban_rail | 19.4 | 19.4 | +0.0 | 620 | 310 | 0 | 0 |
| Chennai Park | `rail-g5a8668bc75` | suburban_rail | 9.6 | 9.6 | +0.0 | 852 | 426 | 0 | 0 |
| Chetpet | `rail-g83fd4e11c9` | suburban_rail | 37.3 | 37.3 | +0.0 | 782 | 391 | 0 | 0 |
| Chromepet | `rail-g672dc57e1d` | suburban_rail | 14.1 | 14.1 | +0.0 | 612 | 306 | 0 | 0 |
| Ennore | `rail-g5788c2cf0e` | suburban_rail | 8.2 | 8.2 | +0.0 | 392 | 196 | 0 | 0 |
| Guduvancheri | `rail-g037c49b125` | suburban_rail | 10.5 | 10.5 | +0.0 | 532 | 266 | 0 | 0 |
| Guindy | `rail-g5c0fa32d18` | suburban_rail | 45.5 | 45.5 | +0.0 | 426 | 213 | 0 | 0 |
| Hindu College | `rail-g7138b805a4` | suburban_rail | 29.3 | 29.3 | +0.0 | 736 | 368 | 0 | 0 |
| Kathikivakkam | `rail-gecd2ce11a0` | suburban_rail | 47.1 | 47.1 | +0.0 | 174 | 87 | 0 | 0 |
| Kattangulathur | `rail-g8d5bad3e53` | suburban_rail | 17.9 | 17.9 | +0.0 | 470 | 235 | 0 | 0 |
| Kodambakkam | `rail-g073d3e5620` | suburban_rail | 42.1 | 42.1 | +0.0 | 760 | 380 | 0 | 0 |
| Korattur | `rail-gef8e0e900c` | suburban_rail | 10.0 | 10.0 | +0.0 | 662 | 331 | 0 | 0 |
| Korukkupet | `rail-g5e417a4c94` | suburban_rail | 3.6 | 3.6 | +0.0 | 1112 | 556 | 0 | 0 |
| Loco Works | `rail-g74efa4c143` | suburban_rail | 49.8 | 49.8 | +0.0 | 474 | 237 | 0 | 0 |
| Mambalam | `rail-g67f9474187` | suburban_rail | 20.0 | 20.0 | +0.0 | 660 | 330 | 0 | 0 |
| Meenambakkam | `rail-ge1532d8df3` | suburban_rail | 31.6 | 31.6 | +0.0 | 266 | 133 | 0 | 0 |
| Minijur | `rail-g164189d95e` | suburban_rail | 34.5 | 34.5 | +0.0 | 446 | 223 | 0 | 0 |
| Nandiambakkam | `rail-gaaa3066347` | suburban_rail | 74.6 | 74.6 | +0.0 | 418 | 209 | 0 | 0 |
| Nungambakkam | `rail-g88755f54aa` | suburban_rail | 39.9 | 39.9 | +0.0 | 672 | 336 | 0 | 0 |
| Pallavaram | `rail-ga44ed19abb` | suburban_rail | 9.3 | 9.3 | +0.0 | 706 | 353 | 0 | 0 |
| Pattabiram | `rail-g89cbd09e70` | suburban_rail | 14.7 | 14.7 | +0.0 | 910 | 455 | 0 | 0 |
| Pattaravakkam | `rail-g1fae57168f` | suburban_rail | 6.8 | 6.8 | +0.0 | 588 | 294 | 0 | 0 |
| Pazhavanthangal | `rail-g3bd7127bf8` | suburban_rail | 10.5 | 10.5 | +0.0 | 610 | 305 | 0 | 0 |
| Perambur | `rail-g03c00f7f50` | suburban_rail | 26.9 | 26.9 | +0.0 | 870 | 435 | 0 | 0 |
| Perungalathur | `rail-gf32d603dbc` | suburban_rail | 9.2 | 9.2 | +0.0 | 782 | 391 | 0 | 0 |
| Potheri | `rail-g798ec5a0c5` | suburban_rail | 40.9 | 40.9 | +0.0 | 504 | 252 | 0 | 0 |
| Putlur | `rail-g7f18e01ddd` | suburban_rail | 55.7 | 55.7 | +0.0 | 574 | 287 | 0 | 0 |
| Royapuram | `rail-gaa53615e72` | suburban_rail | 25.6 | 25.6 | +0.0 | 618 | 309 | 0 | 0 |
| Saidapet | `rail-g16175bd72f` | suburban_rail | 14.2 | 14.2 | +0.0 | 956 | 478 | 0 | 0 |
| Sevvapet Road | `rail-gcd41141ffb` | suburban_rail | 68.1 | 68.1 | +0.0 | 722 | 361 | 0 | 0 |
| Tambaram | `rail-g103b3f1891` | suburban_rail | 10.8 | 10.8 | +0.0 | 594 | 297 | 0 | 0 |
| Tambaram Sanatorium | `rail-ga78037f4b3` | suburban_rail | 12.1 | 12.1 | +0.0 | 430 | 215 | 0 | 0 |
| Thirumullaivoil | `rail-gc197637e61` | suburban_rail | 22.6 | 22.6 | +0.0 | 726 | 363 | 0 | 0 |
| Thiruvallur | `rail-gcde3a887e2` | suburban_rail | 8.4 | 8.4 | +0.0 | 522 | 261 | 0 | 0 |
| Thiruvottiyur | `rail-ge1410ee009` | suburban_rail | 4.2 | 4.2 | +0.0 | 478 | 239 | 0 | 0 |
| Tiruninravur | `rail-g8bae676875` | suburban_rail | 25.7 | 25.7 | +0.0 | 948 | 474 | 0 | 0 |
| Tirusulam | `rail-ga6c8e4dabc` | suburban_rail | 17.4 | 17.4 | +0.0 | 184 | 92 | 0 | 0 |
| Tondiarpet | `rail-g5cd217dab1` | suburban_rail | 12.2 | 12.2 | +0.0 | 722 | 361 | 0 | 0 |
| Urappakkam | `rail-g182fff4729` | suburban_rail | 33.1 | 33.1 | +0.0 | 688 | 344 | 0 | 0 |
| V.O.C. Nagar | `rail-g084de88028` | suburban_rail | 34.0 | 34.0 | +0.0 | 200 | 100 | 0 | 0 |
| Vandalur | `rail-gb282916411` | suburban_rail | 27.7 | 27.7 | +0.0 | 528 | 264 | 0 | 0 |
| Veppambattu | `rail-gca939c9cc5` | suburban_rail | 58.9 | 58.9 | +0.0 | 360 | 180 | 0 | 0 |
| Villivakkam | `rail-ge6f92fffee` | suburban_rail | 6.1 | 6.1 | +0.0 | 1016 | 508 | 0 | 0 |
| Vyasarpadi Jeeva | `rail-gcee5f41b09` | suburban_rail | 20.7 | 20.7 | +0.0 | 880 | 440 | 0 | 0 |
| Washermanpet | `rail-g616e5460bc` | suburban_rail | 22.4 | 22.4 | +0.0 | 1036 | 518 | 0 | 0 |
| Wimco Nagar | `rail-g859510010f` | suburban_rail | 7.1 | 7.1 | +0.0 | 532 | 266 | 0 | 0 |
