# Run compared with an earlier run

- New run: `outputs/chennai/run/current`
- Earlier run: `outputs/chennai/run/archive/20261129104832-5ae9e28b`
- New run: 1,166 stops, 1,166 complete, 0 failed, 0 pending
- Earlier run: 1,179 stops, 1,179 complete, 0 failed, 0 pending

Matched by `stop_id`; matched stops have the same mode and coordinates. Differences are new minus earlier, in percentage points.

## Settings that differ

| Setting | Earlier | New |
| --- | --- | --- |
| method | bbox | network |
| snap_ambiguous_extra_m | (not set) | 20.0 |
| snap_ambiguous_min_snap_m | (not set) | 5.0 |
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
| All | 1166 | 8 | 6.60 | 4.30 | 19.82 | -2.67 | 182 | 320 | 656 | 66.0 | 27.14 | 24.47 |
| bus | 1041 | 7 | 6.27 | 4.20 | 18.50 | -2.81 | 167 | 291 | 600 | 59.7 | 27.48 | 24.67 |
| metro | 51 | 1 | 6.22 | 4.30 | 15.60 | -3.95 | 10 | 16 | 27 | 46.7 | 21.79 | 17.84 |
| mrts | 20 | 0 | 8.39 | 5.90 | 20.09 | -0.10 | 0 | 3 | 10 | 36.9 | 28.13 | 28.04 |
| suburban_rail | 54 | 0 | 12.72 | 6.25 | 37.52 | +0.24 | 5 | 10 | 19 | 66.0 | 25.29 | 25.53 |

## Segments and streets

A street is a segment's geometry, ignoring direction. These totals add up the compared stops, so a street near two stops counts twice.

| Measure | Earlier | New |
| --- | --- | --- |
| Segments | 388,569 | 191,065 |
| Streets | 388,569 | 191,065 |
| Streets saved as more than one segment | 0 | 0 |

| Check | Streets | Stops affected |
| --- | --- | --- |
| Only in the earlier run | 202082 | 1165 |
| Only in the new run | 4578 | 1099 |
| In both, NDVI differs by more than 0.0001 or only one has a value | 0 | 0 |
| In both, shaded status differs | 2954 | 960 |

Largest NDVI difference on a street both runs have: 0.0000.

## Walk distance (new run)

- Streets in both runs but trimmed in the new one: 34,813. Their NDVI is not part of the NDVI check above.
- Over the new run's stops: 39,081 trimmed streets, 14,896 streets with under 10 m reached, 12,366.7 km reached.
- Snap distance: median 5.1 m, largest 315.4 m.

A flag marks a stop for review and does not change its score.

| Flag | Stops |
| --- | --- |
| far_snap | 1 |
| far_scored | 1 |
| walk_ends_early | 5 |
| ambiguous_side | 226 |
| level_rule_applied | 27 |

### Flagged stops

| Stop | ID | Flags | Snap (m) | Nearest scored (m) | Reached (m) | Farthest walk (m) |
| --- | --- | --- | --- | --- | --- | --- |
| Nandanam Officers Enclave | `bus-n10036499426` | ambiguous_side | 5.7 | 5.7 | 7149.4 | 600.0 |
| Vadapalani Junction | `bus-n1007625832` | level_rule_applied | 4.4 | 2.6 | 16218.3 | 600.0 |
| Moolakothalam | `bus-n10115681436` | ambiguous_side | 7.8 | 7.8 | 7169.4 | 600.0 |
| Rampuram MIOT Hospital | `bus-n1015556637` | ambiguous_side | 7.6 | 7.6 | 6514.2 | 600.0 |
| MIOT Hospital | `bus-n1015562222` | ambiguous_side | 5.9 | 5.9 | 6507.4 | 600.0 |
| Pilliayar Koil | `bus-n1015583945` | ambiguous_side | 11.5 | 11.5 | 15984.8 | 600.0 |
| Ashok Pillar | `bus-n1024562407` | ambiguous_side | 20.9 | 20.9 | 11747.0 | 600.0 |
| Island Grounds | `bus-n10536304467` | ambiguous_side | 6.7 | 6.7 | 6585.3 | 600.0 |
| Payaigada | `bus-n10798124380` | ambiguous_side | 6.9 | 6.9 | 13840.2 | 600.0 |
| Govardanagiri | `bus-n11195612552` | ambiguous_side | 8.6 | 8.6 | 13125.8 | 600.0 |
| Kannigapuram | `bus-n11195612556` | ambiguous_side | 12.1 | 12.1 | 13548.2 | 600.0 |
| Tidel park | `bus-n1183430763` | ambiguous_side | 8.6 | 8.6 | 8344.9 | 600.0 |
| Tidel Park | `bus-n1183430887` | ambiguous_side | 5.9 | 5.9 | 6382.6 | 600.0 |
| Avadi Market | `bus-n1185703062` | ambiguous_side | 32.4 | 32.4 | 10453.6 | 600.0 |
| Sri Nallagu Polytechnic college | `bus-n11953087605` | ambiguous_side | 6.9 | 6.9 | 4309.4 | 600.0 |
| BSNL | `bus-n11959593357` | ambiguous_side | 5.4 | 5.4 | 13879.0 | 600.0 |
| Jawaharlal Nehru Road | `bus-n11959617427` | ambiguous_side | 8.6 | 8.6 | 15697.5 | 600.0 |
| Nerkundram | `bus-n11959664547` | ambiguous_side | 8.1 | 8.1 | 7116.3 | 600.0 |
| Vengaya Mandi | `bus-n11959664548` | ambiguous_side | 10.4 | 10.4 | 12678.2 | 600.0 |
| Bus stop 2 | `bus-n12076683371` | far_snap, far_scored | 315.4 | 315.4 | 1791.6 | 600.0 |
| Urapakkam school stop | `bus-n12404453182` | ambiguous_side | 5.5 | 5.5 | 8871.7 | 600.0 |
| Ponniyamman Koyil | `bus-n12986110301` | ambiguous_side | 6.7 | 6.7 | 8215.7 | 600.0 |
| (unnamed) | `bus-n13414854084` | ambiguous_side | 6.5 | 6.5 | 4278.9 | 600.0 |
| Kottivakkam | `bus-n1457114934` | ambiguous_side | 18.7 | 18.7 | 13609.5 | 600.0 |
| Oil Mill | `bus-n1666841444` | ambiguous_side | 5.7 | 5.7 | 10414.9 | 600.0 |
| Tech Park | `bus-n1676204843` | ambiguous_side | 6.1 | 6.1 | 5008.1 | 600.0 |
| Spastic Society | `bus-n1676204850` | ambiguous_side | 6.7 | 6.7 | 5909.4 | 600.0 |
| Tech Park | `bus-n1676204856` | ambiguous_side | 6.6 | 6.6 | 4495.1 | 600.0 |
| C.I.T. Colony | `bus-n1685049528` | ambiguous_side | 5.7 | 5.7 | 13020.9 | 600.0 |
| S.Kolathur Vinayagapuram Stop | `bus-n1899719037` | ambiguous_side | 7.6 | 7.6 | 10551.4 | 600.0 |
| (unnamed) | `bus-n1899719039` | ambiguous_side | 8.4 | 8.4 | 11327.4 | 600.0 |
| Narayana puram | `bus-n1899720980` | walk_ends_early | 3.2 | 3.2 | 59.4 | 59.4 |
| Kaiveli | `bus-n1949567462` | ambiguous_side, level_rule_applied | 13.7 | 6.5 | 9757.3 | 600.0 |
| Kaiveli | `bus-n1949567464` | ambiguous_side | 11.2 | 11.2 | 3459.7 | 600.0 |
| Eachankadu junction | `bus-n2039504294` | ambiguous_side, level_rule_applied | 6.7 | 1.8 | 11863.7 | 600.0 |
| Lakshmi Nagar | `bus-n2072482089` | ambiguous_side | 7.2 | 7.2 | 7707.0 | 600.0 |
| Pallikaranai | `bus-n2077234674` | ambiguous_side | 11.8 | 11.8 | 12246.3 | 600.0 |
| TVS | `bus-n2482014614` | ambiguous_side | 6.1 | 6.1 | 6929.9 | 600.0 |
| TVS | `bus-n2482014616` | ambiguous_side | 6.0 | 6.0 | 7038.1 | 600.0 |
| TVS | `bus-n2482014617` | ambiguous_side | 5.0 | 5.0 | 6669.7 | 600.0 |
| TVS | `bus-n2482014620` | ambiguous_side | 5.1 | 5.1 | 6884.8 | 600.0 |
| General Hospital | `bus-n2482072866` | ambiguous_side | 9.1 | 9.1 | 13517.5 | 600.0 |
| General Hospital | `bus-n2482072867` | ambiguous_side | 9.5 | 9.5 | 13714.9 | 600.0 |
| General Hospital | `bus-n2482072870` | ambiguous_side | 9.1 | 9.1 | 13759.2 | 600.0 |
| General Hospital (Central) | `bus-n2482072873` | ambiguous_side | 10.1 | 10.1 | 13794.8 | 600.0 |
| LIC | `bus-n2482072875` | ambiguous_side | 5.6 | 5.6 | 7953.9 | 600.0 |
| LIC | `bus-n2482072877` | ambiguous_side | 6.0 | 6.0 | 7892.5 | 600.0 |
| L.I.C | `bus-n2482072878` | ambiguous_side | 6.4 | 6.4 | 9348.1 | 600.0 |
| Pallavan Salai | `bus-n2482072921` | ambiguous_side | 10.8 | 10.8 | 7156.3 | 600.0 |
| உயர் நீதிமன்றம் | `bus-n2482072933` | ambiguous_side | 7.8 | 7.8 | 8732.9 | 600.0 |
| Valluvar Statue | `bus-n2485153591` | ambiguous_side | 6.2 | 6.2 | 14154.5 | 600.0 |
| (unnamed) | `bus-n2485153597` | ambiguous_side | 5.5 | 5.5 | 12599.9 | 600.0 |
| Beach Station | `bus-n2486226653` | ambiguous_side | 5.1 | 5.1 | 8913.0 | 600.0 |
| (unnamed) | `bus-n2486226658` | ambiguous_side | 12.0 | 12.0 | 12462.3 | 600.0 |
| Sathya Studio | `bus-n249497892` | walk_ends_early | 0.4 | 0.4 | 491.5 | 436.7 |
| Rajakadai | `bus-n2583555195` | ambiguous_side | 6.9 | 6.9 | 14139.8 | 600.0 |
| Adyar Depot | `bus-n2587520213` | ambiguous_side | 9.8 | 9.8 | 12096.1 | 600.0 |
| Sathya Studio | `bus-n2587520244` | ambiguous_side | 9.1 | 9.1 | 4127.2 | 600.0 |
| Sathya Studio | `bus-n2587520245` | ambiguous_side | 7.7 | 7.7 | 4336.6 | 600.0 |
| Sathya Studio | `bus-n2587520246` | ambiguous_side | 7.3 | 7.3 | 4528.6 | 600.0 |
| Sathya Studio | `bus-n2587520247` | ambiguous_side | 7.4 | 7.4 | 4744.1 | 600.0 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n278745849` | ambiguous_side | 6.0 | 6.0 | 16561.7 | 600.0 |
| Selayur | `bus-n3016141193` | ambiguous_side | 7.5 | 7.5 | 12178.8 | 600.0 |
| Stella Maris | `bus-n301736902` | ambiguous_side | 9.4 | 9.4 | 12418.8 | 600.0 |
| ஆழ்வார் பேட்டை | `bus-n301736913` | ambiguous_side | 10.2 | 10.2 | 12408.9 | 600.0 |
| General Hospital | `bus-n303284240` | ambiguous_side | 8.7 | 8.7 | 13273.3 | 600.0 |
| Nandanam YMCA | `bus-n303510894` | ambiguous_side | 8.8 | 8.8 | 6116.0 | 600.0 |
| சைதாப்பேட்டை பாலம் | `bus-n303512414` | ambiguous_side | 7.5 | 7.5 | 4297.5 | 600.0 |
| Commissioner Office | `bus-n303695784` | ambiguous_side | 5.6 | 5.6 | 11742.2 | 600.0 |
| Aalandur Metro | `bus-n304920824` | ambiguous_side | 14.1 | 14.1 | 8377.9 | 600.0 |
| (unnamed) | `bus-n304920825` | ambiguous_side | 11.8 | 11.8 | 10477.1 | 600.0 |
| Sadasiva Nagar | `bus-n305478863` | ambiguous_side | 8.7 | 8.7 | 13110.6 | 600.0 |
| சைதாப்பேட்டை பாலம் | `bus-n306551393` | ambiguous_side | 15.9 | 15.9 | 10207.0 | 600.0 |
| Simson | `bus-n309062093` | ambiguous_side | 12.9 | 12.9 | 9696.5 | 600.0 |
| LIC | `bus-n309185812` | ambiguous_side | 5.3 | 5.3 | 8017.4 | 600.0 |
| TVS | `bus-n309185820` | ambiguous_side | 5.8 | 5.8 | 6827.7 | 600.0 |
| Kaiveli | `bus-n310593794` | ambiguous_side | 6.0 | 6.0 | 9596.8 | 600.0 |
| Luz Corner | `bus-n3215469782` | ambiguous_side | 17.7 | 17.7 | 8873.8 | 600.0 |
| VM Street | `bus-n3216992158` | ambiguous_side | 7.2 | 7.2 | 11015.0 | 600.0 |
| Woodlands | `bus-n3216998093` | ambiguous_side | 5.9 | 5.9 | 9600.0 | 600.0 |
| Luz Corner | `bus-n3216998713` | ambiguous_side | 13.7 | 13.7 | 7732.5 | 600.0 |
| Andhra Mahila Sabha | `bus-n3217004886` | ambiguous_side | 5.0 | 5.0 | 3594.4 | 600.0 |
| Jayanthi Theatre | `bus-n3217006341` | ambiguous_side | 6.6 | 6.6 | 14257.3 | 600.0 |
| Kottivakkam | `bus-n3247388390` | ambiguous_side | 17.3 | 17.3 | 13279.3 | 600.0 |
| IIT/CLRI | `bus-n325191941` | ambiguous_side | 8.8 | 8.8 | 7585.8 | 600.0 |
| VGP | `bus-n3261262339` | ambiguous_side | 7.7 | 7.7 | 11994.7 | 600.0 |
| Gandhi Mandapam | `bus-n3263003853` | ambiguous_side | 7.7 | 7.7 | 5454.4 | 600.0 |
| Anna University | `bus-n3263017226` | ambiguous_side | 7.2 | 7.2 | 3604.6 | 600.0 |
| Sakthi Nagar | `bus-n3264825519` | ambiguous_side | 5.3 | 5.3 | 11803.2 | 600.0 |
| Banyan Tree | `bus-n334713155` | walk_ends_early | 2.0 | 2.0 | 491.5 | 477.0 |
| Malar Hospital | `bus-n334713159` | ambiguous_side | 6.9 | 6.9 | 12040.7 | 600.0 |
| (unnamed) | `bus-n353719171` | ambiguous_side | 11.0 | 11.0 | 5321.8 | 600.0 |
| Egmore Station | `bus-n355550113` | ambiguous_side | 6.6 | 6.6 | 7867.6 | 600.0 |
| Ice House stop | `bus-n356274121` | ambiguous_side | 5.9 | 5.9 | 11434.2 | 600.0 |
| Nandambakkam | `bus-n365957307` | ambiguous_side | 7.9 | 7.9 | 7181.4 | 600.0 |
| (unnamed) | `bus-n370969686` | ambiguous_side | 7.4 | 7.4 | 6662.8 | 600.0 |
| (unnamed) | `bus-n370969689` | ambiguous_side | 8.9 | 8.9 | 10607.2 | 600.0 |
| Moon lite | `bus-n370969702` | ambiguous_side | 9.5 | 9.5 | 3896.7 | 600.0 |
| Holy Angels Convent | `bus-n3725571283` | ambiguous_side | 6.6 | 6.6 | 11182.1 | 600.0 |
| (unnamed) | `bus-n373156194` | ambiguous_side | 38.4 | 38.4 | 3446.2 | 600.0 |
| Muthamizh Nagar | `bus-n3742401984` | ambiguous_side | 6.7 | 6.7 | 14652.7 | 600.0 |
| Woodlands | `bus-n378688565` | ambiguous_side | 10.4 | 10.4 | 13208.4 | 600.0 |
| Woodlands | `bus-n378688568` | ambiguous_side | 5.7 | 5.7 | 10689.3 | 600.0 |
| (unnamed) | `bus-n386002530` | ambiguous_side | 7.4 | 7.4 | 10349.3 | 600.0 |
| (unnamed) | `bus-n393765035` | ambiguous_side | 5.2 | 5.2 | 7473.0 | 600.0 |
| Law College | `bus-n393765044` | ambiguous_side | 6.0 | 6.0 | 12695.8 | 600.0 |
| Luz Corner | `bus-n407981751` | ambiguous_side | 20.4 | 20.4 | 7500.4 | 600.0 |
| Mylapore Tank | `bus-n410614397` | ambiguous_side | 7.3 | 7.3 | 10246.5 | 600.0 |
| Luz Corner | `bus-n410615353` | ambiguous_side | 17.1 | 17.1 | 5409.5 | 600.0 |
| Royapettah Hospital | `bus-n414712723` | ambiguous_side | 16.1 | 16.1 | 11803.5 | 600.0 |
| Royapettah Hospital | `bus-n414712727` | ambiguous_side | 6.2 | 6.2 | 11861.3 | 600.0 |
| (unnamed) | `bus-n414714010` | ambiguous_side | 5.1 | 5.1 | 7998.9 | 600.0 |
| Tea Kadai | `bus-n4158845697` | ambiguous_side | 11.5 | 11.5 | 9642.1 | 600.0 |
| Luz Corner | `bus-n416412294` | ambiguous_side | 15.3 | 15.3 | 7641.9 | 600.0 |
| (unnamed) | `bus-n418116041` | ambiguous_side | 6.8 | 6.8 | 12964.2 | 600.0 |
| Narada Gana Sabha | `bus-n418116044` | ambiguous_side | 8.8 | 8.8 | 9450.8 | 600.0 |
| (unnamed) | `bus-n4421948893` | ambiguous_side | 8.2 | 8.2 | 3406.1 | 600.0 |
| pattabiram bus stop | `bus-n5229995717` | ambiguous_side | 7.8 | 7.8 | 11360.0 | 600.0 |
| CPWD Quarters Bus Stop | `bus-n5320093328` | ambiguous_side | 9.6 | 9.6 | 10166.5 | 600.0 |
| Thiruvanmiyur RTO | `bus-n5332440110` | ambiguous_side | 6.0 | 6.0 | 15421.8 | 600.0 |
| Aringar Anna Arch | `bus-n5336301540` | ambiguous_side | 24.5 | 24.5 | 3587.9 | 600.0 |
| S. S. Super Market Bus Stop | `bus-n5336309429` | ambiguous_side | 9.1 | 9.1 | 12175.7 | 600.0 |
| Kandasamy College | `bus-n5338606922` | ambiguous_side | 5.8 | 5.8 | 12990.0 | 600.0 |
| Ayyappan Kovil | `bus-n5338616524` | ambiguous_side | 8.1 | 8.1 | 13610.1 | 600.0 |
| ஆயிரம் விளக்கு | `bus-n5356742026` | ambiguous_side | 9.2 | 9.2 | 7460.2 | 600.0 |
| Thirumangalam EB Office | `bus-n5373987234` | ambiguous_side | 6.5 | 6.5 | 19313.7 | 600.0 |
| Collector Nagar | `bus-n5394814347` | ambiguous_side | 7.7 | 7.7 | 13505.9 | 600.0 |
| Collector Nagar | `bus-n5394822729` | ambiguous_side | 14.6 | 14.6 | 13522.8 | 600.0 |
| Vijayakanth Kalyana Mandapam | `bus-n5400380933` | ambiguous_side, level_rule_applied | 7.4 | 0.8 | 9820.0 | 600.0 |
| CPWD Quarters Bus Stop | `bus-n5400381038` | ambiguous_side | 12.2 | 12.2 | 5817.1 | 600.0 |
| Sivan Kovil | `bus-n5400381618` | ambiguous_side | 5.9 | 5.9 | 14851.9 | 600.0 |
| MMDA | `bus-n5400382522` | ambiguous_side | 7.0 | 7.0 | 11856.1 | 600.0 |
| Race Course (Guindy) | `bus-n5486499215` | ambiguous_side | 8.6 | 8.6 | 4998.1 | 600.0 |
| Marudeeswarar Temple | `bus-n5631301095` | ambiguous_side | 11.7 | 11.7 | 12206.8 | 600.0 |
| Malar Hospital | `bus-n5631301100` | ambiguous_side | 6.6 | 6.6 | 12727.9 | 600.0 |
| Malar Hospital | `bus-n5631301101` | ambiguous_side | 6.7 | 6.7 | 9962.7 | 600.0 |
| Poonamallee | `bus-n5631301105` | ambiguous_side | 5.8 | 5.8 | 13880.2 | 600.0 |
| Jayanti | `bus-n5631301117` | ambiguous_side | 6.8 | 6.8 | 15096.8 | 600.0 |
| VHS Hospital | `bus-n5631301119` | ambiguous_side | 15.5 | 15.5 | 5751.6 | 600.0 |
| Adyar | `bus-n5631301421` | ambiguous_side | 5.7 | 5.7 | 11511.0 | 600.0 |
| IIT Gate Bus Stop | `bus-n5631301422` | ambiguous_side | 11.8 | 11.8 | 6170.9 | 600.0 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n5631301423` | ambiguous_side | 8.1 | 8.1 | 12055.1 | 600.0 |
| கிண்டி | `bus-n5631301429` | ambiguous_side | 5.8 | 5.8 | 6668.3 | 600.0 |
| Aalaiamman Koil | `bus-n571352244` | ambiguous_side | 7.5 | 7.5 | 9897.1 | 600.0 |
| Kesavardhini bus stop | `bus-n597593840` | ambiguous_side | 7.2 | 7.2 | 14749.4 | 600.0 |
| YBM Koyambedu | `bus-n6253855210` | ambiguous_side | 15.9 | 15.9 | 10631.6 | 600.0 |
| (unnamed) | `bus-n6367914551` | ambiguous_side | 18.9 | 18.9 | 8678.5 | 600.0 |
| (unnamed) | `bus-n7056229385` | ambiguous_side | 5.9 | 5.9 | 8115.9 | 600.0 |
| T I Miller Bus Stop | `bus-n7185834751` | ambiguous_side | 12.6 | 12.6 | 8366.2 | 600.0 |
| பீர்க்கன்கரணை | `bus-n7281748789` | ambiguous_side, level_rule_applied | 17.5 | 7.6 | 7947.9 | 600.0 |
| ஆழ்வார் பேட்டை | `bus-n7412932328` | ambiguous_side | 52.0 | 52.0 | 7109.1 | 600.0 |
| Telephone Exchange Bus Stop | `bus-n7796477453` | ambiguous_side | 11.9 | 11.9 | 9946.5 | 600.0 |
| Wavin | `bus-n7796505767` | ambiguous_side | 5.4 | 5.4 | 8663.7 | 600.0 |
| Golden Flats | `bus-n7869100702` | ambiguous_side | 5.0 | 5.0 | 15365.5 | 600.0 |
| Dunlop | `bus-n7869208199` | ambiguous_side | 5.2 | 5.2 | 8098.0 | 600.0 |
| Sembakkam | `bus-n7966811036` | ambiguous_side | 5.5 | 5.5 | 10422.6 | 600.0 |
| Otteri | `bus-n812316994` | level_rule_applied | 6.2 | 6.2 | 6618.4 | 600.0 |
| Olympia Tech Park | `bus-n9370267245` | ambiguous_side | 7.1 | 7.1 | 10122.5 | 600.0 |
| Taramani 100 Feet Road | `bus-n9399815494` | level_rule_applied | 7.3 | 7.3 | 16051.9 | 600.0 |
| Jeyachandran | `bus-n9400398353` | ambiguous_side | 5.1 | 5.1 | 11301.5 | 600.0 |
| Tambaram Railway Station | `bus-n9400398391` | ambiguous_side | 6.8 | 6.8 | 7039.9 | 600.0 |
| Velachery Vijaya Nagar | `bus-n9401706170` | ambiguous_side | 10.2 | 10.2 | 13834.4 | 600.0 |
| Velachery Railway Station | `bus-n9402008106` | ambiguous_side | 16.9 | 16.9 | 8899.5 | 600.0 |
| Jeyachandran stores | `bus-n9402032617` | ambiguous_side | 9.3 | 9.3 | 14183.5 | 600.0 |
| Balaiah Garden | `bus-n9412787725` | ambiguous_side | 5.4 | 5.4 | 13980.7 | 600.0 |
| Aalandur Metro | `bus-n9514055812` | level_rule_applied | 13.2 | 11.4 | 10171.5 | 600.0 |
| Pillayar Koil | `bus-n9536043083` | ambiguous_side | 7.6 | 7.6 | 18812.7 | 600.0 |
| Guindy Race Course | `bus-n9554140669` | ambiguous_side | 6.5 | 6.5 | 3274.4 | 600.0 |
| Nanganallur Metro Station | `bus-n9554140671` | ambiguous_side | 5.6 | 5.6 | 5831.1 | 600.0 |
| The Esplanade | `bus-n9872392719` | ambiguous_side | 5.9 | 5.9 | 13456.9 | 600.0 |
| Anna Nagar Roundtana | `bus-n9894539902` | ambiguous_side | 9.1 | 9.1 | 13946.6 | 600.0 |
| Ganesh Nagar | `bus-n9916421668` | ambiguous_side | 5.8 | 5.8 | 13695.5 | 600.0 |
| Nandanam YMCA | `bus-n9918041829` | ambiguous_side | 7.1 | 7.1 | 7846.3 | 600.0 |
| US Embassy | `bus-n9920370156` | ambiguous_side | 6.9 | 6.9 | 8652.5 | 600.0 |
| LIC | `bus-n9920387333` | ambiguous_side | 8.0 | 8.0 | 7836.4 | 600.0 |
| Kotturpuram Bridge | `bus-n9920387338` | ambiguous_side | 8.5 | 8.5 | 10482.6 | 600.0 |
| Thelliyaragaram | `metro-n13972061019` | ambiguous_side | 12.2 | 12.2 | 4087.1 | 600.0 |
| Porur Bypass | `metro-n13972063969` | ambiguous_side | 9.9 | 9.9 | 8428.5 | 600.0 |
| Kattupakkam | `metro-n13972497043` | ambiguous_side | 6.2 | 6.2 | 8349.8 | 600.0 |
| Iyappanthangal | `metro-n13972514096` | ambiguous_side | 9.6 | 9.6 | 11891.0 | 600.0 |
| Alandur | `metro-n5308690568` | ambiguous_side | 22.9 | 22.9 | 9328.4 | 600.0 |
| St. Thomas Mount | `metro-n5319202812` | level_rule_applied | 43.4 | 43.4 | 5780.5 | 600.0 |
| Ekkattuthangal | `metro-n5319207378` | ambiguous_side | 5.7 | 5.7 | 12462.3 | 600.0 |
| Vadapalani | `metro-n5319972798` | ambiguous_side, level_rule_applied | 11.7 | 6.6 | 13534.1 | 600.0 |
| CMBT | `metro-n5321248890` | ambiguous_side | 51.4 | 51.4 | 4111.0 | 600.0 |
| Koyambedu | `metro-n5321248896` | ambiguous_side | 12.7 | 12.7 | 7547.6 | 600.0 |
| Pachaiyappa's College | `metro-n5329907482` | ambiguous_side | 7.8 | 7.8 | 8271.6 | 600.0 |
| Government Estate | `metro-n5337407354` | ambiguous_side | 18.2 | 18.2 | 11104.2 | 600.0 |
| Nanganallur Road | `metro-n6285857237` | ambiguous_side | 6.5 | 6.5 | 3266.3 | 600.0 |
| Meenambakkam | `metro-n6285857239` | ambiguous_side, level_rule_applied | 6.6 | 1.5 | 5813.5 | 600.0 |
| Chennai International Airport | `metro-n6285857241` | ambiguous_side | 23.0 | 23.0 | 5405.1 | 600.0 |
| Guindy | `metro-n6285857248` | ambiguous_side | 13.9 | 13.9 | 2368.5 | 600.0 |
| Wimco Nagar | `metro-n8430636713` | ambiguous_side | 8.7 | 8.7 | 11709.3 | 600.0 |
| Thiruvotriyur | `metro-n8430636714` | ambiguous_side | 6.0 | 6.0 | 8294.4 | 600.0 |
| Kaladipet | `metro-n8430636715` | ambiguous_side | 5.5 | 5.5 | 14662.2 | 600.0 |
| Tollgate | `metro-n8430636716` | ambiguous_side | 7.2 | 7.2 | 12405.5 | 600.0 |
| New Washermenpet | `metro-n8430636817` | ambiguous_side | 8.3 | 8.3 | 11914.4 | 600.0 |
| Guduvancheri | `rail-g037c49b125` | level_rule_applied | 41.4 | 41.4 | 4154.0 | 600.0 |
| Chennai Beach | `rail-g05adcb6f18` | ambiguous_side | 42.0 | 42.0 | 5235.9 | 600.0 |
| Kodambakkam | `rail-g073d3e5620` | ambiguous_side | 42.1 | 42.1 | 12463.4 | 600.0 |
| Ambattur | `rail-g0be383fc9d` | walk_ends_early, level_rule_applied | 20.6 | 20.3 | 59.7 | 46.5 |
| Tambaram | `rail-g103b3f1891` | ambiguous_side | 17.6 | 17.6 | 12082.5 | 600.0 |
| Avadi | `rail-g1377af3376` | ambiguous_side | 43.6 | 43.6 | 11742.3 | 600.0 |
| Urappakkam | `rail-g182fff4729` | ambiguous_side | 36.8 | 36.8 | 7352.3 | 600.0 |
| Greenways Road | `rail-g345c0df9dd` | ambiguous_side | 12.6 | 12.6 | 6435.0 | 600.0 |
| St Thomas Mount | `rail-g4757d39fb5` | level_rule_applied | 50.0 | 50.0 | 5633.2 | 600.0 |
| Guindy | `rail-g5c0fa32d18` | ambiguous_side | 41.7 | 41.7 | 4929.7 | 600.0 |
| Thiruvanmiyur | `rail-g5ccc15f0da` | ambiguous_side | 36.3 | 36.3 | 8873.0 | 600.0 |
| Tondiarpet | `rail-g5cd217dab1` | level_rule_applied | 53.6 | 53.6 | 6409.7 | 600.0 |
| Korukkupet | `rail-g5e417a4c94` | level_rule_applied | 31.7 | 31.7 | 8368.6 | 600.0 |
| Kasturba Nagar | `rail-g61643e5381` | ambiguous_side | 25.3 | 25.3 | 8628.9 | 600.0 |
| Kotturpuram | `rail-g668f16d728` | ambiguous_side | 28.5 | 28.5 | 4790.6 | 600.0 |
| Chromepet | `rail-g672dc57e1d` | ambiguous_side, level_rule_applied | 31.4 | 13.8 | 3740.6 | 600.0 |
| Loco Works | `rail-g74efa4c143` | ambiguous_side | 45.2 | 45.2 | 6866.8 | 600.0 |
| Potheri | `rail-g798ec5a0c5` | walk_ends_early, ambiguous_side, level_rule_applied | 27.1 | 26.1 | 74.7 | 74.7 |
| Annanur | `rail-g80a3e58c81` | ambiguous_side | 79.5 | 79.5 | 4121.3 | 600.0 |
| Chetpet | `rail-g83fd4e11c9` | ambiguous_side | 22.1 | 22.1 | 8740.8 | 600.0 |
| Wimco Nagar | `rail-g859510010f` | ambiguous_side | 46.4 | 46.4 | 9111.8 | 600.0 |
| Pattabiram | `rail-g89cbd09e70` | ambiguous_side, level_rule_applied | 36.9 | 36.9 | 7347.3 | 600.0 |
| Chepauk | `rail-g8af90664c7` | ambiguous_side, level_rule_applied | 13.2 | 10.5 | 3386.4 | 600.0 |
| Chennai Fort | `rail-g97d715686f` | ambiguous_side | 31.1 | 31.1 | 3151.3 | 600.0 |
| Pallavaram | `rail-ga44ed19abb` | ambiguous_side | 22.9 | 22.9 | 6020.3 | 600.0 |
| Velachery | `rail-ga512d772ec` | ambiguous_side | 26.0 | 26.0 | 4788.2 | 600.0 |
| Vandalur | `rail-gb282916411` | ambiguous_side, level_rule_applied | 34.9 | 24.7 | 3926.4 | 600.0 |
| Thiruvallikeni | `rail-gbf230a5b2e` | ambiguous_side, level_rule_applied | 15.8 | 10.0 | 14186.0 | 600.0 |
| Mundakakanni Amman Koil | `rail-gc002506b41` | ambiguous_side | 17.3 | 17.3 | 10299.9 | 600.0 |
| Indira Nagar | `rail-gc154e68e9d` | ambiguous_side | 28.4 | 28.4 | 6966.1 | 600.0 |
| Thirumullaivoil | `rail-gc197637e61` | level_rule_applied | 14.9 | 6.8 | 11409.5 | 600.0 |
| Perungudi | `rail-gc211c0aec7` | ambiguous_side | 45.7 | 45.7 | 12087.3 | 600.0 |
| Thirumayilai | `rail-gc9377c854f` | ambiguous_side | 21.5 | 21.5 | 8881.2 | 600.0 |
| Veppambattu | `rail-gca939c9cc5` | ambiguous_side | 62.1 | 62.1 | 5739.1 | 600.0 |
| Thiruvallur | `rail-gcde3a887e2` | ambiguous_side | 40.7 | 40.7 | 7481.2 | 600.0 |
| Chintadripet | `rail-gd6106223eb` | ambiguous_side | 23.6 | 23.6 | 9115.7 | 600.0 |
| Attipattu | `rail-gde70c6548b` | ambiguous_side | 44.3 | 44.3 | 5881.4 | 600.0 |
| Thiruvottiyur | `rail-ge1410ee009` | level_rule_applied | 17.1 | 17.1 | 1498.3 | 600.0 |
| Villivakkam | `rail-ge6f92fffee` | level_rule_applied | 10.4 | 10.4 | 5336.5 | 600.0 |
| Light House | `rail-geb6691e58c` | ambiguous_side, level_rule_applied | 25.5 | 11.3 | 9733.1 | 600.0 |
| Kathikivakkam | `rail-gecd2ce11a0` | ambiguous_side | 44.9 | 44.9 | 3914.8 | 600.0 |
| Korattur | `rail-gef8e0e900c` | ambiguous_side | 30.6 | 30.6 | 6061.6 | 600.0 |
| Taramani | `rail-gf207975506` | ambiguous_side | 37.3 | 37.3 | 7703.1 | 600.0 |
| Perungalathur | `rail-gf32d603dbc` | ambiguous_side, level_rule_applied | 27.1 | 27.1 | 6137.4 | 600.0 |
| Mandaveli | `rail-gf7c0af1477` | ambiguous_side | 24.4 | 24.4 | 14716.5 | 600.0 |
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
| Without | 1166 | 8 | 6.60 | 4.30 | 19.82 | -2.67 | 182 | 320 | 656 | 66.0 | 27.14 | 24.47 |

## 5 largest differences

| Stop | ID | Mode | Earlier | New | Diff | Segments | Without NDVI | Streets only earlier | Streets only new | Streets with changed shading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V.O.C. Nagar | `rail-g084de88028` | suburban_rail | 34.0 | 100.0 | +66.0 | 100 → 3 | 0 → 0 | 100 | 3 | 0 |
| Banyan Tree | `bus-n334713155` | bus | 59.7 | 0.0 | -59.7 | 129 → 1 | 0 → 0 | 129 | 1 | 0 |
| கிண்டி | `bus-n5631301429` | bus | 26.1 | 79.7 | +53.6 | 138 → 74 | 0 → 0 | 138 | 74 | 0 |
| Carriage Works | `rail-g3dfba2c4c5` | suburban_rail | 28.3 | 77.8 | +49.5 | 286 → 45 | 0 → 0 | 241 | 0 | 1 |
| Guindy | `metro-n6285857248` | metro | 52.3 | 5.6 | -46.7 | 197 → 36 | 0 → 0 | 163 | 2 | 1 |

1158 stop(s) have a different score.

## Removed stops (in the earlier run only; not in any summary)

| ID | Mode | Earlier result | Earlier segments | Why removed |
| --- | --- | --- | --- | --- |
| `bus-n2245351858` | bus | 30.0% | 100 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n330654132` | bus | 5.7% | 281 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n330780587` | bus | 24.5% | 139 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n330780590` | bus | 17.9% | 240 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n330780591` | bus | 8.1% | 223 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n4384995092` | bus | 54.4% | 103 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n4385019891` | bus | 54.4% | 103 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n4385019892` | bus | 47.4% | 97 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n4385062589` | bus | 69.2% | 13 | IIT Madras campus shuttle stop (operator tag missing in OSM; inside the campus boundary), not public transit |
| `bus-n4385062689` | bus | 69.2% | 26 | IIT Madras campus shuttle stop (operator tag missing in OSM; inside the campus boundary), not public transit |
| `bus-n5628388498` | bus | 17.2% | 244 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n5632367706` | bus | 48.0% | 50 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| `bus-n5632367707` | bus | 51.1% | 47 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |

## Added stops (in the new run only; not in any summary)

None.

## In both runs but not compared

None.

## Every compared stop

| Stop | ID | Mode | Earlier score | New score | Diff | Earlier segments | New segments | Earlier without NDVI | New without NDVI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (unnamed) | `bus-n1109183357` | bus | 11.2 | 9.5 | -1.7 | 581 | 252 | 0 | 0 |
| (unnamed) | `bus-n11228615338` | bus | 35.0 | 29.9 | -5.1 | 329 | 177 | 0 | 0 |
| (unnamed) | `bus-n11454500629` | bus | 35.0 | 16.8 | -18.2 | 469 | 184 | 0 | 0 |
| (unnamed) | `bus-n11454501196` | bus | 15.0 | 3.2 | -11.8 | 314 | 154 | 0 | 0 |
| (unnamed) | `bus-n11468853773` | bus | 9.5 | 7.3 | -2.2 | 200 | 55 | 0 | 0 |
| (unnamed) | `bus-n11915150830` | bus | 12.4 | 7.3 | -5.1 | 429 | 192 | 0 | 0 |
| (unnamed) | `bus-n12114421266` | bus | 23.9 | 11.7 | -12.2 | 142 | 60 | 0 | 0 |
| (unnamed) | `bus-n12167706507` | bus | 36.1 | 43.6 | +7.5 | 606 | 374 | 0 | 0 |
| (unnamed) | `bus-n12169680535` | bus | 54.3 | 48.9 | -5.4 | 422 | 235 | 0 | 0 |
| (unnamed) | `bus-n12169680536` | bus | 54.3 | 49.3 | -5.0 | 409 | 229 | 0 | 0 |
| (unnamed) | `bus-n12458688674` | bus | 9.9 | 8.2 | -1.7 | 425 | 147 | 0 | 0 |
| (unnamed) | `bus-n12581554803` | bus | 7.8 | 4.7 | -3.1 | 294 | 86 | 0 | 0 |
| (unnamed) | `bus-n12581635599` | bus | 13.6 | 25.0 | +11.4 | 324 | 120 | 0 | 0 |
| (unnamed) | `bus-n12581645338` | bus | 7.5 | 10.0 | +2.5 | 319 | 160 | 0 | 0 |
| (unnamed) | `bus-n13414854084` | bus | 20.5 | 20.0 | -0.5 | 44 | 35 | 0 | 0 |
| (unnamed) | `bus-n13645694601` | bus | 11.6 | 10.4 | -1.2 | 352 | 173 | 0 | 0 |
| (unnamed) | `bus-n1676252666` | bus | 49.7 | 44.1 | -5.6 | 378 | 188 | 0 | 0 |
| (unnamed) | `bus-n1863536092` | bus | 21.0 | 17.5 | -3.5 | 463 | 269 | 0 | 0 |
| (unnamed) | `bus-n1899719039` | bus | 15.9 | 10.8 | -5.1 | 396 | 185 | 0 | 0 |
| (unnamed) | `bus-n2142333096` | bus | 15.6 | 10.6 | -5.0 | 302 | 170 | 0 | 0 |
| (unnamed) | `bus-n2145429148` | bus | 20.6 | 18.4 | -2.2 | 456 | 245 | 0 | 0 |
| (unnamed) | `bus-n2241072260` | bus | 17.1 | 11.5 | -5.6 | 486 | 191 | 0 | 0 |
| (unnamed) | `bus-n2271085296` | bus | 23.8 | 12.8 | -11.0 | 349 | 148 | 0 | 0 |
| (unnamed) | `bus-n2482075367` | bus | 11.8 | 12.6 | +0.8 | 493 | 294 | 0 | 0 |
| (unnamed) | `bus-n2482301305` | bus | 50.4 | 53.7 | +3.3 | 405 | 218 | 0 | 0 |
| (unnamed) | `bus-n2482301372` | bus | 45.5 | 52.0 | +6.5 | 356 | 175 | 0 | 0 |
| (unnamed) | `bus-n2485153597` | bus | 35.2 | 31.1 | -4.1 | 338 | 177 | 0 | 0 |
| (unnamed) | `bus-n2485980398` | bus | 2.8 | 1.4 | -1.4 | 471 | 290 | 0 | 0 |
| (unnamed) | `bus-n2486085724` | bus | 11.6 | 13.3 | +1.7 | 464 | 241 | 0 | 0 |
| (unnamed) | `bus-n2486106727` | bus | 72.4 | 82.1 | +9.7 | 272 | 134 | 0 | 0 |
| (unnamed) | `bus-n2486226652` | bus | 4.0 | 3.8 | -0.2 | 299 | 212 | 0 | 0 |
| (unnamed) | `bus-n2486226657` | bus | 12.5 | 7.0 | -5.5 | 527 | 315 | 0 | 0 |
| (unnamed) | `bus-n2486226658` | bus | 12.8 | 13.5 | +0.7 | 321 | 185 | 0 | 0 |
| (unnamed) | `bus-n2486226659` | bus | 24.3 | 25.1 | +0.8 | 437 | 235 | 0 | 0 |
| (unnamed) | `bus-n2489157878` | bus | 15.7 | 23.5 | +7.8 | 293 | 187 | 0 | 0 |
| (unnamed) | `bus-n2515095267` | bus | 15.4 | 16.4 | +1.0 | 475 | 287 | 0 | 0 |
| (unnamed) | `bus-n262666364` | bus | 20.8 | 22.6 | +1.8 | 361 | 230 | 0 | 0 |
| (unnamed) | `bus-n303010141` | bus | 47.3 | 50.4 | +3.1 | 395 | 121 | 0 | 0 |
| (unnamed) | `bus-n303536869` | bus | 82.9 | 87.5 | +4.6 | 245 | 128 | 0 | 0 |
| (unnamed) | `bus-n303536872` | bus | 66.1 | 62.0 | -4.1 | 387 | 229 | 0 | 0 |
| (unnamed) | `bus-n303569588` | bus | 68.9 | 67.1 | -1.8 | 257 | 164 | 0 | 0 |
| (unnamed) | `bus-n303695815` | bus | 14.2 | 13.0 | -1.2 | 373 | 138 | 0 | 0 |
| (unnamed) | `bus-n304908971` | bus | 55.7 | 64.2 | +8.5 | 357 | 190 | 0 | 0 |
| (unnamed) | `bus-n304920825` | bus | 18.8 | 15.8 | -3.0 | 324 | 177 | 0 | 0 |
| (unnamed) | `bus-n309323593` | bus | 60.3 | 58.1 | -2.2 | 325 | 191 | 0 | 0 |
| (unnamed) | `bus-n313135889` | bus | 24.3 | 15.9 | -8.4 | 313 | 170 | 0 | 0 |
| (unnamed) | `bus-n316244808` | bus | 22.6 | 26.9 | +4.3 | 349 | 145 | 0 | 0 |
| (unnamed) | `bus-n319473140` | bus | 49.7 | 50.0 | +0.3 | 181 | 138 | 0 | 0 |
| (unnamed) | `bus-n3258047142` | bus | 35.6 | 34.9 | -0.7 | 118 | 83 | 0 | 0 |
| (unnamed) | `bus-n334222809` | bus | 44.3 | 41.9 | -2.4 | 348 | 179 | 0 | 0 |
| (unnamed) | `bus-n353719171` | bus | 14.5 | 15.3 | +0.8 | 110 | 72 | 0 | 0 |
| (unnamed) | `bus-n360807238` | bus | 53.8 | 61.2 | +7.4 | 359 | 183 | 0 | 0 |
| (unnamed) | `bus-n370969652` | bus | 7.2 | 2.6 | -4.6 | 414 | 189 | 0 | 0 |
| (unnamed) | `bus-n370969661` | bus | 16.7 | 7.5 | -9.2 | 96 | 40 | 0 | 0 |
| (unnamed) | `bus-n370969668` | bus | 19.0 | 7.1 | -11.9 | 84 | 42 | 0 | 0 |
| (unnamed) | `bus-n370969686` | bus | 7.7 | 1.9 | -5.8 | 389 | 105 | 0 | 0 |
| (unnamed) | `bus-n370969689` | bus | 7.6 | 5.1 | -2.5 | 393 | 175 | 0 | 0 |
| (unnamed) | `bus-n3724408110` | bus | 42.7 | 37.7 | -5.0 | 302 | 162 | 0 | 0 |
| (unnamed) | `bus-n373156194` | bus | 16.9 | 30.3 | +13.4 | 178 | 33 | 0 | 0 |
| (unnamed) | `bus-n373156202` | bus | 10.9 | 10.2 | -0.7 | 450 | 303 | 0 | 0 |
| (unnamed) | `bus-n373169717` | bus | 2.0 | 2.6 | +0.6 | 296 | 191 | 0 | 0 |
| (unnamed) | `bus-n373169886` | bus | 2.3 | 2.9 | +0.6 | 399 | 207 | 0 | 0 |
| (unnamed) | `bus-n3732413818` | bus | 60.9 | 64.5 | +3.6 | 343 | 169 | 0 | 0 |
| (unnamed) | `bus-n3732415367` | bus | 57.8 | 68.0 | +10.2 | 334 | 153 | 0 | 0 |
| (unnamed) | `bus-n386002530` | bus | 48.1 | 49.6 | +1.5 | 285 | 133 | 0 | 0 |
| (unnamed) | `bus-n386002531` | bus | 55.9 | 56.5 | +0.6 | 261 | 184 | 0 | 0 |
| (unnamed) | `bus-n393765035` | bus | 7.7 | 9.6 | +1.9 | 259 | 115 | 0 | 0 |
| (unnamed) | `bus-n400900464` | bus | 33.3 | 22.1 | -11.2 | 477 | 249 | 0 | 0 |
| (unnamed) | `bus-n400900776` | bus | 22.8 | 14.6 | -8.2 | 347 | 144 | 0 | 0 |
| (unnamed) | `bus-n401880700` | bus | 16.6 | 15.0 | -1.6 | 319 | 213 | 0 | 0 |
| (unnamed) | `bus-n402290952` | bus | 4.4 | 4.8 | +0.4 | 388 | 189 | 0 | 0 |
| (unnamed) | `bus-n402292545` | bus | 20.3 | 22.4 | +2.1 | 418 | 241 | 0 | 0 |
| (unnamed) | `bus-n407983130` | bus | 50.8 | 54.3 | +3.5 | 360 | 151 | 0 | 0 |
| (unnamed) | `bus-n410293823` | bus | 49.6 | 44.1 | -5.5 | 377 | 195 | 0 | 0 |
| (unnamed) | `bus-n410293824` | bus | 47.4 | 47.5 | +0.1 | 386 | 198 | 0 | 0 |
| (unnamed) | `bus-n410613378` | bus | 55.8 | 58.2 | +2.4 | 421 | 184 | 0 | 0 |
| (unnamed) | `bus-n413858335` | bus | 23.3 | 15.8 | -7.5 | 417 | 209 | 0 | 0 |
| (unnamed) | `bus-n414713529` | bus | 25.3 | 23.1 | -2.2 | 162 | 108 | 0 | 0 |
| (unnamed) | `bus-n414713705` | bus | 34.1 | 26.8 | -7.3 | 123 | 82 | 0 | 0 |
| (unnamed) | `bus-n414713706` | bus | 26.2 | 24.1 | -2.1 | 172 | 108 | 0 | 0 |
| (unnamed) | `bus-n414714010` | bus | 30.6 | 18.1 | -12.5 | 121 | 83 | 0 | 0 |
| (unnamed) | `bus-n415913900` | bus | 46.3 | 39.6 | -6.7 | 326 | 144 | 0 | 0 |
| (unnamed) | `bus-n416412351` | bus | 35.2 | 32.6 | -2.6 | 400 | 132 | 0 | 0 |
| (unnamed) | `bus-n417750649` | bus | 52.7 | 66.8 | +14.1 | 334 | 193 | 0 | 0 |
| (unnamed) | `bus-n418116041` | bus | 56.3 | 58.6 | +2.3 | 419 | 215 | 0 | 0 |
| (unnamed) | `bus-n4221545249` | bus | 44.3 | 56.8 | +12.5 | 244 | 95 | 0 | 0 |
| (unnamed) | `bus-n4221545250` | bus | 44.4 | 56.8 | +12.4 | 241 | 95 | 0 | 0 |
| (unnamed) | `bus-n4221545251` | bus | 44.0 | 56.2 | +12.2 | 243 | 96 | 0 | 0 |
| (unnamed) | `bus-n4411849791` | bus | 30.1 | 29.9 | -0.2 | 193 | 127 | 0 | 0 |
| (unnamed) | `bus-n4411855089` | bus | 7.6 | 4.6 | -3.0 | 131 | 87 | 0 | 0 |
| (unnamed) | `bus-n4421925892` | bus | 50.0 | 79.3 | +29.3 | 202 | 58 | 0 | 0 |
| (unnamed) | `bus-n4421948893` | bus | 29.2 | 70.7 | +41.5 | 120 | 41 | 0 | 0 |
| (unnamed) | `bus-n4524178989` | bus | 39.5 | 41.1 | +1.6 | 81 | 56 | 0 | 0 |
| (unnamed) | `bus-n459632401` | bus | 22.9 | 23.6 | +0.7 | 376 | 203 | 0 | 0 |
| (unnamed) | `bus-n459633603` | bus | 22.9 | 23.2 | +0.3 | 376 | 211 | 0 | 0 |
| (unnamed) | `bus-n459633606` | bus | 29.2 | 20.7 | -8.5 | 408 | 227 | 0 | 0 |
| (unnamed) | `bus-n4732042730` | bus | 5.8 | 8.0 | +2.2 | 379 | 199 | 0 | 0 |
| (unnamed) | `bus-n4758897023` | bus | 34.6 | 41.7 | +7.1 | 52 | 36 | 0 | 0 |
| (unnamed) | `bus-n4758897025` | bus | 77.8 | 58.5 | -19.3 | 90 | 41 | 0 | 0 |
| (unnamed) | `bus-n4758901321` | bus | 0.3 | 0.0 | -0.3 | 397 | 267 | 0 | 0 |
| (unnamed) | `bus-n4763212040` | bus | 35.9 | 34.7 | -1.2 | 357 | 190 | 0 | 0 |
| (unnamed) | `bus-n4763212995` | bus | 25.5 | 34.9 | +9.4 | 318 | 152 | 0 | 0 |
| (unnamed) | `bus-n4763213172` | bus | 21.6 | 36.1 | +14.5 | 329 | 144 | 0 | 0 |
| (unnamed) | `bus-n4785434123` | bus | 7.5 | 12.9 | +5.4 | 561 | 280 | 0 | 0 |
| (unnamed) | `bus-n4788407922` | bus | 23.4 | 22.4 | -1.0 | 508 | 312 | 0 | 0 |
| (unnamed) | `bus-n4789389223` | bus | 26.3 | 35.9 | +9.6 | 445 | 223 | 0 | 0 |
| (unnamed) | `bus-n4864012223` | bus | 26.4 | 30.9 | +4.5 | 440 | 246 | 0 | 0 |
| (unnamed) | `bus-n4948353021` | bus | 77.6 | 86.4 | +8.8 | 263 | 125 | 0 | 0 |
| (unnamed) | `bus-n5258976322` | bus | 39.2 | 34.5 | -4.7 | 227 | 168 | 0 | 0 |
| (unnamed) | `bus-n5259114725` | bus | 26.9 | 18.9 | -8.0 | 375 | 180 | 0 | 0 |
| (unnamed) | `bus-n5259129622` | bus | 20.0 | 15.6 | -4.4 | 255 | 96 | 0 | 0 |
| (unnamed) | `bus-n5259141322` | bus | 17.6 | 14.5 | -3.1 | 427 | 241 | 0 | 0 |
| (unnamed) | `bus-n5631301098` | bus | 24.3 | 16.3 | -8.0 | 313 | 172 | 0 | 0 |
| (unnamed) | `bus-n5631301102` | bus | 46.3 | 39.6 | -6.7 | 326 | 144 | 0 | 0 |
| (unnamed) | `bus-n5631301109` | bus | 19.9 | 22.6 | +2.7 | 357 | 230 | 0 | 0 |
| (unnamed) | `bus-n5631301110` | bus | 15.5 | 10.5 | -5.0 | 303 | 171 | 0 | 0 |
| (unnamed) | `bus-n5631301111` | bus | 16.0 | 10.5 | -5.5 | 294 | 162 | 0 | 0 |
| (unnamed) | `bus-n604693344` | bus | 18.7 | 15.0 | -3.7 | 552 | 293 | 0 | 0 |
| (unnamed) | `bus-n6367914551` | bus | 32.1 | 19.0 | -13.1 | 140 | 105 | 0 | 0 |
| (unnamed) | `bus-n675752169` | bus | 21.0 | 20.6 | -0.4 | 385 | 189 | 0 | 0 |
| (unnamed) | `bus-n7056229385` | bus | 25.2 | 28.2 | +3.0 | 242 | 103 | 0 | 0 |
| (unnamed) | `bus-n9514055804` | bus | 14.6 | 12.2 | -2.4 | 513 | 287 | 0 | 0 |
| (unnamed) | `bus-n959609084` | bus | 39.1 | 51.5 | +12.4 | 402 | 99 | 0 | 0 |
| (unnamed) | `bus-n9734428259` | bus | 33.1 | 39.8 | +6.7 | 372 | 133 | 0 | 0 |
| (unnamed) | `bus-n9849242230` | bus | 60.0 | 49.1 | -10.9 | 160 | 108 | 0 | 0 |
| (unnamed) | `bus-n9858006769` | bus | 28.0 | 11.9 | -16.1 | 150 | 59 | 0 | 0 |
| (unnamed) | `bus-n9858006821` | bus | 26.3 | 14.7 | -11.6 | 171 | 68 | 0 | 0 |
| (unnamed) | `bus-n9858006847` | bus | 23.2 | 12.0 | -11.2 | 155 | 108 | 0 | 0 |
| (unnamed) | `bus-n9859637919` | bus | 25.7 | 11.8 | -13.9 | 144 | 51 | 0 | 0 |
| (unnamed) | `bus-n9859638026` | bus | 19.4 | 10.9 | -8.5 | 160 | 64 | 0 | 0 |
| (unnamed) | `bus-n9859638115` | bus | 23.6 | 6.8 | -16.8 | 161 | 73 | 0 | 0 |
| (unnamed) | `bus-n9859933228` | bus | 31.5 | 0.0 | -31.5 | 146 | 9 | 0 | 0 |
| (unnamed) | `bus-n9859933249` | bus | 29.1 | 30.4 | +1.3 | 196 | 115 | 0 | 0 |
| (unnamed) | `bus-n9859933289` | bus | 32.2 | 18.2 | -14.0 | 211 | 99 | 0 | 0 |
| (unnamed) | `bus-n9859933387` | bus | 39.8 | 22.1 | -17.7 | 244 | 122 | 0 | 0 |
| (unnamed) | `bus-n9860073726` | bus | 49.6 | 45.8 | -3.8 | 133 | 59 | 0 | 0 |
| (unnamed) | `bus-n9860380741` | bus | 18.8 | 21.4 | +2.6 | 32 | 28 | 0 | 0 |
| (unnamed) | `bus-n9860380970` | bus | 83.2 | 54.5 | -28.7 | 101 | 33 | 0 | 0 |
| (unnamed) | `bus-n9860380992` | bus | 73.1 | 26.7 | -46.4 | 67 | 30 | 0 | 0 |
| (unnamed) | `bus-n9864935220` | bus | 11.6 | 5.2 | -6.4 | 500 | 154 | 0 | 0 |
| (unnamed) | `bus-n9864935323` | bus | 19.8 | 8.4 | -11.4 | 383 | 167 | 0 | 0 |
| (unnamed) | `bus-n9864935447` | bus | 31.7 | 13.6 | -18.1 | 82 | 44 | 0 | 0 |
| (unnamed) | `bus-n9864935583` | bus | 31.2 | 19.4 | -11.8 | 112 | 36 | 0 | 0 |
| (unnamed) | `bus-n9864935717` | bus | 9.3 | 2.3 | -7.0 | 151 | 86 | 0 | 0 |
| (unnamed) | `bus-n9865114872` | bus | 13.1 | 8.3 | -4.8 | 183 | 72 | 0 | 0 |
| (unnamed) | `bus-n9865114985` | bus | 47.3 | 34.7 | -12.6 | 207 | 121 | 0 | 0 |
| (unnamed) | `bus-n9865115252` | bus | 75.0 | 50.0 | -25.0 | 100 | 46 | 0 | 0 |
| (unnamed) | `bus-n9865115352` | bus | 68.6 | 29.6 | -39.0 | 102 | 27 | 0 | 0 |
| (unnamed) | `bus-n9865115487` | bus | 50.0 | 15.4 | -34.6 | 18 | 13 | 0 | 0 |
| (unnamed) | `bus-n9865115629` | bus | 68.9 | 50.0 | -18.9 | 151 | 38 | 0 | 0 |
| (unnamed) | `bus-n9865222174` | bus | 62.3 | 37.8 | -24.5 | 260 | 37 | 0 | 0 |
| (unnamed) | `bus-n9865222187` | bus | 58.9 | 40.7 | -18.2 | 319 | 86 | 0 | 0 |
| (unnamed) | `bus-n9865222270` | bus | 57.9 | 62.8 | +4.9 | 347 | 43 | 0 | 0 |
| (unnamed) | `bus-n9865222354` | bus | 54.6 | 36.8 | -17.8 | 416 | 163 | 0 | 0 |
| (unnamed) | `bus-n9865806934` | bus | 33.6 | 32.7 | -0.9 | 473 | 205 | 0 | 0 |
| (unnamed) | `bus-n9865806966` | bus | 33.7 | 34.3 | +0.6 | 469 | 207 | 0 | 0 |
| (unnamed) | `bus-n9865807040` | bus | 31.9 | 17.9 | -14.0 | 426 | 168 | 0 | 0 |
| (unnamed) | `bus-n9865807060` | bus | 31.6 | 25.5 | -6.1 | 395 | 188 | 0 | 0 |
| (unnamed) | `bus-n9865807344` | bus | 41.8 | 25.9 | -15.9 | 67 | 54 | 0 | 0 |
| (unnamed) | `bus-n9865807745` | bus | 26.7 | 11.1 | -15.6 | 45 | 36 | 0 | 0 |
| (unnamed) | `bus-n9865807811` | bus | 31.5 | 29.4 | -2.1 | 54 | 51 | 0 | 0 |
| (unnamed) | `bus-n9865807969` | bus | 20.0 | 16.7 | -3.3 | 35 | 36 | 0 | 0 |
| (unnamed) | `bus-n9865807970` | bus | 23.1 | 18.9 | -4.2 | 39 | 37 | 0 | 0 |
| (unnamed) | `bus-n9865808008` | bus | 2.8 | 9.1 | +6.3 | 36 | 22 | 0 | 0 |
| (unnamed) | `bus-n9865808125` | bus | 0.0 | 0.0 | +0.0 | 37 | 19 | 0 | 0 |
| (unnamed) | `bus-n9920341481` | bus | 15.3 | 8.7 | -6.6 | 477 | 184 | 0 | 0 |
| (unnamed) | `bus-n9920341482` | bus | 18.2 | 14.8 | -3.4 | 413 | 149 | 0 | 0 |
| (unnamed) | `bus-n9932746317` | bus | 26.1 | 44.1 | +18.0 | 287 | 127 | 0 | 0 |
| (unnamed) | `bus-n9992430694` | bus | 29.5 | 30.3 | +0.8 | 454 | 208 | 0 | 0 |
| (unnamed) | `bus-n9992430955` | bus | 18.5 | 6.9 | -11.6 | 585 | 204 | 0 | 0 |
| 14 Shops Stop | `bus-n5338606117` | bus | 66.7 | 73.3 | +6.6 | 342 | 131 | 0 | 0 |
| AVM Rajeshwari | `bus-n3215471942` | bus | 50.7 | 45.0 | -5.7 | 339 | 129 | 0 | 0 |
| AVM Rajeshwari Thirumana Mandapam | `bus-n9734386075` | bus | 50.5 | 45.7 | -4.8 | 331 | 129 | 0 | 0 |
| Aadhi Nagar | `bus-n9402032629` | bus | 12.3 | 12.4 | +0.1 | 308 | 217 | 0 | 0 |
| Aalaiamman Koil | `bus-n571352244` | bus | 46.4 | 51.6 | +5.2 | 347 | 153 | 0 | 0 |
| Aalandur Metro | `bus-n304920824` | bus | 17.8 | 17.3 | -0.5 | 337 | 127 | 0 | 0 |
| Aalandur Metro | `bus-n9514055812` | bus | 19.4 | 14.7 | -4.7 | 360 | 156 | 0 | 0 |
| Abirami theatre bus stop | `bus-n6185888872` | bus | 38.6 | 33.1 | -5.5 | 259 | 124 | 0 | 0 |
| Accenture | `bus-n4402620444` | bus | 9.4 | 3.5 | -5.9 | 255 | 114 | 0 | 0 |
| Adayar Signal | `bus-n3215416374` | bus | 56.6 | 48.2 | -8.4 | 267 | 141 | 0 | 0 |
| Adyar | `bus-n5631301421` | bus | 54.0 | 52.8 | -1.2 | 311 | 144 | 0 | 0 |
| Adyar Depot | `bus-n2587520213` | bus | 64.3 | 64.6 | +0.3 | 414 | 195 | 0 | 0 |
| Adyar Depot | `bus-n2587530808` | bus | 64.7 | 64.6 | -0.1 | 411 | 192 | 0 | 0 |
| Adyar Depot | `bus-n3217004939` | bus | 63.7 | 67.2 | +3.5 | 394 | 192 | 0 | 0 |
| Adyar Signal | `bus-n3217004899` | bus | 57.0 | 55.4 | -1.6 | 286 | 186 | 0 | 0 |
| Ajanta | `bus-n312686129` | bus | 44.7 | 50.3 | +5.6 | 331 | 143 | 0 | 0 |
| Ajantha | `bus-n1015581126` | bus | 27.2 | 25.4 | -1.8 | 453 | 268 | 0 | 0 |
| Alamaram Bus Stop | `bus-n9676595400` | bus | 24.4 | 29.1 | +4.7 | 446 | 189 | 0 | 0 |
| Alwarpet | `bus-n301736149` | bus | 68.0 | 60.0 | -8.0 | 353 | 150 | 0 | 0 |
| Alwarthirunagar | `bus-n934859082` | bus | 32.5 | 25.5 | -7.0 | 431 | 231 | 0 | 0 |
| Ambattur Camp | `bus-n11953087600` | bus | 1.9 | 0.7 | -1.2 | 214 | 138 | 0 | 0 |
| Ambattur Industrial Estate Bus Stop | `bus-n7796477467` | bus | 9.8 | 8.5 | -1.3 | 205 | 141 | 0 | 0 |
| Ambattur Industrial Estate Bus Stop | `bus-n7796477468` | bus | 10.5 | 9.0 | -1.5 | 209 | 134 | 0 | 0 |
| Ambattur OT | `bus-n7796211336` | bus | 12.6 | 14.9 | +2.3 | 381 | 221 | 0 | 0 |
| Ambattur OT | `bus-n7843242892` | bus | 11.6 | 11.7 | +0.1 | 449 | 231 | 0 | 0 |
| Ambedkar Nagar | `bus-n3264840298` | bus | 20.8 | 0.0 | -20.8 | 154 | 11 | 0 | 0 |
| Ambedkar nagar | `bus-n11953087580` | bus | 8.3 | 6.1 | -2.2 | 671 | 342 | 0 | 0 |
| Ambedkar nagar | `bus-n11953087581` | bus | 8.4 | 7.8 | -0.6 | 670 | 335 | 0 | 0 |
| Amman Koil | `bus-n1015575816` | bus | 41.1 | 49.6 | +8.5 | 423 | 246 | 0 | 0 |
| Ampa Skywalk | `bus-n941583422` | bus | 30.2 | 15.4 | -14.8 | 606 | 214 | 0 | 0 |
| Amudurmedu | `bus-n9865807385` | bus | 45.0 | 29.0 | -16.0 | 40 | 31 | 0 | 0 |
| Amudurmedu | `bus-n9865807392` | bus | 57.5 | 25.9 | -31.6 | 80 | 27 | 0 | 0 |
| Amutham | `bus-n9084570182` | bus | 23.2 | 33.8 | +10.6 | 436 | 210 | 0 | 0 |
| Anakaputhur Ambedhkar Silai | `bus-n9331603402` | bus | 8.0 | 9.6 | +1.6 | 436 | 229 | 0 | 0 |
| Anakaputhur Amman Temple | `bus-n11197039986` | bus | 7.2 | 2.8 | -4.4 | 499 | 254 | 0 | 0 |
| Anakaputhur Arunmathi Arch | `bus-n9331471612` | bus | 5.6 | 7.1 | +1.5 | 464 | 255 | 0 | 0 |
| Anakaputhur High School | `bus-n9331504032` | bus | 7.6 | 6.5 | -1.1 | 487 | 232 | 0 | 0 |
| Anand Theater | `bus-n9920370157` | bus | 19.8 | 19.1 | -0.7 | 303 | 152 | 0 | 0 |
| Andhra Mahila Sabha | `bus-n3215417205` | bus | 42.6 | 16.1 | -26.5 | 122 | 62 | 0 | 0 |
| Andhra Mahila Sabha | `bus-n3217004886` | bus | 47.3 | 18.5 | -28.8 | 129 | 54 | 0 | 0 |
| Anna Arch | `bus-n5336303647` | bus | 18.3 | 13.8 | -4.5 | 377 | 260 | 0 | 0 |
| Anna Arch | `bus-n7843267874` | bus | 20.2 | 16.2 | -4.0 | 420 | 253 | 0 | 0 |
| Anna Nagar Roundtana | `bus-n5338612406` | bus | 57.4 | 40.0 | -17.4 | 336 | 185 | 0 | 0 |
| Anna Nagar Roundtana | `bus-n9894539902` | bus | 56.9 | 41.1 | -15.8 | 343 | 190 | 0 | 0 |
| Anna Nagar Tower Station | `bus-n5338656232` | bus | 66.8 | 53.6 | -13.2 | 265 | 183 | 0 | 0 |
| Anna Nagar Tower Station | `bus-n5338658745` | bus | 67.3 | 54.0 | -13.3 | 266 | 174 | 0 | 0 |
| Anna Nagar West | `bus-n7796591115` | bus | 63.5 | 55.8 | -7.7 | 444 | 226 | 0 | 0 |
| Anna Peripheral Hospital Stop | `bus-n5336311486` | bus | 61.8 | 67.1 | +5.3 | 306 | 82 | 0 | 0 |
| Anna Peripheral Hospital Stop | `bus-n5338602064` | bus | 61.3 | 62.5 | +1.2 | 313 | 88 | 0 | 0 |
| Anna University | `bus-n3263017226` | bus | 81.1 | 83.3 | +2.2 | 37 | 42 | 0 | 0 |
| Annanagar | `bus-n10291068730` | bus | 53.9 | 57.2 | +3.3 | 482 | 194 | 0 | 0 |
| Annanagar | `bus-n10291068731` | bus | 51.8 | 56.4 | +4.6 | 465 | 188 | 0 | 0 |
| Arasamaram Bus Stop | `bus-n1015570222` | bus | 8.1 | 8.4 | +0.3 | 517 | 297 | 0 | 0 |
| Aringar Anna Arch | `bus-n5336301540` | bus | 22.5 | 42.1 | +19.6 | 382 | 38 | 0 | 0 |
| Arsasi Mandi | `bus-n1453592060` | bus | 19.2 | 14.0 | -5.2 | 499 | 279 | 0 | 0 |
| Ascendas IT park | `bus-n7412932332` | bus | 8.6 | 24.3 | +15.7 | 140 | 37 | 0 | 0 |
| Ashok Pillar | `bus-n1024560151` | bus | 40.1 | 40.8 | +0.7 | 456 | 245 | 0 | 0 |
| Ashok Pillar | `bus-n1024562407` | bus | 54.6 | 50.3 | -4.3 | 416 | 175 | 0 | 0 |
| Ashok Pillar | `bus-n9412862313` | bus | 53.3 | 45.1 | -8.2 | 413 | 204 | 0 | 0 |
| Ashok Pillar (Towards K.K Nagar & Porur) | `bus-n1024558013` | bus | 36.0 | 42.6 | +6.6 | 480 | 258 | 0 | 0 |
| Ashoknagar Moffussil | `bus-n5631301108` | bus | 37.3 | 36.8 | -0.5 | 458 | 253 | 0 | 0 |
| Avadi Market | `bus-n1185703062` | bus | 11.1 | 6.4 | -4.7 | 442 | 173 | 0 | 0 |
| Avadi Mosque | `bus-n11195612555` | bus | 12.4 | 9.6 | -2.8 | 444 | 249 | 0 | 0 |
| Avichi bus stop | `bus-n595735860` | bus | 27.5 | 28.6 | +1.1 | 448 | 199 | 0 | 0 |
| Avvaai Illam | `bus-n3377597538` | bus | 51.3 | 53.1 | +1.8 | 226 | 145 | 0 | 0 |
| Axis bank | `bus-n310592291` | bus | 11.9 | 7.3 | -4.6 | 447 | 233 | 0 | 0 |
| Ayathur Chathiram | `bus-n10237564020` | bus | 64.2 | 54.7 | -9.5 | 159 | 86 | 0 | 0 |
| Ayathur Chathiram | `bus-n10237564021` | bus | 64.2 | 53.5 | -10.7 | 159 | 86 | 0 | 0 |
| Ayurveda Ashramam | `bus-n12147208813` | bus | 10.5 | 0.0 | -10.5 | 105 | 60 | 0 | 0 |
| Ayyapan Koil | `bus-n1015575361` | bus | 35.6 | 46.9 | +11.3 | 464 | 243 | 0 | 0 |
| Ayyappan Kovil | `bus-n5338614518` | bus | 57.9 | 45.4 | -12.5 | 328 | 196 | 0 | 0 |
| Ayyappan Kovil | `bus-n5338616524` | bus | 63.7 | 52.8 | -10.9 | 270 | 163 | 0 | 0 |
| BSNL | `bus-n11959593357` | bus | 34.6 | 29.5 | -5.1 | 460 | 244 | 0 | 0 |
| BSNL Office | `bus-n2587530809` | bus | 65.4 | 67.7 | +2.3 | 407 | 223 | 0 | 0 |
| Baby Nagar | `bus-n3298619178` | bus | 27.7 | 31.1 | +3.4 | 512 | 305 | 0 | 0 |
| Baby Nagar | `bus-n9849200501` | bus | 27.4 | 33.7 | +6.3 | 519 | 300 | 0 | 0 |
| Baby Nagar | `bus-n9849253327` | bus | 28.2 | 28.1 | -0.1 | 458 | 260 | 0 | 0 |
| Baby nagar | `bus-n13439108501` | bus | 27.9 | 31.1 | +3.2 | 512 | 305 | 0 | 0 |
| Balaiah Garden | `bus-n310593525` | bus | 18.2 | 19.4 | +1.2 | 490 | 278 | 0 | 0 |
| Balaiah Garden | `bus-n9412787725` | bus | 17.2 | 20.1 | +2.9 | 495 | 209 | 0 | 0 |
| Balaji Dental College | `bus-n9400398378` | bus | 4.6 | 3.5 | -1.1 | 284 | 142 | 0 | 0 |
| Balaji Dental College | `bus-n9402008111` | bus | 5.2 | 2.8 | -2.4 | 291 | 144 | 0 | 0 |
| Balaji Nagar | `bus-n9400398381` | bus | 4.5 | 3.5 | -1.0 | 309 | 259 | 0 | 0 |
| Banyan Tree | `bus-n334713155` | bus | 59.7 | 0.0 | -59.7 | 129 | 1 | 0 | 0 |
| Barathiyar Nagar | `bus-n9853561301` | bus | 5.0 | 7.3 | +2.3 | 258 | 178 | 0 | 0 |
| Barathiyar Nagar | `bus-n9853561302` | bus | 4.9 | 6.0 | +1.1 | 265 | 183 | 0 | 0 |
| Bazullah road | `bus-n4763208285` | bus | 49.1 | 56.2 | +7.1 | 395 | 217 | 0 | 0 |
| Beach Station | `bus-n10102275912` | bus | 10.4 | 15.4 | +5.0 | 259 | 195 | 0 | 0 |
| Beach Station | `bus-n2486226653` | bus | 10.8 | 14.8 | +4.0 | 240 | 162 | 0 | 0 |
| Besant Nagar | `bus-n417750654` | bus | 58.1 | 65.1 | +7.0 | 339 | 249 | 0 | 0 |
| Bhajan Koil | `bus-n3264835785` | bus | 29.3 | 26.3 | -3.0 | 191 | 152 | 0 | 0 |
| Bharathi Nagar | `bus-n4358666333` | bus | 17.6 | 12.7 | -4.9 | 426 | 267 | 0 | 0 |
| Bharathi Nagar | `bus-n5631301114` | bus | 17.2 | 12.3 | -4.9 | 424 | 268 | 0 | 0 |
| Bharathi Nagar Bus Stop | `bus-n4639687854` | bus | 17.0 | 13.5 | -3.5 | 499 | 267 | 0 | 0 |
| Bharathy Nagar | `bus-n9849246448` | bus | 14.3 | 8.9 | -5.4 | 421 | 270 | 0 | 0 |
| Binny Mills | `bus-n3216970916` | bus | 12.5 | 15.6 | +3.1 | 344 | 179 | 0 | 0 |
| Binny Mills | `bus-n5631301103` | bus | 14.8 | 11.9 | -2.9 | 337 | 168 | 0 | 0 |
| Birla planetarium / CLRI | `bus-n7412932331` | bus | 56.8 | 60.6 | +3.8 | 81 | 33 | 0 | 0 |
| Blue Star | `bus-n5338617221` | bus | 63.6 | 53.4 | -10.2 | 275 | 174 | 0 | 0 |
| Brick Kiln | `bus-n3215508149` | bus | 9.7 | 11.6 | +1.9 | 360 | 207 | 0 | 0 |
| Brittania bus stop | `bus-n8976358611` | bus | 7.4 | 8.6 | +1.2 | 459 | 266 | 0 | 0 |
| Buhari Hotel Bus Stop | `bus-n5332423915` | bus | 22.7 | 29.1 | +6.4 | 489 | 175 | 0 | 0 |
| Bus Stop | `bus-n12458756398` | bus | 8.5 | 11.0 | +2.5 | 248 | 127 | 0 | 0 |
| Bus Stop | `bus-n12512509201` | bus | 21.6 | 21.1 | -0.5 | 287 | 185 | 0 | 0 |
| Bus Stop | `bus-n6057945756` | bus | 77.2 | 86.8 | +9.6 | 250 | 121 | 0 | 0 |
| Bus Stop | `bus-n6518468529` | bus | 62.5 | 57.6 | -4.9 | 488 | 236 | 0 | 0 |
| Bus stop | `bus-n7255754030` | bus | 39.2 | 51.7 | +12.5 | 400 | 116 | 0 | 0 |
| Bus stop 2 | `bus-n12076683371` | bus | 58.1 | 100.0 | +41.9 | 31 | 7 | 0 | 0 |
| Butt Road | `bus-n3264719879` | bus | 29.5 | 30.7 | +1.2 | 322 | 189 | 0 | 0 |
| Butt Road | `bus-n3264883462` | bus | 26.5 | 28.6 | +2.1 | 362 | 220 | 0 | 0 |
| Butt Road | `bus-n391823888` | bus | 28.6 | 31.2 | +2.6 | 332 | 189 | 0 | 0 |
| C.I.T. Colony | `bus-n1685049528` | bus | 55.4 | 60.0 | +4.6 | 345 | 185 | 0 | 0 |
| C.I.T. Colony | `bus-n1685049537` | bus | 57.1 | 57.5 | +0.4 | 324 | 179 | 0 | 0 |
| CMBT | `bus-n401880999` | bus | 27.8 | 5.0 | -22.8 | 309 | 80 | 0 | 0 |
| CPWD Quarters Bus Stop | `bus-n5320093328` | bus | 39.1 | 28.7 | -10.4 | 327 | 143 | 0 | 0 |
| CPWD Quarters Bus Stop | `bus-n5400381038` | bus | 39.2 | 50.6 | +11.4 | 309 | 77 | 0 | 0 |
| CSI Church Bus Stop | `bus-n2739927426` | bus | 19.3 | 20.0 | +0.7 | 367 | 205 | 0 | 0 |
| Camp Road | `bus-n3016127769` | bus | 14.1 | 11.5 | -2.6 | 461 | 260 | 0 | 0 |
| Camp Road | `bus-n3016129434` | bus | 15.3 | 13.4 | -1.9 | 471 | 262 | 0 | 0 |
| Canara Bank Bus Stop | `bus-n7796477442` | bus | 4.9 | 4.8 | -0.1 | 368 | 250 | 0 | 0 |
| Canara Bank Bus Stop | `bus-n7796477443` | bus | 5.8 | 3.7 | -2.1 | 326 | 188 | 0 | 0 |
| Cement Road | `bus-n9514055813` | bus | 15.6 | 8.0 | -7.6 | 179 | 112 | 0 | 0 |
| Chataram Bus Stop | `bus-n1069492323` | bus | 7.9 | 2.8 | -5.1 | 366 | 176 | 0 | 0 |
| Chellammal College | `bus-n9514055815` | bus | 39.3 | 39.6 | +0.3 | 89 | 53 | 0 | 0 |
| Chennai Central Railway Station | `bus-n2486226649` | bus | 11.4 | 10.7 | -0.7 | 299 | 234 | 0 | 0 |
| Chetpet | `bus-n3215500283` | bus | 45.9 | 41.5 | -4.4 | 329 | 159 | 0 | 0 |
| Chetpet | `bus-n3216985475` | bus | 42.4 | 42.1 | -0.3 | 309 | 140 | 0 | 0 |
| Chetpet | `bus-n415913904` | bus | 44.7 | 31.7 | -13.0 | 320 | 189 | 0 | 0 |
| Chidambaram Stores | `bus-n278747097` | bus | 20.4 | 19.3 | -1.1 | 456 | 238 | 0 | 0 |
| Chikkarayapuram | `bus-n9858314115` | bus | 10.7 | 11.8 | +1.1 | 28 | 17 | 0 | 0 |
| Chikkarayapuram | `bus-n9859637814` | bus | 10.0 | 0.0 | -10.0 | 40 | 17 | 0 | 0 |
| Chinmaya Nagar | `bus-n401880679` | bus | 17.3 | 16.2 | -1.1 | 329 | 228 | 0 | 0 |
| Chinna Neelankarai | `bus-n3247406935` | bus | 48.7 | 38.7 | -10.0 | 275 | 137 | 0 | 0 |
| Chinna Neelankarai | `bus-n3262970161` | bus | 45.6 | 41.5 | -4.1 | 287 | 147 | 0 | 0 |
| Chintadripet | `bus-n2241832803` | bus | 16.5 | 18.1 | +1.6 | 333 | 227 | 0 | 0 |
| Chintadripet | `bus-n966556116` | bus | 16.6 | 17.5 | +0.9 | 331 | 223 | 0 | 0 |
| Chola Hotel | `bus-n3215494190` | bus | 50.5 | 40.9 | -9.6 | 364 | 198 | 0 | 0 |
| Chola Hotel | `bus-n3216995856` | bus | 50.0 | 40.3 | -9.7 | 368 | 196 | 0 | 0 |
| Chola Sheraton | `bus-n301736903` | bus | 50.0 | 40.2 | -9.8 | 366 | 199 | 0 | 0 |
| Chola Sheraton | `bus-n355515114` | bus | 50.0 | 42.7 | -7.3 | 368 | 206 | 0 | 0 |
| Choolaimedu | `bus-n7869100704` | bus | 40.0 | 26.1 | -13.9 | 390 | 218 | 0 | 0 |
| Choolaimedu | `bus-n7869148874` | bus | 39.1 | 28.5 | -10.6 | 399 | 214 | 0 | 0 |
| Christ King Covent | `bus-n3016141194` | bus | 14.2 | 8.4 | -5.8 | 309 | 190 | 0 | 0 |
| Church | `bus-n10235135128` | bus | 46.2 | 37.9 | -8.3 | 240 | 161 | 0 | 0 |
| Church | `bus-n10235135129` | bus | 45.8 | 37.9 | -7.9 | 238 | 161 | 0 | 0 |
| Clive Battery | `bus-n2486226656` | bus | 11.6 | 8.6 | -3.0 | 275 | 174 | 0 | 0 |
| Collector Nagar | `bus-n5394814347` | bus | 29.9 | 36.3 | +6.4 | 491 | 212 | 0 | 0 |
| Collector Nagar | `bus-n5394822729` | bus | 25.5 | 26.7 | +1.2 | 502 | 206 | 0 | 0 |
| College Road | `bus-n3216990971` | bus | 50.2 | 71.4 | +21.2 | 265 | 49 | 0 | 0 |
| Commissioner Office | `bus-n2482075364` | bus | 22.5 | 18.0 | -4.5 | 409 | 206 | 0 | 0 |
| Commissioner Office | `bus-n303695784` | bus | 22.8 | 19.1 | -3.7 | 416 | 220 | 0 | 0 |
| Convent Bus Stop | `bus-n3016141192` | bus | 11.9 | 8.0 | -3.9 | 361 | 200 | 0 | 0 |
| DMS | `bus-n308301022` | bus | 44.6 | 29.0 | -15.6 | 323 | 124 | 0 | 0 |
| DMS | `bus-n365279752` | bus | 42.2 | 25.7 | -16.5 | 322 | 109 | 0 | 0 |
| DPI | `bus-n1001424410` | bus | 48.5 | 45.3 | -3.2 | 167 | 106 | 0 | 0 |
| DPI | `bus-n366855005` | bus | 46.4 | 44.1 | -2.3 | 166 | 111 | 0 | 0 |
| DRJ Hospital Bus stop | `bus-n5624538882` | bus | 12.4 | 6.5 | -5.9 | 476 | 215 | 0 | 0 |
| Dams Road | `bus-n309185794` | bus | 8.6 | 8.7 | +0.1 | 573 | 264 | 0 | 0 |
| Devanathan Street | `bus-n418116039` | bus | 53.3 | 50.2 | -3.1 | 420 | 209 | 0 | 0 |
| Dhandeeswaram | `bus-n11959583808` | bus | 17.7 | 24.3 | +6.6 | 446 | 214 | 0 | 0 |
| Dhandeeswaram | `bus-n9370267242` | bus | 17.5 | 22.1 | +4.6 | 440 | 208 | 0 | 0 |
| Doraiswamy Road | `bus-n4417314190` | bus | 31.9 | 22.0 | -9.9 | 339 | 141 | 0 | 0 |
| Dunlop | `bus-n7869100700` | bus | 8.2 | 5.0 | -3.2 | 329 | 181 | 0 | 0 |
| Dunlop | `bus-n7869208199` | bus | 9.5 | 9.3 | -0.2 | 346 | 140 | 0 | 0 |
| ESIC | `bus-n1024570438` | bus | 47.9 | 52.7 | +4.8 | 409 | 148 | 0 | 0 |
| Eachangadu Junction | `bus-n2039504299` | bus | 4.6 | 1.1 | -3.5 | 327 | 179 | 0 | 0 |
| Eachankadu junction | `bus-n2039504294` | bus | 4.7 | 1.4 | -3.3 | 344 | 142 | 0 | 0 |
| East Tambaram | `bus-n3016144952` | bus | 18.6 | 23.1 | +4.5 | 199 | 117 | 0 | 0 |
| East Tambaram | `bus-n3016144953` | bus | 18.3 | 23.0 | +4.7 | 202 | 122 | 0 | 0 |
| Egmore Court | `bus-n2482075369` | bus | 18.6 | 21.8 | +3.2 | 490 | 289 | 0 | 0 |
| Egmore Court | `bus-n303695785` | bus | 22.2 | 27.0 | +4.8 | 459 | 244 | 0 | 0 |
| Egmore Station | `bus-n304921944` | bus | 19.6 | 10.5 | -9.1 | 336 | 143 | 0 | 0 |
| Egmore Station | `bus-n355550113` | bus | 19.4 | 8.5 | -10.9 | 315 | 153 | 0 | 0 |
| Ekkattuthangal | `bus-n5227454884` | bus | 18.7 | 16.5 | -2.2 | 402 | 176 | 0 | 0 |
| Ekkattuthangal | `bus-n5355818030` | bus | 18.9 | 9.1 | -9.8 | 418 | 220 | 0 | 0 |
| Elango Nagar | `bus-n595714972` | bus | 13.8 | 5.1 | -8.7 | 515 | 254 | 0 | 0 |
| Eldams Road | `bus-n301736148` | bus | 50.6 | 40.4 | -10.2 | 360 | 203 | 0 | 0 |
| Erikkarai | `bus-n11959665381` | bus | 4.4 | 1.7 | -2.7 | 408 | 174 | 0 | 0 |
| Erikkarai | `bus-n9554102404` | bus | 13.9 | 13.6 | -0.3 | 410 | 236 | 0 | 0 |
| Erikkarai | `bus-n9554162872` | bus | 14.0 | 13.1 | -0.9 | 408 | 236 | 0 | 0 |
| Erumaiyur | `bus-n9858405398` | bus | 36.2 | 30.2 | -6.0 | 47 | 43 | 0 | 0 |
| Erumaiyur | `bus-n9859553235` | bus | 41.0 | 26.3 | -14.7 | 39 | 38 | 0 | 0 |
| Ethiraj College | `bus-n1001424417` | bus | 39.6 | 52.0 | +12.4 | 255 | 75 | 0 | 0 |
| Ethiraj College | `bus-n1001424418` | bus | 38.7 | 52.0 | +13.3 | 256 | 75 | 0 | 0 |
| Five Furlong Road | `bus-n2157590801` | bus | 19.6 | 27.2 | +7.6 | 230 | 125 | 0 | 0 |
| Five Furlong Road | `bus-n5631301424` | bus | 20.0 | 27.2 | +7.2 | 225 | 125 | 0 | 0 |
| Five Furlong Road | `bus-n9370267244` | bus | 18.9 | 26.5 | +7.6 | 233 | 113 | 0 | 0 |
| Flower Bazaar | `bus-n9504474776` | bus | 4.3 | 4.6 | +0.3 | 394 | 237 | 0 | 0 |
| G. H. | `bus-n3264831529` | bus | 3.3 | 0.9 | -2.4 | 425 | 229 | 0 | 0 |
| G. H. | `bus-n3264860906` | bus | 3.1 | 0.9 | -2.2 | 421 | 233 | 0 | 0 |
| GN Chetty Road | `bus-n9554147562` | bus | 40.3 | 42.1 | +1.8 | 335 | 178 | 0 | 0 |
| Gandhi Mandapam | `bus-n3263003853` | bus | 72.1 | 72.6 | +0.5 | 61 | 62 | 0 | 0 |
| Gandhi Nagar | `bus-n4640168129` | bus | 18.3 | 13.8 | -4.5 | 432 | 210 | 0 | 0 |
| Gandhi Road | `bus-n9370267243` | bus | 22.4 | 25.3 | +2.9 | 366 | 174 | 0 | 0 |
| Gandhi park bus stop | `bus-n4910251723` | bus | 17.3 | 22.9 | +5.6 | 226 | 109 | 0 | 0 |
| Gandhinagar | `bus-n312031432` | bus | 56.7 | 41.8 | -14.9 | 233 | 141 | 0 | 0 |
| Gandhinagar | `bus-n3262996627` | bus | 56.0 | 59.4 | +3.4 | 298 | 160 | 0 | 0 |
| Ganesh Nagar | `bus-n9916421668` | bus | 12.0 | 9.1 | -2.9 | 409 | 232 | 0 | 0 |
| Gangai Amman Koil | `bus-n11195612540` | bus | 4.9 | 5.5 | +0.6 | 508 | 289 | 0 | 0 |
| Gemini | `bus-n3215497034` | bus | 45.2 | 47.8 | +2.6 | 361 | 115 | 0 | 0 |
| Gemini | `bus-n3216995418` | bus | 43.9 | 48.2 | +4.3 | 362 | 114 | 0 | 0 |
| General Hospital | `bus-n2482072866` | bus | 13.6 | 10.9 | -2.7 | 330 | 220 | 0 | 0 |
| General Hospital | `bus-n2482072867` | bus | 13.4 | 11.5 | -1.9 | 329 | 226 | 0 | 0 |
| General Hospital | `bus-n2482072870` | bus | 13.5 | 12.1 | -1.4 | 326 | 224 | 0 | 0 |
| General Hospital | `bus-n303284240` | bus | 12.9 | 11.0 | -1.9 | 326 | 218 | 0 | 0 |
| General Hospital (Central) | `bus-n2482072873` | bus | 14.3 | 10.8 | -3.5 | 329 | 223 | 0 | 0 |
| General Post Office | `bus-n10102264735` | bus | 11.2 | 13.5 | +2.3 | 294 | 193 | 0 | 0 |
| Gerugambakkam High School | `bus-n11197039985` | bus | 5.4 | 7.5 | +2.1 | 467 | 253 | 0 | 0 |
| Globus | `bus-n4407799419` | bus | 46.3 | 56.7 | +10.4 | 341 | 157 | 0 | 0 |
| Golden Flats | `bus-n7869100702` | bus | 25.3 | 27.6 | +2.3 | 459 | 225 | 0 | 0 |
| Govardanagiri | `bus-n11195610936` | bus | 27.9 | 21.3 | -6.6 | 240 | 108 | 0 | 0 |
| Govardanagiri | `bus-n11195612552` | bus | 20.3 | 12.6 | -7.7 | 433 | 214 | 0 | 0 |
| Gowdia Mutt Road | `bus-n1311558794` | bus | 30.9 | 25.7 | -5.2 | 340 | 187 | 0 | 0 |
| Gowrivakkam | `bus-n9400398345` | bus | 18.3 | 18.1 | -0.2 | 241 | 177 | 0 | 0 |
| Gowrivakkan | `bus-n9402032624` | bus | 18.6 | 18.0 | -0.6 | 247 | 183 | 0 | 0 |
| Guindy | `bus-n1007625852` | bus | 20.5 | 1.6 | -18.9 | 185 | 63 | 0 | 0 |
| Guindy | `bus-n2241055785` | bus | 28.4 | 73.7 | +45.3 | 109 | 99 | 0 | 0 |
| Guindy | `bus-n256039818` | bus | 36.5 | 1.4 | -35.1 | 285 | 71 | 0 | 0 |
| Guindy | `bus-n3264712469` | bus | 18.3 | 0.0 | -18.3 | 208 | 65 | 0 | 0 |
| Guindy | `bus-n5631301427` | bus | 36.4 | 1.4 | -35.0 | 283 | 71 | 0 | 0 |
| Guindy Race Course | `bus-n9554140669` | bus | 64.8 | 66.7 | +1.9 | 54 | 48 | 0 | 0 |
| Guindy Railway Station | `bus-n9920341495` | bus | 45.3 | 45.2 | -0.1 | 223 | 73 | 0 | 0 |
| Guindy Station | `bus-n300316947` | bus | 45.0 | 45.1 | +0.1 | 220 | 71 | 0 | 0 |
| Guru Nanak | `bus-n11959599075` | bus | 13.0 | 17.0 | +4.0 | 277 | 94 | 0 | 0 |
| Guru Nanak College | `bus-n313159416` | bus | 11.6 | 15.6 | +4.0 | 275 | 109 | 0 | 0 |
| Guru Nanak College | `bus-n5631301118` | bus | 12.3 | 15.0 | +2.7 | 260 | 100 | 0 | 0 |
| Haddows Road | `bus-n3216991399` | bus | 60.9 | 75.9 | +15.0 | 169 | 58 | 0 | 0 |
| Halcyon Technologies | `bus-n3263015762` | bus | 31.1 | 29.4 | -1.7 | 379 | 248 | 0 | 0 |
| Halda | `bus-n9554156480` | bus | 48.0 | 54.7 | +6.7 | 123 | 75 | 0 | 0 |
| High School | `bus-n9400398372` | bus | 21.4 | 17.5 | -3.9 | 378 | 189 | 0 | 0 |
| High School | `bus-n9402008115` | bus | 21.3 | 17.1 | -4.2 | 375 | 181 | 0 | 0 |
| Hindu Colony | `bus-n278746364` | bus | 21.7 | 19.8 | -1.9 | 539 | 338 | 0 | 0 |
| Holy Angels Convent | `bus-n3725571283` | bus | 56.1 | 60.7 | +4.6 | 342 | 163 | 0 | 0 |
| ICF | `bus-n5338600702` | bus | 40.0 | 48.4 | +8.4 | 205 | 159 | 0 | 0 |
| IGP | `bus-n7412854052` | bus | 3.5 | 1.7 | -1.8 | 317 | 118 | 0 | 0 |
| IIT Gate Bus Stop | `bus-n5631301422` | bus | 43.6 | 35.1 | -8.5 | 133 | 77 | 0 | 0 |
| IIT/CLRI | `bus-n310100943` | bus | 52.4 | 61.1 | +8.7 | 105 | 90 | 0 | 0 |
| IIT/CLRI | `bus-n325191941` | bus | 48.5 | 50.5 | +2.0 | 103 | 97 | 0 | 0 |
| ITC | `bus-n12458688668` | bus | 7.7 | 4.3 | -3.4 | 297 | 115 | 0 | 0 |
| ITC Bus Stop | `bus-n12458713956` | bus | 9.0 | 6.0 | -3.0 | 409 | 116 | 0 | 0 |
| ITC bus Stop | `bus-n12458713955` | bus | 8.7 | 5.0 | -3.7 | 391 | 119 | 0 | 0 |
| Ice House stop | `bus-n356274121` | bus | 21.2 | 21.9 | +0.7 | 283 | 169 | 0 | 0 |
| Ilankali amman koil | `bus-n12188084882` | bus | 15.5 | 9.7 | -5.8 | 523 | 267 | 0 | 0 |
| Ilankali amman koil | `bus-n12188084883` | bus | 15.2 | 9.8 | -5.4 | 519 | 266 | 0 | 0 |
| Income Tax Offrice | `bus-n3216991543` | bus | 44.4 | 68.6 | +24.2 | 372 | 118 | 0 | 0 |
| Independence Day Park | `bus-n3605047768` | bus | 23.6 | 26.7 | +3.1 | 470 | 258 | 0 | 0 |
| Independence Day Park | `bus-n9524652864` | bus | 22.6 | 25.1 | +2.5 | 470 | 243 | 0 | 0 |
| Indira Nagar | `bus-n7577454519` | bus | 9.3 | 4.2 | -5.1 | 356 | 212 | 0 | 0 |
| Indira Nagar | `bus-n7577454520` | bus | 9.6 | 3.8 | -5.8 | 353 | 209 | 0 | 0 |
| Injambakkam | `bus-n3247419936` | bus | 27.6 | 22.5 | -5.1 | 275 | 102 | 0 | 0 |
| Injambakkam | `bus-n3247422104` | bus | 28.2 | 22.5 | -5.7 | 277 | 102 | 0 | 0 |
| Island Grounds | `bus-n10536304466` | bus | 38.6 | 38.6 | +0.0 | 101 | 70 | 0 | 0 |
| Island Grounds | `bus-n10536304467` | bus | 39.8 | 35.8 | -4.0 | 98 | 67 | 0 | 0 |
| Iyankulam | `bus-n11195612551` | bus | 18.9 | 14.5 | -4.4 | 349 | 214 | 0 | 0 |
| JB Estate | `bus-n11195612554` | bus | 12.1 | 10.9 | -1.2 | 423 | 275 | 0 | 0 |
| JK Mahal | `bus-n9849133813` | bus | 21.7 | 18.5 | -3.2 | 549 | 335 | 0 | 0 |
| Jai Gopal Garodia School | `bus-n9524625506` | bus | 17.5 | 16.2 | -1.3 | 399 | 247 | 0 | 0 |
| Jai Nagar Park | `bus-n5400380243` | bus | 22.4 | 18.3 | -4.1 | 366 | 169 | 0 | 0 |
| Jamalia | `bus-n3215525045` | bus | 25.1 | 23.2 | -1.9 | 447 | 233 | 0 | 0 |
| Jamalia | `bus-n3216958497` | bus | 24.4 | 24.9 | +0.5 | 401 | 193 | 0 | 0 |
| Jawaharlal Nehru Road | `bus-n11959617427` | bus | 35.7 | 25.7 | -10.0 | 502 | 272 | 0 | 0 |
| Jayanagar Bus Stop | `bus-n373156197` | bus | 31.2 | 27.3 | -3.9 | 439 | 289 | 0 | 0 |
| Jayanthi Theatre | `bus-n3217006341` | bus | 35.4 | 50.0 | +14.6 | 432 | 230 | 0 | 0 |
| Jayanti | `bus-n317827746` | bus | 35.8 | 44.6 | +8.8 | 422 | 240 | 0 | 0 |
| Jayanti | `bus-n317827781` | bus | 35.9 | 43.7 | +7.8 | 426 | 238 | 0 | 0 |
| Jayanti | `bus-n5486341834` | bus | 34.7 | 39.6 | +4.9 | 404 | 250 | 0 | 0 |
| Jayanti | `bus-n5631301116` | bus | 36.0 | 43.2 | +7.2 | 428 | 241 | 0 | 0 |
| Jayanti | `bus-n5631301117` | bus | 35.5 | 45.1 | +9.6 | 422 | 237 | 0 | 0 |
| Jeyachandran | `bus-n9400398353` | bus | 16.5 | 15.0 | -1.5 | 401 | 173 | 0 | 0 |
| Jeyachandran stores | `bus-n9402032617` | bus | 19.2 | 15.0 | -4.2 | 402 | 220 | 0 | 0 |
| K4 Police Station | `bus-n2394698615` | bus | 65.4 | 69.0 | +3.6 | 301 | 216 | 0 | 0 |
| KK Nagar West MTC Terminus | `bus-n389964617` | bus | 27.3 | 23.4 | -3.9 | 406 | 167 | 0 | 0 |
| KMC | `bus-n3215509332` | bus | 52.4 | 84.0 | +31.6 | 275 | 75 | 0 | 0 |
| KMC | `bus-n3216990390` | bus | 27.6 | 21.2 | -6.4 | 326 | 193 | 0 | 0 |
| Kaiveli | `bus-n1949567462` | bus | 10.6 | 6.2 | -4.4 | 245 | 129 | 0 | 0 |
| Kaiveli | `bus-n1949567464` | bus | 10.9 | 26.8 | +15.9 | 238 | 41 | 0 | 0 |
| Kaiveli | `bus-n310593794` | bus | 10.2 | 4.6 | -5.6 | 226 | 130 | 0 | 0 |
| Kalaimagal Nagar | `bus-n5228340704` | bus | 20.0 | 21.5 | +1.5 | 395 | 130 | 0 | 0 |
| Kalaimagal Nagar | `bus-n5228342635` | bus | 18.5 | 22.0 | +3.5 | 411 | 123 | 0 | 0 |
| Kallarai | `bus-n3264830986` | bus | 11.3 | 13.2 | +1.9 | 373 | 182 | 0 | 0 |
| Kallarai | `bus-n3264861262` | bus | 11.1 | 12.4 | +1.3 | 369 | 178 | 0 | 0 |
| Kallikuppam | `bus-n12202926833` | bus | 12.1 | 11.3 | -0.8 | 481 | 283 | 0 | 0 |
| Kallikuppam | `bus-n12202926834` | bus | 12.2 | 7.9 | -4.3 | 460 | 292 | 0 | 0 |
| Kallikuppam koil | `bus-n12202926835` | bus | 11.5 | 10.0 | -1.5 | 401 | 231 | 0 | 0 |
| Kallukadai Stop | `bus-n5338598421` | bus | 15.7 | 19.5 | +3.8 | 338 | 185 | 0 | 0 |
| Kalpana Hotel Stop | `bus-n5336393773` | bus | 13.4 | 11.8 | -1.6 | 343 | 187 | 0 | 0 |
| Kalyani Hospital | `bus-n9734424821` | bus | 32.5 | 38.5 | +6.0 | 360 | 130 | 0 | 0 |
| Kamarajapuram | `bus-n5090924222` | bus | 15.4 | 10.9 | -4.5 | 480 | 238 | 0 | 0 |
| Kamarajapuram | `bus-n614009832` | bus | 14.2 | 12.5 | -1.7 | 473 | 256 | 0 | 0 |
| Kamatchi Memorial Hospital | `bus-n9400398379` | bus | 5.8 | 6.9 | +1.1 | 190 | 130 | 0 | 0 |
| Kamatchi Memorial Hospital | `bus-n9402008109` | bus | 7.6 | 5.9 | -1.7 | 197 | 118 | 0 | 0 |
| Kanathur | `bus-n3258057379` | bus | 11.2 | 11.0 | -0.2 | 178 | 155 | 0 | 0 |
| Kandanchavadi | `bus-n1453592062` | bus | 7.8 | 4.7 | -3.1 | 372 | 213 | 0 | 0 |
| Kandanchavadi | `bus-n1457114931` | bus | 5.0 | 4.2 | -0.8 | 380 | 240 | 0 | 0 |
| Kandasamy College | `bus-n5338606922` | bus | 62.6 | 44.0 | -18.6 | 358 | 193 | 0 | 0 |
| Kandaswamy College | `bus-n12169834258` | bus | 61.9 | 45.3 | -16.6 | 352 | 203 | 0 | 0 |
| Kandaswamy College | `bus-n12169834259` | bus | 61.4 | 43.8 | -17.6 | 342 | 203 | 0 | 0 |
| Kandhasamy College | `bus-n5336309421` | bus | 60.3 | 45.5 | -14.8 | 340 | 220 | 0 | 0 |
| Kannagi Statue | `bus-n357233537` | bus | 20.1 | 27.8 | +7.7 | 278 | 176 | 0 | 0 |
| Kannagi Statue | `bus-n357233543` | bus | 21.0 | 26.6 | +5.6 | 257 | 154 | 0 | 0 |
| Kannigapuram | `bus-n11195612556` | bus | 5.3 | 3.5 | -1.8 | 505 | 228 | 0 | 0 |
| Kannigapuram | `bus-n11195612557` | bus | 5.6 | 3.6 | -2.0 | 501 | 222 | 0 | 0 |
| Kanthanchavadi | `bus-n10016012917` | bus | 7.9 | 1.2 | -6.7 | 405 | 170 | 0 | 0 |
| Kanthanchavadi | `bus-n10016030270` | bus | 5.9 | 4.9 | -1.0 | 372 | 204 | 0 | 0 |
| Kapaleeshwar Temple | `bus-n3215471511` | bus | 34.0 | 33.1 | -0.9 | 409 | 160 | 0 | 0 |
| Kapaleeshwar Temple | `bus-n3216997832` | bus | 32.5 | 34.7 | +2.2 | 412 | 150 | 0 | 0 |
| Karappakkam | `bus-n12986091907` | bus | 9.2 | 2.0 | -7.2 | 315 | 199 | 0 | 0 |
| Karayan Savadi | `bus-n11195612543` | bus | 7.9 | 8.5 | +0.6 | 418 | 199 | 0 | 0 |
| Karayan Savadi | `bus-n3264830297` | bus | 8.9 | 9.8 | +0.9 | 404 | 183 | 0 | 0 |
| Karayan Savadi | `bus-n3264861573` | bus | 9.0 | 8.2 | -0.8 | 410 | 182 | 0 | 0 |
| Karunakaracheri | `bus-n9865807251` | bus | 38.0 | 28.2 | -9.8 | 79 | 71 | 0 | 0 |
| Kathipara | `bus-n3264719874` | bus | 21.0 | 17.5 | -3.5 | 385 | 183 | 0 | 0 |
| Kathipara | `bus-n391823865` | bus | 20.1 | 16.9 | -3.2 | 368 | 189 | 0 | 0 |
| Kathirvedu Bypas | `bus-n11953087588` | bus | 4.8 | 3.8 | -1.0 | 334 | 157 | 0 | 0 |
| Kathirvedu Bypass | `bus-n11953087589` | bus | 4.1 | 3.6 | -0.5 | 344 | 165 | 0 | 0 |
| Kavankarai | `bus-n11953087603` | bus | 13.1 | 9.6 | -3.5 | 343 | 177 | 0 | 0 |
| Kavankarai | `bus-n11953087604` | bus | 12.3 | 4.5 | -7.8 | 350 | 176 | 0 | 0 |
| Kesavardhini bus stop | `bus-n597593840` | bus | 24.8 | 17.4 | -7.4 | 499 | 247 | 0 | 0 |
| Kolathur Metro Water | `bus-n11953087582` | bus | 2.8 | 1.6 | -1.2 | 505 | 315 | 0 | 0 |
| Kolathur Metro Water | `bus-n11953087583` | bus | 4.1 | 3.3 | -0.8 | 508 | 269 | 0 | 0 |
| Korattur 41D Bus Stand | `bus-n2739929645` | bus | 20.6 | 25.0 | +4.4 | 384 | 260 | 0 | 0 |
| Korattur Aerikarai Bus Stop | `bus-n2739938120` | bus | 14.9 | 15.2 | +0.3 | 302 | 164 | 0 | 0 |
| Korattur Water Canal Road | `bus-n12155348708` | bus | 8.6 | 7.5 | -1.1 | 374 | 133 | 0 | 0 |
| Korattur Water Canal Road | `bus-n12155348709` | bus | 8.5 | 8.0 | -0.5 | 377 | 137 | 0 | 0 |
| Kotivakkam | `bus-n3247394198` | bus | 27.0 | 13.5 | -13.5 | 460 | 223 | 0 | 0 |
| Kottivakkam | `bus-n1457114934` | bus | 26.6 | 15.7 | -10.9 | 481 | 236 | 0 | 0 |
| Kottivakkam | `bus-n1457114942` | bus | 26.7 | 14.8 | -11.9 | 472 | 230 | 0 | 0 |
| Kottivakkam | `bus-n3247388390` | bus | 28.0 | 18.7 | -9.3 | 465 | 230 | 0 | 0 |
| Kottur | `bus-n7412932330` | bus | 51.0 | 59.3 | +8.3 | 196 | 118 | 0 | 0 |
| Kotturpuram | `bus-n7412932329` | bus | 60.3 | 53.5 | -6.8 | 209 | 114 | 0 | 0 |
| Kotturpuram Bridge | `bus-n9920387338` | bus | 53.7 | 55.9 | +2.2 | 285 | 145 | 0 | 0 |
| Koyambedu | `bus-n11959664546` | bus | 6.3 | 3.8 | -2.5 | 318 | 132 | 0 | 0 |
| Koyambedu Market | `bus-n401880712` | bus | 7.1 | 1.7 | -5.4 | 297 | 118 | 0 | 0 |
| Krishna Nagar | `bus-n3729730986` | bus | 5.1 | 7.8 | +2.7 | 544 | 296 | 0 | 0 |
| Krishna Nagar | `bus-n3729730987` | bus | 5.6 | 8.7 | +3.1 | 554 | 309 | 0 | 0 |
| Kumanan Savadi | `bus-n11195612542` | bus | 3.5 | 2.0 | -1.5 | 456 | 253 | 0 | 0 |
| Kumanan Savadi | `bus-n3264829569` | bus | 8.0 | 2.4 | -5.6 | 451 | 253 | 0 | 0 |
| Kumanan Savadi | `bus-n3264865893` | bus | 8.8 | 2.4 | -6.4 | 453 | 254 | 0 | 0 |
| Kumaran Nagar | `bus-n12986110401` | bus | 33.9 | 13.2 | -20.7 | 248 | 129 | 0 | 0 |
| Kumaran Theater | `bus-n9368655291` | bus | 13.0 | 9.0 | -4.0 | 530 | 299 | 0 | 0 |
| Kumaran Theater | `bus-n9417619429` | bus | 12.5 | 8.5 | -4.0 | 535 | 293 | 0 | 0 |
| KumaranKundram | `bus-n2376817233` | bus | 16.0 | 12.1 | -3.9 | 413 | 272 | 0 | 0 |
| Kundrathur | `bus-n9858326388` | bus | 10.3 | 8.5 | -1.8 | 175 | 47 | 0 | 0 |
| Kundrathur | `bus-n9859554219` | bus | 8.2 | 10.5 | +2.3 | 194 | 57 | 0 | 0 |
| Kundrathur - Lake View Road | `bus-n9859637767` | bus | 14.8 | 8.0 | -6.8 | 108 | 50 | 0 | 0 |
| Kundrathur-Natham-Murugan Temple | `bus-n9858326510` | bus | 41.8 | 25.0 | -16.8 | 67 | 28 | 0 | 0 |
| Kundrathur-Natham-Murugan Temple | `bus-n9859554104` | bus | 60.2 | 30.6 | -29.6 | 93 | 36 | 0 | 0 |
| L&T | `bus-n3264882061` | bus | 8.6 | 0.0 | -8.6 | 174 | 56 | 0 | 0 |
| L&T Bus Stop | `bus-n3264721594` | bus | 8.7 | 4.4 | -4.3 | 173 | 45 | 0 | 0 |
| L.I.C | `bus-n1311558792` | bus | 9.5 | 3.7 | -5.8 | 440 | 163 | 0 | 0 |
| L.I.C | `bus-n2481989471` | bus | 9.6 | 5.0 | -4.6 | 439 | 161 | 0 | 0 |
| L.I.C | `bus-n2481989472` | bus | 9.5 | 5.0 | -4.5 | 440 | 161 | 0 | 0 |
| L.I.C | `bus-n2481989473` | bus | 9.3 | 3.7 | -5.6 | 451 | 162 | 0 | 0 |
| L.I.C | `bus-n2482072878` | bus | 6.5 | 4.4 | -2.1 | 444 | 160 | 0 | 0 |
| LIC | `bus-n2482072875` | bus | 16.9 | 17.5 | +0.6 | 278 | 103 | 0 | 0 |
| LIC | `bus-n2482072877` | bus | 16.3 | 15.8 | -0.5 | 283 | 101 | 0 | 0 |
| LIC | `bus-n2482072879` | bus | 11.7 | 3.9 | -7.8 | 478 | 155 | 0 | 0 |
| LIC | `bus-n309185812` | bus | 17.1 | 19.6 | +2.5 | 275 | 107 | 0 | 0 |
| LIC | `bus-n356277093` | bus | 7.8 | 7.4 | -0.4 | 586 | 244 | 0 | 0 |
| LIC | `bus-n9920387333` | bus | 15.9 | 16.2 | +0.3 | 314 | 105 | 0 | 0 |
| Lakshmi Nagar | `bus-n2072482089` | bus | 5.9 | 2.3 | -3.6 | 492 | 133 | 0 | 0 |
| Larsen & Toubro | `bus-n691189595` | bus | 8.5 | 0.0 | -8.5 | 189 | 28 | 0 | 0 |
| Law College | `bus-n393765044` | bus | 7.4 | 6.5 | -0.9 | 338 | 216 | 0 | 0 |
| Little Mount | `bus-n3263015892` | bus | 45.5 | 49.6 | +4.1 | 220 | 135 | 0 | 0 |
| Loane Square | `bus-n2486226651` | bus | 4.3 | 5.9 | +1.6 | 441 | 287 | 0 | 0 |
| Loyer Square | `bus-n10115882552` | bus | 4.6 | 5.0 | +0.4 | 523 | 279 | 0 | 0 |
| Loyola College | `bus-n4421948892` | bus | 49.4 | 53.7 | +4.3 | 314 | 177 | 0 | 0 |
| Loyola College | `bus-n4421967489` | bus | 47.6 | 51.3 | +3.7 | 311 | 187 | 0 | 0 |
| Lucas TVS Bus stop | `bus-n7794498887` | bus | 23.1 | 7.9 | -15.2 | 350 | 191 | 0 | 0 |
| Lucas TVS Bus stop | `bus-n7794498890` | bus | 22.8 | 8.7 | -14.1 | 334 | 172 | 0 | 0 |
| Luz Corner | `bus-n3215469782` | bus | 40.7 | 56.4 | +15.7 | 383 | 133 | 0 | 0 |
| Luz Corner | `bus-n3216998713` | bus | 34.0 | 34.8 | +0.8 | 403 | 132 | 0 | 0 |
| Luz Corner | `bus-n407981751` | bus | 37.9 | 45.2 | +7.3 | 385 | 115 | 0 | 0 |
| Luz Corner | `bus-n410615353` | bus | 40.4 | 51.6 | +11.2 | 381 | 93 | 0 | 0 |
| Luz Corner | `bus-n416412294` | bus | 34.4 | 36.8 | +2.4 | 404 | 125 | 0 | 0 |
| MGR Market | `bus-n5207918374` | bus | 41.8 | 42.4 | +0.6 | 495 | 245 | 0 | 0 |
| MGR Nagar | `bus-n1015583032` | bus | 42.4 | 44.2 | +1.8 | 486 | 233 | 0 | 0 |
| MIOT Hospital | `bus-n1015562222` | bus | 7.6 | 1.2 | -6.4 | 131 | 82 | 0 | 0 |
| MMDA | `bus-n5318537692` | bus | 20.7 | 7.0 | -13.7 | 569 | 115 | 0 | 0 |
| MMDA | `bus-n5400382522` | bus | 23.1 | 7.9 | -15.2 | 566 | 240 | 0 | 0 |
| MMDA Colony | `bus-n9849235452` | bus | 18.5 | 13.2 | -5.3 | 504 | 280 | 0 | 0 |
| MRC Nagar | `bus-n362227770` | bus | 70.3 | 79.3 | +9.0 | 209 | 135 | 0 | 0 |
| Maangadu | `bus-n11195612538` | bus | 9.3 | 8.7 | -0.6 | 450 | 219 | 0 | 0 |
| Maangadu Depot | `bus-n11195612539` | bus | 7.2 | 4.2 | -3.0 | 502 | 261 | 0 | 0 |
| Madanandhapuram | `bus-n1024673452` | bus | 8.8 | 6.2 | -2.6 | 385 | 177 | 0 | 0 |
| Madanankuppam | `bus-n12155348710` | bus | 20.6 | 25.4 | +4.8 | 402 | 232 | 0 | 0 |
| Madanankuppam | `bus-n12155348711` | bus | 21.2 | 25.4 | +4.2 | 401 | 232 | 0 | 0 |
| Madhavaram Rountana | `bus-n11953087586` | bus | 15.6 | 6.7 | -8.9 | 77 | 60 | 0 | 0 |
| Madhavaram Rountana | `bus-n11953087587` | bus | 17.1 | 8.6 | -8.5 | 117 | 70 | 0 | 0 |
| Madhya Kailash | `bus-n325191477` | bus | 42.5 | 35.1 | -7.4 | 214 | 134 | 0 | 0 |
| Madhya Kailash | `bus-n3262998735` | bus | 42.2 | 33.6 | -8.6 | 199 | 125 | 0 | 0 |
| Maduvankarai | `bus-n4221572806` | bus | 17.6 | 29.5 | +11.9 | 238 | 139 | 0 | 0 |
| Madya Kailash | `bus-n577376043` | bus | 40.2 | 27.3 | -12.9 | 189 | 110 | 0 | 0 |
| Mahalakshmi Apartments | `bus-n9514055811` | bus | 9.3 | 10.5 | +1.2 | 344 | 200 | 0 | 0 |
| Mahalakshmi Colony | `bus-n9514055810` | bus | 9.2 | 10.7 | +1.5 | 348 | 205 | 0 | 0 |
| Mahalakshmi Nagar | `bus-n9400398342` | bus | 19.6 | 19.0 | -0.6 | 470 | 247 | 0 | 0 |
| Main Road | `bus-n3264834152` | bus | 20.6 | 16.8 | -3.8 | 199 | 131 | 0 | 0 |
| Main Road | `bus-n3264839775` | bus | 18.7 | 6.4 | -12.3 | 198 | 47 | 0 | 0 |
| Malar Hospital | `bus-n334713159` | bus | 57.3 | 54.5 | -2.8 | 255 | 165 | 0 | 0 |
| Malar Hospital | `bus-n5631301100` | bus | 56.9 | 51.1 | -5.8 | 290 | 190 | 0 | 0 |
| Malar Hospital | `bus-n5631301101` | bus | 57.5 | 48.9 | -8.6 | 252 | 133 | 0 | 0 |
| Malayambakkam-Stalin Nagar | `bus-n9858006724` | bus | 28.3 | 15.1 | -13.2 | 187 | 93 | 0 | 0 |
| Malayambakkam-Stalin Nagar | `bus-n9859637877` | bus | 25.7 | 12.1 | -13.6 | 183 | 66 | 0 | 0 |
| Mandaveli | `bus-n3215426872` | bus | 54.8 | 52.6 | -2.2 | 445 | 230 | 0 | 0 |
| Mandaveli | `bus-n410613113` | bus | 55.1 | 52.6 | -2.5 | 445 | 234 | 0 | 0 |
| Mandaveli | `bus-n418116040` | bus | 54.5 | 51.0 | -3.5 | 429 | 210 | 0 | 0 |
| Mandaveli Market | `bus-n3216999998` | bus | 48.2 | 46.6 | -1.6 | 388 | 204 | 0 | 0 |
| Mandaveli Post Office | `bus-n418116038` | bus | 49.8 | 50.2 | +0.4 | 424 | 225 | 0 | 0 |
| Mangalapuram | `bus-n3215525963` | bus | 24.5 | 10.0 | -14.5 | 449 | 200 | 0 | 0 |
| Mangalapuram | `bus-n3216957362` | bus | 22.8 | 14.8 | -8.0 | 469 | 196 | 0 | 0 |
| Mannadi | `bus-n10115882544` | bus | 5.9 | 6.2 | +0.3 | 508 | 276 | 0 | 0 |
| Mannadi | `bus-n2486226655` | bus | 5.4 | 5.4 | +0.0 | 501 | 279 | 0 | 0 |
| Market | `bus-n11959665380` | bus | 11.8 | 4.3 | -7.5 | 357 | 139 | 0 | 0 |
| Marriage Hall Bus Stop | `bus-n4739613829` | bus | 6.4 | 6.0 | -0.4 | 326 | 182 | 0 | 0 |
| Marudeeswarar Temple | `bus-n318066696` | bus | 38.9 | 27.0 | -11.9 | 324 | 196 | 0 | 0 |
| Marudeeswarar Temple | `bus-n5631301095` | bus | 38.5 | 27.0 | -11.5 | 322 | 196 | 0 | 0 |
| Marundeeswarar Temple | `bus-n3247310921` | bus | 40.9 | 30.4 | -10.5 | 330 | 191 | 0 | 0 |
| Mathur Gate | `bus-n978213017` | bus | 11.4 | 10.7 | -0.7 | 544 | 318 | 0 | 0 |
| Medavakkam | `bus-n9400398352` | bus | 7.1 | 4.8 | -2.3 | 495 | 207 | 0 | 0 |
| Medavakkam | `bus-n9402032619` | bus | 10.7 | 10.5 | -0.2 | 374 | 209 | 0 | 0 |
| Medavakkam Junction | `bus-n694064191` | bus | 15.5 | 13.1 | -2.4 | 354 | 176 | 0 | 0 |
| Medavakkam Junction | `bus-n9402032621` | bus | 17.6 | 9.4 | -8.2 | 295 | 117 | 0 | 0 |
| Meenambakkam Metro | `bus-n9529333083` | bus | 21.8 | 23.0 | +1.2 | 78 | 61 | 0 | 0 |
| Mehtha Nagar | `bus-n7869100703` | bus | 30.9 | 33.7 | +2.8 | 440 | 205 | 0 | 0 |
| Mehtha Nagar | `bus-n7869208200` | bus | 31.1 | 36.1 | +5.0 | 425 | 208 | 0 | 0 |
| Mekala Theatre | `bus-n3215513434` | bus | 16.8 | 11.9 | -4.9 | 304 | 168 | 0 | 0 |
| Mekala Theatre | `bus-n3216986940` | bus | 17.0 | 11.8 | -5.2 | 306 | 170 | 0 | 0 |
| Melpakkam | `bus-n11195612549` | bus | 40.2 | 21.1 | -19.1 | 107 | 38 | 0 | 0 |
| Mettupalayam | `bus-n3215524962` | bus | 29.1 | 20.3 | -8.8 | 278 | 158 | 0 | 0 |
| Mettupalayam | `bus-n3216970886` | bus | 29.0 | 22.9 | -6.1 | 272 | 157 | 0 | 0 |
| Military Quarters | `bus-n7169395980` | bus | 25.9 | 20.7 | -5.2 | 343 | 222 | 0 | 0 |
| Millers Road | `bus-n3215513362` | bus | 23.8 | 21.4 | -2.4 | 281 | 154 | 0 | 0 |
| Millers Road | `bus-n3216986967` | bus | 18.8 | 20.0 | +1.2 | 314 | 160 | 0 | 0 |
| Mint New Bus Stop | `bus-n11502813606` | bus | 22.7 | 18.4 | -4.3 | 423 | 174 | 0 | 0 |
| Mofussil Bus Stop | `bus-n7252487207` | bus | 43.6 | 37.7 | -5.9 | 433 | 223 | 0 | 0 |
| Mogaipair Junction | `bus-n9370309976` | bus | 16.4 | 11.1 | -5.3 | 220 | 126 | 0 | 0 |
| Moolakkothanam | `bus-n10893145245` | bus | 28.4 | 26.0 | -2.4 | 289 | 169 | 0 | 0 |
| Moolakothalam | `bus-n10115681436` | bus | 25.2 | 27.3 | +2.1 | 401 | 121 | 0 | 0 |
| Moolakothalam | `bus-n10115681437` | bus | 24.6 | 16.6 | -8.0 | 410 | 157 | 0 | 0 |
| Moon lite | `bus-n3264878136` | bus | 9.8 | 6.9 | -2.9 | 184 | 58 | 0 | 0 |
| Moon lite | `bus-n370969700` | bus | 10.1 | 7.6 | -2.5 | 178 | 66 | 0 | 0 |
| Moon lite | `bus-n370969702` | bus | 10.4 | 6.7 | -3.7 | 154 | 30 | 0 | 0 |
| Moorthy Nagar | `bus-n11195612553` | bus | 22.5 | 14.8 | -7.7 | 391 | 203 | 0 | 0 |
| Moulivakkam (Bai kadai) | `bus-n1024674757` | bus | 9.5 | 9.0 | -0.5 | 454 | 278 | 0 | 0 |
| Mugalivakkam | `bus-n3264823358` | bus | 6.5 | 6.9 | +0.4 | 338 | 131 | 0 | 0 |
| Mugalivakkam | `bus-n3264873477` | bus | 6.1 | 7.8 | +1.7 | 329 | 116 | 0 | 0 |
| Mugalivakkam | `bus-n370969697` | bus | 6.5 | 9.4 | +2.9 | 323 | 106 | 0 | 0 |
| Music Academy | `bus-n1311558793` | bus | 42.7 | 39.6 | -3.1 | 354 | 169 | 0 | 0 |
| Music Academy | `bus-n301736912` | bus | 47.4 | 48.9 | +1.5 | 346 | 184 | 0 | 0 |
| Music Academy | `bus-n7416129840` | bus | 43.9 | 44.0 | +0.1 | 355 | 175 | 0 | 0 |
| Muthamizh Nagar | `bus-n3742401976` | bus | 5.3 | 5.7 | +0.4 | 532 | 265 | 0 | 0 |
| Muthamizh Nagar | `bus-n3742401984` | bus | 5.2 | 5.5 | +0.3 | 537 | 274 | 0 | 0 |
| Mylapore Tank | `bus-n410614381` | bus | 36.4 | 35.9 | -0.5 | 407 | 170 | 0 | 0 |
| Mylapore Tank | `bus-n410614397` | bus | 34.3 | 34.2 | -0.1 | 414 | 161 | 0 | 0 |
| NGO Colony | `bus-n401769773` | bus | 7.0 | 8.5 | +1.5 | 469 | 270 | 0 | 0 |
| Nagesh Theatre stop | `bus-n4407799377` | bus | 47.1 | 58.9 | +11.8 | 342 | 151 | 0 | 0 |
| Nainar Depot | `bus-n3258047153` | bus | 51.1 | 45.8 | -5.3 | 131 | 96 | 0 | 0 |
| Nainar Depot | `bus-n3261261651` | bus | 50.7 | 46.2 | -4.5 | 136 | 91 | 0 | 0 |
| Nandambakkam | `bus-n3264882332` | bus | 25.8 | 19.1 | -6.7 | 159 | 89 | 0 | 0 |
| Nandambakkam | `bus-n365957307` | bus | 26.1 | 16.9 | -9.2 | 165 | 83 | 0 | 0 |
| Nandanam | `bus-n9514067017` | bus | 47.8 | 49.3 | +1.5 | 251 | 144 | 0 | 0 |
| Nandanam Officers Enclave | `bus-n10036499425` | bus | 49.7 | 38.8 | -10.9 | 368 | 116 | 0 | 0 |
| Nandanam Officers Enclave | `bus-n10036499426` | bus | 49.3 | 39.0 | -10.3 | 349 | 105 | 0 | 0 |
| Nandanam YMCA | `bus-n303510894` | bus | 48.5 | 42.0 | -6.5 | 262 | 81 | 0 | 0 |
| Nandanam YMCA | `bus-n9918041829` | bus | 47.4 | 43.1 | -4.3 | 234 | 123 | 0 | 0 |
| Nanganallur Market | `bus-n2151931377` | bus | 18.6 | 18.5 | -0.1 | 404 | 259 | 0 | 0 |
| Nanganallur Metro Station | `bus-n9554140671` | bus | 47.1 | 39.0 | -8.1 | 191 | 77 | 0 | 0 |
| Narada Gana Sabha | `bus-n418116043` | bus | 67.5 | 65.4 | -2.1 | 283 | 136 | 0 | 0 |
| Narada Gana Sabha | `bus-n418116044` | bus | 64.4 | 64.2 | -0.2 | 281 | 134 | 0 | 0 |
| Narayana puram | `bus-n1899720980` | bus | 12.6 | 0.0 | -12.6 | 278 | 1 | 0 | 0 |
| Narayana puram | `bus-n1899720981` | bus | 11.9 | 5.6 | -6.3 | 286 | 108 | 0 | 0 |
| Narayanapuram | `bus-n978588586` | bus | 12.7 | 3.2 | -9.5 | 379 | 156 | 0 | 0 |
| Narayanasamy Thottam | `bus-n1334303173` | bus | 52.2 | 54.4 | +2.2 | 322 | 206 | 0 | 0 |
| Natesa Nagar | `bus-n595702075` | bus | 20.4 | 22.3 | +1.9 | 431 | 229 | 0 | 0 |
| Natesa Nagar | `bus-n595702076` | bus | 21.1 | 22.4 | +1.3 | 412 | 232 | 0 | 0 |
| Nathamuni Theatre Stop | `bus-n5338328041` | bus | 15.1 | 18.4 | +3.3 | 578 | 266 | 0 | 0 |
| National Institute of Fashion Technology (N.I.F.T) | `bus-n1676204804` | bus | 33.5 | 12.3 | -21.2 | 278 | 81 | 0 | 0 |
| National Institute of Fashion Technology (N.I.F.T) | `bus-n9370524481` | bus | 31.9 | 7.1 | -24.8 | 304 | 70 | 0 | 0 |
| Nazarpet | `bus-n3264834128` | bus | 15.6 | 8.8 | -6.8 | 250 | 160 | 0 | 0 |
| Nazarpet | `bus-n3264851616` | bus | 15.5 | 9.9 | -5.6 | 251 | 181 | 0 | 0 |
| Nedungundram bus stop | `bus-n13254368531` | bus | 57.3 | 49.4 | -7.9 | 241 | 172 | 0 | 0 |
| Nehru nagar | `bus-n560212201` | bus | 13.6 | 11.3 | -2.3 | 354 | 195 | 0 | 0 |
| Nerkundram | `bus-n11959664547` | bus | 6.9 | 5.7 | -1.2 | 262 | 106 | 0 | 0 |
| Nesapakkam | `bus-n1015580858` | bus | 15.9 | 21.0 | +5.1 | 477 | 224 | 0 | 0 |
| Nest Apartment | `bus-n12108836587` | bus | 53.9 | 43.6 | -10.3 | 219 | 94 | 0 | 0 |
| Nethaji Nagar Bus Stop | `bus-n12458643768` | bus | 7.2 | 6.4 | -0.8 | 333 | 251 | 0 | 0 |
| New Woodlands | `bus-n9734354380` | bus | 48.8 | 49.7 | +0.9 | 346 | 147 | 0 | 0 |
| New Woodlands | `bus-n9734368257` | bus | 48.4 | 50.0 | +1.6 | 343 | 142 | 0 | 0 |
| New Woodlands Hotel | `bus-n334222896` | bus | 48.8 | 48.9 | +0.1 | 342 | 139 | 0 | 0 |
| Nungambakkam Police Station | `bus-n7255708042` | bus | 53.1 | 48.8 | -4.3 | 475 | 246 | 0 | 0 |
| Oil Mill | `bus-n1330414243` | bus | 16.6 | 11.4 | -5.2 | 403 | 202 | 0 | 0 |
| Oil Mill | `bus-n1666841444` | bus | 15.6 | 9.9 | -5.7 | 411 | 161 | 0 | 0 |
| Olympia Tech Park | `bus-n4221779489` | bus | 28.8 | 17.4 | -11.4 | 423 | 155 | 0 | 0 |
| Olympia Tech Park | `bus-n9370267245` | bus | 25.8 | 10.9 | -14.9 | 457 | 138 | 0 | 0 |
| Otteri | `bus-n3215523791` | bus | 8.6 | 6.3 | -2.3 | 420 | 285 | 0 | 0 |
| Otteri | `bus-n3216985354` | bus | 8.4 | 5.8 | -2.6 | 418 | 278 | 0 | 0 |
| Otteri | `bus-n812316994` | bus | 26.9 | 16.2 | -10.7 | 167 | 68 | 0 | 0 |
| Oxford School | `bus-n4153840390` | bus | 22.9 | 23.4 | +0.5 | 437 | 235 | 0 | 0 |
| Oxford School | `bus-n4153840689` | bus | 22.3 | 23.8 | +1.5 | 435 | 256 | 0 | 0 |
| P.Orr & Sons | `bus-n309062094` | bus | 12.3 | 17.0 | +4.7 | 333 | 218 | 0 | 0 |
| PSBB | `bus-n1015576952` | bus | 36.8 | 51.9 | +15.1 | 486 | 237 | 0 | 0 |
| PSBB School | `bus-n1015577154` | bus | 42.2 | 52.8 | +10.6 | 436 | 246 | 0 | 0 |
| Padi | `bus-n10291068732` | bus | 29.5 | 20.6 | -8.9 | 292 | 97 | 0 | 0 |
| Padi | `bus-n10291068733` | bus | 28.9 | 0.0 | -28.9 | 305 | 5 | 0 | 0 |
| Pallavakkam | `bus-n3262998692` | bus | 24.4 | 17.0 | -7.4 | 427 | 171 | 0 | 0 |
| Pallavan Salai | `bus-n2482072921` | bus | 22.3 | 24.7 | +2.4 | 233 | 81 | 0 | 0 |
| Pallavan Salai | `bus-n2482072922` | bus | 19.1 | 22.1 | +3.0 | 282 | 68 | 0 | 0 |
| Pallavaram | `bus-n3969967347` | bus | 5.0 | 5.5 | +0.5 | 378 | 235 | 0 | 0 |
| Pallikaranai | `bus-n2077234674` | bus | 11.2 | 8.5 | -2.7 | 376 | 201 | 0 | 0 |
| Pallikkaranai | `bus-n9400398374` | bus | 11.5 | 10.4 | -1.1 | 392 | 212 | 0 | 0 |
| Pammal | `bus-n11197039984` | bus | 6.8 | 6.3 | -0.5 | 518 | 303 | 0 | 0 |
| Pammal | `bus-n9331571508` | bus | 6.5 | 6.5 | +0.0 | 521 | 307 | 0 | 0 |
| Pammal CSI church | `bus-n9331589294` | bus | 5.5 | 4.7 | -0.8 | 559 | 274 | 0 | 0 |
| Pammal Retta Pillayar | `bus-n9331499322` | bus | 5.8 | 6.0 | +0.2 | 538 | 299 | 0 | 0 |
| Panaiyur | `bus-n7170102954` | bus | 45.5 | 32.8 | -12.7 | 310 | 232 | 0 | 0 |
| Panchayat | `bus-n11195612548` | bus | 17.6 | 16.9 | -0.7 | 227 | 65 | 0 | 0 |
| Paruthipattu | `bus-n11195612550` | bus | 24.7 | 23.9 | -0.8 | 154 | 67 | 0 | 0 |
| Patabiram Bridge Stop | `bus-n5229998568` | bus | 30.8 | 26.2 | -4.6 | 321 | 183 | 0 | 0 |
| Payaigada | `bus-n10798124380` | bus | 8.1 | 7.0 | -1.1 | 370 | 230 | 0 | 0 |
| Pazhanthandalam | `bus-n9858405332` | bus | 25.5 | 19.1 | -6.4 | 110 | 47 | 0 | 0 |
| Pazhanthandalam | `bus-n9859553499` | bus | 22.9 | 14.3 | -8.6 | 109 | 70 | 0 | 0 |
| Pazhavanthangal | `bus-n2145422466` | bus | 15.3 | 12.6 | -2.7 | 300 | 198 | 0 | 0 |
| Pazhavanthangal Station | `bus-n308917111` | bus | 16.2 | 11.9 | -4.3 | 315 | 202 | 0 | 0 |
| Pennalur EB | `bus-n454190280` | bus | 28.2 | 12.5 | -15.7 | 39 | 24 | 0 | 0 |
| Pennalur EB | `bus-n454190489` | bus | 29.4 | 15.0 | -14.4 | 34 | 20 | 0 | 0 |
| Perambur Railway Station | `bus-n3215525982` | bus | 22.6 | 28.0 | +5.4 | 434 | 182 | 0 | 0 |
| Perambur Railway Station Bus Stand | `bus-n3216954757` | bus | 22.9 | 27.0 | +4.1 | 437 | 178 | 0 | 0 |
| Periyakasi Temple Stop | `bus-n12458710742` | bus | 8.2 | 9.0 | +0.8 | 256 | 133 | 0 | 0 |
| Perungalathur railway station | `bus-n3016148044` | bus | 10.4 | 10.1 | -0.3 | 415 | 69 | 0 | 0 |
| Phoenix Mall | `bus-n9554098006` | bus | 11.3 | 15.8 | +4.5 | 292 | 146 | 0 | 0 |
| Pillayar Koil | `bus-n3264836166` | bus | 16.4 | 42.9 | +26.5 | 55 | 14 | 0 | 0 |
| Pillayar Koil | `bus-n9514055814` | bus | 17.1 | 23.9 | +6.8 | 486 | 255 | 0 | 0 |
| Pillayar Koil | `bus-n9536043083` | bus | 3.5 | 3.4 | -0.1 | 485 | 385 | 0 | 0 |
| Pillayar Koil | `bus-n9536047321` | bus | 3.7 | 2.9 | -0.8 | 493 | 380 | 0 | 0 |
| Pilliayar Koil | `bus-n1015583945` | bus | 50.3 | 51.5 | +1.2 | 453 | 262 | 0 | 0 |
| Pondicherry Buses Only | `bus-n5400381616` | bus | 37.6 | 37.4 | -0.2 | 460 | 254 | 0 | 0 |
| Pondicherry Guest house | `bus-n1015578911` | bus | 28.6 | 27.9 | -0.7 | 398 | 201 | 0 | 0 |
| Ponniamman Koil | `bus-n310592748` | bus | 14.7 | 13.3 | -1.4 | 469 | 293 | 0 | 0 |
| Ponniamman Koil | `bus-n9412787724` | bus | 15.2 | 13.3 | -1.9 | 461 | 301 | 0 | 0 |
| Ponniyamman Koyil | `bus-n12986110301` | bus | 19.5 | 7.5 | -12.0 | 251 | 120 | 0 | 0 |
| Poonamallee | `bus-n3264832443` | bus | 4.4 | 2.4 | -2.0 | 365 | 211 | 0 | 0 |
| Poonamallee | `bus-n3264852764` | bus | 5.9 | 3.0 | -2.9 | 358 | 231 | 0 | 0 |
| Poonamallee | `bus-n384723341` | bus | 5.8 | 3.4 | -2.4 | 360 | 232 | 0 | 0 |
| Poonamallee | `bus-n5631301105` | bus | 5.8 | 3.4 | -2.4 | 362 | 232 | 0 | 0 |
| Porur Flyover | `bus-n370969671` | bus | 2.3 | 1.2 | -1.1 | 436 | 251 | 0 | 0 |
| Postal Colony | `bus-n1952553763` | bus | 47.4 | 52.5 | +5.1 | 382 | 200 | 0 | 0 |
| Postal Colony | `bus-n1952555473` | bus | 47.3 | 53.9 | +6.6 | 351 | 178 | 0 | 0 |
| Pudhur High School Bus Stop | `bus-n1955951298` | bus | 54.3 | 54.6 | +0.3 | 460 | 271 | 0 | 0 |
| Pudhur High School Bus Stop | `bus-n1955951301` | bus | 54.4 | 55.1 | +0.7 | 461 | 274 | 0 | 0 |
| Pudur | `bus-n12202926837` | bus | 10.0 | 11.1 | +1.1 | 541 | 288 | 0 | 0 |
| Purasawalkam | `bus-n384486247` | bus | 21.3 | 31.0 | +9.7 | 258 | 116 | 0 | 0 |
| Pushpa nagar | `bus-n13513843701` | bus | 53.6 | 51.2 | -2.4 | 431 | 213 | 0 | 0 |
| Puzhal Camp | `bus-n11930865099` | bus | 1.7 | 0.7 | -1.0 | 229 | 139 | 0 | 0 |
| Puzhal Camp | `bus-n11953087593` | bus | 2.8 | 1.4 | -1.4 | 250 | 144 | 0 | 0 |
| Puzhal Jail | `bus-n11953087601` | bus | 12.9 | 6.2 | -6.7 | 224 | 97 | 0 | 0 |
| Puzhal Jail | `bus-n11953087602` | bus | 13.2 | 3.8 | -9.4 | 266 | 104 | 0 | 0 |
| Puzhithivakkam | `bus-n402292542` | bus | 13.3 | 10.0 | -3.3 | 444 | 240 | 0 | 0 |
| Puzhuthivakkam Railway Station (Temporary) | `bus-n11898326816` | bus | 11.9 | 10.2 | -1.7 | 497 | 176 | 0 | 0 |
| R.A. Puram | `bus-n1067520553` | bus | 77.6 | 84.2 | +6.6 | 228 | 120 | 0 | 0 |
| R.K. Road | `bus-n3216986939` | bus | 10.6 | 11.3 | +0.7 | 405 | 212 | 0 | 0 |
| Race Course (Guindy) | `bus-n5486499215` | bus | 45.0 | 45.1 | +0.1 | 222 | 71 | 0 | 0 |
| Radha Krishnan Salai Kalyani Hospital | `bus-n9734416560` | bus | 33.2 | 38.9 | +5.7 | 376 | 131 | 0 | 0 |
| Ragas | `bus-n3258057378` | bus | 47.9 | 40.0 | -7.9 | 48 | 35 | 0 | 0 |
| Ragas | `bus-n3261260258` | bus | 47.9 | 42.9 | -5.0 | 48 | 35 | 0 | 0 |
| Rajakadai | `bus-n2583555195` | bus | 3.0 | 2.7 | -0.3 | 402 | 223 | 0 | 0 |
| Rajalakshmi Nagar | `bus-n9554116143` | bus | 9.8 | 10.0 | +0.2 | 429 | 219 | 0 | 0 |
| Ram Colony | `bus-n1955951295` | bus | 55.1 | 62.2 | +7.1 | 428 | 238 | 0 | 0 |
| Ram Colony | `bus-n1955951303` | bus | 55.3 | 62.2 | +6.9 | 432 | 238 | 0 | 0 |
| Ram Nagar | `bus-n442506948` | bus | 7.4 | 4.3 | -3.1 | 380 | 230 | 0 | 0 |
| Ram Nagar | `bus-n9412787727` | bus | 7.4 | 4.3 | -3.1 | 380 | 230 | 0 | 0 |
| Ramachandra Hospital | `bus-n3264826261` | bus | 19.8 | 8.9 | -10.9 | 81 | 45 | 0 | 0 |
| Ramachandra Hospital | `bus-n3264869925` | bus | 14.2 | 7.0 | -7.2 | 106 | 43 | 0 | 0 |
| Ramapuram | `bus-n3264878737` | bus | 6.6 | 1.2 | -5.4 | 136 | 82 | 0 | 0 |
| Ramarathna | `bus-n1185692895` | bus | 3.5 | 2.1 | -1.4 | 576 | 242 | 0 | 0 |
| Rampuram MIOT Hospital | `bus-n1015556637` | bus | 6.6 | 1.2 | -5.4 | 136 | 80 | 0 | 0 |
| Rani Meiyammai School | `bus-n3217000237` | bus | 55.0 | 49.1 | -5.9 | 358 | 224 | 0 | 0 |
| Rani Meyammai School | `bus-n3215420255` | bus | 52.5 | 53.8 | +1.3 | 324 | 208 | 0 | 0 |
| Ration Shop | `bus-n11959664549` | bus | 4.3 | 7.3 | +3.0 | 323 | 165 | 0 | 0 |
| Rayala Nagar Bus Stop | `bus-n1015570839` | bus | 8.6 | 5.2 | -3.4 | 407 | 268 | 0 | 0 |
| Redhills Market | `bus-n11953087611` | bus | 1.1 | 0.6 | -0.5 | 276 | 168 | 0 | 0 |
| Redhills Market | `bus-n11953087612` | bus | 1.4 | 0.6 | -0.8 | 288 | 179 | 0 | 0 |
| Ripon Building | `bus-n303284248` | bus | 8.7 | 8.5 | -0.2 | 448 | 246 | 0 | 0 |
| Ripon Building | `bus-n966544114` | bus | 9.0 | 9.6 | +0.6 | 431 | 228 | 0 | 0 |
| Roja Medicals | `bus-n1920364154` | bus | 22.1 | 20.9 | -1.2 | 494 | 282 | 0 | 0 |
| Royapettah High Road Police Station | `bus-n1311558795` | bus | 24.3 | 23.1 | -1.2 | 333 | 199 | 0 | 0 |
| Royapettah High Road Police Station | `bus-n315888034` | bus | 24.0 | 23.5 | -0.5 | 317 | 204 | 0 | 0 |
| Royapettah Hospital | `bus-n414712723` | bus | 17.5 | 11.2 | -6.3 | 314 | 188 | 0 | 0 |
| Royapettah Hospital | `bus-n414712727` | bus | 15.3 | 11.3 | -4.0 | 307 | 194 | 0 | 0 |
| S. S. Super Market Bus Stop | `bus-n5336309429` | bus | 71.9 | 82.7 | +10.8 | 313 | 173 | 0 | 0 |
| S.Kolathur Vinayagapuram Stop | `bus-n1899719037` | bus | 14.0 | 2.4 | -11.6 | 342 | 164 | 0 | 0 |
| SA Engineering College | `bus-n11195612547` | bus | 25.3 | 23.8 | -1.5 | 182 | 80 | 0 | 0 |
| SIDCO Nagar | `bus-n5338328029` | bus | 19.3 | 20.2 | +0.9 | 491 | 247 | 0 | 0 |
| SIET | `bus-n301736898` | bus | 45.9 | 31.6 | -14.3 | 399 | 206 | 0 | 0 |
| SIET | `bus-n306551396` | bus | 43.8 | 34.1 | -9.7 | 397 | 214 | 0 | 0 |
| SIET | `bus-n389516314` | bus | 45.0 | 37.6 | -7.4 | 400 | 181 | 0 | 0 |
| SRM College Bus Stop | `bus-n1015569839` | bus | 8.3 | 9.3 | +1.0 | 480 | 248 | 0 | 0 |
| SRP Tools | `bus-n1457114953` | bus | 23.2 | 7.9 | -15.3 | 280 | 114 | 0 | 0 |
| SRP Tools | `bus-n1457114954` | bus | 27.5 | 12.9 | -14.6 | 269 | 116 | 0 | 0 |
| SRP Tools Bus Stand | `bus-n5225963092` | bus | 35.1 | 21.7 | -13.4 | 225 | 92 | 0 | 0 |
| ST Thomas Hospital | `bus-n7169419214` | bus | 26.0 | 21.9 | -4.1 | 346 | 219 | 0 | 0 |
| Sadasiva Nagar | `bus-n305478863` | bus | 13.7 | 10.5 | -3.2 | 475 | 191 | 0 | 0 |
| Sadasiva Nagar | `bus-n9412787729` | bus | 15.3 | 11.1 | -4.2 | 464 | 190 | 0 | 0 |
| Sai Nagar | `bus-n595704144` | bus | 22.6 | 23.7 | +1.1 | 390 | 207 | 0 | 0 |
| Saibaba | `bus-n3247421162` | bus | 14.7 | 11.6 | -3.1 | 490 | 215 | 0 | 0 |
| Saibaba | `bus-n3262960162` | bus | 13.6 | 11.3 | -2.3 | 494 | 231 | 0 | 0 |
| Saidapet Court | `bus-n365983874` | bus | 55.7 | 55.2 | -0.5 | 176 | 134 | 0 | 0 |
| Saint Michaels Polytechnic College | `bus-n9864935802` | bus | 11.3 | 2.3 | -9.0 | 71 | 44 | 0 | 0 |
| Sakthi Nagar | `bus-n3264825519` | bus | 7.5 | 6.6 | -0.9 | 416 | 198 | 0 | 0 |
| Sakthi Nagar | `bus-n3264871280` | bus | 8.3 | 0.0 | -8.3 | 385 | 73 | 0 | 0 |
| Sambandam Nagar | `bus-n277375984` | bus | 14.0 | 11.6 | -2.4 | 478 | 302 | 0 | 0 |
| Sambandam Nagar | `bus-n5631301099` | bus | 13.8 | 11.9 | -1.9 | 477 | 302 | 0 | 0 |
| Santhoshpuram | `bus-n1693491914` | bus | 13.2 | 11.5 | -1.7 | 234 | 130 | 0 | 0 |
| Santhoshpuram | `bus-n1693497698` | bus | 13.3 | 8.5 | -4.8 | 248 | 141 | 0 | 0 |
| Saravana Theatre | `bus-n3215523368` | bus | 7.4 | 7.5 | +0.1 | 443 | 241 | 0 | 0 |
| Saravana Theatre | `bus-n3216986182` | bus | 7.3 | 7.5 | +0.2 | 439 | 240 | 0 | 0 |
| Sathya Studio | `bus-n249497892` | bus | 36.5 | 0.0 | -36.5 | 96 | 1 | 0 | 0 |
| Sathya Studio | `bus-n2587520244` | bus | 47.3 | 20.6 | -26.7 | 129 | 63 | 0 | 0 |
| Sathya Studio | `bus-n2587520245` | bus | 48.1 | 26.5 | -21.6 | 131 | 68 | 0 | 0 |
| Sathya Studio | `bus-n2587520246` | bus | 48.9 | 28.2 | -20.7 | 133 | 71 | 0 | 0 |
| Sathya Studio | `bus-n2587520247` | bus | 49.6 | 30.1 | -19.5 | 135 | 73 | 0 | 0 |
| Sathya Studio | `bus-n5631301097` | bus | 36.8 | 3.8 | -33.0 | 95 | 26 | 0 | 0 |
| Saveetha Hospital | `bus-n11195612541` | bus | 4.6 | 4.2 | -0.4 | 436 | 285 | 0 | 0 |
| Sayani | `bus-n618609725` | bus | 31.2 | 30.8 | -0.4 | 404 | 169 | 0 | 0 |
| Secretariat | `bus-n2482072880` | bus | 13.3 | 12.2 | -1.1 | 60 | 49 | 0 | 0 |
| Secretariat | `bus-n316066248` | bus | 14.0 | 10.5 | -3.5 | 57 | 38 | 0 | 0 |
| Selayur | `bus-n3016141193` | bus | 13.5 | 8.8 | -4.7 | 334 | 193 | 0 | 0 |
| Sembakkam | `bus-n7966811036` | bus | 14.9 | 15.7 | +0.8 | 464 | 166 | 0 | 0 |
| Sembakkam | `bus-n7966811037` | bus | 17.1 | 15.4 | -1.7 | 462 | 227 | 0 | 0 |
| Semozhi Poonga | `bus-n3215497011` | bus | 32.1 | 27.8 | -4.3 | 364 | 187 | 0 | 0 |
| Semozhi Poonga | `bus-n3216994236` | bus | 33.0 | 28.3 | -4.7 | 355 | 187 | 0 | 0 |
| Senneerkuppam | `bus-n11195612545` | bus | 13.6 | 2.8 | -10.8 | 345 | 178 | 0 | 0 |
| Senneerkuppam Electricity Board | `bus-n11195612544` | bus | 8.5 | 4.3 | -4.2 | 423 | 233 | 0 | 0 |
| Senthil nagar | `bus-n11915150827` | bus | 8.6 | 7.5 | -1.1 | 649 | 427 | 0 | 0 |
| Senthil nagar | `bus-n11915150828` | bus | 8.7 | 6.5 | -2.2 | 655 | 415 | 0 | 0 |
| Senthil nagar | `bus-n11915150829` | bus | 8.7 | 9.5 | +0.8 | 667 | 388 | 0 | 0 |
| Senthil nagar | `bus-n12188084879` | bus | 9.3 | 9.5 | +0.2 | 633 | 433 | 0 | 0 |
| Shanti Theatre | `bus-n316244809` | bus | 5.4 | 6.8 | +1.4 | 533 | 292 | 0 | 0 |
| Shastri Nagar | `bus-n11953087584` | bus | 9.6 | 9.6 | +0.0 | 365 | 240 | 0 | 0 |
| Shastri Nagar | `bus-n11953087585` | bus | 9.9 | 8.1 | -1.8 | 355 | 222 | 0 | 0 |
| Sholinganallur | `bus-n5093966251` | bus | 16.0 | 9.4 | -6.6 | 257 | 149 | 0 | 0 |
| Sholinganallur bus stand | `bus-n12361399925` | bus | 14.5 | 6.7 | -7.8 | 255 | 164 | 0 | 0 |
| Simson | `bus-n309062093` | bus | 10.3 | 19.9 | +9.6 | 339 | 171 | 0 | 0 |
| Sivan Kovil | `bus-n5400381618` | bus | 29.8 | 23.5 | -6.3 | 476 | 243 | 0 | 0 |
| Sivan Park | `bus-n1015584175` | bus | 52.2 | 49.6 | -2.6 | 439 | 270 | 0 | 0 |
| Skywalk | `bus-n7843267872` | bus | 22.7 | 25.0 | +2.3 | 472 | 116 | 0 | 0 |
| Skywalk | `bus-n7843267873` | bus | 29.4 | 16.5 | -12.9 | 589 | 212 | 0 | 0 |
| South Malayambakkam | `bus-n9858326268` | bus | 16.1 | 5.1 | -11.0 | 93 | 39 | 0 | 0 |
| South Redhills Road Market | `bus-n12188084884` | bus | 12.1 | 8.6 | -3.5 | 505 | 243 | 0 | 0 |
| South Redhills Road Market | `bus-n5338516190` | bus | 11.6 | 8.4 | -3.2 | 524 | 238 | 0 | 0 |
| Spastic Society | `bus-n1676204841` | bus | 31.5 | 16.9 | -14.6 | 197 | 65 | 0 | 0 |
| Spastic Society | `bus-n1676204850` | bus | 33.0 | 17.1 | -15.9 | 191 | 70 | 0 | 0 |
| Spencer Plaza | `bus-n9920370158` | bus | 21.2 | 19.2 | -2.0 | 179 | 99 | 0 | 0 |
| Spencers | `bus-n334267136` | bus | 58.9 | 65.1 | +6.2 | 341 | 249 | 0 | 0 |
| Sri Chelliamman Temple | `bus-n10237557280` | bus | 56.1 | 71.7 | +15.6 | 123 | 46 | 0 | 0 |
| Sri Chelliamman Temple | `bus-n10237557281` | bus | 56.7 | 70.5 | +13.8 | 127 | 44 | 0 | 0 |
| Sri Nallagu Nadar Polytechnic College | `bus-n11953087606` | bus | 16.5 | 20.0 | +3.5 | 97 | 20 | 0 | 0 |
| Sri Nallagu Polytechnic college | `bus-n11953087605` | bus | 19.6 | 13.8 | -5.8 | 107 | 65 | 0 | 0 |
| Sridevi Kuppam main road bus stop | `bus-n10606088293` | bus | 15.9 | 12.2 | -3.7 | 472 | 296 | 0 | 0 |
| Srinivasa Theatre | `bus-n4153840489` | bus | 25.9 | 26.5 | +0.6 | 410 | 253 | 0 | 0 |
| Srinivasa Theatre | `bus-n4153840589` | bus | 24.7 | 26.0 | +1.3 | 405 | 254 | 0 | 0 |
| Srinivasa nagar | `bus-n12188084880` | bus | 17.7 | 20.4 | +2.7 | 564 | 304 | 0 | 0 |
| Srinivasa nagar | `bus-n12188084881` | bus | 17.8 | 19.9 | +2.1 | 573 | 302 | 0 | 0 |
| St Mary’s Road | `bus-n3215471512` | bus | 49.2 | 51.4 | +2.2 | 433 | 222 | 0 | 0 |
| St. Johns School Bus stop | `bus-n1015572322` | bus | 9.3 | 5.9 | -3.4 | 474 | 203 | 0 | 0 |
| Stella Maris | `bus-n301736902` | bus | 41.0 | 38.8 | -2.2 | 339 | 209 | 0 | 0 |
| Stella Maris | `bus-n405508932` | bus | 41.2 | 38.6 | -2.6 | 342 | 228 | 0 | 0 |
| Stella Maris College | `bus-n3215488159` | bus | 42.2 | 43.2 | +1.0 | 346 | 222 | 0 | 0 |
| Stella Maris College | `bus-n3216995837` | bus | 39.9 | 39.1 | -0.8 | 346 | 207 | 0 | 0 |
| Sterling | `bus-n3216993078` | bus | 52.4 | 58.8 | +6.4 | 328 | 165 | 0 | 0 |
| Sterling Road | `bus-n3215503639` | bus | 59.1 | 57.3 | -1.8 | 330 | 206 | 0 | 0 |
| Sterling Road | `bus-n344411089` | bus | 57.2 | 61.9 | +4.7 | 311 | 197 | 0 | 0 |
| Subbaraya nagar | `bus-n3872358350` | bus | 9.5 | 9.6 | +0.1 | 221 | 94 | 0 | 0 |
| Sunnambu Kolathur | `bus-n1883603286` | bus | 16.1 | 6.9 | -9.2 | 404 | 246 | 0 | 0 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n1899719797` | bus | 12.7 | 5.2 | -7.5 | 417 | 194 | 0 | 0 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n1899719800` | bus | 12.6 | 4.9 | -7.7 | 422 | 204 | 0 | 0 |
| Sunnambu Kolathur Puliyamara Stop | `bus-n964604586` | bus | 12.6 | 4.8 | -7.8 | 419 | 207 | 0 | 0 |
| T I Miller Bus Stop | `bus-n7185777641` | bus | 13.2 | 18.8 | +5.6 | 311 | 117 | 0 | 0 |
| T I Miller Bus Stop | `bus-n7185834751` | bus | 13.1 | 23.2 | +10.1 | 321 | 138 | 0 | 0 |
| TTK Road | `bus-n303010139` | bus | 68.2 | 80.1 | +11.9 | 299 | 171 | 0 | 0 |
| TTK Road | `bus-n9920387336` | bus | 69.3 | 78.3 | +9.0 | 296 | 166 | 0 | 0 |
| TTK Road Adyar Gate | `bus-n9920387335` | bus | 77.1 | 81.0 | +3.9 | 271 | 142 | 0 | 0 |
| TVS | `bus-n2482014614` | bus | 20.5 | 17.9 | -2.6 | 195 | 78 | 0 | 0 |
| TVS | `bus-n2482014616` | bus | 19.9 | 17.1 | -2.8 | 191 | 82 | 0 | 0 |
| TVS | `bus-n2482014617` | bus | 22.8 | 19.2 | -3.6 | 241 | 78 | 0 | 0 |
| TVS | `bus-n2482014618` | bus | 15.8 | 21.2 | +5.4 | 209 | 99 | 0 | 0 |
| TVS | `bus-n2482014620` | bus | 22.2 | 18.8 | -3.4 | 239 | 80 | 0 | 0 |
| TVS | `bus-n2482014623` | bus | 22.4 | 17.5 | -4.9 | 228 | 80 | 0 | 0 |
| TVS | `bus-n309185820` | bus | 21.4 | 19.7 | -1.7 | 234 | 76 | 0 | 0 |
| TVS | `bus-n309185827` | bus | 22.9 | 19.5 | -3.4 | 249 | 77 | 0 | 0 |
| Taj Connemara | `bus-n9920362744` | bus | 28.8 | 35.7 | +6.9 | 212 | 98 | 0 | 0 |
| Taj Hotel | `bus-n360807295` | bus | 50.7 | 59.5 | +8.8 | 349 | 173 | 0 | 0 |
| Tambaram Kulam Bus stop | `bus-n5304399879` | bus | 9.6 | 3.0 | -6.6 | 448 | 267 | 0 | 0 |
| Tambaram Railway Station | `bus-n442131985` | bus | 10.0 | 6.4 | -3.6 | 320 | 140 | 0 | 0 |
| Tambaram Railway Station | `bus-n9400398391` | bus | 4.0 | 0.9 | -3.1 | 275 | 107 | 0 | 0 |
| Tambaram Railway Station | `bus-n9400398392` | bus | 4.0 | 0.9 | -3.1 | 278 | 106 | 0 | 0 |
| Taramani 100 Feet Road | `bus-n9399815493` | bus | 5.3 | 3.1 | -2.2 | 394 | 322 | 0 | 0 |
| Taramani 100 Feet Road | `bus-n9399815494` | bus | 5.3 | 1.9 | -3.4 | 394 | 311 | 0 | 0 |
| Tcs bus stop | `bus-n10297987466` | bus | 16.5 | 2.7 | -13.8 | 164 | 73 | 0 | 0 |
| Tcs bus stop | `bus-n9932032471` | bus | 16.3 | 5.2 | -11.1 | 178 | 97 | 0 | 0 |
| Tea Kadai | `bus-n4158845697` | bus | 19.7 | 16.8 | -2.9 | 396 | 149 | 0 | 0 |
| Tech Park | `bus-n1676204843` | bus | 9.2 | 29.1 | +19.9 | 185 | 55 | 0 | 0 |
| Tech Park | `bus-n1676204856` | bus | 9.5 | 28.0 | +18.5 | 179 | 50 | 0 | 0 |
| Telephone Exchange Bus Stop | `bus-n7796477452` | bus | 18.6 | 15.1 | -3.5 | 183 | 119 | 0 | 0 |
| Telephone Exchange Bus Stop | `bus-n7796477453` | bus | 18.0 | 15.8 | -2.2 | 183 | 114 | 0 | 0 |
| Thabal Petti | `bus-n1467456714` | bus | 20.0 | 23.2 | +3.2 | 395 | 211 | 0 | 0 |
| Thalankuppam | `bus-n371720100` | bus | 6.0 | 5.8 | -0.2 | 265 | 208 | 0 | 0 |
| Thambiah Road | `bus-n3724408109` | bus | 40.9 | 36.0 | -4.9 | 296 | 164 | 0 | 0 |
| Thandurai Bus Stop | `bus-n5225868729` | bus | 44.7 | 40.8 | -3.9 | 206 | 125 | 0 | 0 |
| The Esplanade | `bus-n9872392719` | bus | 11.0 | 11.3 | +0.3 | 299 | 212 | 0 | 0 |
| Thirumalai Pillai Road | `bus-n729821770` | bus | 56.7 | 61.2 | +4.5 | 330 | 214 | 0 | 0 |
| Thirumanam Chithukkadu | `bus-n9865807493` | bus | 39.2 | 25.0 | -14.2 | 102 | 28 | 0 | 0 |
| Thirumanam Chithukkadu | `bus-n9865807510` | bus | 44.2 | 33.3 | -10.9 | 95 | 42 | 0 | 0 |
| Thirumangalam EB Office | `bus-n11953087613` | bus | 27.3 | 22.1 | -5.2 | 278 | 68 | 0 | 0 |
| Thirumangalam EB Office | `bus-n5373987234` | bus | 54.0 | 44.6 | -9.4 | 517 | 312 | 0 | 0 |
| Thirumangalam EB Office Bus Stop | `bus-n5239594891` | bus | 53.5 | 44.0 | -9.5 | 488 | 316 | 0 | 0 |
| Thirumangalam Metro | `bus-n5227401703` | bus | 58.4 | 45.9 | -12.5 | 411 | 218 | 0 | 0 |
| Thirumanglam | `bus-n10291068729` | bus | 58.5 | 57.3 | -1.2 | 484 | 206 | 0 | 0 |
| Thirumudivakkam-SIDCO | `bus-n9858326583` | bus | 18.7 | 8.8 | -9.9 | 171 | 68 | 0 | 0 |
| Thirumudivakkam-SIDCO | `bus-n9859553722` | bus | 21.2 | 15.5 | -5.7 | 165 | 71 | 0 | 0 |
| Thirunagar | `bus-n5400382521` | bus | 9.1 | 7.0 | -2.1 | 395 | 200 | 0 | 0 |
| Thiruvanmiyur | `bus-n3247299914` | bus | 37.3 | 36.6 | -0.7 | 402 | 213 | 0 | 0 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n318069500` | bus | 38.8 | 28.1 | -10.7 | 330 | 199 | 0 | 0 |
| Thiruvanmiyur ECR Moffusil Bus stop | `bus-n5631301423` | bus | 38.3 | 28.1 | -10.2 | 329 | 199 | 0 | 0 |
| Thiruvanmiyur Moffusil bus stop | `bus-n246866326` | bus | 37.6 | 29.6 | -8.0 | 348 | 213 | 0 | 0 |
| Thiruvanmiyur Moffusil bus stop | `bus-n5631301107` | bus | 37.9 | 29.6 | -8.3 | 354 | 213 | 0 | 0 |
| Thiruvanmiyur RTO | `bus-n3247310920` | bus | 38.7 | 34.3 | -4.4 | 426 | 265 | 0 | 0 |
| Thiruvanmiyur RTO | `bus-n5332440110` | bus | 39.0 | 34.6 | -4.4 | 423 | 260 | 0 | 0 |
| Thousand Lights | `bus-n316244810` | bus | 20.3 | 18.1 | -2.2 | 311 | 155 | 0 | 0 |
| Thyagaraya Nagar | `bus-n10308012376` | bus | 42.9 | 28.7 | -14.2 | 343 | 164 | 0 | 0 |
| Tidel Park | `bus-n1183430887` | bus | 41.5 | 23.3 | -18.2 | 270 | 86 | 0 | 0 |
| Tidel park | `bus-n1183430763` | bus | 37.5 | 23.3 | -14.2 | 269 | 103 | 0 | 0 |
| Todhunter Nagar | `bus-n9514055816` | bus | 26.6 | 23.0 | -3.6 | 414 | 209 | 0 | 0 |
| Trisulam Airport | `bus-n1703352021` | bus | 36.9 | 12.5 | -24.4 | 168 | 24 | 0 | 0 |
| Trisulam Airport | `bus-n1703352022` | bus | 16.4 | 16.1 | -0.3 | 110 | 56 | 0 | 0 |
| US Embassy | `bus-n9920370156` | bus | 30.6 | 26.8 | -3.8 | 399 | 112 | 0 | 0 |
| UTI Bank | `bus-n9522345424` | bus | 11.0 | 7.0 | -4.0 | 438 | 214 | 0 | 0 |
| UTI Bank | `bus-n9522345425` | bus | 11.6 | 9.4 | -2.2 | 432 | 233 | 0 | 0 |
| UTI Bank | `bus-n9522345426` | bus | 11.0 | 7.3 | -3.7 | 429 | 233 | 0 | 0 |
| Udhayam Theatre | `bus-n11959593359` | bus | 54.8 | 43.7 | -11.1 | 425 | 142 | 0 | 0 |
| Udhayam Theatre | `bus-n11959593360` | bus | 54.0 | 44.4 | -9.6 | 424 | 144 | 0 | 0 |
| Urapakkam School | `bus-n4158510090` | bus | 24.6 | 22.7 | -1.9 | 394 | 203 | 0 | 0 |
| Urapakkam school stop | `bus-n12404453182` | bus | 30.1 | 17.9 | -12.2 | 355 | 106 | 0 | 0 |
| Uthandi | `bus-n3258049393` | bus | 37.3 | 28.1 | -9.2 | 169 | 135 | 0 | 0 |
| Uthandi | `bus-n3261262160` | bus | 36.0 | 28.6 | -7.4 | 161 | 119 | 0 | 0 |
| VGP | `bus-n3258044670` | bus | 29.7 | 25.1 | -4.6 | 340 | 171 | 0 | 0 |
| VGP | `bus-n3261262339` | bus | 28.6 | 33.1 | +4.5 | 339 | 169 | 0 | 0 |
| VHS Hospital | `bus-n1183431007` | bus | 39.6 | 25.0 | -14.6 | 227 | 72 | 0 | 0 |
| VHS Hospital | `bus-n5631301119` | bus | 41.0 | 25.0 | -16.0 | 234 | 72 | 0 | 0 |
| VM Street | `bus-n3216992158` | bus | 40.1 | 45.0 | +4.9 | 374 | 151 | 0 | 0 |
| VOC Nagar Bus Stop | `bus-n6117608083` | bus | 30.2 | 35.7 | +5.5 | 424 | 224 | 0 | 0 |
| Vaanagaram | `bus-n11959665382` | bus | 10.3 | 4.3 | -6.0 | 271 | 184 | 0 | 0 |
| Vadapalani | `bus-n5318529343` | bus | 34.2 | 23.9 | -10.3 | 489 | 268 | 0 | 0 |
| Vadapalani (Nerkundram Pathai) | `bus-n5318530216` | bus | 10.2 | 7.7 | -2.5 | 410 | 194 | 0 | 0 |
| Vadapalani Junction | `bus-n1007625832` | bus | 24.9 | 17.9 | -7.0 | 445 | 257 | 0 | 0 |
| Vadapalani Koil bus stop | `bus-n595706156` | bus | 24.6 | 20.1 | -4.5 | 516 | 234 | 0 | 0 |
| Valluvar Kottam | `bus-n7871877992` | bus | 50.4 | 54.8 | +4.4 | 395 | 221 | 0 | 0 |
| Valluvar Statue | `bus-n2485153591` | bus | 34.7 | 36.7 | +2.0 | 346 | 207 | 0 | 0 |
| Valluvar Statue | `bus-n3215474364` | bus | 34.8 | 32.6 | -2.2 | 351 | 187 | 0 | 0 |
| Valluvar Statue | `bus-n3216992157` | bus | 33.8 | 32.2 | -1.6 | 370 | 214 | 0 | 0 |
| Valluvar kottam | `bus-n13513843601` | bus | 50.1 | 53.6 | +3.5 | 403 | 211 | 0 | 0 |
| Vanavil | `bus-n301736187` | bus | 45.5 | 33.9 | -11.6 | 343 | 127 | 0 | 0 |
| Vanavil | `bus-n306551395` | bus | 47.9 | 30.9 | -17.0 | 340 | 149 | 0 | 0 |
| Vandalur zoo | `bus-n842831419` | bus | 28.3 | 16.2 | -12.1 | 166 | 68 | 0 | 0 |
| Vani Mahal | `bus-n9514067018` | bus | 48.8 | 34.9 | -13.9 | 332 | 189 | 0 | 0 |
| Vani Mahal | `bus-n9514067019` | bus | 48.5 | 33.9 | -14.6 | 303 | 174 | 0 | 0 |
| Vannanthurai | `bus-n313783576` | bus | 58.4 | 54.8 | -3.6 | 375 | 197 | 0 | 0 |
| Vannanthurai | `bus-n6394588658` | bus | 59.1 | 57.1 | -2.0 | 374 | 198 | 0 | 0 |
| Vanuvampet | `bus-n308811912` | bus | 12.6 | 11.8 | -0.8 | 494 | 220 | 0 | 0 |
| Varadharajapuram | `bus-n9865864093` | bus | 2.1 | 0.0 | -2.1 | 47 | 18 | 0 | 0 |
| Varadharajapuram | `bus-n9865864106` | bus | 18.9 | 2.9 | -16.0 | 95 | 35 | 0 | 0 |
| Varadharajapuram - Rayappa Nagar | `bus-n9859932681` | bus | 32.8 | 61.7 | +28.9 | 177 | 81 | 0 | 0 |
| Varadharajapuram - Rayappa Nagar | `bus-n9859932706` | bus | 70.0 | 62.6 | -7.4 | 150 | 107 | 0 | 0 |
| Varadharajapuram-Kishkinda | `bus-n9858405464` | bus | 41.5 | 10.0 | -31.5 | 94 | 40 | 0 | 0 |
| Varadharajapuram-Kishkinda | `bus-n9859553148` | bus | 36.5 | 7.9 | -28.6 | 85 | 38 | 0 | 0 |
| Velachery Check Post | `bus-n2158620128` | bus | 19.4 | 29.1 | +9.7 | 217 | 127 | 0 | 0 |
| Velachery Check Post | `bus-n2158620129` | bus | 19.9 | 27.9 | +8.0 | 221 | 129 | 0 | 0 |
| Velachery Check Post | `bus-n5631301425` | bus | 19.7 | 29.1 | +9.4 | 213 | 127 | 0 | 0 |
| Velachery Check Post | `bus-n5631301426` | bus | 20.3 | 27.6 | +7.3 | 217 | 127 | 0 | 0 |
| Velachery Railway Station | `bus-n1764308008` | bus | 17.6 | 22.3 | +4.7 | 391 | 148 | 0 | 0 |
| Velachery Railway Station | `bus-n9402008106` | bus | 17.0 | 6.8 | -10.2 | 364 | 118 | 0 | 0 |
| Velachery Vijaya Nagar | `bus-n9401706170` | bus | 19.3 | 19.2 | -0.1 | 488 | 224 | 0 | 0 |
| Velachery Vijayanagar Bus Terminus | `bus-n278744710` | bus | 19.4 | 19.5 | +0.1 | 501 | 251 | 0 | 0 |
| Velachery Vijaynagar | `bus-n9370524480` | bus | 20.3 | 21.2 | +0.9 | 508 | 240 | 0 | 0 |
| Velappanchavadi | `bus-n11959665383` | bus | 22.8 | 0.0 | -22.8 | 123 | 78 | 0 | 0 |
| Vengaya Mandi | `bus-n11959664548` | bus | 7.9 | 4.9 | -3.0 | 392 | 204 | 0 | 0 |
| Veppampattu (Madha Koil) | `bus-n10235135130` | bus | 52.6 | 35.1 | -17.5 | 327 | 191 | 0 | 0 |
| Veppampattu (Madha Koil) | `bus-n10235135131` | bus | 53.2 | 34.2 | -19.0 | 333 | 193 | 0 | 0 |
| Vetrilai Thottam | `bus-n11195612546` | bus | 22.7 | 16.9 | -5.8 | 251 | 172 | 0 | 0 |
| Vetrivel Theatre | `bus-n313442701` | bus | 24.2 | 23.5 | -0.7 | 463 | 319 | 0 | 0 |
| Vetrivel Theatre | `bus-n9524666195` | bus | 24.3 | 24.8 | +0.5 | 453 | 310 | 0 | 0 |
| Vettuvankeni | `bus-n3247410861` | bus | 48.9 | 38.3 | -10.6 | 331 | 162 | 0 | 0 |
| Vettuvankeni | `bus-n3247421163` | bus | 43.7 | 38.2 | -5.5 | 323 | 173 | 0 | 0 |
| Vijayakanth Kalyana Mandapam | `bus-n5400380933` | bus | 6.0 | 6.3 | +0.3 | 334 | 126 | 0 | 0 |
| Vijayanagaram | `bus-n9400398348` | bus | 15.4 | 14.8 | -0.6 | 267 | 142 | 0 | 0 |
| Vijayanallur | `bus-n9864935094` | bus | 18.0 | 11.4 | -6.6 | 529 | 88 | 0 | 0 |
| Virugambakkam | `bus-n3990598049` | bus | 13.6 | 14.5 | +0.9 | 425 | 186 | 0 | 0 |
| Virugambakkam | `bus-n411316688` | bus | 13.5 | 8.4 | -5.1 | 452 | 238 | 0 | 0 |
| Virugambakkam | `bus-n996517630` | bus | 13.3 | 14.1 | +0.8 | 412 | 213 | 0 | 0 |
| Vivekananda College | `bus-n412728360` | bus | 56.1 | 58.3 | +2.2 | 330 | 175 | 0 | 0 |
| Water Tank | `bus-n3258044158` | bus | 50.0 | 32.2 | -17.8 | 138 | 59 | 0 | 0 |
| Water Tank | `bus-n3261264219` | bus | 45.8 | 29.6 | -16.2 | 168 | 81 | 0 | 0 |
| Wavin | `bus-n7796505766` | bus | 16.2 | 15.8 | -0.4 | 303 | 114 | 0 | 0 |
| Wavin | `bus-n7796505767` | bus | 15.6 | 17.2 | +1.6 | 339 | 122 | 0 | 0 |
| West Saidapet | `bus-n2239237792` | bus | 16.6 | 11.9 | -4.7 | 537 | 277 | 0 | 0 |
| West Saidapet | `bus-n4308329989` | bus | 15.6 | 13.6 | -2.0 | 424 | 264 | 0 | 0 |
| West balaji nagar | `bus-n12202926836` | bus | 11.3 | 7.2 | -4.1 | 353 | 195 | 0 | 0 |
| Women's polytechnic | `bus-n1183430572` | bus | 62.9 | 41.3 | -21.6 | 229 | 75 | 0 | 0 |
| Women's polytechnic | `bus-n1183430650` | bus | 63.4 | 33.3 | -30.1 | 227 | 33 | 0 | 0 |
| Woodlands | `bus-n3215478754` | bus | 47.5 | 51.7 | +4.2 | 343 | 151 | 0 | 0 |
| Woodlands | `bus-n3216998093` | bus | 50.6 | 42.5 | -8.1 | 338 | 134 | 0 | 0 |
| Woodlands | `bus-n378688565` | bus | 29.0 | 30.2 | +1.2 | 379 | 199 | 0 | 0 |
| Woodlands | `bus-n378688568` | bus | 28.5 | 26.4 | -2.1 | 379 | 159 | 0 | 0 |
| Woodlands Theatre | `bus-n1311558790` | bus | 8.9 | 7.3 | -1.6 | 325 | 110 | 0 | 0 |
| Woodlands Theatre / Wesley school | `bus-n1311558791` | bus | 8.1 | 7.3 | -0.8 | 347 | 110 | 0 | 0 |
| YBM Koyambedu | `bus-n6253855210` | bus | 9.8 | 3.3 | -6.5 | 265 | 122 | 0 | 0 |
| Yellow Pages | `bus-n310729808` | bus | 45.4 | 44.6 | -0.8 | 355 | 166 | 0 | 0 |
| Yellow Pages | `bus-n5631301115` | bus | 45.2 | 45.2 | +0.0 | 356 | 168 | 0 | 0 |
| Yellow Pages | `bus-n9734398142` | bus | 41.1 | 43.9 | +2.8 | 375 | 157 | 0 | 0 |
| Yellow Pages | `bus-n9734417426` | bus | 41.6 | 43.9 | +2.3 | 377 | 157 | 0 | 0 |
| kumananchavadi | `bus-n4311241791` | bus | 8.6 | 1.5 | -7.1 | 453 | 259 | 0 | 0 |
| pattabiram bus stop | `bus-n5229995717` | bus | 13.4 | 7.3 | -6.1 | 395 | 177 | 0 | 0 |
| அகரம்தென் | `bus-n5259088435` | bus | 26.4 | 31.6 | +5.2 | 163 | 114 | 0 | 0 |
| அய்யப்பன்தாங்கல் | `bus-n3264828694` | bus | 4.7 | 4.2 | -0.5 | 362 | 191 | 0 | 0 |
| அய்யப்பன்தாங்கல் | `bus-n370969655` | bus | 4.7 | 4.2 | -0.5 | 361 | 191 | 0 | 0 |
| அரசு போக்குவரத்து கழகம் விழுப்புரம்,காஞ்சிபுரம் மண்டலம்,தாம்பரம் பேரூந்து நிலையம் | `bus-n6031412486` | bus | 9.0 | 6.1 | -2.9 | 335 | 212 | 0 | 0 |
| ஆயிரம் விளக்கு | `bus-n5356742026` | bus | 31.1 | 27.2 | -3.9 | 366 | 92 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n301736152` | bus | 63.6 | 54.7 | -8.9 | 360 | 117 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n301736165` | bus | 72.9 | 65.7 | -7.2 | 295 | 169 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n301736913` | bus | 68.7 | 64.5 | -4.2 | 339 | 186 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n343721497` | bus | 73.7 | 64.6 | -9.1 | 304 | 178 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n418116045` | bus | 66.7 | 62.2 | -4.5 | 330 | 156 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n5631301112` | bus | 74.1 | 64.8 | -9.3 | 305 | 176 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n5631301113` | bus | 72.9 | 65.7 | -7.2 | 284 | 169 | 0 | 0 |
| ஆழ்வார் பேட்டை | `bus-n7412932328` | bus | 61.4 | 53.0 | -8.4 | 373 | 115 | 0 | 0 |
| உயர் நீதிமன்றம் | `bus-n2482072933` | bus | 8.7 | 8.0 | -0.7 | 264 | 125 | 0 | 0 |
| உயர் நீதிமன்றம் | `bus-n393765046` | bus | 12.0 | 7.9 | -4.1 | 299 | 216 | 0 | 0 |
| கவுல் பஜார் | `bus-n4666745989` | bus | 17.1 | 10.5 | -6.6 | 280 | 191 | 0 | 0 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n2486085722` | bus | 12.8 | 15.8 | +3.0 | 439 | 292 | 0 | 0 |
| கஸ்தூரிபாய் மருத்துவமனை | `bus-n4763208284` | bus | 13.1 | 16.1 | +3.0 | 428 | 292 | 0 | 0 |
| கஸ்பாபுரம் | `bus-n5258977225` | bus | 30.9 | 27.6 | -3.3 | 489 | 297 | 0 | 0 |
| காட்டுப்பாக்கம் | `bus-n3264827350` | bus | 8.3 | 4.5 | -3.8 | 444 | 198 | 0 | 0 |
| காட்டுப்பாக்கம் | `bus-n370969649` | bus | 7.1 | 3.7 | -3.4 | 407 | 189 | 0 | 0 |
| கிண்டி | `bus-n5631301429` | bus | 26.1 | 79.7 | +53.6 | 138 | 74 | 0 | 0 |
| கோவிலாம்பாக்கம் | `bus-n1711224934` | bus | 4.8 | 5.9 | +1.1 | 504 | 287 | 0 | 0 |
| சக்தி நகர் | `bus-n3264869197` | bus | 3.7 | 2.6 | -1.1 | 429 | 234 | 0 | 0 |
| சடையப்பர் கோவில் | `bus-n5259058521` | bus | 36.5 | 37.1 | +0.6 | 288 | 210 | 0 | 0 |
| சின்ன மலை Little Mount Metro | `bus-n3264883515` | bus | 36.7 | 41.1 | +4.4 | 251 | 146 | 0 | 0 |
| சேலையூர் | `bus-n3016138304` | bus | 10.8 | 12.7 | +1.9 | 380 | 166 | 0 | 0 |
| சேலையூர் | `bus-n3016138305` | bus | 11.5 | 10.7 | -0.8 | 384 | 150 | 0 | 0 |
| சைதாப்பேட்டை | `bus-n3263015885` | bus | 19.6 | 16.2 | -3.4 | 439 | 136 | 0 | 0 |
| சைதாப்பேட்டை காவல் நிலையம் | `bus-n3263010049` | bus | 15.6 | 9.1 | -6.5 | 467 | 186 | 0 | 0 |
| சைதாப்பேட்டை பாலம் | `bus-n303512414` | bus | 18.3 | 22.8 | +4.5 | 426 | 57 | 0 | 0 |
| சைதாப்பேட்டை பாலம் | `bus-n306551393` | bus | 16.1 | 12.1 | -4.0 | 417 | 199 | 0 | 0 |
| சோழிங்கநல்லூர் | `bus-n4402620433` | bus | 9.8 | 4.1 | -5.7 | 285 | 122 | 0 | 0 |
| ஜெமினி | `bus-n309323867` | bus | 44.2 | 48.2 | +4.0 | 364 | 110 | 0 | 0 |
| டோல் கேட் | `bus-n964604284` | bus | 0.0 | 0.0 | +0.0 | 25 | 25 | 0 | 0 |
| திருமங்கலம் | `bus-n6518463385` | bus | 58.2 | 56.2 | -2.0 | 495 | 233 | 0 | 0 |
| பதுவஞ்சேரி | `bus-n5259036521` | bus | 32.3 | 27.2 | -5.1 | 412 | 276 | 0 | 0 |
| பரங்கிமலை ரயில் நிலையம் | `bus-n279150540` | bus | 16.3 | 8.0 | -8.3 | 369 | 125 | 0 | 0 |
| பீர்க்கன்கரணை | `bus-n7281748789` | bus | 13.9 | 19.8 | +5.9 | 497 | 111 | 0 | 0 |
| புதுப்பேர் | `bus-n11032338300` | bus | 34.4 | 33.3 | -1.1 | 154 | 60 | 0 | 0 |
| பேசின் பிரிட்ஜ் | `bus-n2495414567` | bus | 24.7 | 40.0 | +15.3 | 365 | 45 | 0 | 0 |
| போரூர் | `bus-n3264825906` | bus | 2.9 | 1.9 | -1.0 | 456 | 267 | 0 | 0 |
| போரூர் | `bus-n370969664` | bus | 3.6 | 2.5 | -1.1 | 421 | 197 | 0 | 0 |
| மியாட் மருத்துவமனை | `bus-n4411798690` | bus | 9.4 | 2.5 | -6.9 | 117 | 81 | 0 | 0 |
| முடிச்சூர் | `bus-n9859933034` | bus | 26.5 | 7.1 | -19.4 | 291 | 99 | 0 | 0 |
| முடிச்சூர் | `bus-n9859933039` | bus | 31.8 | 6.3 | -25.5 | 327 | 111 | 0 | 0 |
| மூவரசம்பட்டு | `bus-n8064696884` | bus | 12.6 | 14.0 | +1.4 | 517 | 314 | 0 | 0 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n278745849` | bus | 12.1 | 8.5 | -3.6 | 471 | 248 | 0 | 0 |
| மூவரசம்பட்டு கூட்ரோடு | `bus-n9417619443` | bus | 11.0 | 8.1 | -2.9 | 456 | 246 | 0 | 0 |
| மூவரசம்பேட்டை | `bus-n310591980` | bus | 11.8 | 14.8 | +3.0 | 526 | 318 | 0 | 0 |
| AG-DMS | `metro-n6285857249` | metro | 45.6 | 32.8 | -12.8 | 342 | 125 | 0 | 0 |
| Alandur | `metro-n5308690568` | metro | 18.0 | 17.5 | -0.5 | 355 | 137 | 0 | 0 |
| Anna Nagar East | `metro-w1314817097` | metro | 58.2 | 45.5 | -12.7 | 352 | 231 | 0 | 0 |
| Anna Nagar Tower | `metro-w1314817095` | metro | 66.3 | 53.8 | -12.5 | 255 | 143 | 0 | 0 |
| Arumbakkam | `metro-n5319972799` | metro | 9.5 | 2.7 | -6.8 | 486 | 183 | 0 | 0 |
| Ashok Nagar | `metro-n5319972796` | metro | 56.5 | 44.4 | -12.1 | 402 | 144 | 0 | 0 |
| CMBT | `metro-n5321248890` | metro | 26.4 | 0.0 | -26.4 | 318 | 37 | 0 | 0 |
| Chennai International Airport | `metro-n6285857241` | metro | 12.1 | 2.0 | -10.1 | 99 | 49 | 0 | 0 |
| Chennai Metro Central | `metro-n6285857251` | metro | 10.0 | 11.8 | +1.8 | 421 | 229 | 0 | 0 |
| Egmore | `metro-n5329907499` | metro | 18.0 | 36.4 | +18.4 | 339 | 88 | 0 | 0 |
| Ekkattuthangal | `metro-n5319207378` | metro | 20.3 | 11.2 | -9.1 | 449 | 215 | 0 | 0 |
| Government Estate | `metro-n5337407354` | metro | 8.9 | 12.7 | +3.8 | 405 | 237 | 0 | 0 |
| Guindy | `metro-n6285857248` | metro | 52.3 | 5.6 | -46.7 | 197 | 36 | 0 | 0 |
| High Court | `metro-n6397600718` | metro | 7.3 | 7.4 | +0.1 | 328 | 202 | 0 | 0 |
| Iyappanthangal | `metro-n13972514096` | metro | 4.6 | 3.3 | -1.3 | 371 | 184 | 0 | 0 |
| Kaladipet | `metro-n8430636715` | metro | 3.3 | 3.3 | +0.0 | 419 | 242 | 0 | 0 |
| Karayanchavadi | `metro-n13972502091` | metro | 10.3 | 9.6 | -0.7 | 397 | 166 | 0 | 0 |
| Kattupakkam | `metro-n13972497043` | metro | 10.8 | 2.8 | -8.0 | 462 | 143 | 0 | 0 |
| Kilpauk | `metro-n5329907487` | metro | 48.9 | 43.3 | -5.6 | 368 | 127 | 0 | 0 |
| Koyambedu | `metro-n5321248896` | metro | 7.1 | 2.4 | -4.7 | 197 | 82 | 0 | 0 |
| Kumananchavadi | `metro-n13972457964` | metro | 10.8 | 3.7 | -7.1 | 417 | 161 | 0 | 0 |
| LIC | `metro-n5337407350` | metro | 9.5 | 5.7 | -3.8 | 442 | 159 | 0 | 0 |
| Little Mount | `metro-n6285857246` | metro | 39.5 | 38.2 | -1.3 | 200 | 123 | 0 | 0 |
| Mannadi | `metro-n5337658075` | metro | 4.8 | 7.1 | +2.3 | 498 | 269 | 0 | 0 |
| Meenambakkam | `metro-n6285857239` | metro | 21.3 | 21.8 | +0.5 | 75 | 55 | 0 | 0 |
| Nandanam | `metro-n6285857243` | metro | 46.9 | 46.3 | -0.6 | 341 | 121 | 0 | 0 |
| Nanganallur Road | `metro-n6285857237` | metro | 46.1 | 52.5 | +6.4 | 193 | 40 | 0 | 0 |
| Nehru Park | `metro-n5329907490` | metro | 30.4 | 24.3 | -6.1 | 322 | 185 | 0 | 0 |
| New Washermenpet | `metro-n8430636817` | metro | 9.8 | 12.9 | +3.1 | 440 | 171 | 0 | 0 |
| Pachaiyappa's College | `metro-n5329907482` | metro | 36.0 | 36.8 | +0.8 | 311 | 117 | 0 | 0 |
| Poonamallee Bus Stand | `metro-n13972488427` | metro | 5.8 | 3.4 | -2.4 | 359 | 232 | 0 | 0 |
| Poonamallee Bypass | `metro-n13972050953` | metro | 16.2 | 4.9 | -11.3 | 222 | 123 | 0 | 0 |
| Poonamallee Government Hospital | `metro-n13972487793` | metro | 7.7 | 2.6 | -5.1 | 413 | 196 | 0 | 0 |
| Porur Bypass | `metro-n13972063969` | metro | 11.6 | 8.6 | -3.0 | 207 | 116 | 0 | 0 |
| Porur Junction | `metro-n13971965462` | metro | 2.7 | 1.4 | -1.3 | 484 | 276 | 0 | 0 |
| Saidapet | `metro-n5337407333` | metro | 21.7 | 19.8 | -1.9 | 456 | 197 | 0 | 0 |
| Shenoy Nagar | `metro-w393560244` | metro | 40.5 | 48.1 | +7.6 | 637 | 385 | 0 | 0 |
| Sir Thiyagaraya College | `metro-n8430632406` | metro | 9.7 | 7.6 | -2.1 | 506 | 278 | 0 | 0 |
| St. Thomas Mount | `metro-n5319202812` | metro | 16.3 | 20.0 | +3.7 | 368 | 90 | 0 | 0 |
| Teynampet | `metro-n6285857242` | metro | 43.5 | 38.3 | -5.2 | 386 | 167 | 0 | 0 |
| Thelliyaragaram | `metro-n13972061019` | metro | 13.6 | 7.7 | -5.9 | 110 | 39 | 0 | 0 |
| Thirumangalam | `metro-w1314817096` | metro | 57.8 | 48.6 | -9.2 | 405 | 214 | 0 | 0 |
| Thiruvotriyur | `metro-n8430636714` | metro | 5.8 | 7.5 | +1.7 | 226 | 120 | 0 | 0 |
| Thiruvottriyur Theradi | `metro-n9580013601` | metro | 2.0 | 1.8 | -0.2 | 403 | 228 | 0 | 0 |
| Thousand Lights | `metro-n6397600723` | metro | 20.2 | 15.9 | -4.3 | 258 | 82 | 0 | 0 |
| Tollgate | `metro-n8430636716` | metro | 13.1 | 12.3 | -0.8 | 405 | 195 | 0 | 0 |
| Tondiarpet | `metro-n8430632416` | metro | 13.6 | 12.7 | -0.9 | 450 | 212 | 0 | 0 |
| Vadapalani | `metro-n5319972798` | metro | 18.3 | 12.4 | -5.9 | 409 | 201 | 0 | 0 |
| Washermenpet | `metro-n5337658099` | metro | 24.5 | 32.0 | +7.5 | 511 | 122 | 0 | 0 |
| Wimco Nagar | `metro-n8430636713` | metro | 9.7 | 1.4 | -8.3 | 206 | 143 | 0 | 0 |
| Wimco Nagar Depot | `metro-n9857416360` | metro | 7.7 | 5.1 | -2.6 | 310 | 118 | 0 | 0 |
| Chennai Beach | `rail-g05adcb6f18` | mrts | 11.8 | 16.8 | +5.0 | 246 | 113 | 0 | 0 |
| Chennai Fort | `rail-g97d715686f` | mrts | 21.0 | 57.9 | +36.9 | 271 | 38 | 0 | 0 |
| Chepauk | `rail-g8af90664c7` | mrts | 19.6 | 30.6 | +11.0 | 275 | 36 | 0 | 0 |
| Chintadripet | `rail-gd6106223eb` | mrts | 19.1 | 26.7 | +7.6 | 303 | 146 | 0 | 0 |
| Greenways Road | `rail-g345c0df9dd` | mrts | 57.9 | 51.1 | -6.8 | 145 | 92 | 0 | 0 |
| Indira Nagar | `rail-gc154e68e9d` | mrts | 63.3 | 44.1 | -19.2 | 237 | 93 | 0 | 0 |
| Kasturba Nagar | `rail-g61643e5381` | mrts | 44.8 | 33.0 | -11.8 | 221 | 100 | 0 | 0 |
| Kotturpuram | `rail-g668f16d728` | mrts | 40.9 | 43.5 | +2.6 | 203 | 69 | 0 | 0 |
| Light House | `rail-geb6691e58c` | mrts | 25.1 | 27.8 | +2.7 | 347 | 162 | 0 | 0 |
| Mandaveli | `rail-gf7c0af1477` | mrts | 59.5 | 63.0 | +3.5 | 400 | 230 | 0 | 0 |
| Mundakakanni Amman Koil | `rail-gc002506b41` | mrts | 25.1 | 23.3 | -1.8 | 414 | 172 | 0 | 0 |
| Park Town | `rail-gee131fa273` | mrts | 15.0 | 12.0 | -3.0 | 273 | 50 | 0 | 0 |
| Perungudi | `rail-gc211c0aec7` | mrts | 15.2 | 13.3 | -1.9 | 494 | 165 | 0 | 0 |
| Puzhuthivakkam | `rail-n5311755243` | mrts | 9.6 | 13.4 | +3.8 | 477 | 97 | 0 | 0 |
| St Thomas Mount | `rail-g4757d39fb5` | mrts | 15.6 | 3.3 | -12.3 | 377 | 91 | 0 | 0 |
| Taramani | `rail-gf207975506` | mrts | 4.1 | 1.5 | -2.6 | 510 | 136 | 0 | 0 |
| Thirumayilai | `rail-gc9377c854f` | mrts | 40.8 | 49.6 | +8.8 | 373 | 135 | 0 | 0 |
| Thiruvallikeni | `rail-gbf230a5b2e` | mrts | 20.1 | 21.2 | +1.1 | 344 | 226 | 0 | 0 |
| Thiruvanmiyur | `rail-g5ccc15f0da` | mrts | 40.6 | 22.9 | -17.7 | 293 | 109 | 0 | 0 |
| Velachery | `rail-ga512d772ec` | mrts | 13.6 | 5.8 | -7.8 | 273 | 69 | 0 | 0 |
| Ambattur | `rail-g0be383fc9d` | suburban_rail | 6.5 | 0.0 | -6.5 | 323 | 1 | 0 | 0 |
| Annanur | `rail-g80a3e58c81` | suburban_rail | 33.4 | 64.8 | +31.4 | 347 | 71 | 0 | 0 |
| Attipattu | `rail-gde70c6548b` | suburban_rail | 64.3 | 35.5 | -28.8 | 325 | 93 | 0 | 0 |
| Attipattu Pudunagar | `rail-g410d58a181` | suburban_rail | 31.2 | 45.8 | +14.6 | 266 | 168 | 0 | 0 |
| Avadi | `rail-g1377af3376` | suburban_rail | 12.0 | 7.4 | -4.6 | 350 | 176 | 0 | 0 |
| Basin Bridge | `rail-gb6dfc692ed` | suburban_rail | 31.6 | 54.5 | +22.9 | 256 | 22 | 0 | 0 |
| Carriage Works | `rail-g3dfba2c4c5` | suburban_rail | 28.3 | 77.8 | +49.5 | 286 | 45 | 0 | 0 |
| Chennai Central | `rail-gae26d96af8` | suburban_rail | 8.3 | 10.9 | +2.6 | 385 | 147 | 0 | 0 |
| Chennai Egmore | `rail-g9fa6322d8b` | suburban_rail | 19.4 | 7.1 | -12.3 | 310 | 141 | 0 | 0 |
| Chennai Park | `rail-g5a8668bc75` | suburban_rail | 9.6 | 10.0 | +0.4 | 426 | 190 | 0 | 0 |
| Chetpet | `rail-g83fd4e11c9` | suburban_rail | 37.3 | 31.8 | -5.5 | 391 | 151 | 0 | 0 |
| Chromepet | `rail-g672dc57e1d` | suburban_rail | 14.1 | 8.9 | -5.2 | 306 | 56 | 0 | 0 |
| Ennore | `rail-g5788c2cf0e` | suburban_rail | 8.2 | 7.8 | -0.4 | 196 | 90 | 0 | 0 |
| Guduvancheri | `rail-g037c49b125` | suburban_rail | 10.5 | 6.8 | -3.7 | 266 | 59 | 0 | 0 |
| Guindy | `rail-g5c0fa32d18` | suburban_rail | 45.5 | 46.2 | +0.7 | 213 | 65 | 0 | 0 |
| Hindu College | `rail-g7138b805a4` | suburban_rail | 29.3 | 25.8 | -3.5 | 368 | 128 | 0 | 0 |
| Kathikivakkam | `rail-gecd2ce11a0` | suburban_rail | 47.1 | 82.8 | +35.7 | 87 | 29 | 0 | 0 |
| Kattangulathur | `rail-g8d5bad3e53` | suburban_rail | 17.9 | 2.3 | -15.6 | 235 | 44 | 0 | 0 |
| Kodambakkam | `rail-g073d3e5620` | suburban_rail | 42.1 | 46.6 | +4.5 | 380 | 161 | 0 | 0 |
| Korattur | `rail-gef8e0e900c` | suburban_rail | 10.0 | 4.3 | -5.7 | 331 | 94 | 0 | 0 |
| Korukkupet | `rail-g5e417a4c94` | suburban_rail | 3.6 | 7.5 | +3.9 | 556 | 161 | 0 | 0 |
| Loco Works | `rail-g74efa4c143` | suburban_rail | 49.8 | 55.2 | +5.4 | 237 | 105 | 0 | 0 |
| Mambalam | `rail-g67f9474187` | suburban_rail | 20.0 | 10.8 | -9.2 | 330 | 93 | 0 | 0 |
| Meenambakkam | `rail-ge1532d8df3` | suburban_rail | 31.6 | 28.6 | -3.0 | 133 | 28 | 0 | 0 |
| Minijur | `rail-g164189d95e` | suburban_rail | 34.5 | 6.0 | -28.5 | 223 | 84 | 0 | 0 |
| Nandiambakkam | `rail-gaaa3066347` | suburban_rail | 74.6 | 88.2 | +13.6 | 209 | 34 | 0 | 0 |
| Nungambakkam | `rail-g88755f54aa` | suburban_rail | 39.9 | 29.2 | -10.7 | 336 | 185 | 0 | 0 |
| Pallavaram | `rail-ga44ed19abb` | suburban_rail | 9.3 | 4.0 | -5.3 | 353 | 99 | 0 | 0 |
| Pattabiram | `rail-g89cbd09e70` | suburban_rail | 14.7 | 26.3 | +11.6 | 455 | 118 | 0 | 0 |
| Pattaravakkam | `rail-g1fae57168f` | suburban_rail | 6.8 | 8.6 | +1.8 | 294 | 152 | 0 | 0 |
| Pazhavanthangal | `rail-g3bd7127bf8` | suburban_rail | 10.5 | 8.8 | -1.7 | 305 | 147 | 0 | 0 |
| Perambur | `rail-g03c00f7f50` | suburban_rail | 26.9 | 17.3 | -9.6 | 435 | 81 | 0 | 0 |
| Perungalathur | `rail-gf32d603dbc` | suburban_rail | 9.2 | 3.2 | -6.0 | 391 | 94 | 0 | 0 |
| Potheri | `rail-g798ec5a0c5` | suburban_rail | 40.9 | 0.0 | -40.9 | 252 | 1 | 0 | 0 |
| Putlur | `rail-g7f18e01ddd` | suburban_rail | 55.7 | 56.7 | +1.0 | 287 | 120 | 0 | 0 |
| Royapuram | `rail-gaa53615e72` | suburban_rail | 25.6 | 20.2 | -5.4 | 309 | 94 | 0 | 0 |
| Saidapet | `rail-g16175bd72f` | suburban_rail | 14.2 | 12.4 | -1.8 | 478 | 241 | 0 | 0 |
| Sevvapet Road | `rail-gcd41141ffb` | suburban_rail | 68.1 | 43.5 | -24.6 | 361 | 92 | 0 | 0 |
| Tambaram | `rail-g103b3f1891` | suburban_rail | 10.8 | 9.3 | -1.5 | 297 | 194 | 0 | 0 |
| Tambaram Sanatorium | `rail-ga78037f4b3` | suburban_rail | 12.1 | 5.4 | -6.7 | 215 | 93 | 0 | 0 |
| Thirumullaivoil | `rail-gc197637e61` | suburban_rail | 22.6 | 32.2 | +9.6 | 363 | 180 | 0 | 0 |
| Thiruvallur | `rail-gcde3a887e2` | suburban_rail | 8.4 | 7.4 | -1.0 | 261 | 94 | 0 | 0 |
| Thiruvottiyur | `rail-ge1410ee009` | suburban_rail | 4.2 | 38.5 | +34.3 | 239 | 13 | 0 | 0 |
| Tiruninravur | `rail-g8bae676875` | suburban_rail | 25.7 | 48.1 | +22.4 | 474 | 131 | 0 | 0 |
| Tirusulam | `rail-ga6c8e4dabc` | suburban_rail | 17.4 | 2.9 | -14.5 | 92 | 34 | 0 | 0 |
| Tondiarpet | `rail-g5cd217dab1` | suburban_rail | 12.2 | 11.1 | -1.1 | 361 | 117 | 0 | 0 |
| Urappakkam | `rail-g182fff4729` | suburban_rail | 33.1 | 37.7 | +4.6 | 344 | 130 | 0 | 0 |
| V.O.C. Nagar | `rail-g084de88028` | suburban_rail | 34.0 | 100.0 | +66.0 | 100 | 3 | 0 | 0 |
| Vandalur | `rail-gb282916411` | suburban_rail | 27.7 | 3.7 | -24.0 | 264 | 27 | 0 | 0 |
| Veppambattu | `rail-gca939c9cc5` | suburban_rail | 58.9 | 31.3 | -27.6 | 180 | 67 | 0 | 0 |
| Villivakkam | `rail-ge6f92fffee` | suburban_rail | 6.1 | 3.5 | -2.6 | 508 | 85 | 0 | 0 |
| Vyasarpadi Jeeva | `rail-gcee5f41b09` | suburban_rail | 20.7 | 6.5 | -14.2 | 440 | 62 | 0 | 0 |
| Washermanpet | `rail-g616e5460bc` | suburban_rail | 22.4 | 35.7 | +13.3 | 518 | 98 | 0 | 0 |
| Wimco Nagar | `rail-g859510010f` | suburban_rail | 7.1 | 1.7 | -5.4 | 266 | 121 | 0 | 0 |
