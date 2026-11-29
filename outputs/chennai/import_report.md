# Station import report: Chennai

## Stops per mode

| Mode | Stops | Renamed | Unnamed |
| --- | --- | --- | --- |
| bus | 1040 | 0 | 170 |
| metro | 51 | 17 | 0 |
| mrts | 20 | 4 | 0 |
| suburban_rail | 54 | 1 | 0 |
| **total** | 1165 | 22 | 170 |

## Warnings

None.

## Steps per source

### bus

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 1063 |

### metro

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 124 |
| unnamed | 41 | 83 |
| name filters (entrance, exit, depot, suffix) | 9 | 74 |
| merge within 100 m | 37 | 37 |
| added by config (+14) | 0 | 51 |

### rail

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 118 |
| outside the bbox | 32 | 86 |
| unnamed | 1 | 85 |
| duplicate names | 9 | 76 |
| excluded by rule | 3 | 73 |
| added by rule (+1) | 0 | 74 |

## Merged stops

The span is the largest distance between two members of a group.

| Source | Kept name | Kept ID | Merged in (name, ID) | Span (m) |
| --- | --- | --- | --- | --- |
| metro | Mannadi | metro-n5337658075 | Mannadi (metro-n603015252); Mannadi (metro-n5337658088) | 10 |
| metro | அரசினர் தோட்டம் | metro-n5337407354 | அரசினர் தோட்டம் (metro-n603015278); அரசினர் தோட்டம் (metro-n6397600719) | 16 |
| metro | Alandur | metro-n5308690568 | D (metro-n12109641351); C (metro-n12109641352); A (metro-n12109641357) | 122 |
| metro | Chennai International Airport | metro-n6285857241 | சென்னை விமான நிலையம் (metro-n5319207344); சென்னை விமான நிலையம் (metro-n6285857240); B (metro-n12109663408); A (metro-n12109663409) | 92 |
| metro | Meenambakkam | metro-n6285857239 | மீனம்பாக்கம் (metro-n5319207346); மீனம்பாக்கம் (metro-n6285857238) | 5 |
| metro | Nanganallur Road | metro-n6285857237 | Nanganallur Road (metro-n5319207355); Nanganallur Road (metro-n6285857236) | 4 |
| metro | சின்னமலை | metro-n6285857246 | சின்னமலை (metro-n5321248424); சின்னமலை (metro-n6285857245) | 9 |
| metro | கிண்டி | metro-n6285857248 | கிண்டி (metro-n5321248425); கிண்டி (metro-n6285857247) | 7 |
| metro | சைதாப்பேட்டை | metro-n5337407333 | சைதாப்பேட்டை (metro-n5760196488); சைதாப்பேட்டை (metro-n6285857244) | 7 |
| metro | நந்தனம் | metro-n6285857243 | நந்தனம் (metro-n5337407335); நந்தனம் (metro-n5760196474) | 5 |
| metro | தேனாம்பேட்டை | metro-n6285857242 | தேனாம்பேட்டை (metro-n5337407339); தேனாம்பேட்டை (metro-n5760196466) | 7 |
| metro | ஆயிரம் விளக்கு | metro-n6397600723 | ஆயிரம் விளக்கு (metro-n5337407346); ஆயிரம் விளக்கு (metro-n6397600722) | 12 |
| metro | ஏ ஜி டி.எம்.எஸ் | metro-n6285857249 | ஏ ஜி டி.எம்.எஸ் (metro-n5337407347); ஏ ஜி டி.எம்.எஸ் (metro-n5760196458) | 5 |
| metro | எல் ஐ சி | metro-n5337407350 | எல் ஐ சி (metro-n6397600720); எல் ஐ சி (metro-n6397600721) | 7 |
| metro | High Court | metro-n6397600718 | High Court (metro-n5337658083); High Court (metro-n6397600717) | 8 |
| metro | Washermanpet | metro-n5337658099 | வண்ணாரப்பேட்டை (metro-n6397600715); வண்ணாரப்பேட்டை (metro-n6397600716) | 15 |
| metro | Central Metro | metro-n6285857251 | Central Metro (metro-n6285857250); Chennai Central (metro-n6285857253) | 4 |

## Rows with the same name

| Source | Name | Rows | Span (m) |
| --- | --- | --- | --- |
| rail | Chennai Beach | 4 | 0.0 |
| rail | Chennai Fort | 2 | 0.0 |
| rail | Parktown | 2 | 0.0 |
| rail | Royapuram | 2 | 0.0 |
| rail | Chennai Central | 2 | 0.0 |
| rail | Basin Bridge | 2 | 0.0 |
| rail | Tambaram | 2 | 0.0 |

## Excluded by name filters

Unnamed and out-of-bbox rows are counted above but not listed.

| Source | Name | Source ID or row | Reason |
| --- | --- | --- | --- |
| metro | Anna Nagar Tower Entrance/Exit | node/5338654280 | name contains 'entrance' |
| metro | Anna Nagar Tower Entrance/Exit | node/5338656231 | name contains 'entrance' |
| metro | Thirumangalam Metro Entrance/Exit | node/9360208171 | name contains 'entrance' |
| metro | Shenoy Nagar Metro Entrance - North East | node/9391348571 | name contains 'entrance' |
| metro | Shenoy Nagar Metro Entrance - North West | node/9391348572 | name contains 'entrance' |
| metro | High Court A4 | node/9980951873 | name ends with ' a4' |
| metro | High Court A2 | node/11035843675 | name ends with ' a2' |
| metro | High Court A1 | node/11037119026 | name ends with ' a1' |
| metro | High Court A3 | node/11037119040 | name ends with ' a3' |

## Station rules

For `exclude`, the result is the ID the stop would have had.

| Source | Rule | Station | Result | Reason |
| --- | --- | --- | --- | --- |
| metro | keep | Wimco Nagar Depot | kept although its name contains 'depot' | Wimco Nagar Depot is a passenger station |
| metro | add | Shenoy Nagar | metro | Green Line station missing from the source file |
| metro | add | Anna Nagar East | metro | Green Line station missing from the source file |
| metro | add | Anna Nagar Tower | metro | Green Line station missing from the source file |
| metro | add | Thirumangalam | metro | Green Line station missing from the source file |
| metro | add | Poonamallee Bypass | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Poonamallee Bus Stand | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Poonamallee Government Hospital | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Karayanchavadi | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Kumananchavadi | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Kattupakkam | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Iyappanthangal | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Thelliyaragaram | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Porur Bypass | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| metro | add | Porur Junction | metro | Yellow Line, open since 11 October 2026; OSM node added after the January 2026 extract |
| rail | assign | St Thomas Mount | mrts | MRTS extension to St Thomas Mount open since March 2026 |
| rail | exclude | BALAJI NAGAR | rail-g1f78d118be | Excluded by decision. 48 m from the OSM Puzhuthivakkam station added below. |
| rail | exclude | ADAMBAKKAM | rail-g764a0e3dea | Excluded for now: verify whether trains stop here |
| rail | exclude | THILAI GANGA NAGAR | rail-g2a8b70190e | Excluded by decision |
| rail | add | Puzhuthivakkam | mrts | MRTS extension open since March 2026 |

## Excluded stops

Listed in `exclude_stops` in the config and removed last, so the steps per source above still include them.

| Mode | ID | Name | Lon | Lat | Reason |
| --- | --- | --- | --- | --- | --- |
| bus | bus-n330654132 | (unnamed) | 80.2385165 | 12.9865619 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n330780587 | (unnamed) | 80.2298190 | 12.9885153 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n330780590 | Taramani Guest House | 80.2332146 | 12.9867147 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n330780591 | (unnamed) | 80.2353872 | 12.9865599 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n2245351858 | (unnamed) | 80.2275498 | 12.9902418 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n4384940991 | (unnamed) | 80.2391518 | 12.9985806 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4384940992 | (unnamed) | 80.2394049 | 12.9991260 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4384979890 | (unnamed) | 80.2359191 | 12.9960586 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4384980791 | (unnamed) | 80.2337735 | 12.9920732 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4384985391 | (unnamed) | 80.2336686 | 12.9921946 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4384995091 | (unnamed) | 80.2362203 | 12.9961354 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4384995092 | (unnamed) | 80.2402119 | 13.0026838 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n4384996591 | (unnamed) | 80.2343355 | 12.9939545 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4385019891 | (unnamed) | 80.2400679 | 13.0025534 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n4385019892 | (unnamed) | 80.2413768 | 13.0038121 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n4385029489 | (unnamed) | 80.2347372 | 12.9941561 | IIT Madras campus shuttle stop (IITM Transport Cell), not public transit |
| bus | bus-n4385062589 | (unnamed) | 80.2330109 | 12.9911913 | IIT Madras campus shuttle stop (operator tag missing in OSM; inside the campus boundary), not public transit |
| bus | bus-n4385062689 | (unnamed) | 80.2321166 | 12.9910868 | IIT Madras campus shuttle stop (operator tag missing in OSM; inside the campus boundary), not public transit |
| bus | bus-n5628388498 | Taramani Guest House | 80.2333649 | 12.9866789 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n5632367706 | (unnamed) | 80.2300317 | 12.9907728 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n5632367707 | Campus cafe | 80.2301226 | 12.9909124 | IIT Madras campus shuttle stop; IIT Madras is a gated campus not served by MTC buses inside it |
| bus | bus-n12076683371 | Bus stop 2 | 80.0755593 | 13.0526232 | College campus stop, inside Panimalar Engineering College |

## Flagged stations

| ID | Station | OSM object | Lon | Lat | Flag |
| --- | --- | --- | --- | --- | --- |
| metro-w393560244 | Shenoy Nagar | way/393560244 | 80.2252010 | 13.0789536 | No station node: coordinates are the centre of the bounding box of station outline way/393560244 |
| metro-w1314817097 | Anna Nagar East | way/1314817097 | 80.2191116 | 13.0846594 | No station node: coordinates are the centre of the bounding box of station outline way/1314817097 |
| metro-w1314817095 | Anna Nagar Tower | way/1314817095 | 80.2086000 | 13.0851400 | No station node: coordinates are the centre of the bounding box of station outline way/1314817095 |
| metro-w1314817096 | Thirumangalam | way/1314817096 | 80.2015200 | 13.0852800 | No station node: coordinates are the centre of the bounding box of station outline way/1314817096 |

## Duplicate coordinates

| Dropped | Dropped ID | Kept | Kept ID |
| --- | --- | --- | --- |
| Temporary unmarked bus stop | bus-n11898334385 | Puzhuthivakkam Railway Station (Temporary) | bus-n11898326816 |

## Name overrides applied

| Mode | Source name | New name | ID |
| --- | --- | --- | --- |
| metro | சைதாப்பேட்டை | Saidapet | metro-n5337407333 |
| metro | எல் ஐ சி | LIC | metro-n5337407350 |
| metro | அரசினர் தோட்டம் | Government Estate | metro-n5337407354 |
| metro | Washermanpet | Washermenpet | metro-n5337658099 |
| metro | தேனாம்பேட்டை | Teynampet | metro-n6285857242 |
| metro | நந்தனம் | Nandanam | metro-n6285857243 |
| metro | சின்னமலை | Little Mount | metro-n6285857246 |
| metro | கிண்டி | Guindy | metro-n6285857248 |
| metro | ஏ ஜி டி.எம்.எஸ் | AG-DMS | metro-n6285857249 |
| metro | Central Metro | Chennai Metro Central | metro-n6285857251 |
| metro | ஆயிரம் விளக்கு | Thousand Lights | metro-n6397600723 |
| metro | தியாகராயா கல்லூரி | Sir Thiyagaraya College | metro-n8430632406 |
| metro | விம்கோ நகர் | Wimco Nagar | metro-n8430636713 |
| metro | Thiruvottriyur | Thiruvotriyur | metro-n8430636714 |
| metro | சுங்கச்சாவடி | Tollgate | metro-n8430636716 |
| metro | புது வண்ணாரப்பேட்டை | New Washermenpet | metro-n8430636817 |
| metro | Thiruvottiyur Theradi | Thiruvottriyur Theradi | metro-n9580013601 |
| mrts | Kasturiba Nagar | Kasturba Nagar | rail-g61643e5381 |
| mrts | Tiruvelikeni | Thiruvallikeni | rail-gbf230a5b2e |
| mrts | Mundakanni Amman Koil | Mundakakanni Amman Koil | rail-gc002506b41 |
| mrts | Parktown | Park Town | rail-gee131fa273 |
| suburban_rail | Charrjage Works | Carriage Works | rail-g3dfba2c4c5 |

## Unnamed stops

170 stops have no name. 24 of them have a `name:en` tag. The import leaves `stop_name` empty; naming is a later step.

| Mode | ID | Lon | Lat | name:en |
| --- | --- | --- | --- | --- |
| bus | bus-n262666364 | 80.279698 | 13.050564 |  |
| bus | bus-n303010141 | 80.247442 | 13.035524 |  |
| bus | bus-n303536869 | 80.254162 | 13.029224 |  |
| bus | bus-n303536872 | 80.259820 | 13.029389 |  |
| bus | bus-n303569588 | 80.249268 | 13.029045 |  |
| bus | bus-n303695815 | 80.263655 | 13.078387 |  |
| bus | bus-n304908971 | 80.250523 | 13.035344 |  |
| bus | bus-n304920825 | 80.200786 | 13.002500 |  |
| bus | bus-n309323593 | 80.244681 | 13.062727 |  |
| bus | bus-n313135889 | 80.254939 | 13.056505 |  |
| bus | bus-n316244808 | 80.257683 | 13.052009 |  |
| bus | bus-n319473140 | 80.255043 | 13.067773 |  |
| bus | bus-n334222809 | 80.268377 | 13.043982 |  |
| bus | bus-n353719171 | 80.187376 | 12.995154 |  |
| bus | bus-n360807238 | 80.247671 | 13.059465 |  |
| bus | bus-n370969652 | 80.127980 | 13.040727 |  |
| bus | bus-n370969661 | 80.142299 | 13.036855 |  |
| bus | bus-n370969668 | 80.142641 | 13.036578 |  |
| bus | bus-n370969686 | 80.163733 | 13.032279 |  |
| bus | bus-n370969689 | 80.163599 | 13.032060 |  |
| bus | bus-n373156194 | 80.167837 | 12.905750 |  |
| bus | bus-n373156202 | 80.198677 | 12.907515 |  |
| bus | bus-n373169717 | 80.298403 | 13.158755 |  |
| bus | bus-n373169886 | 80.302167 | 13.159283 |  |
| bus | bus-n386002530 | 80.238274 | 13.030370 |  |
| bus | bus-n386002531 | 80.243774 | 13.029554 |  |
| bus | bus-n393765035 | 80.285492 | 13.085263 |  |
| bus | bus-n400900464 | 80.211933 | 13.047024 |  |
| bus | bus-n400900776 | 80.207122 | 13.048953 |  |
| bus | bus-n401880700 | 80.197214 | 13.063119 |  |
| bus | bus-n402290952 | 80.124305 | 13.069491 |  |
| bus | bus-n402292545 | 80.204154 | 13.057489 |  |
| bus | bus-n407983130 | 80.264641 | 13.037429 |  |
| bus | bus-n410293823 | 80.232909 | 13.047093 |  |
| bus | bus-n410293824 | 80.233040 | 13.047736 |  |
| bus | bus-n410613378 | 80.265173 | 13.025138 |  |
| bus | bus-n413858335 | 80.270443 | 13.035202 |  |
| bus | bus-n414713529 | 80.282176 | 13.064349 |  |
| bus | bus-n414713705 | 80.283730 | 13.065653 |  |
| bus | bus-n414713706 | 80.282039 | 13.064508 |  |
| bus | bus-n414714010 | 80.283747 | 13.064524 |  |
| bus | bus-n415913900 | 80.242024 | 13.070016 |  |
| bus | bus-n416412351 | 80.267596 | 13.037845 |  |
| bus | bus-n417750649 | 80.267290 | 13.000798 |  |
| bus | bus-n418116041 | 80.265134 | 13.024863 |  |
| bus | bus-n459632401 | 80.203974 | 13.054502 |  |
| bus | bus-n459633603 | 80.204234 | 13.054438 |  |
| bus | bus-n459633606 | 80.201316 | 13.054622 |  |
| bus | bus-n604693344 | 80.277361 | 13.051569 |  |
| bus | bus-n675752169 | 80.242345 | 13.108942 |  |
| bus | bus-n959609084 | 80.247918 | 13.053189 |  |
| bus | bus-n1109183357 | 80.199870 | 13.121013 |  |
| bus | bus-n1676252666 | 80.233005 | 13.046692 |  |
| bus | bus-n1863536092 | 80.214339 | 13.050512 |  |
| bus | bus-n1899719039 | 80.194482 | 12.948669 |  |
| bus | bus-n2142333096 | 80.174487 | 13.014805 |  |
| bus | bus-n2145429148 | 80.188496 | 12.982850 |  |
| bus | bus-n2241072260 | 80.225256 | 13.020821 |  |
| bus | bus-n2271085296 | 80.207174 | 13.048803 |  |
| bus | bus-n2482075367 | 80.267339 | 13.068910 |  |
| bus | bus-n2482301305 | 80.240363 | 13.050375 |  |
| bus | bus-n2482301372 | 80.234939 | 13.057003 |  |
| bus | bus-n2485153597 | 80.268115 | 13.041983 |  |
| bus | bus-n2485980398 | 80.273796 | 13.065246 |  |
| bus | bus-n2486085724 | 80.277664 | 13.060205 |  |
| bus | bus-n2486106727 | 80.250568 | 13.030027 |  |
| bus | bus-n2486226652 | 80.275181 | 13.091953 |  |
| bus | bus-n2486226657 | 80.286670 | 13.099688 |  |
| bus | bus-n2486226658 | 80.274936 | 13.101091 |  |
| bus | bus-n2486226659 | 80.286777 | 13.103491 |  |
| bus | bus-n2489157878 | 80.273971 | 13.072135 |  |
| bus | bus-n2515095267 | 80.196993 | 12.964874 |  |
| bus | bus-n3258047142 | 80.247484 | 12.897592 |  |
| bus | bus-n3724408110 | 80.224621 | 13.042286 |  |
| bus | bus-n3732413818 | 80.239226 | 13.040418 |  |
| bus | bus-n3732415367 | 80.237649 | 13.040774 |  |
| bus | bus-n4221545249 | 80.196009 | 13.001675 |  |
| bus | bus-n4221545250 | 80.196085 | 13.001732 |  |
| bus | bus-n4221545251 | 80.196162 | 13.001783 |  |
| bus | bus-n4411849791 | 80.193512 | 13.014377 | Jaynthi Theatre |
| bus | bus-n4411855089 | 80.183345 | 13.021072 | Main Road |
| bus | bus-n4421925892 | 80.247940 | 13.067122 | College Road |
| bus | bus-n4421948893 | 80.248627 | 13.067929 | College Road / WCC |
| bus | bus-n4524178989 | 79.951218 | 13.144994 | Thaneerkulam |
| bus | bus-n4732042730 | 80.201997 | 13.072644 | SRS travels |
| bus | bus-n4758897023 | 80.216266 | 13.239890 | Gnayuru Outring Road |
| bus | bus-n4758897025 | 80.194342 | 13.223847 | Sothupakkam |
| bus | bus-n4758901321 | 80.183347 | 13.194126 | Sothupakkam Hd Rd |
| bus | bus-n4763212040 | 80.260024 | 13.048667 |  |
| bus | bus-n4763212995 | 80.277501 | 13.032648 |  |
| bus | bus-n4763213172 | 80.277251 | 13.033435 |  |
| bus | bus-n4785434123 | 80.191360 | 13.031501 | MGR STATUE |
| bus | bus-n4788407922 | 80.286793 | 13.108893 | Stanley Subway |
| bus | bus-n4789389223 | 80.286725 | 13.104527 | Stanley - Mint Subway |
| bus | bus-n4864012223 | 80.291385 | 13.107882 | Singaravelar Memorial |
| bus | bus-n4948353021 | 80.254372 | 13.028985 | HM Hospital or kaliappa bus stop |
| bus | bus-n5258976322 | 80.151399 | 12.885623 | Bus stop |
| bus | bus-n5259114725 | 80.141175 | 12.894118 | Thiruvanchery Bus stop |
| bus | bus-n5259129622 | 80.142023 | 12.902248 | Sathya Murthy Nagar |
| bus | bus-n5259141322 | 80.145792 | 12.917799 | Ambedhkar Nagar |
| bus | bus-n5631301098 | 80.254949 | 13.056523 |  |
| bus | bus-n5631301102 | 80.242002 | 13.070009 |  |
| bus | bus-n5631301109 | 80.279673 | 13.050525 |  |
| bus | bus-n5631301110 | 80.174438 | 13.014818 |  |
| bus | bus-n5631301111 | 80.174405 | 13.014592 |  |
| bus | bus-n6367914551 | 80.191232 | 13.015433 | Chennai Trade Centre |
| bus | bus-n7056229385 | 80.262215 | 13.063137 | Quaid e Millath |
| bus | bus-n9514055804 | 80.197745 | 12.988624 |  |
| bus | bus-n9734428259 | 80.271691 | 13.043857 |  |
| bus | bus-n9849242230 | 80.259402 | 13.009892 |  |
| bus | bus-n9858006769 | 80.088804 | 13.032698 |  |
| bus | bus-n9858006821 | 80.087012 | 13.037803 |  |
| bus | bus-n9858006847 | 80.085744 | 13.042026 |  |
| bus | bus-n9859637919 | 80.089621 | 13.032748 |  |
| bus | bus-n9859638026 | 80.087675 | 13.038246 |  |
| bus | bus-n9859638115 | 80.086004 | 13.043927 |  |
| bus | bus-n9859933228 | 80.070915 | 12.896766 |  |
| bus | bus-n9859933249 | 80.070158 | 12.896694 |  |
| bus | bus-n9859933289 | 80.071106 | 12.892166 |  |
| bus | bus-n9859933387 | 80.070952 | 12.890192 |  |
| bus | bus-n9860073726 | 80.232390 | 13.248891 |  |
| bus | bus-n9860380741 | 80.215684 | 13.235769 |  |
| bus | bus-n9860380970 | 80.193274 | 13.222246 |  |
| bus | bus-n9860380992 | 80.183761 | 13.218222 |  |
| bus | bus-n9864935220 | 80.155786 | 13.196231 |  |
| bus | bus-n9864935323 | 80.152896 | 13.192414 |  |
| bus | bus-n9864935447 | 80.147744 | 13.182558 |  |
| bus | bus-n9864935583 | 80.145660 | 13.181041 |  |
| bus | bus-n9864935717 | 80.136228 | 13.178053 |  |
| bus | bus-n9865114872 | 80.116383 | 13.181127 |  |
| bus | bus-n9865114985 | 80.101356 | 13.178992 |  |
| bus | bus-n9865115252 | 80.076781 | 13.175629 |  |
| bus | bus-n9865115352 | 80.072547 | 13.173833 |  |
| bus | bus-n9865115487 | 80.067719 | 13.167766 |  |
| bus | bus-n9865115629 | 80.056218 | 13.152168 |  |
| bus | bus-n9865222174 | 80.053024 | 13.143811 |  |
| bus | bus-n9865222187 | 80.053680 | 13.142269 |  |
| bus | bus-n9865222270 | 80.052631 | 13.138411 |  |
| bus | bus-n9865222354 | 80.053203 | 13.135032 |  |
| bus | bus-n9865806934 | 80.052950 | 13.127616 |  |
| bus | bus-n9865806966 | 80.052188 | 13.127847 |  |
| bus | bus-n9865807040 | 80.052834 | 13.125207 |  |
| bus | bus-n9865807060 | 80.052049 | 13.125044 |  |
| bus | bus-n9865807344 | 80.052797 | 13.107451 |  |
| bus | bus-n9865807745 | 80.059294 | 13.087432 |  |
| bus | bus-n9865807811 | 80.057644 | 13.088114 |  |
| bus | bus-n9865807969 | 80.067313 | 13.076201 |  |
| bus | bus-n9865807970 | 80.068334 | 13.076040 |  |
| bus | bus-n9865808008 | 80.072032 | 13.068663 |  |
| bus | bus-n9865808125 | 80.075581 | 13.064484 |  |
| bus | bus-n9920341481 | 80.226197 | 13.022034 |  |
| bus | bus-n9920341482 | 80.206493 | 13.019538 |  |
| bus | bus-n9932746317 | 80.186667 | 13.107646 | ESI bus stop |
| bus | bus-n9992430694 | 80.280118 | 13.106467 |  |
| bus | bus-n9992430955 | 80.277850 | 13.111271 |  |
| bus | bus-n11228615338 | 80.184221 | 12.887178 | Bus Stop |
| bus | bus-n11454500629 | 80.226838 | 13.074046 |  |
| bus | bus-n11454501196 | 80.113572 | 13.056572 |  |
| bus | bus-n11468853773 | 80.089654 | 13.051191 |  |
| bus | bus-n11915150830 | 80.198391 | 13.118268 |  |
| bus | bus-n12114421266 | 80.191418 | 13.150589 |  |
| bus | bus-n12167706507 | 80.225112 | 13.077238 |  |
| bus | bus-n12169680535 | 80.219883 | 13.084500 |  |
| bus | bus-n12169680536 | 80.219834 | 13.084685 |  |
| bus | bus-n12458688674 | 80.307621 | 13.186223 | Murugan Kovil |
| bus | bus-n12581554803 | 80.230819 | 13.136601 |  |
| bus | bus-n12581635599 | 80.238583 | 13.135099 |  |
| bus | bus-n12581645338 | 80.241354 | 13.129287 |  |
| bus | bus-n13414854084 | 80.167520 | 13.221126 |  |
| bus | bus-n13645694601 | 80.207660 | 13.103230 | Kalpana Hotel Bus Stop |
