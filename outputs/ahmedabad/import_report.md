# Station import report: Ahmedabad

## Stops per mode

| Mode | Stops | Renamed | Unnamed |
| --- | --- | --- | --- |
| brts | 195 | 0 | 0 |
| amts | 2894 | 0 | 0 |
| metro | 54 | 0 | 0 |
| **total** | 3143 | 0 | 0 |

## Warnings

None.

## Steps per source

### brts

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 196 |
| outside the bbox | 0 | 196 |
| unnamed | 0 | 196 |
| Cabin merged into a Station within 75 m | 1 | 195 |

### amts

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 7270 |
| outside the bbox | 762 | 6508 |
| unnamed | 0 | 6508 |
| scheduled_visits <= 0 (excluded) | 437 | 6071 |
| platforms merged (<= 150 m) | 3177 | 2894 |

### metro

| Step | Removed | Remaining |
| --- | --- | --- |
| raw rows | 0 | 53 |
| outside the bbox | 0 | 53 |
| unnamed | 0 | 53 |
| added by config (+1) | 0 | 54 |

## Merged stops

The span is the largest distance between two members of a group.

None.

## Excluded as inactive

Removed before merging (`clean.exclude_when`).

| Source | Name | ID | Lon | Lat | Reason |
| --- | --- | --- | --- | --- | --- |
| amts | Infocity Club Resort | amts-9830 | 72.635219 | 23.196612 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH-0 | amts-9832 | 72.631628 | 23.197099 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH-1.5 | amts-9834 | 72.632013 | 23.201661 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH-2 | amts-9836 | 72.633477 | 23.204661 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH road - Sector 6/7 | amts-9838 | 72.635587 | 23.207882 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vitcos City Bus Stop | amts-9840 | 72.640060 | 23.215254 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pathikasram | amts-9842 | 72.642517 | 23.215638 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pathikasram | amts-9843 | 72.642595 | 23.215425 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vitcos City Bus Stop | amts-9841 | 72.640293 | 23.215174 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH road - Sector 6/7 | amts-9839 | 72.636322 | 23.208672 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH-2 | amts-9837 | 72.633736 | 23.204593 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH-1.5 | amts-9835 | 72.632479 | 23.202131 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | GH-0 | amts-9833 | 72.632382 | 23.197454 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Infocity Club Resort | amts-9831 | 72.635021 | 23.197103 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kankariya Gate no -1 | amts-9890 | 72.601020 | 23.002196 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kankariya Gate no -1 | amts-9891 | 72.601001 | 23.002021 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gujarat University Metro Station | amts-9892 | 72.543744 | 23.044723 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gujarat University Metro Station | amts-9893 | 72.543714 | 23.044942 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sarita Residency (New India Colony) | amts-9894 | 72.675927 | 23.057337 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | S.P.Ring Road (Odhav Gidc) | amts-9895 | 72.674463 | 23.031106 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Airport Circle | amts-9896 | 72.616560 | 23.081165 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hotel Mariott | amts-9898 | 72.504706 | 23.040354 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hotel Mariott | amts-9899 | 72.504724 | 23.040582 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Airport Circle | amts-9897 | 72.616833 | 23.081164 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dev Residency | amts-9900 | 72.664963 | 23.055253 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dev Residency | amts-9901 | 72.664806 | 23.055299 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hariharanand Ashram | amts-3040 | 72.572143 | 23.022435 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Madalpur (Town Hall) | amts-3041 | 72.571248 | 23.023498 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vijalighar | amts-3042 | 72.581718 | 23.026411 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Paththar Kuva | amts-3043 | 72.583823 | 23.026395 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Krushna Cinema | amts-3044 | 72.587953 | 23.027636 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Zaverivad | amts-3045 | 72.589975 | 23.028043 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Haja Patelni Pol | amts-3046 | 72.593443 | 23.028380 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dhana Sutharni Pol | amts-3047 | 72.593750 | 23.028266 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Zakariya Masjid | amts-3048 | 72.595738 | 23.027766 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Revdi Bazar | amts-4820 | 72.597491 | 23.027710 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Madalpur (Town Hall) | amts-4825 | 72.571563 | 23.023034 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hariharanand Ashram | amts-2830 | 72.572457 | 23.022760 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | S.T. Stand | amts-4826 | 72.592098 | 23.016960 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Paldi | amts-2886 | 72.565551 | 23.015023 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tilakbag | amts-2887 | 72.578971 | 23.022228 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinobabhavenagar | amts-7974 | 72.648786 | 22.936313 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinobabhavenagar (Pravesh) | amts-7975 | 72.648968 | 22.938771 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Limdi (Vinobabhavenagar) | amts-7976 | 72.643745 | 22.947295 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bharabhaino Kuvo | amts-7977 | 72.644615 | 22.947703 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ayojannagar Approach | amts-5216 | 72.644388 | 22.950261 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinzol Panini Taanki | amts-7979 | 72.641121 | 22.951636 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.I.D.C. Turning | amts-7980 | 72.639356 | 22.953155 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shaala | amts-7981 | 72.637775 | 22.956010 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinzol Approach | amts-7982 | 72.636923 | 22.958890 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shri Krushna Roller Floor Factory | amts-7983 | 72.635833 | 22.963656 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.C.I. (Trikampura) | amts-7988 | 72.631173 | 22.978971 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Lakshminarayan Society | amts-7996 | 72.619016 | 22.993085 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Lakshminarayan Society | amts-7952 | 72.619143 | 22.993315 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kaans (Gorno Kuvo) | amts-7955 | 72.620175 | 22.986873 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.C.I. (Trikampura) | amts-7960 | 72.631130 | 22.978835 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shri Krushna Roller Floor Factory | amts-7965 | 72.636161 | 22.961485 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinzol Approach | amts-7966 | 72.637625 | 22.956706 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shaala | amts-7967 | 72.639448 | 22.953021 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinzol Panini Taanki | amts-7968 | 72.640971 | 22.951831 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ayojannagar Approach | amts-4433 | 72.644595 | 22.950158 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bharabhaino Kuvo | amts-7970 | 72.644616 | 22.947701 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Limdi (Vinobabhavenagar) | amts-7971 | 72.643763 | 22.947290 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | River Bridge | amts-2171 | 72.589220 | 23.065626 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | River Bridge | amts-3509 | 72.589263 | 23.065743 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Broad Guage Railway Station | amts-3591 | 72.583958 | 23.066015 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suryan Hope Town | amts-3504 | 72.577510 | 23.120588 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jamalpur Darwaja | amts-3486 | 72.584770 | 23.011138 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suryan Hope Town | amts-3503 | 72.577876 | 23.120583 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Museum (Sanskar Kendra) | amts-4388 | 72.568885 | 23.011835 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Rangsagar Flats | amts-7081 | 72.558520 | 22.996641 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jain Wadi | amts-7082 | 72.560517 | 22.997904 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Alok Appartment | amts-7083 | 72.561766 | 22.999003 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Parityag Society | amts-7084 | 72.564573 | 23.001082 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prabhudas Thakkar College | amts-7085 | 72.566468 | 23.003489 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Varsha Flats | amts-7086 | 72.568072 | 23.006057 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vishwakunj Society | amts-7087 | 72.566759 | 23.007636 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vishwakunj Society | amts-4563 | 72.566923 | 23.007630 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Varsha Flats | amts-4564 | 72.568115 | 23.006001 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prabhudas Thakkar College | amts-4565 | 72.566516 | 23.003458 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Parityag Society | amts-4566 | 72.564610 | 23.001041 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Alok Appartment | amts-4567 | 72.561819 | 22.998936 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jain Wadi | amts-4568 | 72.560529 | 22.997851 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Rangsagar Flats | amts-4569 | 72.558496 | 22.996538 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Asarwa Overbridge | amts-4946 | 72.600123 | 23.039023 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gyaspur Gam | amts-4948 | 72.537391 | 22.966870 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gyaspur Gam | amts-4165 | 72.537495 | 22.966815 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gyaspur Approach | amts-4166 | 72.539660 | 22.971633 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gyaspur Bhatha | amts-4167 | 72.538836 | 22.975780 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sharda Mandir | amts-3198 | 72.561005 | 23.019610 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jalaram Mandir | amts-3199 | 72.561995 | 23.017296 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jalaram Mandir | amts-1969 | 72.561820 | 23.017440 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sharda Mandir | amts-1970 | 72.560808 | 23.019781 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Inqlab Society | amts-4175 | 72.553713 | 23.025710 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vasundhara Society | amts-4176 | 72.552111 | 23.027855 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | High Land Park | amts-4177 | 72.546870 | 23.028738 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suchita Apartment (Vijay Char Rasta) | amts-4178 | 72.549661 | 23.043786 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shrmali Society | amts-4649 | 72.566095 | 23.035070 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sunrise Park | amts-4648 | 72.528295 | 23.037451 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sunrise Park | amts-5457 | 72.528495 | 23.037510 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Amrakunj | amts-5708 | 72.593933 | 23.002635 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | S.P.Ring Road (Science City) | amts-2776 | 72.493260 | 23.084038 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | S.P.Ring Road (Science City) | amts-2902 | 72.493188 | 23.083853 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sola Bhagwat Vidyapith | amts-4988 | 72.520603 | 23.087021 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sola Bhagwat Vidyapith | amts-4196 | 72.520573 | 23.087061 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Arjun Tower | amts-5008 | 72.540885 | 23.061298 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandani Flats | amts-5009 | 72.543986 | 23.058708 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sargam Apartment | amts-5010 | 72.546241 | 23.058046 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shraddhadeep Complex | amts-5011 | 72.549890 | 23.063058 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vishwaniketan Vidyavihar | amts-5013 | 72.550740 | 23.053865 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sahajanand Avenue | amts-5014 | 72.550066 | 23.052821 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Naranpura | amts-5015 | 72.551076 | 23.051703 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sarvamangal Society | amts-5016 | 72.551475 | 23.051030 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Thakkarnagar Approach | amts-5019 | 72.641276 | 23.039705 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Thakkarnagar Approach | amts-4215 | 72.641250 | 23.039711 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Darpan Char Rasta | amts-4216 | 72.553076 | 23.046541 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sarvamangal Society | amts-4217 | 72.551258 | 23.050938 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Naranpura | amts-4218 | 72.550971 | 23.051710 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sahajanand Avenue | amts-4219 | 72.549920 | 23.052713 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vishwaniketan Vidyavihar | amts-4220 | 72.550883 | 23.054256 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Swminarayan Museum | amts-4221 | 72.551511 | 23.055125 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ankur Char Rasta | amts-4222 | 72.554571 | 23.058779 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shraddhadeep Complex | amts-4223 | 72.549903 | 23.062928 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sargam Apartment | amts-4225 | 72.546106 | 23.057843 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandani Flats | amts-4226 | 72.543826 | 23.058628 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Arjun Tower | amts-4227 | 72.540736 | 23.061178 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Railway Overbridge | amts-2212 | 72.589049 | 23.067856 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Salatnagar | amts-2264 | 72.608923 | 23.008730 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Salatnagar | amts-2280 | 72.609153 | 23.008301 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Anaj Bazar | amts-2283 | 72.614731 | 23.005191 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jagatpur Gam (Railway Crossing) | amts-2002 | 72.549758 | 23.110725 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Godrejcity Phase-2 | amts-2003 | 72.551273 | 23.114186 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Madhav Park | amts-2005 | 72.558318 | 23.114148 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prahlad Park | amts-2006 | 72.560706 | 23.114268 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhagwatinagar Vasahat | amts-2014 | 72.568345 | 23.114373 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sahaj Residency | amts-2015 | 72.572338 | 23.114635 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | River Bridge | amts-2129 | 72.589030 | 23.068303 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Railway School | amts-8388 | 72.582085 | 23.094693 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandkheda Cross Road | amts-8391 | 72.577385 | 23.102077 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shivashish | amts-8393 | 72.575810 | 23.103955 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shailganga | amts-8394 | 72.575830 | 23.106761 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sonanagar | amts-8395 | 72.575983 | 23.109721 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Valinath Chowk | amts-8396 | 72.577150 | 23.112965 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Manikrupa Prathamik School | amts-8397 | 72.576383 | 23.113073 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sneh Plaza | amts-8398 | 72.573281 | 23.111721 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sahaj Residency | amts-8399 | 72.572221 | 23.114603 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhagwatinagar Vasahat | amts-8400 | 72.568305 | 23.114350 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Uma Bhavani Society | amts-8407 | 72.562366 | 23.115073 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prahlad Park | amts-8408 | 72.560598 | 23.113991 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Madhav Park | amts-8409 | 72.558403 | 23.114121 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Godrejcity Phase-2 | amts-8411 | 72.551460 | 23.114051 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jagatpur Gam (Railway Crossing) | amts-8412 | 72.549516 | 23.110330 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sayona Tilak-1 (Jagatpur) | amts-8415 | 72.547738 | 23.098416 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vandematram Icon | amts-8416 | 72.547321 | 23.097265 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vandematram Arcade | amts-8417 | 72.546440 | 23.094855 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chuval Society | amts-8426 | 72.548218 | 23.081531 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tragad Prathamik School | amts-3563 | 72.557618 | 23.128345 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jay Shree Sadhima | amts-3564 | 72.553945 | 23.129688 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Adani Pratham | amts-3565 | 72.551540 | 23.130308 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Adani Pratham | amts-3573 | 72.551590 | 23.130388 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jay Shree Sadhima | amts-3574 | 72.554043 | 23.129611 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tragad Prathamik School | amts-3575 | 72.557536 | 23.128445 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Uma Bhavani Society | amts-3580 | 72.562338 | 23.115018 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kutbi Mazar (Vorano Rozo) | amts-4273 | 72.608036 | 23.037613 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hotel Mina Plaza | amts-2325 | 72.630616 | 23.108593 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Saraswati Park (Samarath Nagar) | amts-2332 | 72.637083 | 23.086169 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhadreshwar Road | amts-2333 | 72.638890 | 23.086246 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sadhu Vasvani School (Taanki) | amts-2338 | 72.629075 | 23.081135 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Saibaba Mandir | amts-2340 | 72.620383 | 23.080911 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sadhu Vasvani School (Taanki) | amts-2365 | 72.628076 | 23.081058 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hotel Mina Plaza | amts-2378 | 72.630359 | 23.108644 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Airport | amts-5071 | 72.622295 | 23.072168 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Taanki | amts-5072 | 72.621001 | 23.074736 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Mandir | amts-4286 | 72.617020 | 23.080478 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Minister Residence | amts-5073 | 72.597898 | 23.063190 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sujata Flats | amts-5075 | 72.595155 | 23.052495 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shahibag Police Chowki | amts-4284 | 72.594040 | 23.051078 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sujata Flats | amts-4285 | 72.595321 | 23.052983 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Minister Residence | amts-4295 | 72.597902 | 23.063396 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Mandir | amts-7048 | 72.617166 | 23.080539 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Taanki | amts-4287 | 72.619321 | 23.077076 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Airport | amts-4288 | 72.622426 | 23.072023 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Galaxy Cinema | amts-4289 | 72.653115 | 23.078430 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kubernagar | amts-5169 | 72.636335 | 23.070438 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chharanagar | amts-5170 | 72.638868 | 23.071373 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kathwada Fanta | amts-5172 | 72.658901 | 23.075000 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dholinagar Railway Crossing | amts-4385 | 72.641785 | 23.071245 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chharanagar | amts-4386 | 72.638865 | 23.071326 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kubernagar | amts-4387 | 72.636468 | 23.070266 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | M.H.Mills | amts-5188 | 72.604943 | 23.028061 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kala Bhuvan (R.C.Technical) | amts-5189 | 72.604421 | 23.029055 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kala Bhuvan (R.C.Technical) | amts-4389 | 72.604513 | 23.028846 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | M.H.Mills | amts-4390 | 72.604936 | 23.028203 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dr.Ambedkar Hall (Saraspur) | amts-4391 | 72.606806 | 23.029658 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Devnandan Park | amts-2467 | 72.676956 | 23.055171 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pickers Factory | amts-5291 | 72.619015 | 23.039150 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vijay Chowk (Samjuba Hospital) | amts-5656 | 72.631118 | 23.038559 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhakti Circle | amts-4504 | 72.681621 | 23.052096 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ramrajyanagar | amts-4518 | 72.637483 | 23.007661 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sainath Apartment | amts-5211 | 72.638251 | 22.945836 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Garnala (Sindhavaimata) | amts-5212 | 72.640113 | 22.941958 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Saraswati Vidyalay | amts-5213 | 72.644996 | 22.944741 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Limdi (Vinobabhavenagar) | amts-5214 | 72.643686 | 22.947346 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bharabhaino Kuvo | amts-5215 | 72.644563 | 22.947746 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinzol Panini Taanki | amts-5217 | 72.641025 | 22.951730 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.I.D.C. Turning | amts-5218 | 72.639513 | 22.952756 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shala Mandir | amts-5219 | 72.638655 | 22.955508 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ambika Restaurant | amts-5220 | 72.636715 | 22.959586 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Krushna Roller Floor Mills | amts-5221 | 72.635736 | 22.962683 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Chal (Jashoda) | amts-5222 | 72.626495 | 22.978343 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jashodanagar Tekara | amts-5223 | 72.626891 | 22.980936 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chachar Dugdhalay | amts-5231 | 72.615698 | 23.002163 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | L.G.Hospital Corner | amts-5232 | 72.606855 | 22.999944 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Rambag | amts-5234 | 72.601856 | 22.999500 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Van tree heel garden | amts-5673 | 72.597231 | 23.005125 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Van tree heel garden | amts-5674 | 72.597383 | 23.005126 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chachar Dugdhalay | amts-4420 | 72.615695 | 23.002223 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pimpaleshwar Mahadev | amts-4423 | 72.619341 | 22.991408 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jashodanagar Tekara | amts-4426 | 72.627028 | 22.980576 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Chal (Jashoda) | amts-4427 | 72.626385 | 22.978250 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Krushna Roller Floor Mills | amts-4428 | 72.635681 | 22.963050 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ambika Restaurant | amts-4429 | 72.636713 | 22.959668 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shala Mandir | amts-4430 | 72.638655 | 22.955638 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.I.D.C. Turning | amts-4431 | 72.639813 | 22.952636 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vinzol Panini Taanki | amts-4432 | 72.640998 | 22.951766 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bharabhaino Kuvo | amts-4434 | 72.644371 | 22.947711 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Limdi (Vinobabhavenagar) | amts-4435 | 72.643736 | 22.947311 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Saraswati Vidyalay | amts-4436 | 72.645041 | 22.944716 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Garnala (Sindhavaimata) | amts-4437 | 72.640120 | 22.941976 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sainath Apartment | amts-4438 | 72.638235 | 22.945638 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jashodanagar Patiya | amts-5239 | 72.623400 | 22.983550 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dhanjibhai Industrial Estate | amts-5241 | 72.636543 | 22.994855 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jogeshwar Estate | amts-5242 | 72.638660 | 22.997273 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Anjali Vidyalay | amts-5243 | 72.640343 | 23.000768 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jain Milan Society | amts-5244 | 72.640206 | 23.004495 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Panchvati Raw House | amts-5245 | 72.655486 | 23.080798 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suttarnu Karkhanu | amts-5246 | 72.657430 | 23.083180 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chamundani Chali | amts-5247 | 72.660535 | 23.087073 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Naroda Railway Crossing(KarmachariRajyaVima) | amts-5248 | 72.661265 | 23.089943 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gujarat Agro | amts-7410 | 72.664904 | 23.094743 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Octroinaka (Chiloda) | amts-5251 | 72.671346 | 23.107226 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ranasan Circle | amts-4439 | 72.673140 | 23.110430 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Octroinaka (Chiloda) | amts-4440 | 72.671411 | 23.106875 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gujarat Agro | amts-4442 | 72.664950 | 23.094436 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suttarnu Karkhanu | amts-4446 | 72.657628 | 23.083186 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Panchvati Raw House | amts-4447 | 72.655373 | 23.080443 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jain Milan Society | amts-4448 | 72.640488 | 23.004178 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Anjali Vidyalay | amts-4449 | 72.640441 | 23.000670 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jogeshwar Estate | amts-4450 | 72.638794 | 22.997201 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dhanjibhai Industrial Estate | amts-4451 | 72.636708 | 22.994785 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jashodanagar Patiya | amts-7411 | 72.623408 | 22.983234 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Moti Bhoyan Chokdi | amts-5546 | 72.451338 | 23.174796 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bansidhar Mills | amts-7184 | 72.627460 | 23.051906 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Chal (Memco) | amts-7185 | 72.625226 | 23.050461 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shukan Bunglows | amts-7467 | 72.664021 | 23.050565 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Octroinaka (Nikol) | amts-7473 | 72.656848 | 23.040716 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Swaminarayannagar | amts-7474 | 72.654050 | 23.040441 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Uttamnagar (Nikol) | amts-7475 | 72.650123 | 23.039336 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhaththa (Swastiknagar) | amts-7476 | 72.647281 | 23.038488 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Silk Mills | amts-7477 | 72.644883 | 23.038265 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Anil Starch Tenament | amts-7482 | 72.626710 | 23.039726 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhagwatinagar Society | amts-7489 | 72.608918 | 23.034446 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shardaben Hospital | amts-7432 | 72.610495 | 23.032183 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhagwatinagar Society | amts-7433 | 72.608846 | 23.034490 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Anil Starch Tenament | amts-7439 | 72.626798 | 23.039751 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Silk Mills | amts-7444 | 72.644890 | 23.038345 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhaththa (Swastiknagar) | amts-7445 | 72.647380 | 23.038643 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Uttamnagar (Nikol) | amts-7446 | 72.650368 | 23.039628 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Swaminarayannagar | amts-7447 | 72.653781 | 23.040580 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Municipal Octroinaka (Nikol) | amts-7448 | 72.657321 | 23.040891 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Shukan Bunglows | amts-7454 | 72.664110 | 23.050713 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Saurashtra Patel Samajni Wadi | amts-7455 | 72.665141 | 23.050573 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Adinathnagar | amts-7540 | 72.661836 | 23.015040 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dipalinagar | amts-7541 | 72.661648 | 23.017418 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.I.D.C. Tanki | amts-7543 | 72.656666 | 23.021043 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Nari Sanrakshan Gruh | amts-7544 | 72.654266 | 23.021000 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhikshuk Gruh | amts-7534 | 72.653300 | 23.022366 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Nari Sanrakshan Gruh | amts-7535 | 72.654370 | 23.020990 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | G.I.D.C. Tanki | amts-7536 | 72.656588 | 23.021036 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dipalinagar | amts-7538 | 72.661685 | 23.017371 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Adinathnagar | amts-7539 | 72.661883 | 23.015035 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ambikanagar | amts-7616 | 72.659641 | 23.029357 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hema Park | amts-7617 | 72.656876 | 23.029325 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sushrut Swami Park | amts-7618 | 72.654208 | 23.029235 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Umiyadham | amts-7619 | 72.651845 | 23.029545 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gokul Park | amts-7620 | 72.651883 | 23.031396 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Viratnagar Canal (Tapshil Society) | amts-7621 | 72.648493 | 23.030190 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Krishna Park | amts-7622 | 72.648673 | 23.028561 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gopinath Society | amts-7623 | 72.645451 | 23.026163 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kailas Estate | amts-7624 | 72.642718 | 23.025748 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Divyaprabha Apartment | amts-7625 | 72.642385 | 23.026980 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gandhi Park | amts-7626 | 72.641046 | 23.027770 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Mohannagar | amts-7630 | 72.636675 | 23.033303 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bapunagar | amts-7631 | 72.634000 | 23.033860 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gandhi Park | amts-7595 | 72.641073 | 23.027955 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Divyaprabha Apartment | amts-7596 | 72.642371 | 23.027043 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kailas Estate | amts-7597 | 72.642780 | 23.025753 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gopinath Society | amts-7598 | 72.645406 | 23.026166 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Viratnagar Canal (Tapshil Society) | amts-7600 | 72.648380 | 23.030260 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gokul Park | amts-7601 | 72.652148 | 23.031015 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Umiyadham | amts-7602 | 72.651890 | 23.029506 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sushrut Swami Park | amts-7603 | 72.653998 | 23.029310 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Hema Park | amts-7604 | 72.656945 | 23.029391 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ambikanagar | amts-7605 | 72.659881 | 23.029488 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Janatanagar (Manmohanpark) | amts-7606 | 72.662551 | 23.031140 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Narsinhji | amts-7901 | 72.607121 | 23.019280 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Rajpur Tollnaka | amts-7902 | 72.607090 | 23.016935 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | St. Joseph School | amts-7903 | 72.607550 | 23.014248 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | St. Joseph School | amts-7835 | 72.607405 | 23.014311 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Rajpur Tollnaka | amts-7836 | 72.607013 | 23.016610 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Narsinhji | amts-7837 | 72.607035 | 23.019290 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhav Nirzar | amts-8030 | 72.518150 | 23.027951 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Railway Crossing (Maninagar) | amts-8220 | 72.614756 | 22.994931 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Talavdi (Sadarnagar) | amts-4789 | 72.620310 | 23.082915 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Asarwa Overbridge | amts-7090 | 72.600136 | 23.039067 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Swminarayan Museum | amts-7102 | 72.551573 | 23.055034 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Delhi Darwaja BRT | amts-1477 | 72.589836 | 23.037680 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prem Darwaja BRT | amts-3892 | 72.594794 | 23.037318 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kankariya Railway colony | amts-8493 | 72.607998 | 23.010713 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kankariya Railway colony | amts-8494 | 72.608050 | 23.010718 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tirupati Balaji Mandir | amts-8611 | 72.539852 | 23.127432 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tirupati Balaji Mandir | amts-8612 | 72.539974 | 23.127205 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tirupati Balaji Trning | amts-8619 | 72.540986 | 23.129894 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Gujarat High Court (BRTS) | amts-8653 | 72.526780 | 23.081022 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sahajanand Apartment | amts-8730 | 72.606498 | 22.989738 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sahajanand Apartment | amts-8731 | 72.606393 | 22.989607 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kumkum Vidhyalaya | amts-8732 | 72.609027 | 22.989034 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kumkum Vidhyalaya | amts-8733 | 72.608896 | 22.988958 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Uganda Park | amts-8734 | 72.598912 | 22.993160 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Uganda Park | amts-8735 | 72.598815 | 22.993051 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Nelson School | amts-8736 | 72.601154 | 22.991896 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Nelson School | amts-8737 | 72.601090 | 22.991768 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Divine School | amts-8738 | 72.603085 | 22.990869 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Divine School | amts-8739 | 72.603021 | 22.990750 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Maninagar | amts-8754 | 72.611949 | 22.998446 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Bhalakiya Mills | amts-8755 | 72.613842 | 23.006051 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suramy Gold | amts-8760 | 72.523611 | 23.088574 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Suramy Gold | amts-8761 | 72.523632 | 23.088602 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sola Bhagwat Mandir | amts-8762 | 72.521640 | 23.088048 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sola Bhagwat Mandir | amts-8763 | 72.521670 | 23.088071 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vishwakarma Mandir | amts-8764 | 72.592874 | 23.101928 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vishwakarma Mandir | amts-8765 | 72.592987 | 23.101772 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Maruti Society | amts-8766 | 72.595793 | 23.104215 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | New Maruti Society | amts-8767 | 72.595916 | 23.104111 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tapovan Circle (S.P.Ring Road) | amts-8772 | 72.613780 | 23.118382 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ratnam Royals | amts-8819 | 72.601292 | 23.119540 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ratnam Royals | amts-8820 | 72.601627 | 23.119281 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandkheda Fire Station | amts-8821 | 72.599649 | 23.119137 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandkheda Fire Station | amts-8822 | 72.599649 | 23.119184 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ashray Sarin | amts-8823 | 72.598106 | 23.118756 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ashray Sarin | amts-8824 | 72.597976 | 23.118772 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Fire Station Cross Road | amts-8839 | 72.605048 | 23.111785 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Fire Station Cross Road | amts-8840 | 72.605084 | 23.111818 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Visat Circle | amts-8849 | 72.589539 | 23.099058 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Visat Circle | amts-8850 | 72.589272 | 23.099095 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Revdi Bazar | amts-8914 | 72.599957 | 23.027953 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Revdi Bazar | amts-8915 | 72.599940 | 23.027869 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kalupur | amts-8916 | 72.599307 | 23.029937 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Khadiya Gate | amts-8918 | 72.594474 | 23.022632 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raypur Chakla | amts-8919 | 72.593551 | 23.020727 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pakhali ni Pole | amts-8920 | 72.594538 | 23.018653 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Khadiya Char Rasta | amts-8922 | 72.594962 | 23.024341 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prahlad Park | amts-8949 | 72.580457 | 23.120193 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Anmol Life Style | amts-8973 | 72.661706 | 23.107656 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pragatinagar | amts-8981 | 72.555674 | 23.064287 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pragatinagar | amts-8982 | 72.555535 | 23.064411 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pallav Society | amts-8983 | 72.552241 | 23.061874 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Pallav Society | amts-8984 | 72.552542 | 23.061982 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandlodia Rai.Station | amts-8985 | 72.548442 | 23.075140 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandlodia Rai.Station | amts-8986 | 72.548593 | 23.075037 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Jamalpur Char Rasta | amts-9193 | 72.581140 | 23.009950 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sonariya Blocks | amts-9198 | 72.617894 | 23.027667 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Chandulal ni Chali | amts-9200 | 72.615742 | 23.030615 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raj Ratna Bunglows | amts-6103 | 72.627878 | 22.983931 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raj Ratna Bunglows | amts-6104 | 72.627964 | 22.983937 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Om Kaleshwar Mahadev | amts-6105 | 72.629510 | 22.984858 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Om Kaleshwar Mahadev | amts-6106 | 72.629542 | 22.984686 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sitaram Chowk | amts-6107 | 72.632884 | 22.984808 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sitaram Chowk | amts-6108 | 72.632981 | 22.984817 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Parmeshwar Bunglows | amts-6109 | 72.632677 | 22.983670 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Parmeshwar Bunglows | amts-6110 | 72.632810 | 22.983695 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Indrapuri Township (Trikampura) | amts-6111 | 72.632178 | 22.982177 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Indrapuri Township (Trikampura) | amts-6112 | 72.632146 | 22.982164 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | City Pulse - Randesan | amts-8286 | 72.637198 | 23.174547 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | City Pulse - Randesan | amts-8287 | 72.637375 | 23.174611 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raksha Shakti Circle | amts-8288 | 72.638269 | 23.185165 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raksha Shakti Circle | amts-8289 | 72.638871 | 23.186225 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Infocity | amts-8290 | 72.639062 | 23.191331 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Infocity | amts-8291 | 72.639271 | 23.191518 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | CH-Road Indroda CIrcle | amts-8292 | 72.639408 | 23.194650 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | CH-Road Indroda CIrcle | amts-8293 | 72.639681 | 23.194833 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | CH-3 Circle (Sector-11) | amts-8298 | 72.648277 | 23.213228 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | CH-3 Circle (Sector-11) | amts-8299 | 72.648400 | 23.213050 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vidhan Sabha - Udhyog Bhavan Crossroad | amts-8300 | 72.650510 | 23.216859 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Vidhan Sabha - Udhyog Bhavan Crossroad | amts-8301 | 72.650940 | 23.217110 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Juna Sachivalay | amts-8302 | 72.653719 | 23.222039 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Juna Sachivalay | amts-8303 | 72.654138 | 23.222280 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prerna Circle CH-5 | amts-8304 | 72.658229 | 23.229180 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Prerna Circle CH-5 | amts-8305 | 72.658792 | 23.229703 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Yuva Chetna Circle CH-6 | amts-8306 | 72.664052 | 23.237528 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Yuva Chetna Circle CH-6 | amts-8307 | 72.663880 | 23.237282 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Namaste Circle Sector-30 | amts-8308 | 72.670393 | 23.234069 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Akshardham Mandir (Gandhinagar) | amts-8310 | 72.674387 | 23.233093 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Akshardham Mandir (Gandhinagar) | amts-8311 | 72.674397 | 23.233349 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Tapovan Circle (S.P.Ring Road) | amts-9409 | 72.615052 | 23.119624 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sughad Metro Station | amts-9410 | 72.622217 | 23.125375 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Koba Metro Station | amts-9412 | 72.631412 | 23.132701 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Koba Metro Station | amts-9413 | 72.631508 | 23.132578 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sughad Metro Station | amts-9411 | 72.622228 | 23.125030 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sarkari Engg. College | amts-9438 | 72.597760 | 23.105820 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sarkari Engg. College | amts-9439 | 72.597967 | 23.105730 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Merudham JainTemple | amts-9697 | 72.616794 | 23.121011 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Amiyapur | amts-9699 | 72.618888 | 23.122729 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Narmada Canal | amts-9701 | 72.626165 | 23.128521 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raysan | amts-9703 | 72.636283 | 23.166518 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kudasan | amts-9705 | 72.636881 | 23.171946 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ugati Park Kudasan | amts-9707 | 72.637617 | 23.178731 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dholeshwar Mahadev Crossroad | amts-9709 | 72.637906 | 23.181877 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dholakuva | amts-9711 | 72.638678 | 23.188887 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | White House | amts-9715 | 72.648950 | 23.214398 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Nirmanbhavan Crossroad | amts-9717 | 72.649757 | 23.215674 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Firestation | amts-9719 | 72.652430 | 23.219975 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Panchdev Mandir | amts-9721 | 72.660901 | 23.233442 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sector-21 | amts-9723 | 72.667655 | 23.235599 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Sector-21 | amts-9724 | 72.667819 | 23.235293 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Panchdev Mandir | amts-9722 | 72.660959 | 23.233100 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Firestation | amts-9720 | 72.652805 | 23.220119 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Nirmanbhavan Crossroad | amts-9718 | 72.649991 | 23.215591 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | White House | amts-9716 | 72.649259 | 23.214421 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dholakuva | amts-9712 | 72.639191 | 23.188961 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Dholeshwar Mahadev Crossroad | amts-9710 | 72.638345 | 23.181962 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Ugati Park Kudasan | amts-9708 | 72.637835 | 23.178820 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Kudasan | amts-9706 | 72.637131 | 23.172292 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Raysan | amts-9704 | 72.636499 | 23.166740 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Narmada Canal | amts-9702 | 72.626451 | 23.128476 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Amiyapur | amts-9700 | 72.619409 | 23.122866 | no scheduled visit in the AMTS schedule export (probably inactive) |
| amts | Merudham JainTemple | amts-9698 | 72.617112 | 23.121058 | no scheduled visit in the AMTS schedule export (probably inactive) |

## Satellites merged into stations

A satellite (for example a BRTS cabin) within the configured distance of a station is part of it. The station keeps its name and position.

| Source | Station | Station ID | Merged in (name, ID) | Distance (m) |
| --- | --- | --- | --- | --- |
| brts | Naroda S. T. Workshop | brts-g2fdd0fd077 | Naroda S T Workshop CABIN (brts-g2fdd0fd077) | 0 |

## Standalone satellites

No station near enough: kept as stops, with the flag shown.

| Source | Name | ID | Lon | Lat | Flags |
| --- | --- | --- | --- | --- | --- |
| brts | R.T.O Circle | brts-gf8d58f5d8c | 72.581127 | 23.068423 | cabin |
| brts | R.T.O Extension | brts-gec406849bd | 72.581418 | 23.068932 | cabin |
| brts | Kalupur | brts-g93b8061622 | 72.600349 | 23.026879 | cabin |
| brts | Vishvakarma Engineering College | brts-gd841ce804b | 72.596594 | 23.104972 | cabin |
| brts | Bethak | brts-gff34a4b12f | 72.649228 | 23.071868 | cabin |
| brts | Naroda Gam | brts-g79922e12e0 | 72.655830 | 23.077071 | cabin |
| brts | Vasna | brts-g287f4b53f2 | 72.547914 | 23.002185 | cabin |
| brts | Sola Bhagwat | brts-g54c9019b92 | 72.527832 | 23.086194 | cabin |
| brts | Sarkari Litho Press Cabin | brts-gea4ee1afe8 | 72.586281 | 23.039412 | cabin |
| brts | Gujarat High Court | brts-g366ea12195 | 72.526410 | 23.079619 | cabin |
| brts | Gota Cross Road | brts-g1750c402f5 | 72.531696 | 23.098721 | cabin |
| brts | Science City | brts-g04b7f51a2f | 72.499527 | 23.080317 | cabin |
| brts | Bhadaj Circle | brts-g4f59605aa5 | 72.495212 | 23.082980 | cabin |
| brts | Gota Vasant Nagar Township | brts-g284cca4ea0 | 72.524919 | 23.106456 | cabin |
| brts | Karnavati Club | brts-gf84dd31815 | 72.505194 | 23.019797 | cabin |
| brts | Prahalad Nagar Cross Road | brts-gab693b237c | 72.502863 | 23.012420 | cabin |
| brts | Makarba Road | brts-g3145a5b114 | 72.499035 | 23.000030 | cabin |
| brts | Sanand Circle | brts-ga379ad332b | 72.495313 | 22.987987 | cabin |
| brts | Ujala Circle | brts-gd845275acd | 72.492756 | 22.980119 | cabin |
| brts | SOBO Center | brts-g45c7d97cd3 | 72.474978 | 23.017719 | cabin |
| brts | Sukhasan Char Rasta | brts-g8bd03d5e7d | 72.469008 | 23.016107 | cabin |
| brts | South Bopal BRTS Terminus | brts-g27bca05f5d | 72.465673 | 23.016089 | cabin |
| brts | Muktidham Naroda | brts-g4e4ceba6af | 72.664288 | 23.076760 | cabin |
| brts | Haridarshan Char Rasta | brts-g4956143b83 | 72.672813 | 23.070224 | cabin |
| brts | Swaminarayan Park | brts-g1aefa4190c | 72.674701 | 23.073055 | cabin |
| brts | Sthapatya Eligance | brts-ga9feb55a40 | 72.675277 | 23.082949 | cabin |
| brts | Hanspura Ring Road | brts-g6b98240878 | 72.685875 | 23.088263 | cabin |
| brts | Chittavan | brts-g87c5b9e16a | 72.470381 | 23.024208 | cabin |
| brts | Basant Bahar | brts-g154ef46924 | 72.466916 | 23.028659 | cabin |
| brts | Pravinnagar | brts-gf87e13428a | 72.542307 | 22.998054 | cabin |
| brts | Maktampura Ward Office | brts-gb81574df0d | 72.535085 | 22.995750 | cabin |
| brts | Juhapura Road | brts-g2de7243ea3 | 72.530090 | 22.994573 | cabin |
| brts | Khurshid Park | brts-g00ec2c7d38 | 72.518333 | 22.991032 | cabin |
| brts | Ambar Tower | brts-g5db55f9700 | 72.512412 | 22.988919 | cabin |
| brts | Sarkhej Circle | brts-g1eaf80ed46 | 72.503058 | 22.987521 | cabin |
| brts | Hanuman Camp | brts-g1a3e2a6894 | 72.600594 | 23.066308 | cabin |
| brts | Naroda Bazaar | brts-g5641deaaa3 | 72.656186 | 23.074680 | cabin |
| brts | G.E.B (Naroda) | brts-gd247a368ec | 72.672253 | 23.080555 | cabin |
| brts | Hanspura Gam | brts-g85aaa284aa | 72.680452 | 23.085260 | cabin |
| brts | Kalpataru Park | brts-g195251e93d | 72.586358 | 23.136461 | cabin |
| brts | Adalaj Circle | brts-ge45dae619d | 72.586919 | 23.166944 | cabin |
| brts | Adalaj S.T. Stand | brts-g16ff22d257 | 72.575140 | 23.175303 | cabin |
| brts | Trimandir | brts-g04fb819cd8 | 72.572731 | 23.176821 | cabin |
| brts | Gayatri Mandir | brts-g2eb880971b | 72.595317 | 23.061989 | cabin |
| brts | Amba Township | brts-g7867d7000d | 72.576306 | 23.189715 | cabin |
| brts | Swagat City | brts-gb93503466b | 72.587831 | 23.160146 | cabin |
| brts | Prabha Hanuman | brts-gaffb007ef6 | 72.565852 | 23.181576 | cabin |
| brts | Ahmedabad Domestic Airport | brts-g497a24f130 | 72.621076 | 23.071765 | cabin |

## Platform merges

**amts:** 6071 platforms, 2894 stops after merging (2681 merged groups). 0 nearby same-identity pairs were kept apart because a major road lies between them. Every group is in `platform_merges.csv`.

| Rule | Value | Groups |
| --- | --- | --- |
| identity | code | 2681 |
| side | ignored | 2681 |
| group size | 2 | 2397 |
| group size | 3 | 114 |
| group size | 4 | 148 |
| group size | 5 | 10 |
| group size | 6 | 9 |
| group size | 7 | 1 |
| group size | 8 | 1 |
| group size | 11 | 1 |

## Stops sharing a `station_code` that stay separate (amts)

180 values of `station_code` still give more than one stop, because their platforms are farther apart than the merge distance. First 40, most stops first.

| station_code | Stops | Smallest distance (m) | Names |
| --- | --- | --- | --- |
| 1798 | 5 | 6367 | Jogni Matanu Mandir; Jogni Matanu Mandir; Jogni Matanu Mandir; Jogni Matanu Mandir; Jogni Matanu Mandir |
| 2935 | 4 | 110 | Thakkarnagar Approach; Thakkarnagar Approach; Thakkarnagar Approach; Thakkarnagar Approach |
| 2176 | 4 | 142 | Narol Circle; Narol Circle; Narol Circle; Narol Circle |
| 2621 | 4 | 162 | Sarkari Gochar; Sarkari Gochar; Sarkari Gochar; Sarkari Gochar |
| 1954 | 4 | 167 | Lakshminagar; Lakshminagar; Lakshminagar; Lakshminagar |
| 1731 | 4 | 170 | Iskon Mandir; Iskon Mandir; Iskon Mandir; Iskon Mandir |
| 1326 | 3 | 117 | C.T.M. Cross Road; C.T.M. Cross Road; C.T.M. Cross Road |
| 1426 | 3 | 123 | Darpan Six Roads; Darpan Six Roads; Darpan Six Roads |
| 2848 | 3 | 130 | Subhash Bridge Circle; Subhash Bridge Circle; Subhash Bridge Circle |
| 1840 | 3 | 137 | Kalupur Terminus; Kalupur Terminus; Kalupur Terminus |
| 2852 | 3 | 137 | Suchita Apartment (Vijay Char Rasta); Suchita Apartment (Vijay Char Rasta); Suchita Apartment (Vijay Char Rasta) |
| 2073 | 3 | 137 | Memco; Memco; Memco |
| 2833 | 3 | 147 | Sonini Chali; Sonini Chali; Sonini Chali |
| 2975 | 3 | 152 | Usmanpura; Usmanpura; Usmanpura |
| 1746 | 3 | 157 | Jain Upashray (Hira Panna Flats); Jain Upashray (Hira Panna Flats); Jain Upashray (Hira Panna Flats) |
| 2729 | 3 | 158 | Shivranjni Society; Shivranjni Society; Shivranjni Society |
| 1848 | 3 | 165 | Kamnath Mahadev; Kamnath Mahadev; Kamnath Mahadev |
| 2711 | 3 | 173 | Shastrinagar; Shastrinagar; Shastrinagar |
| 1705 | 3 | 189 | Income Tax Office; Income Tax Office; Income Tax Office |
| 1838 | 3 | 199 | Kalupur Overbridge; Kalupur Overbridge; Kalupur Overbridge |
| 1753 | 3 | 226 | Jamalpur Darwaja; Jamalpur Darwaja; Jamalpur Darwaja |
| 2824 | 3 | 235 | Someshwar Park; Someshwar Park; Someshwar Park |
| 2821 | 3 | 378 | Sola Overbridge; Sola Overbridge; Sola Overbridge |
| 2072 | 3 | 5632 | Meldi Matanu Mandir; Meldi Matanu Mandir; Meldi Matanu Mandir |
| 2638 | 2 | 101 | Sarthak School (Sattadhar Cross Road); Sarthak School (Sattadhar Cross Road) |
| 1620 | 2 | 110 | Gujarat Housing Board Office; Gujarat Housing Board Office |
| 1791 | 2 | 112 | Jivraj Park; Jivraj Park |
| 1559 | 2 | 114 | Gnangita Prathamik School; Gnangita Prathamik School |
| 2079 | 2 | 119 | Mental Corner; Mental Corner |
| 1349 | 2 | 120 | Chamunda; Chamunda |
| 2297 | 2 | 122 | Panjarapol; Panjarapol |
| 1144 | 2 | 122 | Ankur Society; Ankur Society |
| 2512 | 2 | 127 | Ruby Coach Builders; Ruby Coach Builders |
| 2362 | 2 | 128 | Prahladnagar Cross Road; Prahladnagar Cross Road |
| 1874 | 2 | 128 | Keshariyajinagar Society; Keshariyajinagar Society |
| 1804 | 2 | 130 | Juna Octroinaka; Juna Octroinaka |
| 2053 | 2 | 130 | Mansi Complex; Mansi Complex |
| 2323 | 2 | 131 | Patel Mills; Patel Mills |
| 1823 | 2 | 132 | Kailasnagar; Kailasnagar |
| 1639 | 2 | 134 | Gurukrupa Vidyalay; Gurukrupa Vidyalay |

## Rows with the same name

None.

## Excluded by name filters

Unnamed and out-of-bbox rows are counted above but not listed.

None.

## Station rules

For `exclude`, the result is the ID the stop would have had.

| Source | Rule | Station | Result | Reason |
| --- | --- | --- | --- | --- |
| metro | add | Sabarmati Railway Station | metro | Red Line station, opened 28 November 2026 (GMRC press note of 27 November 2026) |

## Excluded stops

Listed in `exclude_stops` in the config and removed last, so the steps per source above still include them.

None.

## Flagged stations

| ID | Station | OSM object | Lon | Lat | Flag |
| --- | --- | --- | --- | --- | --- |
| metro-n7944287422 | Sabarmati Railway Station | node/7944287422 | 72.5864485 | 23.0696747 | OSM still tags this node railway=construction (checked 2026-12-08), and it is in no route relation. The opening date is taken from GMRC and from the project owner; coordinates are the OSM node. |

## Duplicate coordinates

None.

## Name overrides applied

None.

## Unnamed stops

0 stops have no name. 0 of them have a `name:en` tag. The import leaves `stop_name` empty; naming is a later step.

None.
