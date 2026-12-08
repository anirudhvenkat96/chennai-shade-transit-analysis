# Ahmedabad: research note (draft)

Researched 2026-11-27. Draft config: `cities/ahmedabad.draft.yaml`.

This note does not describe the contents of any local, non-public file.

## 1. Local files (name and type only)

From the local project data folder. None are copied into this repository.

| File | Type |
|---|---|
| `4.1 & 4.2 Stations_23.10.2026.xlsx` | Excel workbook |
| `6.1 BRTS_Metro Integrated station.xlsx` | Excel workbook |
| `2.3 Routes with frequency.xlsx` | Excel workbook |
| `3.1 depots and Routes.xlsx` | Excel workbook |
| `READ FIRST_BRTS_Data_Contents_and_Quality_Notes_26102026.docx` | Word document |
| `SBP_Ahmedabad_Final_ESA_Report.pdf` (not opened) | PDF |
| `Stop_20251224-123840.csv` | CSV |
| `Route_20251224-123840.csv` | CSV |
| `Stoponroute_20251224-123840.csv` | CSV |
| `Distance_20251224-123840.csv` | CSV |
| `Schedule_20251224-123840.csv` | CSV |
| `Scheduleforroute_20251224-123840.csv` | CSV |
| `Scheduleforstoponroute_20251224-123840.csv` | CSV |
| `Road Width_AMC.shp` (with sidecar files) | Shapefile |
| `Footpath_AMC.shp` (with sidecar files) | Shapefile |
| `ALL ROAD DETAILS - DT.12-08-2025.xlsx` | Excel workbook |
| `03.06.2026_Point Wise Data_.xlsx` | Excel workbook |
| `Transport Hubs.gpkg` | GeoPackage |
| `interchnages_ref.gpkg` | GeoPackage |
| `brts.xlsx`, `bus_stops.xlsx`, `vssc_metro_01.xlsx` | Excel workbooks |

## 2. Recommended source per mode

| Mode | Analysis source | Public alternative |
|---|---|---|
| Janmarg BRTS | Local operator station list, subject to permission | Community GTFS |
| AMTS | Local operator scheduling export, subject to permission | Community GTFS |
| Metro | OSM subway route stop nodes, checked against GMRC | None found |
| Indian Railways | Undecided; OSM if included | |

### Public bus feeds

- [croyla/amd-gtfs](https://github.com/croyla/amd-gtfs): built from the AMTS,
  Janmarg and Gandhinagar bus websites. The repository has an
  [MIT licence](https://raw.githubusercontent.com/croyla/amd-gtfs/main/LICENSE).
  That does not by itself establish rights to the operators' source data.
- [Mobility Database mdb-3131](https://mobilitydatabase.org/feeds/gtfs/mdb-3131):
  community listing of the croyla feed (AMTS and Janmarg). 639 routes; service
  2026-09-30 to 2027-03-29; downloaded by the listing 2026-10-01; its validator
  showed 1 error.
- [reclaimchennai/India_GTFS](https://github.com/reclaimchennai/India_GTFS):
  AMTS, Janmarg and Gandhinagar bus: 975 routes, 6,638 stops, service
  2026-09-30 to 2027-11-23. No licence stated for this entry.

No official operator or government GTFS download was found. This was a search,
not proof that none exists. The feeds themselves were not downloaded.

### OpenStreetMap (queried 2026-11-27)

Queried through the `maps.mail.ru` Overpass mirror, box 22.80 to 23.35 N,
72.35 to 72.80 E. (c) OpenStreetMap contributors, ODbL.

- **Bus:** 197 elements from `node highway=bus_stop` plus
  `public_transport=platform`; 168 are `highway=bus_stop`; 25 carry a BRT or
  Janmarg tag. Far below the 6,638 stops in the reclaim feed (which also covers
  Gandhinagar). BRT stations tagged in other ways were not counted. 5 bus route
  relations. Not suitable as the bus source.
- **Metro:** stop nodes of the 8 subway route relations have 53 distinct names,
  matching the 53 stations open on 2026-11-27 (some spellings differ: `PDPU` for
  PDEU, `Stadium` for SP Stadium, `Shahpur Station`,
  `Gujarat University Station`). They do not include Sabarmati Railway Station.
  A query for `railway=station|halt` nodes found only 30 tagged as metro, so use
  the route relations.
- **Railway:** 27 `railway=station|halt` nodes not tagged as metro lie inside the
  proposed bbox. Passenger service at each was not checked.
- The [OSM wiki page](https://wiki.openstreetmap.org/wiki/Ahmedabad) says nothing
  about how complete transit mapping is.
- No AMC boundary came back from the one boundary query (it returned the
  district), so it is not established whether OSM has one.

### BRTS median stations

- Use one point per station, not one per platform or direction.
- Do not merge stations by distance alone. Review close pairs by hand.
- With `method: bbox` a median point works as in Chennai. With
  `method: network`, the nearest graph node may be on a carriageway or bus lane.
  Check where each station snaps, and whether the graph lets a walker leave it
  as real crossings do.
- The 8 m segment buffer may pick up median planting that gives pedestrians no
  shade. Divided roads mapped as two ways are scored as two segments.
- BRTS and metro interchanges stay as separate stops unless coordinates match.

## 3. Metro status

Open on 2026-11-27: **53 stations** (interchanges counted once).
**54 from 2026-11-28**: GMRC's press note of 27.11.2026 says
[Sabarmati Railway Station](https://www.gujaratmetrorail.com/ahmedabad/wp-content/uploads/2026/06/Press-Note-Eng-on-27.11.2026.pdf)
(Red Line) opens then. Confirm that it did. Wikipedia still showed it as under
construction.

Lines: Blue (Vastral Gam to Thaltej Gam), Red (APMC to Motera Stadium), Yellow
(Motera Stadium to Mahatma Mandir, Gandhinagar), Violet (GNLU to GIFT City).

| Date | Newly open | Stations |
|---|---|---|
| 2019-03-04 (public 03-06) | 6 | Blue: Apparel Park, Amraiwadi, Rabari Colony, Vastral, Nirant Cross Road, Vastral Gam |
| 2022-09-30 (public: Blue 10-02, Red 10-06) | 24 | Blue: Thaltej, Doordarshan Kendra, Gurukul Road, Gujarat University, Commerce Six Road, SP Stadium, Old High Court, Shahpur, Gheekanta, Kalupur Railway Station, Kankaria East. Red: APMC, Jivraj Park, Rajiv Nagar, Shreyas, Paldi, Gandhigram, Usmanpura, Vijay Nagar, Vadaj, Ranip, AEC, Sabarmati, Motera Stadium |
| 2024-09-16 (public 09-17) | 8 | Yellow: GNLU, Raysan, Randesan, Dholakuva Circle, Infocity, Sector-1. Violet: PDEU, GIFT City |
| 2024-12-08 | 1 | Blue: Thaltej Gam (the Wikipedia table cites no source for this date) |
| 2025-04-27 | 7 | Yellow: Koteshwar Road, Vishwakarma College, Tapovan Circle, Narmada Canal, Koba Circle, Sector-10A, Sachivalaya |
| 2025-09-28 | 2 | Yellow: Juna Koba, Koba Gam |
| 2026-01-11 | 5 | Yellow: Akshardham, Juna Sachivalaya, Sector-16, Sector-24, Mahatma Mandir (some reports say 01-12) |
| 2026-11-28 (announced) | 1 | Red: Sabarmati Railway Station |

Not open: the airport (Pink) line and the extension beyond GIFT City.

OSM places 20 of the 53 open stations outside the ward polygons in section 4,
mainly Gandhinagar and GIFT City.

Sources:

- [Wikipedia station list](https://en.wikipedia.org/wiki/List_of_Ahmedabad_Metro_stations)
  (tagged as needing an update),
  [system](https://en.wikipedia.org/wiki/Ahmedabad_Metro),
  [Yellow Line](https://en.wikipedia.org/wiki/Yellow_Line_(Ahmedabad_Metro)),
  [Red Line](https://en.wikipedia.org/wiki/Red_Line_(Ahmedabad_Metro)).
  Station lists and most dates come from these pages. The news articles they cite
  were not opened.
- Government releases found by search but not opened in full:
  [PIB, 30 Sep 2022](https://www.pib.gov.in/PressReleasePage.aspx?PRID=1863712&reg=48&lang=2),
  [PIB, 16 Sep 2024](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2055342&reg=48&lang=2),
  [PIB, January 2026](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2213509&reg=3&lang=2).
- [DeshGujarat, 11 Jan 2026](https://deshgujarat.com/2026/01/11/pm-modi-inaugurates-sachivalaya-mahatma-mandir-route-of-ahmedabad-gandhinagar-metro/)
  (search result).
- [GMRC site](https://www.gujaratmetrorail.com/ahmedabad/): homepage and the
  27.11.2026 press note were read.

## 4. Geography

- **Wards:** [bharatlas, 48 AMC wards](https://bharatlas.com/view/wards_ahmedabad),
  source OpenCity, shown as CC0-1.0, snapshot 2026-05-26. The boundary's own
  vintage is not stated. Extent: 72.4472 to 72.7037 E, 22.9121 to 23.1386 N.
  The OpenCity dataset search returned HTTP 403.
- **AMC area:** sources disagree:
  [AUDA](https://www.auda.org.in/uploads/Urban-Planning-and-Development-Practices-of-AUDA.pdf)
  488.17 sq km (2020),
  [World Bank](https://documents1.worldbank.org/curated/en/290671605294532766/pdf/Metropolitan-Ahmedabad-Scaling-Up-with-Contiguous-Replication-of-Town-Planning-Schemes.pdf)
  468.92,
  [Wikipedia](https://en.wikipedia.org/wiki/Ahmedabad_Municipal_Corporation)
  505 (2021). The first two figures come from search summaries. Check the
  official boundary.
- **Open metro stop extent (OSM):** 72.507 to 72.6856 E, 22.9971 to 23.2385 N.
- **Proposed bbox:** `[72.43, 22.90, 72.71, 23.26]`.
- **CRS:** EPSG:32643 (UTM 43N covers 72 to 78 E).
- **OSM extract:**
  [Geofabrik Western Zone](https://download.geofabrik.de/asia/india/western-zone.html).
  No Gujarat-only extract is listed. Latest and newest dated file on 2026-11-27:
  `western-zone-261126.osm.pbf`, 213 MB, with `.md5`. Draft uses
  `western-zone-261101.osm.pbf`, 212 MB, with `.md5`. ODbL. The
  [polygon](https://download.geofabrik.de/asia/india/western-zone.poly) appears
  to contain the bbox's area (checked by reading coordinates, for the box 72.40
  to 72.75 E, 22.85 to 23.27 N).

No public population, land use or tree canopy layer was researched.

## 5. NDVI window

Draft: Sentinel-2, 2023-01-01 to 2023-04-30, the same as Chennai.

- Climate summaries show these months are dry, ahead of the monsoon
  ([Weather Spark](https://weatherspark.com/y/107349/Average-Weather-in-Ahmedabad-Gujarat-India-Year-Round)).
- Rain was reported on
  [29 April 2023](https://deshgujarat.com/2023/04/29/thundershower-in-ahmedabad-forecast-for-more-rains-in-the-city-and-elsewhere-in-gujarat/)
  and again in late May 2023
  ([DT Next](https://www.dtnext.in/news/sports/unseasonal-rain-hailstorm-in-ahmedabad-ipl-final-match-715483)).
- To check (reasoning, no source found): winter irrigated crops at the city edge
  in January and February could raise NDVI near outer stops; spring leaf fall
  could lower tree NDVI. An alternative is 1 March to 31 May, the hot season,
  when shade matters most.
- A [Landsat study of Ahmedabad](https://indjst.org/articles/satellite-based-trends-analysis-of-land-surface-temperature-vegetation-growth-and-precipitation-evaluating-seasonal-variation-and-correlation-in-ahmedabad-india)
  was found by search; it does not settle the window.
- No source was found that tests the 0.3 threshold for Ahmedabad.

2023 is kept so the two cities use the same year. Image availability and cloud
cover for the window were not checked in Earth Engine.
