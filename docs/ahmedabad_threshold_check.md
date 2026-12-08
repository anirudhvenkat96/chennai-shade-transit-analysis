# Ahmedabad NDVI threshold check (plan)

Run once `data/ahmedabad/raw/ahmedabad_ndvi_2023.tif` exists. The current threshold
is 0.3 (Chennai's value), for Jan to Apr 2023. Ahmedabad is semi-arid and the window
is its dry season, so tree canopy may read lower than in Chennai and bare soil higher.
Nothing here changes the config. The output is a recommendation.

## 1. NDVI histogram, study area
- Read the raster over the bbox [72.43, 22.90, 72.71, 23.26], masking nodata.
- Histogram in 0.05 bins from -0.2 to 1.0, with the 0.25, 0.30 and 0.35 lines marked.
- Also report percentiles (10, 25, 50, 75, 90, 95) and the share of pixels above each
  threshold. A clear valley between a bare/built peak and a vegetation tail is where
  the threshold belongs. No valley means the choice is a judgement call.
- Repeat inside a 300 m buffer of the street network, because streets matter more
  than fields and the river bed. Mark the Sabarmati river bed separately if it skews
  the result.

## 2. Share of street length above 0.25, 0.30, 0.35
- Walk network (after `04_network.py` is built), sample NDVI along each segment the way
  stage 05 does, with the same sampling code. Do not reimplement it.
- Report length-weighted share of street above each threshold: city-wide, and by area
  (old city inside the ring, west bank, east side, Gandhinagar).
- Judge by the size of the swing. If 0.25 to 0.35 moves the share by more than about
  10 points, the threshold matters and needs ground truth.

## 3. Spot-check maps
- Run stage 05 on `cities/ahmedabad.test_stops.csv` (50 stops), then draw a map per
  known place with segments coloured green/not-green at 0.25, 0.30 and 0.35 side by
  side, over satellite imagery.
- Places: Law Garden, CG Road, Navrangpura, Paldi, Vastrapur Lake, IIM Ahmedabad,
  Sabarmati Riverfront, Lal Darwaja, Kalupur, Maninagar, Naroda or Vatva (industrial),
  and a Gandhinagar metro station (Akshardham or Infocity).
- Expected on the ground: IIM, Law Garden and Gandhinagar green; Kalupur and Lal Darwaja
  not; CG Road and Paldi moderate; Vatva bare or roofs; riverfront open water and
  grass, not tree shade.
- For each place write one line: matches what I see / too generous / too strict.

## Decision
Keep 0.30 if the places match and the 0.25 to 0.35 swing is small. Otherwise choose the
value at which most known places match, record why in REFACTOR_PLAN.md section 11 (A6),
and rerun the analysis. Dry-season lawns and scrub can read like canopy, so also check
two or three places by street-level imagery, not satellite alone.

## Run: scripts and season check

Run with `pipeline/threshold_check.py` (jobs `hist`, `share`, `rescore`, `maps`). Results are in
`outputs/ahmedabad/threshold_check/`. `street_share` samples 40,000 streets per city (about
13% of Ahmedabad's streets and 7% of Chennai's), about 0.3 points of sampling error.

### Season: scene counts (not run, needs Earth Engine)
The raster does not record which scenes went into the median, so the monthly share cannot
be read from it. This snippet counts the scenes behind the composite, with the export's
own filter, by month. Paste it into the Code Editor; it exports nothing.

```js
var bbox = ee.Geometry.Rectangle([72.43, 22.90, 72.71, 23.26]);
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(bbox)
  .filterDate('2023-01-01', '2023-04-30')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 5));
print('scenes in composite', s2.size());
var months = ee.List.sequence(1, 4).map(function (m) {
  return ee.Feature(null, {month: m, scenes: s2.filter(ee.Filter.calendarRange(m, m, 'month')).size()});
});
print(ee.FeatureCollection(months));
// Per-pixel count of valid observations, to see where the median rests on few scenes.
Map.addLayer(s2.select('B4').count().clip(bbox), {min: 0, max: 40}, 'scenes per pixel');
```

## Edge-band sampling (walk.sampling)

The centre-line method averages NDVI within 8 m of a street's centre line. On a wide road
that is mostly carriageway. `walk.sampling.method: edge` (pipeline/edgesample.py) samples a
band on each side instead, from the kerb outwards. `centre` stays the default, so Chennai
and every existing run are unchanged.

- **Half-width:** OSM `width`, else `lanes` x 3.25 m, else a default by highway type
  (carriageway width, both directions: trunk and motorway 16 m, primary 14, secondary 11,
  tertiary 8, unclassified and residential 6, living street 5, service 4, track 3,
  pedestrian 3, footway/path/cycleway/steps 2; one-way ways x 0.65, since a divided road is
  two one-way ways). Only 51 of 55,084 Ahmedabad ways have `width` and 725 have `lanes`, so
  the defaults decide almost everywhere. Build the tags with
  `python pipeline/04_network.py --city ahmedabad --road-widths` (pyrosm gives `width`,
  `lanes` and `oneway`).
- **Band:** `band_m` 8 beyond the kerb, never starting nearer the centre line than
  `min_offset_m` 3, so a narrow street's band does not overlap its centre.
- **Reading:** bilinear NDVI at points every 3 m along the street and 4 across the band, on
  both sides, averaged (`combine: mean`, or `max` for the better side). Zonal statistics
  would count every 10 m pixel a thin band touches, which re-reads the carriageway.
- **Limit:** a pixel is 10 m. A band beside a 7 to 14 m carriageway sits within one pixel of
  the road, so the trees' NDVI is blended with the road's. Edge sampling cannot fully undo that.
- **Divided roads:** each carriageway is sampled on both sides. The inner side faces the median
  and the opposite carriageway, which dilutes the mean. `max` ignores it.

Compare on saved test runs with `python pipeline/threshold_check.py edge --city ahmedabad`.
Maps: `python pipeline/threshold_check.py maps --city ahmedabad --sampling edge`.
