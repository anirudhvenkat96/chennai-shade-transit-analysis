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
