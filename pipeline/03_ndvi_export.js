// Stage 03: dry-season NDVI export (Google Earth Engine).
//
// Recreated from the original export parameters. The original script is not in
// this repo, and this version has not been checked against the existing raster.
//
// How to use: paste into https://code.earthengine.google.com, click Run, then
// start the export in the Tasks tab. Download the GeoTIFF from Google Drive and
// save it to the city's ndvi.path.
//
// The Earth Engine Code Editor cannot read local files, so the values from
// cities/<city>.yaml go in the CONFIG block below. It is the only part that
// changes between cities. For now, copy the values by hand. A later pipeline
// step can generate this block from the YAML.

// --- BEGIN CONFIG (from cities/chennai.yaml) ---
var CONFIG = {
  cityId: 'chennai',                    // city.id
  bbox: [79.9, 12.8, 80.4, 13.3],       // geo.bbox [west, south, east, north]
  startDate: '2023-01-01',              // ndvi.dry_season.start
  endDate: '2023-04-30',                // ndvi.dry_season.end (excluded by filterDate)
  collection: 'COPERNICUS/S2_SR_HARMONIZED', // ndvi.gee.collection
  maxCloudPct: 5,                       // ndvi.gee.max_cloud_pct
  composite: 'median',                  // ndvi.gee.composite
  ndviBands: ['B8', 'B4'],              // ndvi.gee.ndvi_bands
  scaleM: 10,                           // ndvi.gee.scale_m
  crs: 'EPSG:4326',                     // ndvi.gee.crs
  fileFormat: 'GeoTIFF'                 // ndvi.gee.file_format
};
// --- END CONFIG ---

if (CONFIG.composite !== 'median') {
  throw new Error('Unsupported composite: ' + CONFIG.composite);
}

var region = ee.Geometry.Rectangle(CONFIG.bbox);

var scenes = ee.ImageCollection(CONFIG.collection)
  .filterBounds(region)
  .filterDate(CONFIG.startDate, CONFIG.endDate)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', CONFIG.maxCloudPct));

print('Scenes in composite:', scenes.size());

// Composite first, then NDVI from the composite bands.
var ndvi = scenes.median()
  .normalizedDifference(CONFIG.ndviBands)
  .rename('NDVI')
  .clip(region);

// For example: chennai_ndvi_2023
var exportName = CONFIG.cityId + '_ndvi_' + CONFIG.startDate.slice(0, 4);

Export.image.toDrive({
  image: ndvi,
  description: exportName,
  fileNamePrefix: exportName,
  region: region,
  scale: CONFIG.scaleM,
  crs: CONFIG.crs,
  fileFormat: CONFIG.fileFormat,
  maxPixels: 1e9  // headroom for cities larger than Chennai
});
