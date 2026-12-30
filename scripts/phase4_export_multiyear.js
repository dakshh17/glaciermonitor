// ============================================================
// PHASE 4: Harmonized Multi-Year Glacier Export (Gangotri Basin)
// Years: 2000 (L5), 2010 (L5), 2015 (L8), 2020 (S2), 2025 (S2)
// Output bands (identical order & 0-1 reflectance scaling):
//   blue, green, red, nir, swir1, swir2, elev, slope
// Resolution: 30 m | CRS: EPSG:32644
// ============================================================

// 1. Area of Interest (same Gangotri box as Phase 2)
var aoi = ee.Geometry.Rectangle([78.85, 30.70, 79.35, 31.05]);

// 2. Shared Copernicus 30m DEM + slope
var demCollection = ee.ImageCollection('COPERNICUS/DEM/GLO30')
  .filterBounds(aoi)
  .select('DEM');

var elev = demCollection.mosaic()
  .setDefaultProjection(demCollection.first().projection())
  .rename('elev')
  .clip(aoi);

var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

// Helper: cloud mask + scale Landsat 5 Collection 2 Level-2 to 0-1 reflectance
function prepL5(image) {
  var qa = image.select('QA_PIXEL');
  // Bits 3 (cloud) and 4 (cloud shadow) must be 0
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  var optical = image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  return optical.updateMask(mask);
}

// Helper: cloud mask + scale Landsat 8 Collection 2 Level-2 to 0-1 reflectance
function prepL8(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  var optical = image.select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  return optical.updateMask(mask);
}

// Helper: cloud mask + scale Sentinel-2 SR Harmonized to 0-1 reflectance
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function prepS2(image) {
  var mask = image.select('cs_cdf').gte(0.6);
  var optical = image.select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
    .multiply(0.0001)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  return optical.updateMask(mask);
}

// Build composite per year (always post-monsoon: Aug 20 - Oct 31)
function getComposite(year, sensor) {
  var start = year + '-08-20';
  var end   = year + '-10-31';
  var col;
  if (sensor === 'L5') {
    col = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
      .filterBounds(aoi).filterDate(start, end).map(prepL5);
  } else if (sensor === 'L8') {
    col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
      .filterBounds(aoi).filterDate(start, end).map(prepL8);
  } else {
    col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterBounds(aoi).filterDate(start, end)
      .linkCollection(cs, ['cs_cdf']).map(prepS2);
  }
  print(year + ' (' + sensor + ') scenes:', col.size());
  return col.median().addBands(elev).addBands(slope).toFloat().clip(aoi);
}

var jobs = [
  {year: 2000, sensor: 'L5', name: 'gangotri_2000_L5'},
  {year: 2010, sensor: 'L5', name: 'gangotri_2010_L5'},
  {year: 2015, sensor: 'L8', name: 'gangotri_2015_L8'},
  {year: 2020, sensor: 'S2', name: 'gangotri_2020_S2'},
  {year: 2025, sensor: 'S2', name: 'gangotri_2025_S2'}
];

Map.centerObject(aoi, 11);

jobs.forEach(function(job) {
  var img = getComposite(job.year, job.sensor);
  Map.addLayer(
    img,
    {bands: ['red', 'green', 'blue'], min: 0, max: 0.8},
    job.name,
    job.year === 2025
  );
  Export.image.toDrive({
    image: img,
    description: job.name,
    folder: 'glaciermonitor_exports',
    fileNamePrefix: job.name,
    region: aoi,
    scale: 30,
    crs: 'EPSG:32644',
    maxPixels: 1e9
  });
});
