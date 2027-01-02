// ============================================================
// V2 UPGRADE: 9-Band Optical + DEM + THERMAL (ST_B6 / ST_B10)
// Targets the #1 bottleneck found in V1:
//   Clean-ice Recall = 85.7% | Debris Recall = 67.8% (-17.9 pts!)
//
// Adds:
//   - Band 9: Surface Temperature (Kelvin) from Landsat Thermal
//             (rock over ice stays COLDER than bare valley rock!)
//   - 6 NEW Himalayan basins (zero overlap with Val/Test!)
//   - Peak-melt post-monsoon window: Aug 10 - Oct 20 (DOY 222-293)
//
// Bands: blue, green, red, nir, swir1, swir2, elev, slope, thermal_k
// Folder: glaciermonitor_v2/ (keeps V1 completely untouched!)
// ============================================================

function prepL57_thermal(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)   // no cloud
    .and(qa.bitwiseAnd(1 << 4).eq(0));     // no cloud shadow
  var opt = image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2).clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  var therm = image.select(['ST_B6'])
    .multiply(0.00341802).add(149.0).clamp(220, 340)
    .rename(['thermal_k']);
  return opt.addBands(therm).updateMask(mask);
}

function prepL89_thermal(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  var opt = image.select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'])
    .multiply(0.0000275).add(-0.2).clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  var therm = image.select(['ST_B10'])
    .multiply(0.00341802).add(149.0).clamp(220, 340)
    .rename(['thermal_k']);
  return opt.addBands(therm).updateMask(mask);
}

function getL57(aoi) {
  var l5 = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
    .filterBounds(aoi).filterDate('1998-08-10', '2002-10-20')
    .filter(ee.Filter.dayOfYear(222, 293)).map(prepL57_thermal);
  var l7 = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2')
    .filterBounds(aoi).filterDate('1999-08-10', '2003-05-01') // strictly before SLC-off!
    .filter(ee.Filter.dayOfYear(222, 293)).map(prepL57_thermal);
  return l5.merge(l7);
}

function getL89(aoi) {
  var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterBounds(aoi).filterDate('2024-08-10', '2025-10-20')
    .filter(ee.Filter.dayOfYear(222, 293)).map(prepL89_thermal);
  var l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    .filterBounds(aoi).filterDate('2024-08-10', '2025-10-20')
    .filter(ee.Filter.dayOfYear(222, 293)).map(prepL89_thermal);
  return l8.merge(l9);
}

var jobs = [
  // 6 NEW diverse Himalayan training basins (~2000 date-matched to RGI 7.0)
  {name: 'v2_train_zanskar',         bounds: [76.10, 33.05, 76.95, 33.60], crs: 'EPSG:32643', mode: 'L57'},
  {name: 'v2_train_karakoram_hunza', bounds: [74.40, 36.10, 75.30, 36.65], crs: 'EPSG:32643', mode: 'L57'},
  {name: 'v2_train_annapurna',       bounds: [83.60, 28.40, 84.30, 28.85], crs: 'EPSG:32644', mode: 'L57'},
  {name: 'v2_train_manaslu',         bounds: [84.40, 28.35, 85.10, 28.80], crs: 'EPSG:32645', mode: 'L57'},
  {name: 'v2_train_makalu',          bounds: [87.25, 27.60, 87.90, 28.05], crs: 'EPSG:32645', mode: 'L57'},
  {name: 'v2_train_bhutan',          bounds: [89.40, 27.80, 90.20, 28.25], crs: 'EPSG:32645', mode: 'L57'},

  // Gangotri 2025 test set WITH thermal band (same exact box as V1!)
  {name: 'v2_gangotri_2025_thermal', bounds: [78.85, 30.70, 79.35, 31.05], crs: 'EPSG:32644', mode: 'L89'},

  // Existing V1 training/val basins WITH thermal band (so ALL basins have 9 bands!)
  {name: 'v2_train_chandra_lahaul',  bounds: [76.80, 32.10, 77.70, 32.65], crs: 'EPSG:32643', mode: 'L57'},
  {name: 'v2_train_spiti_kinnaur',   bounds: [77.80, 31.65, 78.60, 32.25], crs: 'EPSG:32644', mode: 'L57'},
  {name: 'v2_train_nanda_devi',      bounds: [79.55, 30.05, 80.35, 30.65], crs: 'EPSG:32644', mode: 'L57'},
  {name: 'v2_train_api_west_nepal',  bounds: [80.40, 29.95, 81.10, 30.50], crs: 'EPSG:32644', mode: 'L57'},
  {name: 'v2_train_langtang_nepal',  bounds: [85.30, 28.05, 85.95, 28.45], crs: 'EPSG:32645', mode: 'L57'},
  {name: 'v2_train_khumbu_everest',  bounds: [86.50, 27.75, 87.20, 28.15], crs: 'EPSG:32645', mode: 'L57'},
  {name: 'v2_train_zemu_sikkim',     bounds: [88.00, 27.55, 88.60, 27.95], crs: 'EPSG:32645', mode: 'L57'}
];

Map.setCenter(82.0, 30.5, 5);

jobs.forEach(function(job) {
  var aoi = ee.Geometry.Rectangle(job.bounds);
  var col = (job.mode === 'L57') ? getL57(aoi) : getL89(aoi);
  print(job.name + ' scenes:', col.size());

  var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
  var elev = demCol.mosaic().setDefaultProjection(demCol.first().projection()).rename('elev').clip(aoi);
  var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

  var med = col.median();
  var outImg = med.select(['blue', 'green', 'red', 'nir', 'swir1', 'swir2'])
    .addBands(elev)
    .addBands(slope)
    .addBands(med.select(['thermal_k']))
    .toFloat()
    .clip(aoi);

  var isTest = job.name === 'v2_gangotri_2025_thermal';
  Map.addLayer(aoi, {color: isTest ? 'red' : '00ffff'}, job.name, true);

  Export.image.toDrive({
    image: outImg,
    description: job.name,
    folder: 'glaciermonitor_v2',
    fileNamePrefix: job.name,
    region: aoi,
    scale: 30,
    crs: job.crs,
    maxPixels: 1e9
  });
});
