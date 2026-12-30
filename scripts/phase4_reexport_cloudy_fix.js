// ============================================================
// PHASE 4 FIX: Clean 1999-2002 Optical Composites (L5 + pre-SLC-off L7!)
// Note: Landsat 7 had NO scan-line gaps before May 31, 2003,
//       and combining L5 + L7 (1998-2002 post-monsoon) gives
//       nearly 0% clouds/NaNs while staying date-matched to RGI 7.0 (~2000)!
// ============================================================

function prepLandsat57(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  return image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2'])
    .updateMask(mask);
}

function getL5L7(aoi, start, end) {
  var l5 = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
    .filterBounds(aoi).filterDate(start, end)
    .filter(ee.Filter.dayOfYear(232, 314)) // Aug 20 - Nov 10
    .map(prepLandsat57);
  var l7 = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2')
    .filterBounds(aoi).filterDate(start, '2003-05-01') // strictly before SLC failure!
    .filter(ee.Filter.dayOfYear(232, 314))
    .map(prepLandsat57);
  return l5.merge(l7);
}

var jobs = [
  // Gangotri 2000 (was 86.94% NaN)
  {name: 'gangotri_2000_L5',     bounds: [78.85, 30.70, 79.35, 31.05], crs: 'EPSG:32644', folder: 'glaciermonitor_exports',  start: '1998-08-20', end: '2002-11-10'},
  // Cloudy training basins (L5-only had 28-79% NaN)
  {name: 'train_api_west_nepal', bounds: [80.40, 29.95, 81.10, 30.50], crs: 'EPSG:32644', folder: 'glaciermonitor_training', start: '1998-08-20', end: '2002-11-10'},
  {name: 'train_nanda_devi',     bounds: [79.55, 30.05, 80.35, 30.65], crs: 'EPSG:32644', folder: 'glaciermonitor_training', start: '1998-08-20', end: '2002-11-10'},
  {name: 'train_zemu_sikkim',    bounds: [88.00, 27.55, 88.60, 27.95], crs: 'EPSG:32645', folder: 'glaciermonitor_training', start: '1998-08-20', end: '2002-11-10'},
  {name: 'train_khumbu_everest', bounds: [86.50, 27.75, 87.20, 28.15], crs: 'EPSG:32645', folder: 'glaciermonitor_training', start: '1998-08-20', end: '2002-11-10'}
];

jobs.forEach(function(job) {
  var aoi = ee.Geometry.Rectangle(job.bounds);
  var col = getL5L7(aoi, job.start, job.end);
  print(job.name + ' (L5+L7 1998-2002) scenes:', col.size());

  var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
  var elev = demCol.mosaic().setDefaultProjection(demCol.first().projection()).rename('elev').clip(aoi);
  var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

  var img = col.median().addBands(elev).addBands(slope).toFloat().clip(aoi);

  Export.image.toDrive({
    image: img,
    description: job.name,
    folder: job.folder,
    fileNamePrefix: job.name,
    region: aoi,
    scale: 30,
    crs: job.crs,
    maxPixels: 1e9
  });
});

print('Tip: Also re-run phase4_reexport_landsat_fix.js ONLY for 2010 (21.89% NaN) and 2015 (9.12% NaN)!');
