// ============================================================
// PHASE 4 FIX: Clean 3-Year Post-Monsoon Landsat Composites
// Fixes high NaN% in single-year exports:
//   2000 (was 86.94% NaN) -> 1999-2001 Aug 20 - Oct 31
//   2010 (was 21.89% NaN) -> 2009-2011 Aug 20 - Oct 31
//   2015 (was  9.12% NaN) -> 2014-2016 Aug 20 - Oct 31
// Bands (0-1 reflectance): blue, green, red, nir, swir1, swir2, elev, slope
// ============================================================

var aoi = ee.Geometry.Rectangle([78.85, 30.70, 79.35, 31.05]);

var demCollection = ee.ImageCollection('COPERNICUS/DEM/GLO30')
  .filterBounds(aoi)
  .select('DEM');

var elev = demCollection.mosaic()
  .setDefaultProjection(demCollection.first().projection())
  .rename('elev')
  .clip(aoi);

var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

function prepL5(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  return image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2'])
    .updateMask(mask);
}

function prepL8(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  return image.select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2'])
    .updateMask(mask);
}

var jobs = [
  {name: 'gangotri_2000_L5', start: '1999-08-20', end: '2001-10-31', sensor: 'L5'},
  {name: 'gangotri_2010_L5', start: '2009-08-20', end: '2011-10-31', sensor: 'L5'},
  {name: 'gangotri_2015_L8', start: '2014-08-20', end: '2016-10-31', sensor: 'L8'}
];

Map.centerObject(aoi, 11);

jobs.forEach(function(job) {
  var col;
  if (job.sensor === 'L5') {
    col = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
      .filterBounds(aoi)
      .filterDate(job.start, job.end)
      .filter(ee.Filter.dayOfYear(232, 304))
      .map(prepL5);
  } else {
    col = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
      .filterBounds(aoi)
      .filterDate(job.start, job.end)
      .filter(ee.Filter.dayOfYear(232, 304))
      .map(prepL8);
  }

  print(job.name + ' (' + job.start + ' to ' + job.end + ' post-monsoon) scenes:', col.size());

  var img = col.median().addBands(elev).addBands(slope).toFloat().clip(aoi);
  Map.addLayer(img, {bands: ['red', 'green', 'blue'], min: 0, max: 0.8}, job.name + ' (clean)', job.name === 'gangotri_2000_L5');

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
