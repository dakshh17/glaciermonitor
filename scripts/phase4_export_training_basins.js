// ============================================================
// PHASE 4 (Large Training Set): Multi-Basin Himalayan Exports
// Date-matched to RGI 7.0 (~2000): Landsat 5, Aug 20 - Oct 31 (1999-2001)
// ZERO overlap with Gangotri Test Basin [78.85, 30.70, 79.35, 31.05]
// Bands (0-1 reflectance): blue, green, red, nir, swir1, swir2, elev, slope
// Resolution: 30 m
// ============================================================

var basins = [
  {name: 'train_chandra_lahaul', bounds: [76.80, 32.10, 77.70, 32.65], crs: 'EPSG:32643'},
  {name: 'train_spiti_kinnaur',  bounds: [77.80, 31.65, 78.60, 32.25], crs: 'EPSG:32644'},
  {name: 'train_nanda_devi',     bounds: [79.55, 30.05, 80.35, 30.65], crs: 'EPSG:32644'},
  {name: 'train_api_west_nepal', bounds: [80.40, 29.95, 81.10, 30.50], crs: 'EPSG:32644'},
  {name: 'train_langtang_nepal', bounds: [85.30, 28.05, 85.95, 28.45], crs: 'EPSG:32645'},
  {name: 'train_khumbu_everest', bounds: [86.50, 27.75, 87.20, 28.15], crs: 'EPSG:32645'},
  {name: 'train_zemu_sikkim',    bounds: [88.00, 27.55, 88.60, 27.95], crs: 'EPSG:32645'}
];

// Gangotri test box (shown in red only so you can visually confirm zero overlap)
var gangotriTest = ee.Geometry.Rectangle([78.85, 30.70, 79.35, 31.05]);
Map.addLayer(gangotriTest, {color: 'red'}, 'Gangotri TEST ONLY (excluded)', true);
Map.setCenter(82.0, 29.8, 6);

// Landsat 5 cloud mask + scale to 0-1 reflectance
function prepL5(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  var optical = image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  return optical.updateMask(mask);
}

// Keep ONLY post-monsoon days (Aug 20 - Oct 31) across 1999, 2000, 2001
function postMonsoonL5(aoi) {
  return ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
    .filterBounds(aoi)
    .filterDate('1999-08-20', '2001-10-31')
    .filter(ee.Filter.dayOfYear(232, 304))
    .map(prepL5);
}

basins.forEach(function(b) {
  var aoi = ee.Geometry.Rectangle(b.bounds);
  var col = postMonsoonL5(aoi);
  print(b.name + ' (L5 1999-2001 post-monsoon) scenes:', col.size());

  var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
  var elev = demCol.mosaic()
    .setDefaultProjection(demCol.first().projection())
    .rename('elev')
    .clip(aoi);
  var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

  var img = col.median().addBands(elev).addBands(slope).toFloat().clip(aoi);

  Map.addLayer(aoi, {color: '00ffff'}, b.name + ' (box)', true);
  Map.addLayer(img, {bands: ['red', 'green', 'blue'], min: 0, max: 0.8}, b.name, false);

  Export.image.toDrive({
    image: img,
    description: b.name,
    folder: 'glaciermonitor_training',
    fileNamePrefix: b.name,
    region: aoi,
    scale: 30,
    crs: b.crs,
    maxPixels: 1e9
  });
});
