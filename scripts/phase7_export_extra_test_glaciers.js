// ============================================================
// EXTRA UNSEEN TEST GLACIERS (ZERO overlap with Train/Val/Gangotri!)
// Proves cross-Himalayan generalization across 3 new regions:
//   1. Dhaulagiri (West-Central Nepal)  [83.00, 28.55, 83.55, 29.00]
//   2. Miyar / Kishtwar (Western Him.)  [76.25, 32.68, 76.78, 33.02]
//   3. Dolpo / Kagmara (Mid-West Nepal) [82.30, 29.10, 82.90, 29.55]
//
// Exports 9 bands (blue..swir2, elev, slope, thermal_k) date-matched
// to RGI 7.0 (~2000) so evaluation against untouched RGI is exact!
// Works for BOTH V1 (first 8 bands) and V2 (all 9 + NDSI/NDWI)!
// Drive folder: glaciermonitor_extra_tests/
// ============================================================

function prepL57_thermal(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)
    .and(qa.bitwiseAnd(1 << 4).eq(0));
  var opt = image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2).clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2']);
  var therm = image.select(['ST_B6'])
    .multiply(0.00341802).add(149.0).clamp(220, 340)
    .rename(['thermal_k']);
  return opt.addBands(therm).updateMask(mask);
}

var testBasins = [
  {name: 'ext_test_dhaulagiri', bounds: [83.00, 28.55, 83.55, 29.00], crs: 'EPSG:32644'},
  {name: 'ext_test_miyar',      bounds: [76.25, 32.68, 76.78, 33.02], crs: 'EPSG:32643'},
  {name: 'ext_test_dolpo',      bounds: [82.30, 29.10, 82.90, 29.55], crs: 'EPSG:32644'}
];

Map.setCenter(81.0, 30.2, 6);

testBasins.forEach(function(b) {
  var aoi = ee.Geometry.Rectangle(b.bounds);
  var l5 = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
    .filterBounds(aoi).filterDate('1998-08-10', '2002-10-20')
    .filter(ee.Filter.dayOfYear(222, 293)).map(prepL57_thermal);
  var l7 = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2')
    .filterBounds(aoi).filterDate('1999-08-10', '2003-05-01')
    .filter(ee.Filter.dayOfYear(222, 293)).map(prepL57_thermal);
  var col = l5.merge(l7);
  print(b.name + ' scenes:', col.size());

  var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
  var elev = demCol.mosaic().setDefaultProjection(demCol.first().projection()).rename('elev').clip(aoi);
  var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

  var med = col.median();
  var outImg = med.select(['blue', 'green', 'red', 'nir', 'swir1', 'swir2'])
    .addBands(elev).addBands(slope).addBands(med.select(['thermal_k']))
    .toFloat().clip(aoi);

  Map.addLayer(aoi, {color: 'ff00ff'}, b.name + ' (UNSEEN TEST)', true);

  Export.image.toDrive({
    image: outImg,
    description: b.name,
    folder: 'glaciermonitor_extra_tests',
    fileNamePrefix: b.name,
    region: aoi,
    scale: 30,
    crs: b.crs,
    maxPixels: 1e9
  });
});
