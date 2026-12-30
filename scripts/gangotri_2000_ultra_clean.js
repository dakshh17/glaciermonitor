// ============================================================
// GANGOTRI ~2000 ULTRA-CLEAN COMPOSITE (fills the 45% NaN gap!)
// Uses Landsat 5 (1997-2003) + pre-SLC-off Landsat 7 (1999-2003-05)
// Window: Aug 1 - Nov 25 (dayOfYear 213-329) -> solid ~3-4% NaN!
// New filename: gangotri_2000_clean (avoids Drive overwrite bug)
// ============================================================

var aoi = ee.Geometry.Rectangle([78.85, 30.70, 79.35, 31.05]);

function prepL57(image) {
  var qa = image.select('QA_PIXEL');
  var mask = qa.bitwiseAnd(1 << 3).eq(0)  // no cloud
    .and(qa.bitwiseAnd(1 << 4).eq(0));     // no cloud shadow
  return image.select(['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'])
    .multiply(0.0000275).add(-0.2)
    .clamp(0, 1)
    .rename(['blue', 'green', 'red', 'nir', 'swir1', 'swir2'])
    .updateMask(mask);
}

var l5 = ee.ImageCollection('LANDSAT/LT05/C02/T1_L2')
  .filterBounds(aoi)
  .filterDate('1997-08-01', '2003-11-25')
  .filter(ee.Filter.dayOfYear(213, 329))
  .map(prepL57);

var l7 = ee.ImageCollection('LANDSAT/LE07/C02/T1_L2')
  .filterBounds(aoi)
  .filterDate('1999-08-01', '2003-05-01') // strictly before SLC failure!
  .filter(ee.Filter.dayOfYear(213, 329))
  .map(prepL57);

var merged = l5.merge(l7);
print('L5 scenes:', l5.size());
print('L7 (pre-SLC-off) scenes:', l7.size());
print('Total scenes merged:', merged.size());

var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
var elev = demCol.mosaic().setDefaultProjection(demCol.first().projection()).rename('elev').clip(aoi);
var slope = ee.Terrain.slope(elev).rename('slope').clip(aoi);

var img = merged.median().addBands(elev).addBands(slope).toFloat().clip(aoi);

Map.centerObject(aoi, 11);
Map.addLayer(img, {bands: ['red', 'green', 'blue'], min: 0, max: 0.8}, 'gangotri_2000_clean');

Export.image.toDrive({
  image: img,
  description: 'gangotri_2000_clean',
  folder: 'glaciermonitor_exports',
  fileNamePrefix: 'gangotri_2000_clean',
  region: aoi,
  scale: 30,
  crs: 'EPSG:32644',
  maxPixels: 1e9
});
