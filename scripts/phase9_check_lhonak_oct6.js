// ============================================================
// PHASE 9 DIAGNOSTIC: South Lhonak BEFORE vs AFTER Oct 4, 2023
// Compares True Colour, NDWI>0.2, and S1 VV<-16 on Sep 14 vs Oct 6!
// ============================================================

var aoi = ee.Geometry.Point([88.196, 27.913]).buffer(2400).bounds();

var s2Before = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate('2023-09-13', '2023-09-17').first().clip(aoi);
var s2After  = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate('2023-10-05', '2023-10-08').first().clip(aoi);

var s1Before = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi).filterDate('2023-09-24', '2023-09-30')
  .filter(ee.Filter.eq('instrumentMode', 'IW')).first().clip(aoi);
var s1After  = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi).filterDate('2023-10-06', '2023-10-12')
  .filter(ee.Filter.eq('instrumentMode', 'IW')).first().clip(aoi);

Map.setCenter(88.196, 27.913, 14);
Map.addLayer(s2Before, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3500}, 'S2 BEFORE (Sep 2023)');
Map.addLayer(s2After,  {bands: ['B4', 'B3', 'B2'], min: 0, max: 3500}, 'S2 AFTER (Oct 2023)');
Map.addLayer(s2After.normalizedDifference(['B3', 'B8']).gt(0.2).selfMask(), {palette: ['00bfff']}, 'S2 AFTER NDWI>0.2', false);
Map.addLayer(s1Before.select('VV').lt(-16).selfMask(), {palette: ['00ff00']}, 'S1 BEFORE VV<-16', false);
Map.addLayer(s1After.select('VV').lt(-16).selfMask(),  {palette: ['ff0000']}, 'S1 AFTER VV<-16', false);

var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
var dem = demCol.mosaic().setDefaultProjection(demCol.first().projection());
var flat = ee.Terrain.slope(dem).lt(10);

function areaHa(mask) {
  return ee.Image.pixelArea().updateMask(mask).reduceRegion({
    reducer: ee.Reducer.sum(), geometry: aoi, scale: 10, maxPixels: 1e7
  }).getNumber('area').divide(10000);
}

print('S2 BEFORE date:', s2Before.date().format('YYYY-MM-dd'),
      '| NDWI>0.2 (ha):', areaHa(s2Before.normalizedDifference(['B3','B8']).gt(0.2).and(flat)));
print('S2 AFTER  date:', s2After.date().format('YYYY-MM-dd'),
      '| NDWI>0.2 (ha):', areaHa(s2After.normalizedDifference(['B3','B8']).gt(0.2).and(flat)));
print('S2 AFTER  MNDWI>0.2 (ha):', areaHa(s2After.normalizedDifference(['B3','B11']).gt(0.2).and(flat)));
print('S1 BEFORE date:', s1Before.date().format('YYYY-MM-dd'),
      '| VV<-16 (ha):', areaHa(s1Before.select('VV').lt(-16).and(flat)));
print('S1 AFTER  date:', s1After.date().format('YYYY-MM-dd'),
      '| VV<-16 (ha):', areaHa(s1After.select('VV').lt(-16).and(flat)));
print('S1 BEFORE | VV<-18 (ha):', areaHa(s1Before.select('VV').lt(-18).and(flat)));
print('S1 AFTER  | VV<-18 (ha):', areaHa(s1After.select('VV').lt(-18).and(flat)));
