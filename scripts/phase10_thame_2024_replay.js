// ============================================================
// PHASE 10 BONUS: 2nd Real Himalayan GLOF Replay!
// Thame / Ngole Cho (Thyanbo) cascading GLOF, Aug 16, 2024 (Nepal)
// ICIMOD IDs: GL086573E27827N, GL086569E27826N, GL086570E27823N
// Tests our EXACT same S1 VV<-16 dB + rel_orbit + S2 NDWI>0.2 rule
// WITHOUT retuning thresholds!
// ============================================================

var aoi = ee.Geometry.Point([86.571, 27.826]).buffer(900).bounds();
var aoiArea = aoi.area(10);

var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(aoi).select('DEM');
var elev = demCol.mosaic().setDefaultProjection(demCol.first().projection());
var flat = ee.Terrain.slope(elev).lt(12);
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');

// Visual check: Before vs After Aug 16, 2024
var s2Pre = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate('2024-07-01', '2024-08-15')
  .linkCollection(cs, ['cs_cdf'])
  .map(function(i) { return i.updateMask(i.select('cs_cdf').gte(0.6)); }).median().clip(aoi);
var s2Post = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate('2024-08-17', '2024-10-31')
  .linkCollection(cs, ['cs_cdf'])
  .map(function(i) { return i.updateMask(i.select('cs_cdf').gte(0.6)); }).median().clip(aoi);

Map.setCenter(86.571, 27.826, 15);
Map.addLayer(s2Pre,  {bands: ['B4','B3','B2'], min: 0, max: 3500}, 'S2 PRE (Jul-Aug 15, 2024)');
Map.addLayer(s2Post, {bands: ['B4','B3','B2'], min: 0, max: 3500}, 'S2 POST (Aug 17-Oct 2024)');
Map.addLayer(aoi, {color: 'yellow'}, 'Ngole Cho Complex AOI', false);

// S2 NDWI > 0.2 time series (2023-2024)
var s2Feats = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate('2023-05-01', '2024-11-30')
  .linkCollection(cs, ['cs_cdf'])
  .map(function(img) {
    var clear = img.select('cs_cdf').gte(0.6);
    var cf = ee.Image.pixelArea().updateMask(clear).reduceRegion({
      reducer: ee.Reducer.sum(), geometry: aoi, scale: 20, maxPixels: 1e6
    }).getNumber('area').divide(aoiArea);
    var water = img.normalizedDifference(['B3','B8']).gt(0.2).and(flat).and(clear);
    var ha = ee.Image.pixelArea().updateMask(water).reduceRegion({
      reducer: ee.Reducer.sum(), geometry: aoi, scale: 10, maxPixels: 1e6
    }).getNumber('area').divide(10000);
    return ee.Feature(null, {
      date: img.date().format('YYYY-MM-dd'),
      sensor: 'S2_NDWI',
      area_ha: ha,
      clear_frac: cf,
      pass_dir: 'OPTICAL',
      rel_orbit: -1
    });
  });

// S1 VV < -16 dB + exact rel_orbit (2023-2024)
var s1Feats = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi).filterDate('2023-05-01', '2024-11-30')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .map(function(img) {
    var water = img.select('VV').lt(-16).and(flat);
    var ha = ee.Image.pixelArea().updateMask(water).reduceRegion({
      reducer: ee.Reducer.sum(), geometry: aoi, scale: 10, maxPixels: 1e6
    }).getNumber('area').divide(10000);
    var cf = ee.Image.pixelArea().updateMask(img.select('VV').mask()).reduceRegion({
      reducer: ee.Reducer.sum(), geometry: aoi, scale: 20, maxPixels: 1e6
    }).getNumber('area').divide(aoiArea);
    return ee.Feature(null, {
      date: img.date().format('YYYY-MM-dd'),
      sensor: 'S1_VV16',
      area_ha: ha,
      clear_frac: cf,
      pass_dir: img.get('orbitProperties_pass'),
      rel_orbit: img.get('relativeOrbitNumber_start')
    });
  });

var merged = s2Feats.merge(s1Feats);
print('Thame / Ngole Cho rows:', merged.size());

Export.table.toDrive({
  collection: merged,
  description: 'thame_ngole_cho_2024',
  folder: 'glaciermonitor_lakes',
  fileNamePrefix: 'thame_ngole_cho_2024',
  fileFormat: 'CSV',
  selectors: ['date', 'sensor', 'area_ha', 'clear_frac', 'pass_dir', 'rel_orbit']
});
