// ============================================================
// PHASE 9 (Step 9.2): Multi-Sensor Glacial Lake Time Series
// Exports 1 clean CSV per lake to Drive folder glaciermonitor_lakes/:
//   date, sensor (S2 / S1 / GPM), area_ha, clear_frac, rain_mm
// IMPORTANT: Run phase9_verify_lakes.js FIRST and adjust lon/lat if needed!
// ============================================================

var lakes = [
  {id: 'kedar_tal',     lon: 78.958, lat: 30.912, buf: 700,  start: '2017-05-01', end: '2025-11-30'},
  {id: 'vasudhara_tal', lon: 79.755, lat: 30.901, buf: 1200, start: '2017-05-01', end: '2025-11-30'},
  {id: 'south_lhonak',  lon: 88.196, lat: 27.913, buf: 2400, start: '2019-05-01', end: '2024-11-30'}
];

var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM');

lakes.forEach(function(lk) {
  var aoi = ee.Geometry.Point([lk.lon, lk.lat]).buffer(lk.buf).bounds();
  var aoiArea = aoi.area(10);

  var elev = demCol.filterBounds(aoi).mosaic()
    .setDefaultProjection(demCol.filterBounds(aoi).first().projection());
  var slope = ee.Terrain.slope(elev);
  var flatMask = slope.lt(12);

  // --- 1. Sentinel-2 Optical (NDWI > 0.2 on flat terrain, 10 m) ---
  var s2Feats = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(lk.start, lk.end)
    .linkCollection(cs, ['cs_cdf'])
    .map(function(img) {
      var clear = img.select('cs_cdf').gte(0.6);
      var clearArea = ee.Image.pixelArea().updateMask(clear).reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 20, maxPixels: 1e7
      }).getNumber('area');
      var clearFrac = clearArea.divide(aoiArea);

      var ndwi = img.normalizedDifference(['B3', 'B8']);
      var water = ndwi.gt(0.2).and(flatMask).and(clear);
      var waterArea = ee.Image.pixelArea().updateMask(water).reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 10, maxPixels: 1e7
      }).getNumber('area').divide(10000); // m2 -> hectares

      return ee.Feature(null, {
        date: img.date().format('YYYY-MM-dd'),
        sensor: 'S2',
        area_ha: waterArea,
        clear_frac: clearFrac,
        rain_mm: -1
      });
    });

  // --- 2. Sentinel-1 SAR Radar Fallback (VV < -14 dB on flat terrain, 10 m) ---
  var s1Feats = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi)
    .filterDate(lk.start, lk.end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .map(function(img) {
      var water = img.select('VV').lt(-14).and(flatMask);
      var waterArea = ee.Image.pixelArea().updateMask(water).reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 10, maxPixels: 1e7
      }).getNumber('area').divide(10000);

      // Coverage check (avoid half-swath edge scenes)
      var covArea = ee.Image.pixelArea().updateMask(img.select('VV').mask()).reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 20, maxPixels: 1e7
      }).getNumber('area');
      var covFrac = covArea.divide(aoiArea);

      return ee.Feature(null, {
        date: img.date().format('YYYY-MM-dd'),
        sensor: 'S1',
        area_ha: waterArea,
        clear_frac: covFrac,
        rain_mm: -1
      });
    });

  // --- 3. GPM IMERG Daily Rainfall (aggregated daily -> super fast!) ---
  var rainStart = ee.Date((lk.id === 'south_lhonak') ? '2023-08-01' : '2025-05-01');
  var rainEnd   = ee.Date((lk.id === 'south_lhonak') ? '2023-11-15' : '2025-11-15');
  var nDays = rainEnd.difference(rainStart, 'day').subtract(1);
  var imergCol = ee.ImageCollection('NASA/GPM_L3/IMERG_V07')
    .filterDate(rainStart, rainEnd)
    .select('precipitation');

  var rainFeats = ee.FeatureCollection(
    ee.List.sequence(0, nDays).map(function(d) {
      var d0 = rainStart.advance(d, 'day');
      var d1 = d0.advance(1, 'day');
      var dailySum = imergCol.filterDate(d0, d1).sum().multiply(0.5); // 30-min mm/hr * 0.5 -> mm/day
      var mm = dailySum.reduceRegion({
        reducer: ee.Reducer.mean(), geometry: aoi.buffer(5000), scale: 11132, maxPixels: 1e6
      }).get('precipitation');
      return ee.Feature(null, {
        date: d0.format('YYYY-MM-dd'),
        sensor: 'GPM',
        area_ha: -1,
        clear_frac: 1,
        rain_mm: ee.Algorithms.If(mm, mm, 0)
      });
    })
  );

  var merged = s2Feats.merge(s1Feats).merge(rainFeats);
  print(lk.id + ' rows (S2 + S1 + GPM):', merged.size());

  Export.table.toDrive({
    collection: merged,
    description: lk.id + '_timeseries',
    folder: 'glaciermonitor_lakes',
    fileNamePrefix: lk.id + '_timeseries',
    fileFormat: 'CSV',
    selectors: ['date', 'sensor', 'area_ha', 'clear_frac', 'rain_mm']
  });
});
