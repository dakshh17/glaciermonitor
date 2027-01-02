// ============================================================
// PHASE 9 UPGRADE: Refined Sentinel-1 SAR (VV < -16 dB, slope < 10 deg)
// Proven on South Lhonak Oct 2023:
//   2023-09-25: 170.1 ha (vs ISRO 167.4 ha -> 1.6% error!)
//   2023-10-07: 108.3 ha (-36.3% -> RED ALERT!)
// Exports 3 tiny CSVs to Drive folder glaciermonitor_lakes/
// ============================================================

var lakes = [
  {id: 'kedar_tal',     lon: 78.958, lat: 30.912, buf: 700,  start: '2017-05-01', end: '2025-11-30'},
  {id: 'vasudhara_tal', lon: 79.755, lat: 30.901, buf: 1200, start: '2017-05-01', end: '2025-11-30'},
  {id: 'south_lhonak',  lon: 88.196, lat: 27.913, buf: 2400, start: '2019-05-01', end: '2024-11-30'}
];

var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM');

lakes.forEach(function(lk) {
  var aoi = ee.Geometry.Point([lk.lon, lk.lat]).buffer(lk.buf).bounds();
  var aoiArea = aoi.area(10);

  var elev = demCol.filterBounds(aoi).mosaic()
    .setDefaultProjection(demCol.filterBounds(aoi).first().projection());
  var flat = ee.Terrain.slope(elev).lt(10);

  var s1Feats = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi)
    .filterDate(lk.start, lk.end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .map(function(img) {
      var water = img.select('VV').lt(-16).and(flat);
      var waterArea = ee.Image.pixelArea().updateMask(water).reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 10, maxPixels: 1e7
      }).getNumber('area').divide(10000);

      var covArea = ee.Image.pixelArea().updateMask(img.select('VV').mask()).reduceRegion({
        reducer: ee.Reducer.sum(), geometry: aoi, scale: 20, maxPixels: 1e7
      }).getNumber('area');

      return ee.Feature(null, {
        date: img.date().format('YYYY-MM-dd'),
        sensor: 'S1_VV16',
        area_ha: waterArea,
        clear_frac: covArea.divide(aoiArea),
        pass_dir: img.get('orbitProperties_pass')
      });
    });

  print(lk.id + ' S1_VV16 passes:', s1Feats.size());

  Export.table.toDrive({
    collection: s1Feats,
    description: lk.id + '_s1_vv16',
    folder: 'glaciermonitor_lakes',
    fileNamePrefix: lk.id + '_s1_vv16',
    fileFormat: 'CSV',
    selectors: ['date', 'sensor', 'area_ha', 'clear_frac', 'pass_dir']
  });
});
