// ============================================================
// PHASE 9 (Step 9.1): Visually Verify Exact Lake Locations
// Run this FIRST in GEE Code Editor and check each lake by eye!
// ============================================================

var lakes = [
  {name: 'Kedar Tal (Uttarakhand)',     lon: 78.958, lat: 30.912, buf: 1200, start: '2025-08-20', end: '2025-10-31'},
  {name: 'Vasudhara Tal (Chamoli)',     lon: 79.755, lat: 30.901, buf: 1500, start: '2025-08-20', end: '2025-10-31'},
  {name: 'South Lhonak Lake (Sikkim)',  lon: 88.196, lat: 27.913, buf: 2400, start: '2023-08-20', end: '2023-10-01'}
];

var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM');

lakes.forEach(function(lk) {
  var pt = ee.Geometry.Point([lk.lon, lk.lat]);
  var aoi = pt.buffer(lk.buf).bounds();

  var img = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi)
    .filterDate(lk.start, lk.end)
    .linkCollection(cs, ['cs_cdf'])
    .map(function(i) { return i.updateMask(i.select('cs_cdf').gte(0.6)); })
    .median()
    .clip(aoi);

  var elev = demCol.filterBounds(aoi).mosaic()
    .setDefaultProjection(demCol.filterBounds(aoi).first().projection());
  var slope = ee.Terrain.slope(elev);

  var ndwi = img.normalizedDifference(['B3', 'B8']);
  var water = ndwi.gt(0.2).and(slope.lt(12)).selfMask();

  Map.addLayer(img, {bands: ['B4', 'B3', 'B2'], min: 0, max: 4000}, lk.name + ' (True colour)');
  Map.addLayer(water, {palette: ['00bfff']}, lk.name + ' (NDWI water)');
  Map.addLayer(aoi, {color: 'yellow'}, lk.name + ' (AOI box)', false);
  Map.addLayer(pt, {color: 'red'}, lk.name + ' (center dot)');
});

// Start centered on South Lhonak (toggle Layers to inspect the other two!)
Map.setCenter(88.196, 27.913, 14);
print('CHECK ALL 3 LAKES:');
print('1) Kedar Tal:     Map.setCenter(78.958, 30.912, 14)');
print('2) Vasudhara Tal: Map.setCenter(79.755, 30.901, 14)');
print('3) South Lhonak:  Map.setCenter(88.196, 27.913, 14)');
print('If the blue lake is NOT inside the yellow box, click Inspector, read exact lon/lat, and update Phase 9.2!');
