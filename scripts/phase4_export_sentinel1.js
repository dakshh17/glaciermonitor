// ============================================================
// PHASE 4 (Radar): Sentinel-1 SAR Backscatter (VV, VH) Export
// Note: Early 2015 S1 had sparse dual-pol (VV+VH) coverage over
//       Uttarakhand, so we check 2015 and use 2016/2020/2025
//       post-monsoon (Aug 20 - Oct 31) as clean VV+VH exports.
// Output bands: VV, VH (in dB) | 30 m | EPSG:32644
// ============================================================

var aoi = ee.Geometry.Rectangle([78.85, 30.70, 79.35, 31.05]);
var jobs = [
  {year: 2015, start: '2015-08-20', end: '2015-10-31'},
  {year: 2016, start: '2016-08-20', end: '2016-10-31'},
  {year: 2020, start: '2020-08-20', end: '2020-10-31'},
  {year: 2025, start: '2025-08-20', end: '2025-10-31'}
];

Map.centerObject(aoi, 11);

jobs.forEach(function(job) {
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterBounds(aoi)
    .filterDate(job.start, job.end)
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .select(['VV', 'VH']);

  var count = s1.size();
  print('Sentinel-1 ' + job.year + ' (VV+VH) scenes:', count);

  // Only queue export if at least 1 scene exists (avoids Error code 3)
  count.evaluate(function(n) {
    if (!n || n === 0) {
      print('SKIPPING gangotri_s1_' + job.year + ' (0 VV+VH scenes found)');
      return;
    }

    var composite = s1.median().toFloat().clip(aoi);
    var name = 'gangotri_s1_' + job.year;

    Map.addLayer(
      composite,
      {bands: ['VV'], min: -20, max: 0},
      name + ' (VV)',
      job.year === 2025
    );

    Export.image.toDrive({
      image: composite,
      description: name,
      folder: 'glaciermonitor_exports',
      fileNamePrefix: name,
      region: aoi,
      scale: 30,
      crs: 'EPSG:32644',
      maxPixels: 1e9
    });
  });
});
