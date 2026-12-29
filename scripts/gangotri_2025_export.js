// ============================================================
// PHASE 2: Gangotri Basin Sentinel-2 + DEM Starter Script
// ============================================================

// 1. Define the Area of Interest (AOI): [west, south, east, north]
var aoi = ee.Geometry.Rectangle([78.85, 30.70, 79.35, 31.05]);

// 2. Load Cloud Score+ (used to automatically detect clouds & shadows)
var cs = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');

// 3. Load Sentinel-2 surface reflectance images for post-monsoon 2025
var s2Collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate('2025-08-20', '2025-10-31')
  .linkCollection(cs, ['cs_cdf'])
  .map(function(image) {
    // Keep only pixels that are mostly cloud-free (score >= 0.6)
    return image.updateMask(image.select('cs_cdf').gte(0.6));
  });

// Print how many satellite scenes were found (check the Console tab!)
print('Sentinel-2 scenes found:', s2Collection.size());

// 4. Take the median value of each pixel across all clear scenes
var img = s2Collection.median().clip(aoi);

// 5. Load Copernicus 30m DEM (elevation map) and calculate slope
var demCollection = ee.ImageCollection('COPERNICUS/DEM/GLO30')
  .filterBounds(aoi)
  .select('DEM');

var elev = demCollection.mosaic()
  .setDefaultProjection(demCollection.first().projection())
  .rename('elev');

var slope = ee.Terrain.slope(elev).rename('slope');

// 6. Compute simple spectral indices
var ndsi = img.normalizedDifference(['B3', 'B11']).rename('NDSI');
var ndwi = img.normalizedDifference(['B3', 'B8']).rename('NDWI');

// Initial threshold rules (visual starting point only — not final!)
var iceMask = ndsi.gt(0.4);
var waterMask = ndwi.gt(0.2).and(slope.lt(10)).and(elev.gt(3500));

// 7. Display layers on the interactive map
Map.centerObject(aoi, 11);
Map.addLayer(aoi, {color: 'yellow'}, 'Study Area (AOI)', false);
Map.addLayer(img, {bands: ['B4', 'B3', 'B2'], min: 0, max: 8000}, 'True colour');
Map.addLayer(img, {bands: ['B11', 'B8', 'B4'], min: 0, max: 6000}, 'False colour (SWIR-NIR-Red)', false);
Map.addLayer(iceMask.selfMask(), {palette: ['00ffff']}, 'Snow and ice (NDSI > 0.4)');
Map.addLayer(waterMask.selfMask(), {palette: ['0000ff']}, 'Possible water (NDWI > 0.2)');

// 8. Build the final 8-band image for export
//    Band order: B2(Blue), B3(Green), B4(Red), B8(NIR), B11(SWIR1), B12(SWIR2), elev, slope
var exportImg = img.select(['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
  .addBands(elev.clip(aoi))
  .addBands(slope.clip(aoi))
  .toFloat();

print('Export band order:', exportImg.bandNames());
print('AOI area (sq km):', aoi.area().divide(1e6));

// 9. Queue the export to Google Drive
Export.image.toDrive({
  image: exportImg,
  description: 'gangotri_2025',
  folder: 'glaciermonitor_exports',
  fileNamePrefix: 'gangotri_2025',
  region: aoi,
  scale: 30,
  crs: 'EPSG:32644',
  maxPixels: 1e9
});
