// NBS-CarbonSim: inputs for InVEST Nutrient Delivery Ratio, Kristianstad core (+5 km margin).
// Paste into the Earth Engine Code Editor and run; then start the three tasks in the Tasks tab.
// Outputs go to Google Drive folder NBS_CarbonSim, in SWEREF 99 TM (EPSG:3006).
//
// 1. DEM: Copernicus GLO-30 (30 m).
// 2. Runoff proxy: mean annual precipitation 2015-2024, ERA5-Land monthly (mm per year), on the same 30 m grid.
// 3. Watersheds: HydroSHEDS HydroBASINS level 12 intersecting the area.
//    (Better, if you can download it: SMHI SVAR "delavrinningsområden" for the same area.)

var region = ee.Geometry.Rectangle([13.9115, 55.8062, 14.3489, 56.1464]);
var crs = 'EPSG:3006';

var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').filterBounds(region)
  .mosaic().setDefaultProjection('EPSG:4326', null, 30).rename('dem');

var precip = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
  .filterDate('2015-01-01', '2025-01-01').select('total_precipitation_sum')
  .sum().divide(10).multiply(1000)          // m over 10 years -> mm per year
  .rename('precip_mm_yr');

var basins = ee.FeatureCollection('WWF/HydroSHEDS/v1/Basins/hybas_12').filterBounds(region);

Map.centerObject(region, 10);
Map.addLayer(dem.clip(region), {min: 0, max: 100}, 'DEM');
Map.addLayer(precip.clip(region), {min: 500, max: 800}, 'Precipitation');
Map.addLayer(basins, {color: 'blue'}, 'Basins');

Export.image.toDrive({image: dem.clip(region).toFloat(), description: 'K_DEM_GLO30', folder: 'NBS_CarbonSim',
  region: region, crs: crs, scale: 30, maxPixels: 1e9});
Export.image.toDrive({image: precip.clip(region).resample('bilinear').toFloat(), description: 'K_PRECIP_ERA5L_2015_2024',
  folder: 'NBS_CarbonSim', region: region, crs: crs, scale: 30, maxPixels: 1e9});
Export.table.toDrive({collection: basins, description: 'K_BASINS_HYBAS12', folder: 'NBS_CarbonSim',
  fileFormat: 'GeoJSON'});
