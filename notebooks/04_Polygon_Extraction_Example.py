# Databricks notebook source
# MAGIC %md
# MAGIC # Tree Polygon Extraction from LiDAR Point Clouds
# MAGIC
# MAGIC This notebook demonstrates how to extract 2D geometric polygons from tree instance segmentation results.
# MAGIC
# MAGIC ## Features
# MAGIC - Multiple extraction methods (alpha shapes, convex hull, concave hull, circle fit)
# MAGIC - CRS transformation support
# MAGIC - Export to multiple GIS formats (GeoJSON, Shapefile, GeoPackage, CSV)
# MAGIC - Polygon metrics calculation
# MAGIC - Integration with inference pipeline
# MAGIC
# MAGIC ## Prerequisites
# MAGIC - Completed setup from `01_Setup_Environment`
# MAGIC - Inference results from `03_Inference`
# MAGIC - GIS dependencies installed (shapely, geopandas, pyproj)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install GIS Dependencies

# COMMAND ----------

# Install GIS libraries if not already installed
%pip install shapely>=2.0.0 geopandas>=0.13.0 pyproj>=3.5.0 fiona>=1.9.0

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Import Libraries

# COMMAND ----------

import sys
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, '/Workspace/lidar_d_panoptic_segmentation')

from lidar_d_panoptic_segmentation.inference.polygon_extraction import (
    TreePolygonExtractor,
    GISExporter,
    extract_tree_polygons
)
from lidar_d_panoptic_segmentation.inference.databricks_inference import DatabricksInferencePipeline
from lidar_d_panoptic_segmentation.utils.databricks_paths import path_manager

import logging
logging.basicConfig(level=logging.INFO)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Example 1: Standalone Polygon Extraction
# MAGIC
# MAGIC Extract polygons from existing segmentation results

# COMMAND ----------

# Load example segmentation results (replace with your actual file)
# This assumes you have run inference and have a labeled point cloud
from plyfile import PlyData

# Example input file path from Unity Catalog volume
input_file = "/Volumes/panoptic_segmentation/datasets/results/plot1_predicted.ply"

# Load point cloud with instance labels
ply = PlyData.read(input_file)
vertex = ply['vertex']

points = np.column_stack([vertex['x'], vertex['y'], vertex['z']])
instance_labels = np.array(vertex['instance'])

print(f"Loaded {len(points)} points")
print(f"Found {len(np.unique(instance_labels)) - 1} tree instances")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Extract Polygons Using Different Methods

# COMMAND ----------

# Method 1: Alpha Shapes (recommended for detailed boundaries)
print("Extracting polygons using alpha shapes...")
polygons_alpha = extract_tree_polygons(
    points=points,
    instance_labels=instance_labels,
    method='alpha_shape',
    alpha=2.0,
    simplify_tolerance=0.1,
    crs='EPSG:32633',  # UTM Zone 33N (adjust for your data)
    output_path='/Volumes/panoptic_segmentation/datasets/results/polygons/plot1_alpha.geojson',
    output_format='geojson'
)

print(f"Extracted {len(polygons_alpha)} polygons")
print(f"Total crown area: {sum(p['area'] for p in polygons_alpha):.2f} m²")

# COMMAND ----------

# Method 2: Convex Hull (simple, fast)
print("\nExtracting polygons using convex hull...")
polygons_convex = extract_tree_polygons(
    points=points,
    instance_labels=instance_labels,
    method='convex_hull',
    crs='EPSG:32633',
    output_path='/Volumes/panoptic_segmentation/datasets/results/polygons/plot1_convex.geojson',
    output_format='geojson'
)

print(f"Extracted {len(polygons_convex)} polygons")

# COMMAND ----------

# Method 3: Circle Fit (for circular crown approximation)
print("\nExtracting polygons using circle fit...")
polygons_circle = extract_tree_polygons(
    points=points,
    instance_labels=instance_labels,
    method='circle',
    num_circle_points=32,
    crs='EPSG:32633',
    output_path='/Volumes/panoptic_segmentation/datasets/results/polygons/plot1_circle.geojson',
    output_format='geojson'
)

print(f"Extracted {len(polygons_circle)} polygons")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Examine Polygon Attributes

# COMMAND ----------

# Display attributes for first polygon
if polygons_alpha:
    first_polygon = polygons_alpha[0]
    print("Polygon attributes:")
    for key, value in first_polygon.items():
        if key != 'geometry':
            print(f"  {key}: {value}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. CRS Transformation

# COMMAND ----------

# Transform polygons to different CRS (e.g., WGS84 for web mapping)
from lidar_d_panoptic_segmentation.inference.polygon_extraction import TreePolygonExtractor

extractor = TreePolygonExtractor(crs='EPSG:32633')

# Transform to WGS84 (lat/lon)
polygons_wgs84 = extractor.transform_crs(
    polygons_alpha,
    target_crs='EPSG:4326'
)

# Export in WGS84
GISExporter.to_geojson(
    polygons_wgs84,
    '/Volumes/panoptic_segmentation/datasets/results/polygons/plot1_wgs84.geojson',
    crs='EPSG:4326'
)

print("Transformed to WGS84 and saved")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Export to Different Formats

# COMMAND ----------

# Export to Shapefile
GISExporter.to_shapefile(
    polygons_alpha,
    '/Volumes/panoptic_segmentation/datasets/results/polygons/plot1.shp',
    crs='EPSG:32633'
)
print("Exported to Shapefile")

# Export to GeoPackage
GISExporter.to_geopackage(
    polygons_alpha,
    '/Volumes/panoptic_segmentation/datasets/results/polygons/plot1.gpkg',
    crs='EPSG:32633'
)
print("Exported to GeoPackage")

# Export to CSV with WKT
GISExporter.to_csv(
    polygons_alpha,
    '/Volumes/panoptic_segmentation/datasets/results/polygons/plot1.csv',
    crs='EPSG:32633'
)
print("Exported to CSV")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Example 2: Integrated Inference with Polygon Extraction

# COMMAND ----------

# Create widgets for configuration
dbutils.widgets.text("model_name", "panoptic_segmentation.models.PointGroup-PAPER", "Model Name")
dbutils.widgets.text("input_file", "/Volumes/panoptic_segmentation/datasets/point_clouds/plot2.las", "Input File")
dbutils.widgets.dropdown("polygon_method", "alpha_shape", ["alpha_shape", "convex_hull", "concave_hull", "circle"], "Polygon Method")
dbutils.widgets.text("crs", "EPSG:32633", "CRS")
dbutils.widgets.dropdown("output_format", "geojson", ["geojson", "shapefile", "geopackage", "csv"], "Output Format")

# COMMAND ----------

# Load inference pipeline
model_name = dbutils.widgets.get("model_name")
pipeline = DatabricksInferencePipeline(
    model_name=model_name,
    model_version="latest",
    device="cuda"
)

# COMMAND ----------

# Run inference with polygon extraction enabled
input_file = dbutils.widgets.get("input_file")
polygon_method = dbutils.widgets.get("polygon_method")
crs = dbutils.widgets.get("crs")
output_format = dbutils.widgets.get("output_format")

output_file = "/Volumes/panoptic_segmentation/datasets/results/plot2_predicted.las"

result = pipeline.process_file(
    input_path=input_file,
    output_path=output_file,
    extract_polygons=True,
    polygon_method=polygon_method,
    polygon_crs=crs,
    polygon_output_format=output_format
)

print("\nInference Results:")
print(f"  Status: {result['status']}")
print(f"  Points: {result['num_points']}")
print(f"  Instances: {result['num_instances']}")
print(f"  Polygons: {result.get('num_polygons', 0)}")
print(f"  Total Area: {result.get('total_area', 0):.2f} m²")
print(f"  Polygon File: {result.get('polygon_file', 'N/A')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Example 3: Batch Processing with Spark

# COMMAND ----------

# Process multiple files with polygon extraction
input_volume = "/Volumes/panoptic_segmentation/datasets/point_clouds/batch"
output_table = "panoptic_segmentation.datasets.inference_results_with_polygons"

pipeline.process_batch_spark(
    input_volume_path=input_volume,
    output_delta_table=output_table,
    file_pattern="*.las",
    extract_polygons=True,
    polygon_method="alpha_shape",
    polygon_crs="EPSG:32633",
    polygon_output_format="geojson"
)

print(f"Batch processing complete. Results saved to {output_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Query Results from Delta Lake

# COMMAND ----------

# Query results table
results_df = spark.table("panoptic_segmentation.datasets.inference_results_with_polygons")

display(results_df.select(
    "input_file",
    "num_instances",
    "num_polygons",
    "total_area",
    "status"
))

# COMMAND ----------

# Calculate summary statistics
summary = results_df.selectExpr(
    "count(*) as total_files",
    "sum(num_instances) as total_instances",
    "sum(num_polygons) as total_polygons",
    "sum(total_area) as total_crown_area_m2",
    "avg(total_area / num_polygons) as avg_crown_area_m2"
).collect()[0]

print("\nBatch Processing Summary:")
print(f"  Total files processed: {summary['total_files']}")
print(f"  Total instances: {summary['total_instances']}")
print(f"  Total polygons: {summary['total_polygons']}")
print(f"  Total crown area: {summary['total_crown_area_m2']:.2f} m²")
print(f"  Average crown area: {summary['avg_crown_area_m2']:.2f} m²")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Visualization (Optional)

# COMMAND ----------

# Visualize polygons using matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import shape

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

methods = [
    ('Alpha Shape', polygons_alpha),
    ('Convex Hull', polygons_convex),
    ('Circle Fit', polygons_circle)
]

for ax, (method_name, polygons) in zip(axes, methods):
    ax.set_title(f'{method_name} ({len(polygons)} trees)')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_aspect('equal')

    # Plot each polygon
    for i, poly_dict in enumerate(polygons[:50]):  # Limit to 50 for visualization
        geom = shape(poly_dict['geometry'])
        if geom.is_valid:
            # Get exterior coordinates
            x, y = geom.exterior.xy
            patch = MplPolygon(
                list(zip(x, y)),
                fill=True,
                alpha=0.3,
                edgecolor='blue',
                facecolor='green'
            )
            ax.add_patch(patch)

    ax.autoscale_view()

plt.tight_layout()
display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Advanced Usage: Custom Polygon Extraction

# COMMAND ----------

# Create custom extractor with specific parameters
custom_extractor = TreePolygonExtractor(
    method='alpha_shape',
    alpha=1.5,  # Lower alpha = more detailed boundary
    simplify_tolerance=0.05,  # Lower tolerance = more vertices
    min_points=10,  # Require at least 10 points per instance
    crs='EPSG:32633'
)

# Extract polygons for each instance manually
custom_polygons = []
for instance_id in np.unique(instance_labels):
    if instance_id == 0:  # Skip background
        continue

    # Get points for this instance
    instance_mask = instance_labels == instance_id
    instance_points = points[instance_mask]

    # Extract polygon
    poly_dict = custom_extractor.extract_polygon(
        points=instance_points,
        instance_id=int(instance_id),
        attributes={
            'num_points': len(instance_points),
            'source_file': 'plot1_predicted.ply'
        }
    )

    if poly_dict:
        custom_polygons.append(poly_dict)

print(f"Extracted {len(custom_polygons)} custom polygons")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC This notebook demonstrated:
# MAGIC
# MAGIC 1. ✅ Standalone polygon extraction from segmented point clouds
# MAGIC 2. ✅ Multiple extraction methods (alpha shapes, convex hull, circle fit)
# MAGIC 3. ✅ CRS transformation between coordinate systems
# MAGIC 4. ✅ Export to various GIS formats (GeoJSON, Shapefile, GeoPackage, CSV)
# MAGIC 5. ✅ Integration with inference pipeline for automated processing
# MAGIC 6. ✅ Batch processing with Spark and Delta Lake
# MAGIC 7. ✅ Polygon metrics and visualization
# MAGIC 8. ✅ Custom polygon extraction with specific parameters
# MAGIC
# MAGIC ## Next Steps
# MAGIC
# MAGIC - Use polygons for forest inventory analysis
# MAGIC - Integrate with ArcGIS/QGIS for spatial analysis
# MAGIC - Calculate stand-level metrics from polygon attributes
# MAGIC - Visualize results on web maps using WGS84 exports
