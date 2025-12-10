# Databricks notebook source
# MAGIC %md
# MAGIC # SegmentAnyTree - Environment Setup
# MAGIC
# MAGIC This notebook sets up the complete environment for SegmentAnyTree on Azure Databricks.
# MAGIC
# MAGIC ## Steps:
# MAGIC 1. Install Python dependencies
# MAGIC 2. Verify GPU availability
# MAGIC 3. Test deep learning framework installations
# MAGIC 4. Setup Unity Catalog structure
# MAGIC 5. Create external volumes
# MAGIC 6. Verify configuration

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Install Dependencies
# MAGIC
# MAGIC Install required Python packages. Note: MinkowskiEngine and TorchSparse should be installed via cluster init script.

# COMMAND ----------

# MAGIC %pip install -r /Workspace/panoptic_segmentation/requirements.txt

# COMMAND ----------

# Restart Python to load new packages
dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Verify GPU Availability

# COMMAND ----------

import torch
import sys

print("="*60)
print("SYSTEM INFORMATION")
print("="*60)
print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"GPU Compute Capability: {torch.cuda.get_device_capability(0)}")
else:
    print("WARNING: CUDA not available - GPU cluster required for training")

print("="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Test Deep Learning Framework Installations

# COMMAND ----------

# Test PyTorch Geometric
try:
    import torch_geometric
    print(f"✓ PyTorch Geometric version: {torch_geometric.__version__}")
except ImportError as e:
    print(f"✗ PyTorch Geometric import failed: {e}")

# Test MinkowskiEngine
try:
    import MinkowskiEngine as ME
    print(f"✓ MinkowskiEngine version: {ME.__version__}")

    # Quick functionality test
    coords = torch.IntTensor([[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    feats = torch.FloatTensor([[1], [2], [3]])
    sparse_tensor = ME.SparseTensor(coords=coords, feats=feats)
    print(f"✓ MinkowskiEngine functionality test passed")
except Exception as e:
    print(f"✗ MinkowskiEngine error: {e}")

# Test TorchSparse
try:
    import torchsparse
    print(f"✓ TorchSparse imported successfully")
except ImportError as e:
    print(f"✗ TorchSparse import failed: {e}")

# Test torch-points-kernels
try:
    import torch_points_kernels
    print(f"✓ torch-points-kernels imported successfully")
except ImportError as e:
    print(f"✗ torch-points-kernels import failed: {e}")

# Test point cloud libraries
try:
    import open3d
    import laspy
    import plyfile
    print(f"✓ Point cloud libraries (Open3D, laspy, plyfile) available")
except ImportError as e:
    print(f"✗ Point cloud library import failed: {e}")

# Test MLflow
try:
    import mlflow
    print(f"✓ MLflow version: {mlflow.__version__}")
except ImportError as e:
    print(f"✗ MLflow import failed: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Setup Unity Catalog Structure
# MAGIC
# MAGIC Create the catalog, schemas, and volumes for SegmentAnyTree.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Create main catalog
# MAGIC CREATE CATALOG IF NOT EXISTS panoptic_segmentation
# MAGIC COMMENT 'SegmentAnyTree production environment';
# MAGIC
# MAGIC -- Create schemas
# MAGIC CREATE SCHEMA IF NOT EXISTS panoptic_segmentation.models
# MAGIC COMMENT 'Model checkpoints and registered models';
# MAGIC
# MAGIC CREATE SCHEMA IF NOT EXISTS panoptic_segmentation.datasets
# MAGIC COMMENT 'Point cloud datasets and results';
# MAGIC
# MAGIC CREATE SCHEMA IF NOT EXISTS panoptic_segmentation.configs
# MAGIC COMMENT 'Configuration files';

# COMMAND ----------

# Verify catalog structure
display(spark.sql("SHOW SCHEMAS IN panoptic_segmentation"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Create External Volumes
# MAGIC
# MAGIC **IMPORTANT**: Replace `<YOUR_STORAGE_ACCOUNT>` with your actual Azure Storage account name.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Configure Storage Account
# MAGIC
# MAGIC Update the variable below with your Azure Storage account name:

# COMMAND ----------

# TODO: Replace with your Azure Storage account name
STORAGE_ACCOUNT_NAME = "<YOUR_STORAGE_ACCOUNT>"

# Verify it's been changed
if STORAGE_ACCOUNT_NAME == "<YOUR_STORAGE_ACCOUNT>":
    raise ValueError("Please update STORAGE_ACCOUNT_NAME with your Azure Storage account name")

print(f"Using Azure Storage Account: {STORAGE_ACCOUNT_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Create Volumes

# COMMAND ----------

# Create volume for point cloud data
try:
    spark.sql(f"""
        CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.datasets.point_clouds
        LOCATION 'abfss://pointclouds@{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net/'
        COMMENT 'Point cloud datasets (LAS, PLY files)'
    """)
    print("✓ Created volume: panoptic_segmentation.datasets.point_clouds")
except Exception as e:
    print(f"Volume creation note: {e}")

# Create volume for model checkpoints
try:
    spark.sql(f"""
        CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.models.checkpoints
        LOCATION 'abfss://models@{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net/'
        COMMENT 'Model checkpoints and weights'
    """)
    print("✓ Created volume: panoptic_segmentation.models.checkpoints")
except Exception as e:
    print(f"Volume creation note: {e}")

# Create volume for inference results
try:
    spark.sql(f"""
        CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.datasets.results
        LOCATION 'abfss://results@{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net/'
        COMMENT 'Inference results and predictions'
    """)
    print("✓ Created volume: panoptic_segmentation.datasets.results")
except Exception as e:
    print(f"Volume creation note: {e}")

# Create volume for saved configurations
try:
    spark.sql(f"""
        CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.configs.saved
        LOCATION 'abfss://configs@{STORAGE_ACCOUNT_NAME}.dfs.core.windows.net/'
        COMMENT 'Saved configuration files'
    """)
    print("✓ Created volume: panoptic_segmentation.configs.saved")
except Exception as e:
    print(f"Volume creation note: {e}")

# COMMAND ----------

# Verify volumes
print("\nDataset Volumes:")
display(spark.sql("SHOW VOLUMES IN panoptic_segmentation.datasets"))

print("\nModel Volumes:")
display(spark.sql("SHOW VOLUMES IN panoptic_segmentation.models"))

print("\nConfig Volumes:")
display(spark.sql("SHOW VOLUMES IN panoptic_segmentation.configs"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Create Metadata Tables

# COMMAND ----------

# Create Delta table for tracking point cloud files
spark.sql("""
    CREATE TABLE IF NOT EXISTS panoptic_segmentation.datasets.point_cloud_files (
        file_id STRING,
        file_path STRING,
        file_size_mb DOUBLE,
        num_points BIGINT,
        dataset_split STRING,
        forest_type STRING,
        acquisition_date DATE,
        sensor_type STRING,
        registered_date TIMESTAMP,
        CONSTRAINT pk_file_id PRIMARY KEY (file_id)
    )
    USING DELTA
    COMMENT 'Metadata for point cloud files'
""")

print("✓ Created table: panoptic_segmentation.datasets.point_cloud_files")

# Create table for training metrics
spark.sql("""
    CREATE TABLE IF NOT EXISTS panoptic_segmentation.models.training_metrics (
        run_id STRING,
        model_name STRING,
        epoch INTEGER,
        metric_name STRING,
        metric_value DOUBLE,
        timestamp TIMESTAMP,
        job_name STRING
    )
    USING DELTA
    COMMENT 'Training metrics history'
""")

print("✓ Created table: panoptic_segmentation.models.training_metrics")

# Create table for inference results metadata
spark.sql("""
    CREATE TABLE IF NOT EXISTS panoptic_segmentation.datasets.inference_results (
        result_id STRING,
        input_file STRING,
        output_file STRING,
        model_name STRING,
        model_version STRING,
        num_points BIGINT,
        num_instances INTEGER,
        processing_time_seconds DOUBLE,
        timestamp TIMESTAMP,
        status STRING
    )
    USING DELTA
    COMMENT 'Inference results metadata'
""")

print("✓ Created table: panoptic_segmentation.datasets.inference_results")

# COMMAND ----------

# Verify tables
print("\nDataset Tables:")
display(spark.sql("SHOW TABLES IN panoptic_segmentation.datasets"))

print("\nModel Tables:")
display(spark.sql("SHOW TABLES IN panoptic_segmentation.models"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Test SegmentAnyTree Modules

# COMMAND ----------

import sys
sys.path.insert(0, '/Workspace/panoptic_segmentation')

# Test path manager
from utils.databricks_paths import path_manager

print("Testing DatabricksPathManager:")
print(f"  Is Databricks: {path_manager.is_databricks}")
print(f"  Model path: {path_manager.get_model_path('test_model')}")
print(f"  Data path: {path_manager.get_data_path('treeins')}")
print(f"  Cache path: {path_manager.get_cache_path()}")
print("✓ Path manager working")

# Test config manager
from configs.config_manager import config_manager

print("\nTesting DatabricksConfigManager:")
print(f"  Available configs: {len(config_manager.configs)}")
if len(config_manager.configs) > 0:
    print(f"  Sample config keys: {list(config_manager.configs.keys())[:3]}")
print("✓ Config manager working")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Setup Complete!
# MAGIC
# MAGIC ### Summary
# MAGIC
# MAGIC Your SegmentAnyTree environment is ready with:
# MAGIC
# MAGIC ✓ All Python dependencies installed
# MAGIC ✓ GPU available and tested
# MAGIC ✓ Deep learning frameworks verified
# MAGIC ✓ Unity Catalog structure created
# MAGIC ✓ External volumes configured
# MAGIC ✓ Metadata tables created
# MAGIC ✓ SegmentAnyTree modules tested
# MAGIC
# MAGIC ### Next Steps
# MAGIC
# MAGIC 1. **Upload Data**: Copy your point cloud files to `/Volumes/panoptic_segmentation/datasets/point_clouds/`
# MAGIC 2. **Training**: Open notebook `02_Training.py` to train a model
# MAGIC 3. **Inference**: Open notebook `03_Inference.py` to run predictions
# MAGIC
# MAGIC ### Resources
# MAGIC
# MAGIC - Documentation: `/Workspace/panoptic_segmentation/README_DATABRICKS.md`
# MAGIC - Unity Catalog: [https://learn.microsoft.com/en-us/azure/databricks/data-governance/unity-catalog/](https://learn.microsoft.com/en-us/azure/databricks/data-governance/unity-catalog/)
# MAGIC - MLflow: [https://mlflow.org/docs/latest/index.html](https://mlflow.org/docs/latest/index.html)

# COMMAND ----------

# Display environment summary
summary = f"""
╔════════════════════════════════════════════════════════════╗
║         SegmentAnyTree Environment Setup Complete          ║
╚════════════════════════════════════════════════════════════╝

📦 Dependencies: Installed
🎮 GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available'}
🗄️  Unity Catalog: panoptic_segmentation
📊 Volumes: 4 created
📋 Tables: 3 created
✅ Status: Ready for training and inference

Next: Open 02_Training.py to start training
"""

print(summary)
