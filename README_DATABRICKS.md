# LiDAR-D Panoptic Segmentation on Azure Databricks

## Overview

LiDAR-D Panoptic Segmentation has been refactored for Azure Databricks with Unity Catalog integration, providing production-scale tree instance segmentation from LiDAR point clouds.

## Quick Start

### 1. Prerequisites

- Azure Databricks workspace with Unity Catalog enabled
- GPU cluster (recommended: Standard_NC24ads_A100_v4)
- Azure Storage account for data and models

### 2. Setup

#### Upload Refactored Code

```bash
# Upload the databricks_refactor directory to your Databricks workspace
databricks workspace import-dir ./databricks_refactor /Workspace/panoptic_segmentation --overwrite
```

#### Create Unity Catalog Structure

Run in a Databricks SQL cell:

```sql
CREATE CATALOG IF NOT EXISTS panoptic_segmentation;
CREATE SCHEMA IF NOT EXISTS panoptic_segmentation.models;
CREATE SCHEMA IF NOT EXISTS panoptic_segmentation.datasets;
CREATE SCHEMA IF NOT EXISTS panoptic_segmentation.configs;

-- Create external volumes (replace <storage_account> with your Azure Storage account)
CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.datasets.point_clouds
LOCATION 'abfss://pointclouds@<storage_account>.dfs.core.windows.net/';

CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.models.checkpoints
LOCATION 'abfss://models@<storage_account>.dfs.core.windows.net/';

CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.datasets.results
LOCATION 'abfss://results@<storage_account>.dfs.core.windows.net/';
```

#### Create GPU Cluster

1. Navigate to Compute → Create Cluster
2. Configuration:
   - **Cluster name**: segment-any-tree-gpu
   - **Databricks Runtime**: 13.3 LTS ML (includes Apache Spark 3.4.1, GPU, Scala 2.12)
   - **Node type**: Standard_NC24ads_A100_v4 (or NC-series with GPU)
   - **Workers**: 0 (single-node for GPU training)
   - **Init script**: `/Workspace/panoptic_segmentation/scripts/init_panoptic_segmentation.sh`

3. Click "Create Cluster" and wait for initialization (10-15 minutes)

### 3. Upload Data

```python
# From a Databricks notebook
dbutils.fs.cp(
    "file:/local/path/to/data/*.las",
    "/Volumes/panoptic_segmentation/datasets/point_clouds/raw/",
    recurse=True
)
```

Or use Azure Storage Explorer to upload directly to the storage account.

### 4. Training

Open and run the training notebook:
```
/Workspace/panoptic_segmentation/notebooks/02_Training.py
```

### 5. Inference

Open and run the inference notebook:
```
/Workspace/panoptic_segmentation/notebooks/03_Inference.py
```

## Architecture

### Directory Structure

```
databricks_refactor/
├── utils/                      # Path management and utilities
│   ├── __init__.py
│   └── databricks_paths.py     # Unity Catalog path abstraction
├── data/                       # Dataset loaders
│   ├── __init__.py
│   └── databricks_dataset.py   # UC-aware dataset class
├── training/                   # Training modules
│   ├── __init__.py
│   └── databricks_trainer.py   # MLflow-integrated trainer
├── inference/                  # Inference pipeline
│   ├── __init__.py
│   └── databricks_inference.py # Spark-enabled inference
├── configs/                    # Configuration management
│   ├── __init__.py
│   └── config_manager.py       # Widget-based config builder
├── notebooks/                  # Databricks notebooks
│   ├── 01_Setup_Environment.py
│   ├── 02_Training.py
│   ├── 03_Inference.py
│   └── 04_Model_Serving.py
├── workflows/                  # Databricks workflow definitions
│   └── production_pipeline.json
├── tests/                      # Unit and integration tests
│   └── test_databricks_components.py
├── scripts/                    # Utility scripts
│   └── init_panoptic_segmentation.sh
├── requirements.txt            # Python dependencies
└── README_DATABRICKS.md       # This file
```

### Unity Catalog Organization

```
panoptic_segmentation/
├── models/
│   ├── checkpoints/ (Volume)   # Model weights and checkpoints
│   └── PointGroup-PAPER        # Registered model in UC
├── datasets/
│   ├── point_clouds/ (Volume)  # Raw and processed point clouds
│   ├── results/ (Volume)       # Inference results
│   └── point_cloud_files       # Delta table with metadata
└── configs/
    └── saved/ (Volume)         # Saved configurations
```

## Key Features

### 1. Path Abstraction

The `DatabricksPathManager` provides unified path handling:

```python
from utils.databricks_paths import path_manager

# Automatically uses Unity Catalog on Databricks, local paths in development
model_path = path_manager.get_model_path("PointGroup-PAPER")
data_path = path_manager.get_data_path("treeins", split="train")
```

### 2. MLflow Integration

Training automatically tracks experiments:

```python
from training.databricks_trainer import DatabricksTrainer

trainer = DatabricksTrainer(cfg, experiment_name="my_experiment")
trainer.train()  # Metrics logged to MLflow, model registered to UC
```

### 3. Spark-Enabled Inference

Process large batches with Spark:

```python
from inference.databricks_inference import DatabricksInferencePipeline

pipeline = DatabricksInferencePipeline(
    model_name="panoptic_segmentation.models.PointGroup-PAPER",
    model_version="latest"
)

# Process batch with Spark
pipeline.process_batch_spark(
    input_volume_path="/Volumes/panoptic_segmentation/datasets/point_clouds/batch",
    output_delta_table="panoptic_segmentation.datasets.inference_results"
)
```

### 4. Configuration Management

Widget-based configuration for notebooks:

```python
from configs.config_manager import config_manager

# Create widgets
dbutils.widgets.dropdown("model", "area4_ablation_3heads_5", [...])
dbutils.widgets.text("batch_size", "2")

# Build config from widgets
config = config_manager.create_config_from_widgets(dbutils)

# Or programmatically
config = config_manager.get_config(
    task="panoptic",
    model="area4_ablation_3heads_5",
    data="treeins_rad8",
    overrides={"training.batch_size": 4}
)
```

## Differences from Original Implementation

| Aspect | Original | Databricks Refactor |
|--------|----------|-------------------|
| **Storage** | Local filesystem | Unity Catalog Volumes + Delta Lake |
| **Configuration** | Hydra YAML files | Widget-based + ConfigManager |
| **Experiment Tracking** | Weights & Biases | MLflow |
| **Model Registry** | File-based checkpoints | Unity Catalog Models |
| **Deployment** | Docker containers | Databricks Jobs + Workflows |
| **Parallelization** | Python multiprocessing | Spark UDFs |
| **Monitoring** | Manual | SQL Dashboards + Alerts |
| **Data Versioning** | None | Delta Lake time travel |

## Performance Tuning

### GPU Memory Optimization

```python
# Adjust batch size based on GPU memory
config.training.batch_size = 4  # A100 80GB
config.training.batch_size = 2  # V100 32GB
config.training.batch_size = 1  # T4 16GB
```

### Data Loading

```python
# Use local SSD for caching
cache_dir = path_manager.get_cache_path("torch_points")
# Automatically uses /local_disk0/tmp/ on Databricks
```

### Spark Configuration

For batch inference:

```python
spark.conf.set("spark.sql.shuffle.partitions", "200")
spark.conf.set("spark.sql.adaptive.enabled", "true")
```

## Troubleshooting

### MinkowskiEngine Installation Failed

Check init script logs in Cluster → Event Log. Common issues:
- CUDA version mismatch
- Insufficient build resources

Solution: Use pre-built cluster image or increase driver memory.

### Out of Memory During Training

```python
# Reduce batch size
config.training.batch_size = 1

# Increase voxel size (reduces points)
config.data.grid_size = 0.3  # default: 0.2
```

### Unity Catalog Permissions

```sql
-- Grant user access
GRANT USE CATALOG ON CATALOG panoptic_segmentation TO `user@company.com`;
GRANT USE SCHEMA ON SCHEMA panoptic_segmentation.datasets TO `user@company.com`;
GRANT READ VOLUME ON VOLUME panoptic_segmentation.datasets.point_clouds TO `user@company.com`;
GRANT WRITE VOLUME ON VOLUME panoptic_segmentation.datasets.results TO `user@company.com`;
```

### Model Loading Fails

Ensure model is registered in Unity Catalog:

```python
# Check registered models
import mlflow
client = mlflow.tracking.MlflowClient()
models = client.search_registered_models()
for m in models:
    print(f"Model: {m.name}, Versions: {len(m.latest_versions)}")
```

## Cost Optimization

1. **Use Spot Instances**: Enable spot instances for non-critical training
2. **Auto-terminate Clusters**: Set idle timeout to 30 minutes
3. **Right-size Clusters**: Use T4 for development, A100 for production
4. **Delta Lake Optimization**: Run `OPTIMIZE` and `VACUUM` regularly

```sql
OPTIMIZE panoptic_segmentation.datasets.inference_results;
VACUUM panoptic_segmentation.datasets.inference_results RETAIN 168 HOURS;
```

## Support

- **Documentation**: `/Workspace/panoptic_segmentation/docs/`
- **Original Paper**: Wielgosz et al. (2024) - Remote Sensing of Environment
- **GitHub**: https://github.com/maciekwielgosz/LiDAR-D Panoptic Segmentation

## License

Same as original LiDAR-D Panoptic Segmentation repository.

## Citation

If you use this work, please cite:

```bibtex
@article{wielgosz2024segmentanytree,
  title={LiDAR-D Panoptic Segmentation: A sensor and platform agnostic deep learning model for tree segmentation using laser scanning data},
  author={Wielgosz, Maciej and others},
  journal={Remote Sensing of Environment},
  year={2024}
}
```
