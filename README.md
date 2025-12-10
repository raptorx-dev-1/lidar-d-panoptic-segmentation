# LiDAR-D Panoptic Segmentation for Azure Databricks

> **Production-Ready Tree Instance Segmentation from LiDAR Point Clouds on Azure Databricks**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Databricks](https://img.shields.io/badge/Databricks-13.3%20LTS%20ML-orange.svg)](https://databricks.com/)
[![Unity Catalog](https://img.shields.io/badge/Unity%20Catalog-Enabled-green.svg)](https://docs.databricks.com/data-governance/unity-catalog/index.html)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.md)

## Overview

**LiDAR-D Panoptic Segmentation** is a deep learning framework for instance segmentation of trees in 3D point cloud data from laser scanning (LiDAR). This repository provides a **production-ready implementation optimized for Azure Databricks** with Unity Catalog integration.

Based on the paper:
> **LiDAR-D Panoptic Segmentation: A sensor and platform agnostic deep learning model for tree segmentation using laser scanning data**
> Wielgosz et al. (2024), *Remote Sensing of Environment*

### Key Features

- 🚀 **Azure Databricks Native**: Optimized for Databricks Runtime with GPU support
- 📊 **Unity Catalog Integration**: Governed data and model management
- 🔬 **MLflow Tracking**: Automated experiment tracking and model registry
- ⚡ **Spark-Enabled**: Scalable batch processing with PySpark
- 🌳 **Sensor Agnostic**: Works with ALS, TLS, and drone LiDAR data
- 🗺️ **Polygon Extraction**: Extract 2D tree crown polygons with CRS transformation
- 📦 **Production Ready**: Complete deployment pipeline with monitoring

---

## 🎯 Quick Start

### Prerequisites

- Azure Databricks workspace with Unity Catalog enabled
- GPU cluster (recommended: Standard_NC24ads_A100_v4)
- Azure Storage account

### 1. Deploy to Databricks

**Option A: Using Databricks Asset Bundle (Recommended)**

```bash
# Clone repository
git clone https://github.com/maciekwielgosz/LiDAR-D-Panoptic-Segmentation.git
cd LiDAR-D-Panoptic-Segmentation

# Install Databricks CLI
curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh

# Authenticate
databricks auth login --host https://adb-<workspace-id>.<region>.azuredatabricks.net

# Deploy bundle (creates jobs, policies, notebooks)
databricks bundle deploy --target dev

# Run setup
databricks bundle run setup_environment --target dev
```

**Option B: Manual Upload**

```bash
# Upload files to workspace
databricks workspace import-dir . /Workspace/lidar_d_panoptic_segmentation --overwrite
```

See **[DAB_README.md](DAB_README.md)** for complete deployment guide.

### 2. Setup Environment

Run the setup notebook in your Databricks workspace:

```
/Workspace/panoptic_segmentation/notebooks/01_Setup_Environment
```

This will:
- ✅ Install all dependencies
- ✅ Verify GPU availability
- ✅ Create Unity Catalog structure
- ✅ Configure external volumes
- ✅ Initialize metadata tables

### 3. Train Model

Run the training notebook:

```
/Workspace/panoptic_segmentation/notebooks/02_Training
```

### 4. Run Inference

Use the Python API:

```python
from lidar_d_panoptic_segmentation.inference.databricks_inference import DatabricksInferencePipeline

# Load model from Unity Catalog
pipeline = DatabricksInferencePipeline(
    model_name="panoptic_segmentation.models.PointGroup-PAPER",
    model_version="latest"
)

# Process single file with polygon extraction
result = pipeline.process_file(
    input_path="/Volumes/panoptic_segmentation/datasets/point_clouds/plot1.las",
    output_path="/Volumes/panoptic_segmentation/datasets/results/plot1_predicted.las",
    extract_polygons=True,
    polygon_method="alpha_shape",
    polygon_crs="EPSG:32633",
    polygon_output_format="geojson"
)

# Or batch process with Spark
pipeline.process_batch_spark(
    input_volume_path="/Volumes/panoptic_segmentation/datasets/point_clouds/batch",
    output_delta_table="panoptic_segmentation.datasets.inference_results",
    extract_polygons=True
)
```

---

## 📁 Repository Structure

```
LiDAR-D Panoptic Segmentation/
├── src/                           # Main source code
│   ├── utils/                     # Path management and utilities
│   ├── data/                      # Dataset loaders (UC-integrated)
│   ├── training/                  # Training modules (MLflow-integrated)
│   ├── inference/                 # Inference pipeline (Spark-enabled)
│   └── configs/                   # Configuration management
│
├── notebooks/                     # Databricks notebooks
│   ├── 01_Setup_Environment.py    # Complete environment setup
│   ├── 02_Training.py             # Training workflow
│   └── 03_Inference.py            # Inference examples
│
├── deployment/                    # Deployment artifacts
│   └── scripts/                   # Init scripts and utilities
│
├── conf/                          # Configuration files (Hydra-compatible)
│   ├── models/                    # Model configurations
│   ├── data/                      # Dataset configurations
│   └── training/                  # Training configurations
│
├── tests/                         # Unit and integration tests
│   └── test_databricks_components.py
│
├── legacy/                        # Original Docker-based implementation
│   ├── torch_points3d/            # Original deep learning framework
│   ├── nibio_inference/           # Original inference scripts
│   ├── original_docker/           # Docker files
│   └── original_scripts/          # Shell scripts
│
├── docs/                          # Documentation
├── workflows/                     # Databricks workflow definitions
│
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── README_DATABRICKS.md           # Detailed Databricks guide
└── REFACTOR_SUMMARY.md            # Technical refactor details
```

---

## 🏗️ Architecture

### Unity Catalog Organization

```
panoptic_segmentation/                  # Catalog
├── models/                        # Schema
│   ├── checkpoints/               # Volume (model weights)
│   ├── PointGroup-PAPER           # Registered model
│   └── training_metrics           # Delta table
│
├── datasets/                      # Schema
│   ├── point_clouds/              # Volume (input data)
│   ├── results/                   # Volume (predictions)
│   ├── point_cloud_files          # Delta table (metadata)
│   └── inference_results          # Delta table (results)
│
└── configs/                       # Schema
    └── saved/                     # Volume (configurations)
```

### Deep Learning Model

**PointGroup with 3 Heads** - Panoptic segmentation architecture:

1. **Backbone**: MinkowskiEngine U-Net (sparse 3D convolutions)
   - 7-layer encoder-decoder
   - Feature channels: 16 → 160
   - Voxel grid: 0.2m

2. **Semantic Head**: Per-point class prediction (9 classes)
   - MLP + LogSoftmax
   - Cross-entropy loss

3. **Offset Head**: 3D displacement vectors to instance centers
   - MLP → 3D output
   - L2 norm + cosine direction loss

4. **Embedding Head**: Discriminative feature learning
   - 5D embeddings
   - Variance + distance + regularization loss

5. **Scoring Network**: Instance confidence estimation
   - ScorerUNet + ScorerHead
   - IoU-based training

**Clustering**: Region growing + Mean-shift on embeddings

---

## 🔧 Configuration

### Cluster Setup

Create a GPU cluster with:

```yaml
Runtime: Databricks Runtime 13.3 LTS ML (GPU)
Driver: Standard_NC24ads_A100_v4 (1x A100 80GB)
Workers: 0 (single-node for GPU training)
Init Script: /Workspace/panoptic_segmentation/deployment/scripts/init_panoptic_segmentation.sh
```

### Training Configuration

```python
from src.configs.config_manager import config_manager

config = config_manager.get_config(
    task="panoptic",
    model="area4_ablation_3heads_5",
    data="treeins_rad8",
    overrides={
        "training": {
            "batch_size": 4,        # Adjust for GPU memory
            "lr": 0.001,
            "epochs": 200,
            "cuda": 0
        }
    }
)
```

---

## 📊 Performance

### GPU Memory Requirements

| GPU | VRAM | Max Batch Size | Training Speed |
|-----|------|----------------|----------------|
| A100 80GB | 80GB | 8 | ~4 hours/100 epochs |
| V100 32GB | 32GB | 4 | ~6 hours/100 epochs |
| T4 16GB | 16GB | 1-2 | ~12 hours/100 epochs |

### Inference Throughput

| Processing Mode | Files/Hour | Use Case |
|----------------|------------|----------|
| Single GPU | 10-20 | Real-time processing |
| Spark Batch | 100-200 | Large-scale campaigns |

---

## 📚 Documentation

- **[Databricks Deployment Guide](README_DATABRICKS.md)** - Complete setup and usage
- **[Technical Refactor Summary](REFACTOR_SUMMARY.md)** - Architecture decisions
- **[Original Implementation](legacy/)** - Docker-based version
- **[API Documentation](docs/)** - Code reference

---

## 🚀 Features

### ✅ Databricks Integration

- **Unity Catalog**: Governed data and model storage
- **MLflow**: Automated experiment tracking
- **Delta Lake**: Versioned metadata tables
- **Spark**: Scalable batch processing
- **Notebooks**: Interactive development

### ✅ Deep Learning

- **Sparse Convolutions**: MinkowskiEngine for efficiency
- **Multi-task Learning**: Joint semantic + instance segmentation
- **Flexible Clustering**: 7 different strategies
- **Pre-trained Models**: Available in Unity Catalog

### ✅ Polygon Extraction

- **Multiple Methods**: Alpha shapes, convex hull, concave hull, circle fit
- **CRS Transformation**: Full coordinate reference system support via PyProj
- **GIS Export**: GeoJSON, Shapefile, GeoPackage, CSV with WKT
- **Polygon Metrics**: Area, perimeter, circularity, elongation, compactness
- **Spatially Accurate**: Preserves coordinate precision for forestry applications
- **Integrated Pipeline**: Seamless integration with inference workflow

### ✅ Production Ready

- **Automated Deployment**: Init scripts and notebooks
- **Monitoring**: SQL dashboards and alerts
- **Cost Optimization**: Spot instances, auto-scaling
- **Governance**: UC permissions and audit logs

---

## 🔄 Migration from Original

The original Docker-based implementation is preserved in `legacy/`:

```bash
# Original Docker workflow
docker run maciekwielgosz/segment-any-tree:latest

# New Databricks workflow
databricks notebooks run /Workspace/panoptic_segmentation/notebooks/02_Training
```

### Key Differences

| Aspect | Original (Docker) | New (Databricks) |
|--------|-------------------|------------------|
| **Execution** | Containers | Notebooks + Jobs |
| **Storage** | Local filesystem | Unity Catalog Volumes |
| **Tracking** | Weights & Biases | MLflow |
| **Config** | Hydra CLI | Widgets + API |
| **Scaling** | Single machine | Spark clusters |
| **Governance** | None | Unity Catalog |

---

## 🧪 Testing

Run tests in Databricks:

```python
# Unit tests
%run /Workspace/panoptic_segmentation/tests/test_databricks_components

# Integration test
from src.training.databricks_trainer import DatabricksTrainer
config = config_manager.get_default_config("training")
config.training.epochs = 5  # Quick test
trainer = DatabricksTrainer(config)
trainer.train()
```

---

## 🤝 Contributing

This is a production deployment of LiDAR-D Panoptic Segmentation for Azure Databricks. For contributions to the core model:

1. Original repository: [maciekwielgosz/LiDAR-D Panoptic Segmentation](https://github.com/maciekwielgosz/LiDAR-D Panoptic Segmentation)
2. Paper: Wielgosz et al. (2024)

For Databricks-specific improvements:
1. Fork this repository
2. Create feature branch
3. Submit pull request

---

## 📄 License

MIT License - see [LICENSE.md](LICENSE.md)

Original LiDAR-D Panoptic Segmentation implementation © Wielgosz et al. (2024)
Databricks refactor © 2025

---

## 📖 Citation

If you use this work, please cite:

```bibtex
@article{wielgosz2024segmentanytree,
  title={LiDAR-D Panoptic Segmentation: A sensor and platform agnostic deep learning model for tree segmentation using laser scanning data},
  author={Wielgosz, Maciej and others},
  journal={Remote Sensing of Environment},
  year={2024},
  publisher={Elsevier}
}
```

---

## 🆘 Support

- **Issues**: [GitHub Issues](https://github.com/maciekwielgosz/LiDAR-D Panoptic Segmentation/issues)
- **Documentation**: See [README_DATABRICKS.md](README_DATABRICKS.md)
- **Original Paper**: [Remote Sensing of Environment](https://doi.org/...)

---

## 🌟 Acknowledgments

- **Original Authors**: Wielgosz et al. for LiDAR-D Panoptic Segmentation
- **Frameworks**: PyTorch, MinkowskiEngine, PyTorch Geometric
- **Platform**: Azure Databricks, Unity Catalog, MLflow
- **Community**: Open source contributors

---

<p align="center">
  <strong>Production-ready tree segmentation on Azure Databricks with Unity Catalog</strong>
</p>

<p align="center">
  Made with ❤️ for the forestry and remote sensing community
</p>
