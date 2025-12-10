# Repository Rename Summary

## Overview

The repository has been completely refactored from **SegmentAnyTree** to **LiDAR-D Panoptic Segmentation** with the following naming conventions:

- **Repository Name**: `lidar-d-panoptic-segmentation`
- **Python Package**: `lidar_d_panoptic_segmentation`
- **Unity Catalog**: `panoptic_segmentation`
- **Workspace Path**: `/Workspace/lidar_d_panoptic_segmentation`

---

## Changes Made

### 1. Directory Structure

```
OLD: src/
NEW: lidar_d_panoptic_segmentation/
```

All source code moved from `src/` to `lidar_d_panoptic_segmentation/` directory.

### 2. Unity Catalog

**Catalog Name**:
- OLD: `segment_any_tree`
- NEW: `panoptic_segmentation`

**Example Paths**:
- OLD: `/Volumes/segment_any_tree/datasets/point_clouds`
- NEW: `/Volumes/panoptic_segmentation/datasets/point_clouds`

**Table Names**:
- OLD: `segment_any_tree.datasets.point_cloud_files`
- NEW: `panoptic_segmentation.datasets.point_cloud_files`

### 3. Workspace Paths

**All Databricks workspace paths updated**:
- OLD: `/Workspace/segment_any_tree/`
- NEW: `/Workspace/lidar_d_panoptic_segmentation/`

### 4. Python Imports

**All imports updated**:
```python
# OLD
from src.utils.databricks_paths import path_manager
from src.training.databricks_trainer import DatabricksTrainer

# NEW
from lidar_d_panoptic_segmentation.utils.databricks_paths import path_manager
from lidar_d_panoptic_segmentation.training.databricks_trainer import DatabricksTrainer
```

### 5. Model Names

**MLflow/Unity Catalog registered models**:
- OLD: `segment_any_tree.models.PointGroup-PAPER`
- NEW: `panoptic_segmentation.models.PointGroup-PAPER`

### 6. Scripts

**Init Script**:
- OLD: `deployment/scripts/init_segment_any_tree.sh`
- NEW: `deployment/scripts/init_panoptic_segmentation.sh`

### 7. Documentation

All documentation files updated:
- `README.md` - Main project page
- `README_DATABRICKS.md` - Databricks guide
- `GETTING_STARTED.md` - Tutorial
- `REFACTOR_SUMMARY.md` - Technical details

### 8. Configuration

**pyproject.toml**:
```toml
# OLD
name = "torch_points3d"

# NEW
name = "lidar_d_panoptic_segmentation"
```

---

## Migration Guide

### For Existing Deployments

If you have an existing deployment with the old naming:

#### 1. Update Unity Catalog References

```sql
-- Rename catalog (if needed)
-- Note: Unity Catalog doesn't support RENAME, so you'll need to recreate

-- Create new catalog
CREATE CATALOG IF NOT EXISTS panoptic_segmentation;

-- Migrate data and tables to new catalog
-- (Manual migration or use CLONE)
```

#### 2. Update Workspace Files

```bash
# Redeploy with new structure
./deployment/deploy_to_databricks.sh <your-workspace-url>
```

#### 3. Update Notebooks

All notebook cells with references to `segment_any_tree` need updating:
- Replace `segment_any_tree` → `panoptic_segmentation`
- Replace `/Workspace/segment_any_tree` → `/Workspace/lidar_d_panoptic_segmentation`
- Replace `from src.` → `from lidar_d_panoptic_segmentation.`

#### 4. Update Registered Models

```python
import mlflow

# Re-register models with new naming
client = mlflow.tracking.MlflowClient()

# Log model with new name
mlflow.pytorch.log_model(
    model,
    artifact_path="model",
    registered_model_name="panoptic_segmentation.models.PointGroup-PAPER"
)
```

---

## Reference Table

| Component | Old Name | New Name |
|-----------|----------|----------|
| **Repository** | SegmentAnyTree | lidar-d-panoptic-segmentation |
| **Python Package** | src | lidar_d_panoptic_segmentation |
| **UC Catalog** | segment_any_tree | panoptic_segmentation |
| **Workspace Path** | /Workspace/segment_any_tree | /Workspace/lidar_d_panoptic_segmentation |
| **Model Name** | segment_any_tree.models.* | panoptic_segmentation.models.* |
| **Init Script** | init_segment_any_tree.sh | init_panoptic_segmentation.sh |
| **GitHub URL** | maciekwielgosz/SegmentAnyTree | your-org/lidar-d-panoptic-segmentation |

---

## Verification Checklist

After rename, verify:

- [ ] Python imports work: `from lidar_d_panoptic_segmentation.utils import path_manager`
- [ ] Unity Catalog paths: `/Volumes/panoptic_segmentation/...`
- [ ] Workspace path: `/Workspace/lidar_d_panoptic_segmentation/`
- [ ] Init script name: `init_panoptic_segmentation.sh`
- [ ] Documentation updated: All `.md` files
- [ ] Notebooks updated: All `.py` files in `notebooks/`
- [ ] Deployment script: `deploy_to_databricks.sh`
- [ ] SQL setup: `setup_unity_catalog.sql`

---

## Notes

- **Legacy code** remains in `legacy/` directory with original naming
- **Original SegmentAnyTree paper** citations preserved
- **Git history** intact
- **Model architecture** unchanged (still PointGroup with 3 heads)

---

**Date**: December 10, 2025
**Version**: 2.0.0
