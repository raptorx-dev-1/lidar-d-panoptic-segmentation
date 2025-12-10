"""
SegmentAnyTree for Azure Databricks

Production-ready tree instance segmentation from LiDAR point clouds.

This package provides:
- Unity Catalog integrated data loaders
- MLflow-tracked training pipelines
- Spark-enabled inference
- Comprehensive configuration management
"""

__version__ = "2.0.0"
__author__ = "Wielgosz et al. (original), Databricks Team (refactor)"
__license__ = "MIT"

# Core modules
from . import utils
from . import data
from . import training
from . import inference
from . import configs

__all__ = [
    'utils',
    'data',
    'training',
    'inference',
    'configs',
]
