"""
Databricks-optimized dataset loader with Unity Catalog integration

Extends the original TreeinsFusedDataset to work seamlessly with:
- Unity Catalog volumes
- DBFS storage
- Local SSD caching for performance
- Delta Lake metadata tables
"""
import sys
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

# Add parent directory to path to import torch_points3d
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from torch_points3d.datasets.panoptic.treeins import TreeinsFusedDataset
except ImportError:
    # Fallback if torch_points3d not in path
    TreeinsFusedDataset = None
    logging.warning("Could not import TreeinsFusedDataset - base class unavailable")

from ..utils.databricks_paths import path_manager

logger = logging.getLogger(__name__)


class DatabricksTreeDataset:
    """
    Extended TreeinsFusedDataset with Databricks/Unity Catalog support

    This wrapper class provides:
    - Automatic path resolution for Unity Catalog volumes
    - DBFS-aware file I/O
    - Local SSD caching for faster data loading
    - Integration with Delta Lake metadata tables
    """

    def __init__(self,
                 dataset_opt,
                 unity_catalog_path: Optional[str] = None,
                 cache_dir: Optional[str] = None,
                 use_delta_metadata: bool = False):
        """
        Initialize Databricks-compatible dataset

        Args:
            dataset_opt: Dataset configuration (OmegaConf DictConfig)
            unity_catalog_path: Optional explicit UC volume path
            cache_dir: Optional cache directory (uses local SSD on Databricks)
            use_delta_metadata: Whether to load file metadata from Delta Lake
        """
        self.dataset_opt = dataset_opt
        self.use_delta_metadata = use_delta_metadata

        # Override dataroot with Unity Catalog path if provided
        if unity_catalog_path:
            dataset_opt.dataroot = unity_catalog_path
            logger.info(f"Using explicit Unity Catalog path: {unity_catalog_path}")
        elif hasattr(dataset_opt, 'catalog_schema'):
            # Auto-construct from Unity Catalog configuration
            dataset_opt.dataroot = path_manager.get_volume_path(
                schema=dataset_opt.catalog_schema,
                volume="point_clouds",
                path=dataset_opt.get("dataset_folder", "")
            )
            logger.info(f"Auto-configured UC path: {dataset_opt.dataroot}")

        # Setup cache directory on DBFS local SSD (faster I/O)
        if cache_dir is None and path_manager.is_databricks:
            cache_dir = path_manager.get_cache_path("torch_points")
            os.makedirs(cache_dir, exist_ok=True)
            dataset_opt.cache_dir = cache_dir
            logger.info(f"Using local SSD cache: {cache_dir}")

        # Initialize base dataset if available
        if TreeinsFusedDataset is not None:
            try:
                self.base_dataset = TreeinsFusedDataset(dataset_opt)
                logger.info(f"Initialized TreeinsFusedDataset with {len(self.base_dataset)} samples")
            except Exception as e:
                logger.error(f"Failed to initialize base dataset: {e}")
                self.base_dataset = None
        else:
            self.base_dataset = None
            logger.warning("TreeinsFusedDataset not available - using placeholder")

        # Load metadata from Delta Lake if requested
        if use_delta_metadata:
            self._load_metadata_from_delta()

    def _load_metadata_from_delta(self):
        """
        Load dataset metadata from Delta Lake table

        This allows tracking of:
        - File locations and sizes
        - Dataset splits (train/val/test)
        - Acquisition metadata (date, sensor type, etc.)
        """
        try:
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.getOrCreate()

            metadata_df = spark.table("panoptic_segmentation.datasets.point_cloud_files")
            self.metadata = metadata_df.toPandas()
            logger.info(f"Loaded metadata for {len(self.metadata)} files from Delta Lake")
        except Exception as e:
            logger.warning(f"Could not load Delta Lake metadata: {e}")
            self.metadata = None

    def __len__(self):
        """Return number of samples in dataset"""
        if self.base_dataset is not None:
            return len(self.base_dataset)
        return 0

    def __getitem__(self, idx):
        """Get sample by index"""
        if self.base_dataset is not None:
            return self.base_dataset[idx]
        raise NotImplementedError("Base dataset not available")

    def get_uc_registered_path(self) -> str:
        """
        Return Unity Catalog registered path for this dataset

        Returns:
            UC volume path to dataset root
        """
        if hasattr(self.dataset_opt, 'dataroot'):
            return self.dataset_opt.dataroot
        return path_manager.get_data_path("treeins")

    def get_file_metadata(self, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a specific file from Delta Lake

        Args:
            file_path: Path to point cloud file

        Returns:
            Dictionary with file metadata or None if not found
        """
        if self.metadata is None:
            return None

        file_row = self.metadata[self.metadata['file_path'] == file_path]
        if len(file_row) > 0:
            return file_row.iloc[0].to_dict()
        return None

    def filter_by_split(self, split: str):
        """
        Filter dataset to specific split (train/val/test)

        Args:
            split: Dataset split name
        """
        if self.metadata is not None:
            split_files = self.metadata[self.metadata['dataset_split'] == split]['file_path'].tolist()
            logger.info(f"Filtered to {len(split_files)} files in {split} split")
            # TODO: Apply filtering to base_dataset
        else:
            logger.warning("Cannot filter by split - metadata not loaded")

    @property
    def num_classes(self):
        """Number of semantic classes"""
        if self.base_dataset is not None:
            return self.base_dataset.num_classes
        return 9  # Default for tree dataset

    @property
    def feature_dimension(self):
        """Dimension of input features"""
        if self.base_dataset is not None:
            return self.base_dataset.feature_dimension
        return 1  # Default

    @property
    def stuff_classes(self):
        """Stuff classes (non-instance classes)"""
        if self.base_dataset is not None:
            return self.base_dataset.stuff_classes
        return [0, 1, 2]  # Default

    @property
    def thing_classes(self):
        """Thing classes (instance classes - trees)"""
        if self.base_dataset is not None:
            return self.base_dataset.thing_classes
        return [3, 4, 5, 6, 7, 8]  # Default


def load_dataset_from_uc(
    catalog: str,
    schema: str,
    volume_name: str,
    dataset_config: dict,
    use_delta_metadata: bool = True
) -> DatabricksTreeDataset:
    """
    Load point cloud dataset from Unity Catalog volume

    Args:
        catalog: UC catalog name
        schema: UC schema name
        volume_name: Volume containing point clouds
        dataset_config: Dataset configuration dict
        use_delta_metadata: Whether to load file metadata from Delta Lake

    Returns:
        DatabricksTreeDataset instance

    Example:
        >>> dataset = load_dataset_from_uc(
        ...     catalog="panoptic_segmentation",
        ...     schema="datasets",
        ...     volume_name="point_clouds",
        ...     dataset_config={
        ...         "task": "panoptic",
        ...         "radius": 8,
        ...         "grid_size": 0.2
        ...     }
        ... )
    """
    from omegaconf import DictConfig

    # Create config with UC paths
    config = DictConfig(dataset_config)
    config.catalog_schema = schema

    # Construct UC volume path
    uc_path = f"/Volumes/{catalog}/{schema}/{volume_name}"

    logger.info(f"Loading dataset from Unity Catalog: {uc_path}")

    return DatabricksTreeDataset(
        dataset_opt=config,
        unity_catalog_path=uc_path,
        use_delta_metadata=use_delta_metadata
    )


def register_dataset_in_delta(
    dataset_path: str,
    catalog: str = "panoptic_segmentation",
    schema: str = "datasets",
    table_name: str = "point_cloud_files"
) -> None:
    """
    Register point cloud files in Delta Lake metadata table

    Args:
        dataset_path: Path to dataset directory
        catalog: UC catalog name
        schema: UC schema name
        table_name: Delta table name for metadata
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import input_file_name, current_timestamp
        import pyspark.sql.functions as F

        spark = SparkSession.builder.getOrCreate()

        # Read point cloud files
        files_df = spark.read.format("binaryFile").load(f"{dataset_path}/**/*.ply")

        # Extract metadata
        metadata_df = files_df.select(
            F.md5(F.col("path")).alias("file_id"),
            F.col("path").alias("file_path"),
            (F.col("length") / 1024.0 / 1024.0).alias("file_size_mb"),
            F.when(F.col("path").contains("_train.ply"), "train")
             .when(F.col("path").contains("_val.ply"), "val")
             .when(F.col("path").contains("_test.ply"), "test")
             .otherwise("unknown").alias("dataset_split"),
            F.lit("mixed").alias("forest_type"),
            F.current_date().alias("acquisition_date"),
            F.lit("mixed").alias("sensor_type"),
            F.current_timestamp().alias("registered_date")
        )

        # Write to Delta table
        full_table_name = f"{catalog}.{schema}.{table_name}"
        metadata_df.write.format("delta").mode("overwrite").saveAsTable(full_table_name)

        logger.info(f"Registered {metadata_df.count()} files in {full_table_name}")

    except Exception as e:
        logger.error(f"Failed to register dataset in Delta Lake: {e}")
        raise
