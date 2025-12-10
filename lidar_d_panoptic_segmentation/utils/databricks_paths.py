"""
Databricks-aware path management with Unity Catalog integration

This module provides abstraction for path handling across:
- Local file systems (development)
- DBFS (Databricks File System)
- Unity Catalog Volumes (production)
"""
from pathlib import Path
from typing import Union, Optional
import os
import logging

logger = logging.getLogger(__name__)


class DatabricksPathManager:
    """
    Handles path translation between local, DBFS, and Unity Catalog volumes

    Provides a unified interface for accessing data regardless of whether
    running locally or on Databricks, with automatic detection of environment.
    """

    def __init__(self, catalog: str = "panoptic_segmentation"):
        """
        Initialize path manager

        Args:
            catalog: Unity Catalog catalog name
        """
        self.catalog = catalog
        self.is_databricks = "DATABRICKS_RUNTIME_VERSION" in os.environ

        if self.is_databricks:
            logger.info(f"Running on Databricks, using Unity Catalog: {catalog}")
        else:
            logger.info("Running locally, using local file paths")

    def get_volume_path(self, schema: str, volume: str, path: str = "") -> str:
        """
        Get Unity Catalog volume path

        Args:
            schema: UC schema name (e.g., 'datasets', 'models')
            volume: UC volume name (e.g., 'point_clouds', 'checkpoints')
            path: Optional subpath within volume

        Returns:
            Full path to volume location

        Example:
            >>> pm = DatabricksPathManager()
            >>> pm.get_volume_path("datasets", "point_clouds", "train/plot1.las")
            '/Volumes/panoptic_segmentation/datasets/point_clouds/train/plot1.las'
        """
        if self.is_databricks:
            base = f"/Volumes/{self.catalog}/{schema}/{volume}"
        else:
            # For local development, use local data directory
            base = f"./data/{schema}/{volume}"

        if path:
            return str(Path(base) / path)
        return base

    def get_model_path(self, model_name: str, checkpoint_name: str = "") -> str:
        """
        Get model checkpoint path in Unity Catalog

        Args:
            model_name: Name of the model (e.g., 'PointGroup-PAPER')
            checkpoint_name: Optional specific checkpoint file

        Returns:
            Path to model checkpoint directory or file
        """
        return self.get_volume_path("models", "checkpoints",
                                   f"{model_name}/{checkpoint_name}" if checkpoint_name else model_name)

    def get_data_path(self, dataset_name: str, split: Optional[str] = None, filename: str = "") -> str:
        """
        Get dataset path in Unity Catalog

        Args:
            dataset_name: Name of dataset (e.g., 'treeins', 'npm3d')
            split: Optional split name ('train', 'val', 'test')
            filename: Optional specific file

        Returns:
            Path to dataset location
        """
        subpath = dataset_name
        if split:
            subpath = f"{subpath}/{split}"
        if filename:
            subpath = f"{subpath}/{filename}"

        return self.get_volume_path("datasets", "point_clouds", subpath)

    def get_config_path(self, config_name: str) -> str:
        """
        Get configuration file path

        Args:
            config_name: Name of config file (with or without .yaml extension)

        Returns:
            Path to configuration file
        """
        if not config_name.endswith('.yaml'):
            config_name = f"{config_name}.yaml"

        if self.is_databricks:
            # Configs stored in workspace or UC volume
            return f"/Workspace/panoptic_segmentation/conf/{config_name}"
        return f"./conf/{config_name}"

    def get_results_path(self, experiment_name: str, run_id: Optional[str] = None) -> str:
        """
        Get path for storing inference results

        Args:
            experiment_name: Name of experiment/job
            run_id: Optional specific run ID

        Returns:
            Path to results directory
        """
        subpath = experiment_name
        if run_id:
            subpath = f"{subpath}/{run_id}"

        return self.get_volume_path("datasets", "results", subpath)

    def get_cache_path(self, cache_type: str = "torch_points") -> str:
        """
        Get path for caching intermediate data

        On Databricks, uses local SSD for faster I/O.

        Args:
            cache_type: Type of cache ('torch_points', 'preprocessing', etc.)

        Returns:
            Path to cache directory
        """
        if self.is_databricks:
            # Use local disk on Databricks for fast I/O
            return f"/local_disk0/tmp/{cache_type}_cache"
        else:
            return f"./cache/{cache_type}"

    def ensure_path_exists(self, path: str) -> str:
        """
        Ensure directory exists, create if necessary

        Args:
            path: Directory path to ensure exists

        Returns:
            The same path (for chaining)
        """
        path_obj = Path(path)

        if self.is_databricks and path.startswith('/Volumes/'):
            # Unity Catalog volumes are managed, just check access
            if not path_obj.exists():
                logger.warning(f"Unity Catalog volume path may not exist: {path}")
        else:
            # Create local directory
            path_obj.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {path}")

        return path

    def convert_to_dbfs_path(self, path: str) -> str:
        """
        Convert local path to DBFS path if on Databricks

        Args:
            path: Original path

        Returns:
            DBFS path if on Databricks, otherwise original path
        """
        if self.is_databricks and not path.startswith(('/dbfs/', '/Volumes/')):
            # Convert relative paths to DBFS
            if not path.startswith('/'):
                return f"/dbfs/{path}"
        return path

    def is_volume_path(self, path: str) -> bool:
        """Check if path is a Unity Catalog volume path"""
        return path.startswith('/Volumes/')

    def is_dbfs_path(self, path: str) -> bool:
        """Check if path is a DBFS path"""
        return path.startswith('/dbfs/')

    def get_workspace_path(self, notebook_path: str) -> str:
        """
        Get full workspace path for a notebook

        Args:
            notebook_path: Relative notebook path

        Returns:
            Full workspace path
        """
        if self.is_databricks:
            if not notebook_path.startswith('/Workspace/'):
                return f"/Workspace/panoptic_segmentation/{notebook_path}"
            return notebook_path
        return notebook_path

    def list_files(self, path: str, pattern: str = "*") -> list:
        """
        List files in a directory (works with UC volumes and local)

        Args:
            path: Directory path
            pattern: Glob pattern for filtering files

        Returns:
            List of file paths
        """
        path_obj = Path(path)

        if not path_obj.exists():
            logger.warning(f"Path does not exist: {path}")
            return []

        return [str(p) for p in path_obj.glob(pattern) if p.is_file()]

    def get_relative_path(self, full_path: str, base_path: str) -> str:
        """
        Get relative path from base path

        Args:
            full_path: Full file path
            base_path: Base directory path

        Returns:
            Relative path
        """
        return str(Path(full_path).relative_to(base_path))


# Global singleton instance
path_manager = DatabricksPathManager()


def configure_path_manager(catalog: str = "panoptic_segmentation") -> DatabricksPathManager:
    """
    Configure and return global path manager instance

    Args:
        catalog: Unity Catalog catalog name

    Returns:
        Configured DatabricksPathManager instance
    """
    global path_manager
    path_manager = DatabricksPathManager(catalog=catalog)
    return path_manager
