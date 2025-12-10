"""
Configuration management for Databricks environment

Replaces Hydra's file-based config with a more Databricks-friendly approach:
- Widget/parameter-based configuration
- Unity Catalog storage for configs
- Programmatic config composition
"""
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from omegaconf import DictConfig, OmegaConf

from ..utils.databricks_paths import path_manager

logger = logging.getLogger(__name__)


class DatabricksConfigManager:
    """
    Manages configuration with Databricks widgets and Unity Catalog

    Provides programmatic configuration management that works well with
    Databricks notebooks and jobs, while maintaining compatibility with
    the original Hydra-based configs.
    """

    def __init__(self, base_config_path: Optional[str] = None):
        """
        Initialize configuration manager

        Args:
            base_config_path: Path to base configuration directory
                            Defaults to original conf/ directory
        """
        if base_config_path is None:
            # Try to find conf directory
            possible_paths = [
                Path(__file__).parent.parent.parent / "conf",
                Path("/Workspace/panoptic_segmentation/conf"),
                Path("./conf")
            ]
            for path in possible_paths:
                if path.exists():
                    base_config_path = str(path)
                    break

        self.base_path = Path(base_config_path) if base_config_path else None
        self.configs = {}

        if self.base_path and self.base_path.exists():
            self._load_base_configs()
            logger.info(f"Loaded configurations from: {self.base_path}")
        else:
            logger.warning(f"Configuration directory not found: {base_config_path}")

    def _load_base_configs(self):
        """Load all YAML configs into memory"""
        if not self.base_path:
            return

        for config_file in self.base_path.rglob("*.yaml"):
            try:
                relative_path = config_file.relative_to(self.base_path)
                config_key = str(relative_path).replace(".yaml", "").replace(os.sep, ".")
                self.configs[config_key] = OmegaConf.load(str(config_file))
                logger.debug(f"Loaded config: {config_key}")
            except Exception as e:
                logger.error(f"Failed to load config {config_file}: {e}")

        logger.info(f"Loaded {len(self.configs)} configuration files")

    def get_config(self,
                   task: str = "panoptic",
                   model: str = "area4_ablation_3heads_5",
                   data: str = "treeins_rad8",
                   training: str = "treeins",
                   overrides: Optional[Dict[str, Any]] = None) -> DictConfig:
        """
        Build configuration from components

        Args:
            task: Task type (panoptic, segmentation)
            model: Model configuration name
            data: Dataset configuration name
            training: Training configuration name
            overrides: Dictionary of parameter overrides

        Returns:
            Merged DictConfig

        Example:
            >>> cfg = config_manager.get_config(
            ...     task="panoptic",
            ...     model="area4_ablation_3heads_5",
            ...     data="treeins_rad8",
            ...     overrides={"training.batch_size": 4}
            ... )
        """
        # Load base config
        cfg = self.configs.get("config", OmegaConf.create({}))
        if not cfg:
            # Create minimal config
            cfg = OmegaConf.create({
                "model_name": "PointGroup-PAPER",
                "task": task,
                "training": {},
                "data": {},
                "models": {}
            })

        # Merge task config
        task_key = f"task.{task}"
        if task_key in self.configs:
            cfg = OmegaConf.merge(cfg, {"task": self.configs[task_key]})
            logger.debug(f"Merged task config: {task}")

        # Merge model config
        model_key = f"models.panoptic.{model}"
        if model_key in self.configs:
            cfg.models = self.configs[model_key]
            logger.debug(f"Merged model config: {model}")
        else:
            logger.warning(f"Model config not found: {model_key}")

        # Merge data config
        data_key = f"data.panoptic.{data}"
        if data_key in self.configs:
            cfg.data = self.configs[data_key]
            logger.debug(f"Merged data config: {data}")
        else:
            logger.warning(f"Data config not found: {data_key}")

        # Merge training config
        training_key = f"training.{training}"
        if training_key in self.configs:
            if not hasattr(cfg, 'training'):
                cfg.training = OmegaConf.create({})
            cfg.training = OmegaConf.merge(cfg.training, self.configs[training_key])
            logger.debug(f"Merged training config: {training}")

        # Apply overrides
        if overrides:
            override_cfg = OmegaConf.create(overrides)
            cfg = OmegaConf.merge(cfg, override_cfg)
            logger.debug(f"Applied {len(overrides)} overrides")

        return cfg

    def save_config_to_uc(self, config: DictConfig, name: str) -> str:
        """
        Save configuration to Unity Catalog volume

        Args:
            config: Configuration to save
            name: Configuration name

        Returns:
            Path where config was saved
        """
        config_path = path_manager.get_volume_path(
            "configs", "saved", f"{name}.yaml"
        )

        # Ensure directory exists
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)

        # Save config
        OmegaConf.save(config, config_path)
        logger.info(f"Saved configuration to: {config_path}")

        return config_path

    def load_config_from_uc(self, name: str) -> DictConfig:
        """
        Load configuration from Unity Catalog volume

        Args:
            name: Configuration name

        Returns:
            Loaded configuration
        """
        config_path = path_manager.get_volume_path(
            "configs", "saved", f"{name}.yaml"
        )

        if not Path(config_path).exists():
            raise FileNotFoundError(f"Configuration not found: {config_path}")

        cfg = OmegaConf.load(config_path)
        logger.info(f"Loaded configuration from: {config_path}")

        return cfg

    def list_available_configs(self, category: Optional[str] = None) -> List[str]:
        """
        List available configuration files

        Args:
            category: Optional category to filter ('task', 'models', 'data', 'training')

        Returns:
            List of config keys
        """
        if category:
            return [k for k in self.configs.keys() if k.startswith(f"{category}.")]
        return list(self.configs.keys())

    def create_config_from_widgets(self, dbutils=None) -> DictConfig:
        """
        Create configuration from Databricks widgets

        Args:
            dbutils: Databricks utilities object

        Returns:
            Configuration built from widget values

        Note:
            Requires widgets to be defined in the notebook:
            - task
            - model
            - data
            - learning_rate
            - batch_size
            - epochs
            - job_name
        """
        if dbutils is None:
            logger.warning("dbutils not provided - cannot read widgets")
            return OmegaConf.create({})

        try:
            # Read widget values
            task = dbutils.widgets.get("task")
            model = dbutils.widgets.get("model")
            data = dbutils.widgets.get("data")
            lr = float(dbutils.widgets.get("learning_rate"))
            batch_size = int(dbutils.widgets.get("batch_size"))
            epochs = int(dbutils.widgets.get("epochs"))
            job_name = dbutils.widgets.get("job_name")

            # Build config
            config = self.get_config(
                task=task,
                model=model,
                data=data,
                overrides={
                    "training": {
                        "lr": lr,
                        "batch_size": batch_size,
                        "epochs": epochs
                    },
                    "job_name": job_name
                }
            )

            logger.info(f"Created config from widgets: {job_name}")
            return config

        except Exception as e:
            logger.error(f"Failed to create config from widgets: {e}")
            raise

    def get_default_config(self, config_type: str = "training") -> DictConfig:
        """
        Get default configuration for a type

        Args:
            config_type: Type of config ('training', 'inference', 'evaluation')

        Returns:
            Default configuration
        """
        defaults = {
            "training": {
                "model_name": "PointGroup-PAPER",
                "task": "panoptic",
                "training": {
                    "batch_size": 2,
                    "lr": 0.001,
                    "epochs": 200,
                    "cuda": 0,
                    "num_workers": 4
                },
                "data": {
                    "task": "panoptic",
                    "radius": 8,
                    "grid_size": 0.2,
                    "sampling_format": "cylinder"
                }
            },
            "inference": {
                "model_name": "panoptic_segmentation.models.PointGroup-PAPER",
                "model_version": "latest",
                "device": "cuda",
                "batch_processing": True
            },
            "evaluation": {
                "model_name": "PointGroup-PAPER",
                "stage_name": "test",
                "batch_size": 1,
                "cuda": 0
            }
        }

        if config_type not in defaults:
            logger.warning(f"Unknown config type: {config_type}, returning empty config")
            return OmegaConf.create({})

        return OmegaConf.create(defaults[config_type])


# Global singleton instance
config_manager = DatabricksConfigManager()


def configure_config_manager(base_config_path: str) -> DatabricksConfigManager:
    """
    Configure and return global config manager instance

    Args:
        base_config_path: Path to base configuration directory

    Returns:
        Configured DatabricksConfigManager instance
    """
    global config_manager
    config_manager = DatabricksConfigManager(base_config_path=base_config_path)
    return config_manager


import os
from typing import List
