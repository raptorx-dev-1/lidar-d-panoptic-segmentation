"""
Databricks-optimized trainer with MLflow integration

Extends the base Trainer class to provide:
- MLflow experiment tracking
- Unity Catalog model registration
- Distributed checkpointing to UC volumes
- Databricks-specific optimizations
"""
import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any
import logging

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from torch_points3d.trainer import Trainer as BaseTrainer
except ImportError:
    BaseTrainer = object
    logging.warning("Could not import base Trainer - using placeholder")

from omegaconf import DictConfig, OmegaConf
import torch

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logging.warning("MLflow not available - experiment tracking disabled")

from ..utils.databricks_paths import path_manager

logger = logging.getLogger(__name__)


class DatabricksTrainer:
    """
    Extended trainer with Databricks-specific features:
    - MLflow experiment tracking (metrics, parameters, artifacts)
    - Unity Catalog model registration
    - Distributed checkpointing to volumes
    - Databricks job integration
    - Optimized GPU utilization
    """

    def __init__(self, cfg: DictConfig, experiment_name: Optional[str] = None):
        """
        Initialize Databricks trainer

        Args:
            cfg: Hydra/OmegaConf configuration
            experiment_name: Optional MLflow experiment name
        """
        self._cfg = cfg
        self._mlflow_run = None
        self._experiment_name = experiment_name

        # Setup MLflow
        if MLFLOW_AVAILABLE:
            self._setup_mlflow(experiment_name)
        else:
            logger.warning("MLflow not available - metrics will not be tracked")

        # Modify config for Databricks paths
        self._cfg = self._adapt_config_for_databricks(cfg)

        # Initialize base trainer if available
        if BaseTrainer != object:
            try:
                self._base_trainer = BaseTrainer(self._cfg)
                logger.info("Initialized base Trainer successfully")
            except Exception as e:
                logger.error(f"Failed to initialize base Trainer: {e}")
                self._base_trainer = None
        else:
            self._base_trainer = None
            logger.warning("Base Trainer not available")

    def _setup_mlflow(self, experiment_name: Optional[str]):
        """Setup MLflow experiment tracking"""
        if not MLFLOW_AVAILABLE:
            return

        if experiment_name:
            # Use user-specific experiment path on Databricks
            username = self._get_username()
            experiment_path = f"/Users/{username}/{experiment_name}"
        else:
            # Use shared experiment
            experiment_path = "/Shared/panoptic_segmentation/training"

        try:
            mlflow.set_experiment(experiment_path)
            logger.info(f"MLflow experiment set to: {experiment_path}")
        except Exception as e:
            logger.error(f"Failed to setup MLflow experiment: {e}")

    def _get_username(self) -> str:
        """Get current Databricks username"""
        username = os.environ.get("DATABRICKS_USER")
        if not username:
            # Try alternate environment variables
            username = os.environ.get("USER", "unknown")
        return username

    def _adapt_config_for_databricks(self, cfg: DictConfig) -> DictConfig:
        """
        Adapt configuration for Databricks environment

        Args:
            cfg: Original configuration

        Returns:
            Modified configuration with Databricks paths
        """
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))

        # Update checkpoint directory to Unity Catalog volume
        if hasattr(cfg, 'training') and hasattr(cfg.training, 'checkpoint_dir'):
            model_name = cfg.get('model_name', 'pointgroup')
            job_name = cfg.get('job_name', 'default')
            cfg.training.checkpoint_dir = path_manager.get_model_path(
                f"{model_name}_{job_name}"
            )
            logger.info(f"Checkpoint directory: {cfg.training.checkpoint_dir}")

        # Update data paths to Unity Catalog
        if hasattr(cfg, 'data') and hasattr(cfg.data, 'dataroot'):
            if not path_manager.is_volume_path(cfg.data.dataroot):
                dataset_name = cfg.data.get('dataset_name', 'treeins')
                cfg.data.dataroot = path_manager.get_data_path(dataset_name)
                logger.info(f"Data root: {cfg.data.dataroot}")

        return cfg

    def train(self):
        """
        Run training with MLflow tracking

        This method wraps the base trainer's train() method and adds:
        - MLflow run management
        - Parameter logging
        - Metric logging
        - Model registration
        """
        if not MLFLOW_AVAILABLE:
            logger.warning("MLflow not available - training without experiment tracking")
            if self._base_trainer:
                return self._base_trainer.train()
            else:
                raise RuntimeError("Base trainer not available")

        # Start MLflow run
        run_name = self._cfg.get('job_name', 'training')
        with mlflow.start_run(run_name=run_name) as run:
            self._mlflow_run = run
            logger.info(f"Started MLflow run: {run.info.run_id}")

            # Log parameters
            self._log_parameters()

            # Log configuration
            self._log_configuration()

            # Run training
            if self._base_trainer:
                # Monkey-patch metric logging
                self._patch_metric_logging()
                result = self._base_trainer.train()
            else:
                logger.error("Cannot train - base trainer not available")
                result = None

            # Register model to Unity Catalog
            self._register_model_to_uc()

            return result

    def _log_parameters(self):
        """Log training parameters to MLflow"""
        if not MLFLOW_AVAILABLE or not self._mlflow_run:
            return

        try:
            params = {
                "model_name": self._cfg.get('model_name', 'unknown'),
                "learning_rate": self._cfg.training.get('lr', 'unknown'),
                "batch_size": self._cfg.training.get('batch_size', 'unknown'),
                "num_epochs": self._cfg.training.get('epochs', 'unknown'),
                "optimizer": self._cfg.training.optimizer.get('class_name', 'unknown')
                            if hasattr(self._cfg.training, 'optimizer') else "unknown",
                "cuda": self._cfg.training.get('cuda', -1),
                "num_workers": self._cfg.training.get('num_workers', 0),
            }

            # Add model-specific parameters
            if hasattr(self._cfg, 'models'):
                model_cfg = self._cfg.models
                if hasattr(model_cfg, 'loss_weights'):
                    for k, v in model_cfg.loss_weights.items():
                        params[f"loss_weight_{k}"] = v

            mlflow.log_params(params)
            logger.info(f"Logged {len(params)} parameters to MLflow")
        except Exception as e:
            logger.error(f"Failed to log parameters: {e}")

    def _log_configuration(self):
        """Log full configuration to MLflow as artifact"""
        if not MLFLOW_AVAILABLE or not self._mlflow_run:
            return

        try:
            config_yaml = OmegaConf.to_yaml(self._cfg)
            mlflow.log_text(config_yaml, "config.yaml")
            logger.info("Logged configuration to MLflow")
        except Exception as e:
            logger.error(f"Failed to log configuration: {e}")

    def _patch_metric_logging(self):
        """Monkey-patch base trainer to log metrics to MLflow"""
        if not self._base_trainer or not MLFLOW_AVAILABLE:
            return

        # Store original methods
        original_log = getattr(self._base_trainer, '_log_epoch_metrics', None)

        def mlflow_log_wrapper(epoch: int, metrics: Dict[str, Any]):
            """Wrapper to log metrics to MLflow"""
            # Call original method if exists
            if original_log:
                original_log(epoch, metrics)

            # Log to MLflow
            try:
                mlflow.log_metrics(metrics, step=epoch)
            except Exception as e:
                logger.error(f"Failed to log metrics to MLflow: {e}")

        # Patch the method
        if hasattr(self._base_trainer, '_log_epoch_metrics'):
            self._base_trainer._log_epoch_metrics = mlflow_log_wrapper

    def _register_model_to_uc(self):
        """Register trained model to Unity Catalog"""
        if not MLFLOW_AVAILABLE or not self._mlflow_run:
            return

        try:
            # Get model from trainer
            if not self._base_trainer or not hasattr(self._base_trainer, '_model'):
                logger.warning("Model not available for registration")
                return

            model = self._base_trainer._model

            # Log PyTorch model to MLflow
            model_name = f"panoptic_segmentation.models.{self._cfg.get('model_name', 'pointgroup')}"

            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
                registered_model_name=model_name
            )

            # Add Unity Catalog metadata tags
            mlflow.set_tags({
                "unity_catalog.catalog": "panoptic_segmentation",
                "unity_catalog.schema": "models",
                "model_type": "panoptic_segmentation",
                "framework": "torch_points3d",
                "architecture": self._cfg.get('model_name', 'unknown'),
                "training_job": self._cfg.get('job_name', 'unknown'),
            })

            logger.info(f"Registered model to Unity Catalog: {model_name}")

        except Exception as e:
            logger.error(f"Failed to register model: {e}")

    def eval(self, stage_name: str = "test"):
        """
        Run evaluation

        Args:
            stage_name: Evaluation stage ('val', 'test')
        """
        if self._base_trainer:
            return self._base_trainer.eval(stage_name=stage_name)
        else:
            raise RuntimeError("Base trainer not available")

    @property
    def model(self):
        """Get the model instance"""
        if self._base_trainer:
            return self._base_trainer._model
        return None

    @property
    def dataset(self):
        """Get the dataset instance"""
        if self._base_trainer:
            return self._base_trainer._dataset
        return None


def create_trainer_from_config(
    config_path: str,
    overrides: Optional[Dict[str, Any]] = None,
    experiment_name: Optional[str] = None
) -> DatabricksTrainer:
    """
    Create trainer from configuration file

    Args:
        config_path: Path to configuration YAML file
        overrides: Optional configuration overrides
        experiment_name: Optional MLflow experiment name

    Returns:
        DatabricksTrainer instance

    Example:
        >>> trainer = create_trainer_from_config(
        ...     config_path="/Workspace/panoptic_segmentation/conf/config.yaml",
        ...     overrides={"training.batch_size": 4},
        ...     experiment_name="my_experiment"
        ... )
        >>> trainer.train()
    """
    # Load configuration
    cfg = OmegaConf.load(config_path)

    # Apply overrides
    if overrides:
        override_cfg = OmegaConf.create(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    return DatabricksTrainer(cfg, experiment_name=experiment_name)
