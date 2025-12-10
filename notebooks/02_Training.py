# Databricks notebook source
# MAGIC %md
# MAGIC # SegmentAnyTree - Model Training
# MAGIC
# MAGIC Train the PointGroup model for tree instance segmentation on point cloud data.
# MAGIC
# MAGIC This notebook demonstrates:
# MAGIC - Configuration management
# MAGIC - MLflow experiment tracking
# MAGIC - Model training with GPU
# MAGIC - Unity Catalog model registration

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup

# COMMAND ----------

import sys
sys.path.insert(0, '/Workspace/panoptic_segmentation')

from training.databricks_trainer import DatabricksTrainer
from configs.config_manager import config_manager
from omegaconf import OmegaConf
import mlflow
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Configure Training
# MAGIC
# MAGIC Create configuration widgets for interactive parameter tuning.

# COMMAND ----------

# Create widgets for configuration
dbutils.widgets.dropdown("task", "panoptic", ["panoptic", "segmentation"], "Task Type")
dbutils.widgets.dropdown("model", "area4_ablation_3heads_5",
                         ["area4_ablation_3heads_5", "area4_ablation_3heads_6"], "Model")
dbutils.widgets.dropdown("data", "treeins_rad8", ["treeins_rad8"], "Dataset")
dbutils.widgets.text("learning_rate", "0.001", "Learning Rate")
dbutils.widgets.text("batch_size", "2", "Batch Size")
dbutils.widgets.text("epochs", "200", "Epochs")
dbutils.widgets.text("job_name", "databricks_training_run_1", "Job Name")
dbutils.widgets.dropdown("cuda", "0", ["0", "-1"], "CUDA Device (0=GPU, -1=CPU)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Build Configuration

# COMMAND ----------

# Build configuration from widgets
config = config_manager.get_config(
    task=dbutils.widgets.get("task"),
    model=dbutils.widgets.get("model"),
    data=dbutils.widgets.get("data"),
    training="treeins",
    overrides={
        "training": {
            "lr": float(dbutils.widgets.get("learning_rate")),
            "batch_size": int(dbutils.widgets.get("batch_size")),
            "epochs": int(dbutils.widgets.get("epochs")),
            "cuda": int(dbutils.widgets.get("cuda")),
            "num_workers": 4
        },
        "job_name": dbutils.widgets.get("job_name"),
        "model_name": "PointGroup-PAPER"
    }
)

# Display configuration
print("="*60)
print("TRAINING CONFIGURATION")
print("="*60)
print(OmegaConf.to_yaml(config))
print("="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Initialize Trainer

# COMMAND ----------

# Create trainer with MLflow experiment tracking
experiment_name = f"panoptic_segmentation/{dbutils.widgets.get('job_name')}"

trainer = DatabricksTrainer(
    cfg=config,
    experiment_name=experiment_name
)

print(f"✓ Trainer initialized")
print(f"  Experiment: {experiment_name}")
print(f"  Model: {config.get('model_name', 'unknown')}")
print(f"  Device: {'cuda' if config.training.cuda >= 0 else 'cpu'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Start Training
# MAGIC
# MAGIC Training will:
# MAGIC - Log metrics to MLflow
# MAGIC - Save checkpoints to Unity Catalog volume
# MAGIC - Register final model in Unity Catalog

# COMMAND ----------

# Start training
print("Starting training...")
print("This may take several hours depending on:")
print("  - Dataset size")
print("  - Number of epochs")
print("  - GPU specifications")
print("")
print("Monitor progress in:")
print("  1. This notebook cell output")
print("  2. MLflow UI (link below)")
print("="*60)

try:
    result = trainer.train()
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
except Exception as e:
    print("\n" + "="*60)
    print("TRAINING FAILED")
    print("="*60)
    print(f"Error: {e}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. View Results

# COMMAND ----------

# Get current MLflow run
if mlflow.active_run():
    run = mlflow.active_run()
    run_id = run.info.run_id
    experiment_id = run.info.experiment_id

    print("="*60)
    print("TRAINING RESULTS")
    print("="*60)
    print(f"Run ID: {run_id}")
    print(f"Experiment ID: {experiment_id}")
    print(f"Status: {run.info.status}")
    print(f"Duration: {(run.info.end_time - run.info.start_time)/1000:.2f} seconds")
    print("")
    print("View in MLflow UI:")
    print(f"https://<workspace>.cloud.databricks.com/#mlflow/experiments/{experiment_id}/runs/{run_id}")
    print("="*60)
else:
    print("No active MLflow run found")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Display Training Metrics

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt

if mlflow.active_run():
    run_id = mlflow.active_run().info.run_id
    client = mlflow.tracking.MlflowClient()

    # Get loss metrics
    loss_metrics = client.get_metric_history(run_id, "loss")

    if loss_metrics:
        # Convert to DataFrame
        metrics_df = pd.DataFrame([
            {"epoch": m.step, "loss": m.value}
            for m in loss_metrics
        ])

        # Display table
        print("Training Loss History:")
        display(metrics_df)

        # Plot loss curve
        plt.figure(figsize=(10, 6))
        plt.plot(metrics_df['epoch'], metrics_df['loss'], marker='o', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Over Time')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    else:
        print("No loss metrics found")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Verify Model Registration

# COMMAND ----------

# Check registered model in Unity Catalog
model_name = f"panoptic_segmentation.models.{config.get('model_name', 'PointGroup-PAPER')}"

try:
    client = mlflow.tracking.MlflowClient()
    model_info = client.get_registered_model(model_name)

    print("="*60)
    print("REGISTERED MODEL INFO")
    print("="*60)
    print(f"Model Name: {model_info.name}")
    print(f"Creation Time: {model_info.creation_timestamp}")
    print(f"Last Updated: {model_info.last_updated_timestamp}")
    print(f"Description: {model_info.description}")
    print("")
    print("Latest Versions:")
    for version in model_info.latest_versions:
        print(f"  Version {version.version}: {version.current_stage}")
    print("="*60)

except Exception as e:
    print(f"Could not retrieve model info: {e}")
    print("Model may still be registering...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Training Complete!
# MAGIC
# MAGIC ### What's Next?
# MAGIC
# MAGIC 1. **Evaluate Model**: Run validation metrics on test set
# MAGIC 2. **Run Inference**: Open `03_Inference.py` to test on new data
# MAGIC 3. **Model Serving**: Deploy model for production use
# MAGIC
# MAGIC ### Resources
# MAGIC
# MAGIC - Model Checkpoints: `/Volumes/panoptic_segmentation/models/checkpoints/`
# MAGIC - MLflow Experiments: Workspace → Machine Learning → Experiments
# MAGIC - Registered Models: Workspace → Machine Learning → Models
