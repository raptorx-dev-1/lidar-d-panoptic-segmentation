# Getting Started with LiDAR-D Panoptic Segmentation on Azure Databricks

This guide will walk you through deploying and using LiDAR-D Panoptic Segmentation on Azure Databricks from scratch.

## Prerequisites

Before you begin, ensure you have:

- ✅ Azure subscription with Databricks workspace
- ✅ Unity Catalog enabled in your workspace
- ✅ Azure Storage account for data and models
- ✅ Databricks CLI installed locally
- ✅ Git installed locally

## Step 1: Local Setup

### 1.1 Clone the Repository

```bash
git clone https://github.com/maciekwielgosz/LiDAR-D Panoptic Segmentation.git
cd LiDAR-D Panoptic Segmentation
```

### 1.2 Install Databricks CLI

```bash
pip install databricks-cli
```

### 1.3 Configure Databricks CLI

```bash
databricks configure --token
```

You'll be prompted for:
- **Databricks Host**: Your workspace URL (e.g., `https://adb-1234567890123456.azuredatabricks.net`)
- **Token**: Generate from User Settings → Access Tokens in Databricks UI

## Step 2: Azure Storage Setup

### 2.1 Create Storage Containers

In your Azure Storage account, create the following containers:

- `pointclouds` - For input point cloud data
- `models` - For model checkpoints
- `results` - For inference results
- `configs` - For saved configurations

### 2.2 Note Your Storage Account Name

You'll need this when setting up Unity Catalog. Example: `mystorageaccount`

## Step 3: Deploy to Databricks

### 3.1 Deploy Code

```bash
./deployment/deploy_to_databricks.sh https://your-workspace.azuredatabricks.net
```

This uploads all code, notebooks, and configuration files to `/Workspace/panoptic_segmentation/`

### 3.2 Verify Deployment

Log into Databricks UI and navigate to:
```
Workspace → /Workspace/panoptic_segmentation/
```

You should see:
- `src/` - Source code
- `notebooks/` - Databricks notebooks
- `deployment/` - Deployment scripts
- `conf/` - Configuration files

## Step 4: Create GPU Cluster

### 4.1 Navigate to Compute

In Databricks UI: **Compute → Create Cluster**

### 4.2 Configure Cluster

```yaml
Cluster Name: segment-any-tree-gpu
Databricks Runtime: 13.3 LTS ML (includes Apache Spark 3.4.1, GPU, Scala 2.12)
Node Type:
  Driver: Standard_NC24ads_A100_v4
  Workers: 0 (single-node)
Autopilot: Off
Auto Termination: 30 minutes
```

### 4.3 Add Init Script

Under **Advanced Options → Init Scripts**, add:

```
Workspace: /Workspace/panoptic_segmentation/deployment/scripts/init_panoptic_segmentation.sh
```

### 4.4 Create Cluster

Click **Create Cluster** and wait 10-15 minutes for initialization.

**Note**: The first start takes longer due to compiling MinkowskiEngine.

## Step 5: Setup Unity Catalog

### 5.1 Update SQL Script

1. Open `/Workspace/panoptic_segmentation/deployment/setup_unity_catalog.sql`
2. Replace `<YOUR_STORAGE_ACCOUNT>` with your actual storage account name
3. Update all 4 volume locations

### 5.2 Run SQL Setup

In Databricks UI:

1. Navigate to **SQL → SQL Editor**
2. Copy contents of `setup_unity_catalog.sql`
3. Paste and execute

This creates:
- Catalog: `panoptic_segmentation`
- Schemas: `models`, `datasets`, `configs`
- External volumes linked to Azure Storage
- Metadata tables

### 5.3 Verify

Run:
```sql
SHOW SCHEMAS IN panoptic_segmentation;
SHOW VOLUMES IN panoptic_segmentation.datasets;
SHOW TABLES IN panoptic_segmentation.datasets;
```

## Step 6: Environment Setup

### 6.1 Open Setup Notebook

Navigate to:
```
Workspace → /Workspace/panoptic_segmentation/notebooks/01_Setup_Environment
```

### 6.2 Attach to Cluster

Click **Connect** and select your GPU cluster.

### 6.3 Run All Cells

Click **Run All** or execute cells sequentially.

This notebook will:
- Install Python dependencies
- Verify GPU availability
- Test all installations
- Verify Unity Catalog structure

**Expected time**: 5-10 minutes

### 6.4 Verify Output

Check that all steps show ✓ (checkmarks):

```
✓ Dependencies installed
✓ GPU available: NVIDIA A100-SXM4-80GB
✓ MinkowskiEngine imported successfully
✓ Unity Catalog structure verified
```

## Step 7: Upload Training Data

### 7.1 Prepare Data Locally

Organize your point cloud files:

```
data/
├── train/
│   ├── plot_001.las
│   ├── plot_002.las
│   └── ...
├── val/
│   ├── plot_050.las
│   └── ...
└── test/
    ├── plot_100.las
    └── ...
```

### 7.2 Upload to Azure Storage

**Option A: Azure Storage Explorer**

1. Open Azure Storage Explorer
2. Navigate to your storage account → `pointclouds` container
3. Upload folders: `train/`, `val/`, `test/`

**Option B: Databricks Notebook**

```python
# From a Databricks notebook
dbutils.fs.cp(
    "file:/local/path/to/data/",
    "/Volumes/panoptic_segmentation/datasets/point_clouds/",
    recurse=True
)
```

**Option C: Azure CLI**

```bash
az storage blob upload-batch \
    --account-name <your-storage-account> \
    --destination pointclouds \
    --source ./data/ \
    --pattern "*.las"
```

### 7.3 Register Metadata

Create a notebook cell:

```python
from src.data.databricks_dataset import register_dataset_in_delta

register_dataset_in_delta(
    dataset_path="/Volumes/panoptic_segmentation/datasets/point_clouds",
    catalog="panoptic_segmentation",
    schema="datasets",
    table_name="point_cloud_files"
)
```

## Step 8: Train Your First Model

### 8.1 Open Training Notebook

```
Workspace → /Workspace/panoptic_segmentation/notebooks/02_Training
```

### 8.2 Configure Training Parameters

Update the widgets at the top:

```python
Task Type: panoptic
Model: area4_ablation_3heads_5
Dataset: treeins_rad8
Learning Rate: 0.001
Batch Size: 2  # Adjust for your GPU
Epochs: 200
Job Name: my_first_training_run
```

### 8.3 Run Training

Click **Run All**

Training will:
- Load your dataset from Unity Catalog
- Train the PointGroup model
- Log metrics to MLflow
- Save checkpoints to UC volumes
- Register final model in UC

**Expected time**: 4-6 hours for 200 epochs on A100

### 8.4 Monitor Progress

Track progress in:

1. **Notebook output**: Live training logs
2. **MLflow UI**: Experiments → panoptic_segmentation → your run
3. **Cluster metrics**: GPU utilization, memory

### 8.5 View Results

After training completes:

```python
# In the training notebook
print(f"Final mIoU: {trainer.best_miou}")
print(f"Model registered: panoptic_segmentation.models.PointGroup-PAPER")
```

## Step 9: Run Inference

### 9.1 Quick Test (Single File)

```python
from src.inference.databricks_inference import DatabricksInferencePipeline

# Load trained model
pipeline = DatabricksInferencePipeline(
    model_name="panoptic_segmentation.models.PointGroup-PAPER",
    model_version="latest"
)

# Process a test file
result = pipeline.process_file(
    input_path="/Volumes/panoptic_segmentation/datasets/point_clouds/test/plot_001.las",
    output_path="/Volumes/panoptic_segmentation/datasets/results/plot_001_predicted.las"
)

print(f"Detected {result['num_instances']} trees")
```

### 9.2 Batch Processing

```python
# Process entire directory with Spark
pipeline.process_batch_spark(
    input_volume_path="/Volumes/panoptic_segmentation/datasets/point_clouds/test",
    output_delta_table="panoptic_segmentation.datasets.inference_results",
    file_pattern="*.las"
)
```

### 9.3 View Results

```sql
SELECT
    input_file,
    num_points,
    num_instances,
    processing_time_seconds
FROM panoptic_segmentation.datasets.inference_results
ORDER BY timestamp DESC
```

## Step 10: Download Predictions

### 10.1 Via Databricks UI

1. Navigate to **Data → panoptic_segmentation.datasets → results**
2. Browse files
3. Download individual files

### 10.2 Via Notebook

```python
dbutils.fs.cp(
    "/Volumes/panoptic_segmentation/datasets/results/",
    "file:/local/destination/",
    recurse=True
)
```

### 10.3 Via Azure Storage Explorer

Connect to your storage account and download from `results` container.

## Troubleshooting

### Issue: Cluster Init Failed

**Solution**: Check init script logs:
- Cluster → Event Log → Init Scripts
- Look for MinkowskiEngine compilation errors
- Increase driver memory if needed

### Issue: Out of Memory During Training

**Solution**: Reduce batch size:
```python
config.training.batch_size = 1  # Instead of 2 or 4
```

### Issue: Unity Catalog Permissions

**Solution**: Grant yourself access:
```sql
GRANT USE CATALOG ON CATALOG panoptic_segmentation TO `your.email@company.com`;
GRANT ALL PRIVILEGES ON SCHEMA panoptic_segmentation.datasets TO `your.email@company.com`;
```

### Issue: Model Not Found

**Solution**: Verify model registration:
```python
import mlflow
client = mlflow.tracking.MlflowClient()
models = client.search_registered_models("name='panoptic_segmentation.models.PointGroup-PAPER'")
print(models)
```

## Next Steps

### Production Deployment

1. **Create Databricks Job**:
   - Schedule regular retraining
   - Automate inference on new data
   - Set up alerts

2. **Setup Monitoring**:
   - Create SQL dashboards
   - Track model performance
   - Monitor data drift

3. **Optimize Costs**:
   - Use spot instances
   - Auto-terminate idle clusters
   - Optimize Delta tables

### Advanced Usage

- **Distributed Training**: Scale to multi-GPU
- **Hyperparameter Tuning**: Use Hyperopt
- **Model Serving**: Deploy REST API endpoint
- **Custom Models**: Extend for your use case

## Resources

- **Documentation**: [README_DATABRICKS.md](README_DATABRICKS.md)
- **Technical Details**: [REFACTOR_SUMMARY.md](REFACTOR_SUMMARY.md)
- **API Reference**: [docs/](docs/)
- **Original Paper**: Wielgosz et al. (2024)

## Support

- **Issues**: GitHub Issues
- **Questions**: Discussions
- **Bugs**: Create detailed issue report

---

**Congratulations!** 🎉 You're now running LiDAR-D Panoptic Segmentation on Azure Databricks with Unity Catalog!
