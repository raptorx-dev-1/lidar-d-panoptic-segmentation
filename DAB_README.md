# Databricks Asset Bundle (DAB) Guide

## Overview

This repository includes a complete Databricks Asset Bundle for deploying and managing the LiDAR-D Panoptic Segmentation platform on Azure Databricks.

## 🏗️ Bundle Structure

```
.
├── databricks.yml                    # Main bundle configuration
├── resources/                        # Job and resource definitions
│   ├── setup_job.yml                # Environment setup job
│   ├── training_job.yml             # Model training job
│   ├── inference_job.yml            # Batch inference job
│   ├── single_inference_job.yml     # Single file inference
│   ├── cluster_policy.yml           # GPU cluster policy
│   └── pipeline.yml                 # End-to-end pipeline
└── deployment/
    └── scripts/
        └── init_panoptic_segmentation.sh  # Cluster init script
```

## 🚀 Quick Start

### Prerequisites

1. **Install Databricks CLI** (>= 0.205.0):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh
   ```

2. **Authenticate** with your workspace:
   ```bash
   databricks auth login --host https://adb-<workspace-id>.<region>.azuredatabricks.net
   ```

3. **Configure workspace** (optional, for non-default profile):
   ```bash
   databricks configure --profile myworkspace
   ```

### Deployment

#### 1. Deploy to Development Environment

```bash
# Deploy all resources
databricks bundle deploy --target dev

# Validate configuration without deploying
databricks bundle validate --target dev
```

#### 2. Deploy to Production Environment

```bash
# Deploy to production (requires service principal)
databricks bundle deploy --target prod
```

## 📋 Available Jobs

The bundle creates the following jobs:

### 1. **Setup Environment**
Initializes Unity Catalog, creates volumes, and verifies GPU environment.

```bash
# Deploy and run
databricks bundle deploy --target dev
databricks bundle run setup_environment --target dev
```

**What it does:**
- Creates Unity Catalog and schemas
- Creates volumes for data, models, and results
- Verifies GPU and dependencies
- Initializes metadata tables

### 2. **Train Model**
Trains PointGroup model with MLflow tracking.

```bash
# Run training job
databricks bundle run train_model --target dev
```

**What it does:**
- Trains panoptic segmentation model
- Logs metrics to MLflow
- Registers model in Unity Catalog
- Validates on test set

**Parameters:**
- `epochs`: Number of training epochs (default: 200)
- `batch_size`: Training batch size (default: 4)
- `learning_rate`: Learning rate (default: 0.001)

### 3. **Batch Inference**
Processes multiple point clouds with Spark and extracts polygons.

```bash
# Run batch inference
databricks bundle run batch_inference --target dev

# With custom parameters
databricks bundle run batch_inference --target dev \
  --param file_pattern="*.las" \
  --param polygon_method="alpha_shape" \
  --param polygon_crs="EPSG:32633"
```

**What it does:**
- Loads model from Unity Catalog
- Processes all files in input volume
- Extracts tree crown polygons
- Saves results to Delta Lake
- Computes summary statistics

**Available Parameters:**
- `file_pattern`: File pattern to process (default: "*.las")
- `polygon_method`: Extraction method (alpha_shape, convex_hull, concave_hull, circle)
- `polygon_crs`: Coordinate reference system (e.g., "EPSG:32633")

### 4. **Single File Inference**
Processes individual files on-demand.

```bash
# Process single file
databricks bundle run single_file_inference --target dev \
  --param input_path="/Volumes/panoptic_segmentation/datasets/point_clouds/plot1.las" \
  --param output_path="/Volumes/panoptic_segmentation/datasets/results/plot1_predicted.las" \
  --param polygon_method="alpha_shape"
```

**What it does:**
- Processes single point cloud file
- Extracts polygons
- Exports to specified format

### 5. **End-to-End Pipeline**
Complete workflow from setup through inference.

```bash
# Run full pipeline
databricks bundle run end_to_end_pipeline --target dev
```

**Pipeline stages:**
1. Setup Environment
2. Train Model
3. Validate Model
4. Batch Inference
5. Compute Metrics

## 🎯 Environment Configuration

### Development (`dev`)

- **Purpose**: Individual developer testing
- **Catalog**: `panoptic_segmentation_dev`
- **Path**: `/Workspace/Users/${user}/lidar_d_panoptic_segmentation`
- **Mode**: Development (resources are prefixed with user name)

```bash
databricks bundle deploy --target dev
```

### Staging (`staging`)

- **Purpose**: Integration testing and QA
- **Catalog**: `panoptic_segmentation_staging`
- **Path**: `/Workspace/lidar_d_panoptic_segmentation_staging`
- **Mode**: Production (uses service principal)

```bash
databricks bundle deploy --target staging
```

### Production (`prod`)

- **Purpose**: Production workloads
- **Catalog**: `panoptic_segmentation`
- **Path**: `/Workspace/lidar_d_panoptic_segmentation`
- **Mode**: Production (uses service principal)

```bash
databricks bundle deploy --target prod
```

## ⚙️ Configuration Variables

Override default variables in deployment:

```yaml
# Custom databricks.yml or via CLI
variables:
  catalog: my_custom_catalog
  cluster_node_type: Standard_NC48ads_A100_v4
  data_volume: /Volumes/my_catalog/datasets/lidar
```

**Available Variables:**

| Variable | Description | Default |
|----------|-------------|---------|
| `catalog` | Unity Catalog name | `panoptic_segmentation` |
| `workspace_path` | Workspace deployment path | `/Workspace/lidar_d_panoptic_segmentation` |
| `cluster_node_type` | GPU node type | `Standard_NC24ads_A100_v4` |
| `cluster_runtime` | Databricks runtime | `13.3.x-gpu-ml-scala2.12` |
| `model_name` | Registered model name | `${catalog}.models.PointGroup-PAPER` |
| `data_volume` | Data volume path | `/Volumes/${catalog}/datasets/point_clouds` |
| `results_volume` | Results volume path | `/Volumes/${catalog}/datasets/results` |

## 🔧 Advanced Usage

### Custom Job Parameters

```bash
# Training with custom parameters
databricks bundle run train_model --target dev \
  --param epochs=100 \
  --param batch_size=8 \
  --param learning_rate=0.0005
```

### View Job Status

```bash
# List all bundle resources
databricks bundle summary --target dev

# Get job status
databricks jobs list --output json | jq '.jobs[] | select(.settings.name | contains("[dev]"))'
```

### Continuous Deployment

Set up GitHub Actions or Azure DevOps:

```yaml
# .github/workflows/deploy.yml
name: Deploy DAB

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: databricks/setup-cli@main
      - name: Deploy to staging
        run: |
          databricks bundle deploy --target staging
        env:
          DATABRICKS_HOST: ${{ secrets.DATABRICKS_HOST }}
          DATABRICKS_TOKEN: ${{ secrets.DATABRICKS_TOKEN }}
```

### Destroy Resources

```bash
# Remove all bundle resources
databricks bundle destroy --target dev
```

⚠️ **Warning**: This will delete all jobs, policies, and related resources!

## 📊 Monitoring and Logs

### View Job Runs

```bash
# List recent runs
databricks jobs runs list --job-id <job-id> --limit 10

# Get run details
databricks jobs runs get --run-id <run-id>

# Get run output
databricks jobs runs get-output --run-id <run-id>
```

### MLflow Tracking

All training runs are tracked in MLflow:

```python
import mlflow

# Set tracking URI
mlflow.set_tracking_uri("databricks")

# Search experiments
experiments = mlflow.search_experiments(filter_string="name LIKE '%panoptic%'")

# Get runs
runs = mlflow.search_runs(experiment_ids=[exp.experiment_id for exp in experiments])
```

### Query Results

```sql
-- View inference results
SELECT * FROM panoptic_segmentation.datasets.inference_results
WHERE status = 'success'
ORDER BY num_instances DESC;

-- View pipeline metrics
SELECT * FROM panoptic_segmentation.datasets.pipeline_metrics
ORDER BY execution_time DESC;
```

## 🔐 Service Principal Setup

For staging and production deployments:

### 1. Create Service Principal

```bash
# Azure AD
az ad sp create-for-rbac --name "lidar-segmentation-sp"

# Get application ID
export SP_APP_ID="<application-id>"
```

### 2. Grant Workspace Access

In Databricks workspace:
1. Navigate to **Admin Settings** → **Service Principals**
2. Add the service principal
3. Grant necessary permissions

### 3. Configure Bundle

```yaml
# databricks.yml
targets:
  prod:
    run_as:
      service_principal_name: ${var.prod_sp_application_id}
```

### 4. Set Environment Variable

```bash
export DATABRICKS_SP_CLIENT_ID="<client-id>"
export DATABRICKS_SP_CLIENT_SECRET="<client-secret>"
```

## 🛠️ Troubleshooting

### Common Issues

#### 1. Bundle Validation Errors

```bash
# Validate configuration
databricks bundle validate --target dev

# Check for syntax errors
yamllint databricks.yml
```

#### 2. Job Failures

```bash
# Get error details
databricks jobs runs get --run-id <run-id>

# View logs in workspace UI
# Workflow → Job Runs → Click on failed run → View logs
```

#### 3. Init Script Failures

Check cluster event logs:
1. Navigate to **Compute** → **All-purpose Clusters**
2. Select your cluster
3. Click **Event Log** tab
4. Look for init script errors

#### 4. Permission Issues

Ensure service principal or user has:
- `CAN_MANAGE` on Unity Catalog
- `CAN_USE` on schemas and volumes
- `CAN_MANAGE_PRODUCTION` on models (for registration)

## 📚 Additional Resources

- **Databricks Asset Bundles**: https://docs.databricks.com/dev-tools/bundles/
- **CLI Reference**: https://docs.databricks.com/dev-tools/cli/
- **Unity Catalog**: https://docs.databricks.com/data-governance/unity-catalog/
- **MLflow**: https://mlflow.org/docs/latest/index.html

## 🆘 Support

For issues specific to this bundle:
1. Check the [GitHub Issues](https://github.com/your-org/lidar-d-panoptic-segmentation/issues)
2. Review job logs in Databricks workspace
3. Validate configuration with `databricks bundle validate`

For general DAB questions:
- [Databricks Community Forums](https://community.databricks.com/)
- [Databricks Documentation](https://docs.databricks.com/)
