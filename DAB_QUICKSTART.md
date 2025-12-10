# Databricks Asset Bundle - Quick Start

## 🚀 5-Minute Setup

### 1. Install CLI
```bash
curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sh
```

### 2. Authenticate
```bash
databricks auth login --host https://adb-YOUR-WORKSPACE-ID.YOUR-REGION.azuredatabricks.net
```

### 3. Deploy
```bash
databricks bundle deploy --target dev
```

### 4. Run Setup
```bash
databricks bundle run setup_environment --target dev
```

✅ **Done!** Your infrastructure is deployed.

---

## 📝 Essential Commands

### Deployment
```bash
# Deploy to dev
databricks bundle deploy --target dev

# Deploy to production
databricks bundle deploy --target prod

# Validate before deploying
databricks bundle validate --target dev

# View what will be deployed
databricks bundle summary --target dev
```

### Running Jobs
```bash
# Setup environment
databricks bundle run setup_environment --target dev

# Train model
databricks bundle run train_model --target dev

# Run batch inference
databricks bundle run batch_inference --target dev

# Process single file
databricks bundle run single_file_inference --target dev \
  --param input_path="/Volumes/panoptic_segmentation_dev/datasets/point_clouds/plot1.las"

# Run full pipeline
databricks bundle run end_to_end_pipeline --target dev
```

### Monitoring
```bash
# List jobs
databricks jobs list --output json | jq '.jobs[] | select(.settings.name | contains("[dev]"))'

# Get job runs
databricks jobs runs list --job-id <job-id>

# Get run output
databricks jobs runs get-output --run-id <run-id>
```

### Cleanup
```bash
# Destroy all resources (CAUTION!)
databricks bundle destroy --target dev
```

---

## 🎯 Common Workflows

### First Time Setup
```bash
# 1. Deploy bundle
databricks bundle deploy --target dev

# 2. Initialize environment
databricks bundle run setup_environment --target dev

# 3. Upload sample data to:
#    /Volumes/panoptic_segmentation_dev/datasets/point_clouds/

# 4. Run test inference
databricks bundle run single_file_inference --target dev
```

### Daily Development
```bash
# 1. Make code changes

# 2. Deploy updates
databricks bundle deploy --target dev

# 3. Test changes
databricks bundle run single_file_inference --target dev
```

### Training New Model
```bash
# 1. Prepare training data in:
#    /Volumes/panoptic_segmentation_dev/datasets/point_clouds/

# 2. Run training
databricks bundle run train_model --target dev

# 3. Monitor in MLflow UI
#    Workspace → Experiments → panoptic_segmentation

# 4. Test trained model
databricks bundle run single_file_inference --target dev \
  --param model_version="latest"
```

### Batch Processing
```bash
# 1. Upload files to volume:
#    /Volumes/panoptic_segmentation_dev/datasets/point_clouds/batch/

# 2. Run batch inference
databricks bundle run batch_inference --target dev \
  --param file_pattern="*.las" \
  --param polygon_method="alpha_shape"

# 3. Query results
databricks sql \
  "SELECT * FROM panoptic_segmentation_dev.datasets.inference_results"
```

---

## 🔧 Customization

### Override Parameters
```bash
# Training with custom epochs
databricks bundle run train_model --target dev \
  --param epochs=100 \
  --param batch_size=8

# Inference with different polygon method
databricks bundle run batch_inference --target dev \
  --param polygon_method="convex_hull" \
  --param polygon_crs="EPSG:4326"
```

### Modify Configuration
```bash
# Edit databricks.yml to change defaults
variables:
  cluster_node_type: Standard_NC48ads_A100_v4  # Use larger GPU
  catalog: my_custom_catalog                   # Use custom catalog

# Redeploy
databricks bundle deploy --target dev
```

---

## 🌍 Multi-Environment

### Development
```bash
# Your personal testing environment
databricks bundle deploy --target dev
databricks bundle run setup_environment --target dev

# Resources created:
# - Catalog: panoptic_segmentation_dev
# - Path: /Workspace/Users/your.email@domain.com/lidar_d_panoptic_segmentation
```

### Staging
```bash
# Team integration environment
databricks bundle deploy --target staging

# Resources created:
# - Catalog: panoptic_segmentation_staging
# - Path: /Workspace/lidar_d_panoptic_segmentation_staging
# - Runs as: Service Principal
```

### Production
```bash
# Production environment
databricks bundle deploy --target prod

# Resources created:
# - Catalog: panoptic_segmentation
# - Path: /Workspace/lidar_d_panoptic_segmentation
# - Runs as: Service Principal
```

---

## 🐛 Troubleshooting

### Bundle won't deploy
```bash
# Validate configuration
databricks bundle validate --target dev

# Check YAML syntax
yamllint databricks.yml resources/*.yml
```

### Job fails immediately
```bash
# Check cluster init script logs
# Workspace → Compute → Clusters → Event Log

# View job run details
databricks jobs runs get --run-id <run-id>
```

### Permission denied
```bash
# Ensure you have Unity Catalog permissions:
# - CAN_USE on catalog
# - CAN_USE on schemas
# - CAN_READ_VOLUME and CAN_WRITE_VOLUME on volumes
```

### Init script timeout
```bash
# Common causes:
# 1. PyPI package download slow → Use Databricks artifact repository
# 2. GDAL installation fails → Check apt-get sources
# 3. GPU drivers not available → Verify GPU runtime selected

# View logs in cluster event log
```

---

## 📊 Where to Find Things

### Jobs
```
Workspace → Workflows → Jobs → Filter by "[dev]"
```

### Models
```
Catalog → panoptic_segmentation_dev → models → PointGroup-PAPER
```

### Data
```
Catalog → panoptic_segmentation_dev → datasets → point_clouds
Catalog → panoptic_segmentation_dev → datasets → results
```

### Experiments
```
Workspace → Experiments → panoptic_segmentation
```

### Cluster Policies
```
Workspace → Compute → Policies → [dev] LiDAR Segmentation GPU Policy
```

---

## 🎓 Learn More

- **Full Guide**: [DAB_README.md](DAB_README.md)
- **Implementation Details**: [DAB_SUMMARY.md](DAB_SUMMARY.md)
- **Databricks Docs**: https://docs.databricks.com/dev-tools/bundles/

---

## ⚡ Power User Tips

### 1. Watch mode (auto-deploy on changes)
```bash
# Automatically deploy when files change
databricks bundle deploy --target dev --watch
```

### 2. Run with custom config
```bash
# Override variables for one-off runs
databricks bundle run batch_inference --target dev \
  --var catalog=my_test_catalog \
  --var data_volume=/Volumes/my_test_catalog/datasets/point_clouds
```

### 3. Sync files only (no deployment)
```bash
# Update notebooks without redeploying jobs
databricks bundle sync --target dev
```

### 4. Parallel job execution
```bash
# Run multiple jobs simultaneously
databricks bundle run setup_environment --target dev --no-wait &
databricks bundle run single_file_inference --target dev --no-wait &
wait
```

### 5. View bundle resources
```bash
# See all deployed resources
databricks bundle summary --target dev --output json | jq '.'
```

---

**Quick Reference Version**: 1.0
**Last Updated**: 2025-12-10
