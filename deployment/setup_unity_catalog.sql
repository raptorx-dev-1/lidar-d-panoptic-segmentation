-- SegmentAnyTree Unity Catalog Setup
-- Run this SQL script in Databricks to create the Unity Catalog structure
--
-- Prerequisites:
-- - Unity Catalog enabled in workspace
-- - CREATE CATALOG permissions
-- - Azure Storage account configured

-- ========================================
-- 1. CREATE CATALOG AND SCHEMAS
-- ========================================

CREATE CATALOG IF NOT EXISTS panoptic_segmentation
COMMENT 'SegmentAnyTree production environment for tree instance segmentation from LiDAR point clouds';

USE CATALOG panoptic_segmentation;

CREATE SCHEMA IF NOT EXISTS models
COMMENT 'Model checkpoints, registered models, and training metrics';

CREATE SCHEMA IF NOT EXISTS datasets
COMMENT 'Point cloud datasets, inference results, and metadata';

CREATE SCHEMA IF NOT EXISTS configs
COMMENT 'Configuration files and experiment settings';

-- ========================================
-- 2. CREATE EXTERNAL VOLUMES
-- ========================================

-- IMPORTANT: Replace <YOUR_STORAGE_ACCOUNT> with your Azure Storage account name

-- Volume for point cloud data
CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.datasets.point_clouds
LOCATION 'abfss://pointclouds@<YOUR_STORAGE_ACCOUNT>.dfs.core.windows.net/'
COMMENT 'Point cloud datasets in LAS/PLY format';

-- Volume for model checkpoints
CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.models.checkpoints
LOCATION 'abfss://models@<YOUR_STORAGE_ACCOUNT>.dfs.core.windows.net/'
COMMENT 'Model weights and training checkpoints';

-- Volume for inference results
CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.datasets.results
LOCATION 'abfss://results@<YOUR_STORAGE_ACCOUNT>.dfs.core.windows.net/'
COMMENT 'Inference predictions and segmentation results';

-- Volume for saved configurations
CREATE EXTERNAL VOLUME IF NOT EXISTS panoptic_segmentation.configs.saved
LOCATION 'abfss://configs@<YOUR_STORAGE_ACCOUNT>.dfs.core.windows.net/'
COMMENT 'Saved experiment configurations and parameters';

-- ========================================
-- 3. CREATE METADATA TABLES
-- ========================================

-- Table for tracking point cloud files
CREATE TABLE IF NOT EXISTS panoptic_segmentation.datasets.point_cloud_files (
    file_id STRING NOT NULL COMMENT 'Unique file identifier (MD5 hash)',
    file_path STRING NOT NULL COMMENT 'Full path to file in UC volume',
    file_size_mb DOUBLE COMMENT 'File size in megabytes',
    num_points BIGINT COMMENT 'Number of points in cloud',
    dataset_split STRING COMMENT 'train, val, or test split',
    forest_type STRING COMMENT 'Forest ecosystem type',
    acquisition_date DATE COMMENT 'Date of data acquisition',
    sensor_type STRING COMMENT 'ALS, TLS, or Drone',
    processing_status STRING COMMENT 'raw, processed, or annotated',
    registered_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP() COMMENT 'Registration timestamp',
    CONSTRAINT pk_file_id PRIMARY KEY (file_id)
)
USING DELTA
COMMENT 'Metadata catalog for point cloud files';

-- Table for training metrics
CREATE TABLE IF NOT EXISTS panoptic_segmentation.models.training_metrics (
    metric_id STRING NOT NULL COMMENT 'Unique metric record ID',
    run_id STRING NOT NULL COMMENT 'MLflow run ID',
    model_name STRING NOT NULL COMMENT 'Model architecture name',
    epoch INTEGER COMMENT 'Training epoch number',
    metric_name STRING NOT NULL COMMENT 'Metric name (loss, mIoU, etc.)',
    metric_value DOUBLE NOT NULL COMMENT 'Metric value',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP() COMMENT 'Metric log timestamp',
    job_name STRING COMMENT 'Training job name',
    CONSTRAINT pk_metric_id PRIMARY KEY (metric_id)
)
USING DELTA
COMMENT 'Training metrics history for all experiments';

-- Table for evaluation results
CREATE TABLE IF NOT EXISTS panoptic_segmentation.models.evaluation_results (
    eval_id STRING NOT NULL COMMENT 'Unique evaluation ID',
    model_name STRING NOT NULL COMMENT 'Model name',
    model_version STRING NOT NULL COMMENT 'Model version',
    test_dataset STRING COMMENT 'Test dataset name',
    overall_accuracy DOUBLE COMMENT 'Overall accuracy',
    mean_iou DOUBLE COMMENT 'Mean Intersection over Union',
    mean_precision DOUBLE COMMENT 'Mean precision',
    mean_recall DOUBLE COMMENT 'Mean recall',
    num_instances_detected INTEGER COMMENT 'Total instances detected',
    num_instances_gt INTEGER COMMENT 'Ground truth instances',
    eval_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP() COMMENT 'Evaluation timestamp',
    CONSTRAINT pk_eval_id PRIMARY KEY (eval_id)
)
USING DELTA
COMMENT 'Model evaluation results on test sets';

-- Table for inference results metadata
CREATE TABLE IF NOT EXISTS panoptic_segmentation.datasets.inference_results (
    result_id STRING NOT NULL COMMENT 'Unique result ID',
    input_file STRING NOT NULL COMMENT 'Input file path',
    output_file STRING NOT NULL COMMENT 'Output file path',
    model_name STRING NOT NULL COMMENT 'Model used for inference',
    model_version STRING NOT NULL COMMENT 'Model version',
    num_points BIGINT COMMENT 'Number of points processed',
    num_instances INTEGER COMMENT 'Number of tree instances detected',
    processing_time_seconds DOUBLE COMMENT 'Processing time in seconds',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP() COMMENT 'Inference timestamp',
    status STRING DEFAULT 'completed' COMMENT 'processing, completed, or failed',
    error_message STRING COMMENT 'Error message if failed',
    CONSTRAINT pk_result_id PRIMARY KEY (result_id)
)
USING DELTA
COMMENT 'Inference results metadata and performance tracking';

-- Table for model registry
CREATE TABLE IF NOT EXISTS panoptic_segmentation.models.model_registry (
    model_id STRING NOT NULL COMMENT 'Unique model ID',
    model_name STRING NOT NULL COMMENT 'Model name',
    model_version STRING NOT NULL COMMENT 'Version number',
    architecture STRING COMMENT 'Model architecture (PointGroup, etc.)',
    training_job STRING COMMENT 'Training job name',
    training_date TIMESTAMP COMMENT 'Training completion date',
    best_miou DOUBLE COMMENT 'Best mIoU on validation set',
    num_parameters BIGINT COMMENT 'Number of model parameters',
    checkpoint_path STRING COMMENT 'Path to checkpoint in UC volume',
    mlflow_run_id STRING COMMENT 'MLflow run ID',
    status STRING DEFAULT 'active' COMMENT 'active, archived, or deprecated',
    registered_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP() COMMENT 'Registration timestamp',
    CONSTRAINT pk_model_id PRIMARY KEY (model_id)
)
USING DELTA
COMMENT 'Model registry with versioning and metadata';

-- ========================================
-- 4. CREATE INDEXES FOR PERFORMANCE
-- ========================================

-- Indexes on frequently queried columns
CREATE INDEX IF NOT EXISTS idx_file_path ON panoptic_segmentation.datasets.point_cloud_files (file_path);
CREATE INDEX IF NOT EXISTS idx_dataset_split ON panoptic_segmentation.datasets.point_cloud_files (dataset_split);
CREATE INDEX IF NOT EXISTS idx_run_id ON panoptic_segmentation.models.training_metrics (run_id);
CREATE INDEX IF NOT EXISTS idx_model_version ON panoptic_segmentation.models.model_registry (model_name, model_version);

-- ========================================
-- 5. SET PERMISSIONS (EXAMPLE)
-- ========================================

-- Grant permissions to a user or group
-- Replace <user_or_group> with actual principal

-- GRANT USE CATALOG ON CATALOG panoptic_segmentation TO `user@company.com`;
-- GRANT USE SCHEMA ON SCHEMA panoptic_segmentation.datasets TO `user@company.com`;
-- GRANT USE SCHEMA ON SCHEMA panoptic_segmentation.models TO `user@company.com`;
-- GRANT USE SCHEMA ON SCHEMA panoptic_segmentation.configs TO `user@company.com`;

-- GRANT SELECT, MODIFY ON VOLUME panoptic_segmentation.datasets.point_clouds TO `user@company.com`;
-- GRANT SELECT, MODIFY ON VOLUME panoptic_segmentation.datasets.results TO `user@company.com`;
-- GRANT SELECT, MODIFY ON VOLUME panoptic_segmentation.models.checkpoints TO `user@company.com`;
-- GRANT SELECT, MODIFY ON VOLUME panoptic_segmentation.configs.saved TO `user@company.com`;

-- GRANT SELECT, MODIFY ON TABLE panoptic_segmentation.datasets.point_cloud_files TO `user@company.com`;
-- GRANT SELECT, MODIFY ON TABLE panoptic_segmentation.datasets.inference_results TO `user@company.com`;
-- GRANT SELECT, MODIFY ON TABLE panoptic_segmentation.models.training_metrics TO `user@company.com`;
-- GRANT SELECT, MODIFY ON TABLE panoptic_segmentation.models.evaluation_results TO `user@company.com`;
-- GRANT SELECT, MODIFY ON TABLE panoptic_segmentation.models.model_registry TO `user@company.com`;

-- ========================================
-- 6. VERIFY SETUP
-- ========================================

-- Verify catalogs
SHOW CATALOGS LIKE 'panoptic_segmentation';

-- Verify schemas
SHOW SCHEMAS IN panoptic_segmentation;

-- Verify volumes
SHOW VOLUMES IN panoptic_segmentation.datasets;
SHOW VOLUMES IN panoptic_segmentation.models;
SHOW VOLUMES IN panoptic_segmentation.configs;

-- Verify tables
SHOW TABLES IN panoptic_segmentation.datasets;
SHOW TABLES IN panoptic_segmentation.models;

-- ========================================
-- SETUP COMPLETE
-- ========================================

SELECT 'Unity Catalog setup complete!' AS status;
SELECT 'Next: Run /Workspace/panoptic_segmentation/notebooks/01_Setup_Environment' AS next_step;
