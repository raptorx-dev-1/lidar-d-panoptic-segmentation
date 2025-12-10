"""
Databricks-optimized inference pipeline with Unity Catalog integration

Provides scalable inference for point cloud segmentation:
- Unity Catalog model loading
- Batch processing with Spark
- Results saved to Delta Lake
- Distributed processing for large datasets
- Optional polygon extraction for tree instances
"""
import sys
import os
from pathlib import Path
from typing import List, Union, Optional, Dict, Any
import logging
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
from torch_geometric.data import Data

try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logging.warning("MLflow not available - model loading from UC disabled")

from ..utils.databricks_paths import path_manager
from .polygon_extraction import TreePolygonExtractor, GISExporter, extract_tree_polygons

logger = logging.getLogger(__name__)


class DatabricksInferencePipeline:
    """
    Inference pipeline optimized for Databricks with:
    - Unity Catalog model loading via MLflow
    - Batch processing with Spark UDFs
    - Results saved to Delta Lake
    - GPU-accelerated processing
    - Support for large point clouds via tiling
    """

    def __init__(self,
                 model_name: str,
                 model_version: Optional[str] = None,
                 device: str = "cuda"):
        """
        Initialize inference pipeline

        Args:
            model_name: UC registered model name (e.g., "panoptic_segmentation.models.PointGroup-PAPER")
            model_version: Model version, defaults to latest
            device: torch device ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.model_version = model_version or "latest"
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load model from Unity Catalog
        self.model = self._load_model_from_uc(model_name, self.model_version)
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Model loaded and ready on {self.device}")
        else:
            logger.error("Failed to load model")

    def _load_model_from_uc(self, model_name: str, version: str):
        """
        Load model from Unity Catalog via MLflow

        Args:
            model_name: Full model name in UC
            version: Model version ('latest' or specific version number)

        Returns:
            Loaded PyTorch model or None if failed
        """
        if not MLFLOW_AVAILABLE:
            logger.error("MLflow not available - cannot load model from UC")
            return None

        try:
            model_uri = f"models:/{model_name}/{version}"
            logger.info(f"Loading model from: {model_uri}")

            # Load using MLflow
            model = mlflow.pytorch.load_model(model_uri, map_location=self.device)
            logger.info(f"Successfully loaded model: {model_name} v{version}")
            return model

        except Exception as e:
            logger.error(f"Failed to load model from UC: {e}")
            return None

    def process_file(self,
                     input_path: str,
                     output_path: str,
                     config: Optional[Dict[str, Any]] = None,
                     extract_polygons: bool = False,
                     polygon_method: str = "alpha_shape",
                     polygon_crs: Optional[str] = None,
                     polygon_output_path: Optional[str] = None,
                     polygon_output_format: str = "geojson") -> Dict[str, Any]:
        """
        Process single point cloud file

        Args:
            input_path: Path to input LAS/PLY file (can be UC volume path)
            output_path: Path to save results (can be UC volume path)
            config: Optional inference configuration
            extract_polygons: If True, extract 2D polygons for each tree instance
            polygon_method: Polygon extraction method ('alpha_shape', 'convex_hull', 'concave_hull', 'circle')
            polygon_crs: CRS for polygon coordinates (e.g., 'EPSG:32633'). If None, uses source CRS
            polygon_output_path: Path to save polygons. If None, derives from output_path
            polygon_output_format: Format for polygon export ('geojson', 'shapefile', 'geopackage', 'csv')

        Returns:
            Dictionary with inference results metadata
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        config = config or {}
        logger.info(f"Processing file: {input_path}")

        try:
            # 1. Load point cloud
            points, features, metadata = self._load_point_cloud(input_path)
            logger.debug(f"Loaded {len(points)} points")

            # 2. Coordinate normalization (UTM to local)
            points_local, offset = self._normalize_coordinates(points)

            # 3. Prepare data for model
            data = self._prepare_batch(points_local, features)

            # 4. Run inference
            with torch.no_grad():
                output = self.model(data)

            # 5. Extract results
            semantic_pred = output.semantic_logits.argmax(dim=1).cpu().numpy()
            instance_pred = self._extract_instances(output)

            # 6. Denormalize coordinates
            points_original = self._denormalize_coordinates(points_local.cpu().numpy(), offset)

            # 7. Save results
            self._save_results(
                output_path,
                points_original,
                semantic_pred,
                instance_pred,
                metadata
            )

            # 8. Extract polygons if requested
            polygon_results = None
            if extract_polygons and len(instance_pred) > 0:
                polygon_results = self._extract_and_save_polygons(
                    points_original,
                    instance_pred,
                    semantic_pred,
                    method=polygon_method,
                    crs=polygon_crs or metadata.get('crs'),
                    output_path=polygon_output_path,
                    output_format=polygon_output_format,
                    base_output_path=output_path
                )

            results = {
                "input_file": input_path,
                "output_file": output_path,
                "num_points": len(points),
                "num_instances": len(instance_pred),
                "status": "success"
            }

            if polygon_results:
                results.update({
                    "polygon_file": polygon_results.get("output_path"),
                    "num_polygons": polygon_results.get("num_polygons", 0),
                    "total_area": polygon_results.get("total_area", 0.0)
                })

            logger.info(f"Processing complete: {len(instance_pred)} instances detected")
            if polygon_results:
                logger.info(f"Extracted {polygon_results.get('num_polygons', 0)} polygons")

            return results

        except Exception as e:
            logger.error(f"Error processing file {input_path}: {e}")
            return {
                "input_file": input_path,
                "output_file": output_path,
                "num_points": 0,
                "num_instances": 0,
                "status": "failed",
                "error": str(e)
            }

    def _load_point_cloud(self, file_path: str):
        """
        Load point cloud from file

        Args:
            file_path: Path to LAS/LAZ/PLY file

        Returns:
            Tuple of (points, features, metadata)
        """
        file_ext = Path(file_path).suffix.lower()

        if file_ext in ['.las', '.laz']:
            return self._load_las(file_path)
        elif file_ext == '.ply':
            return self._load_ply(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")

    def _load_las(self, file_path: str):
        """Load LAS/LAZ file"""
        try:
            import laspy
            las = laspy.read(file_path)
            points = torch.tensor(las.xyz, dtype=torch.float32)

            # Extract features (intensity if available)
            if hasattr(las, 'intensity'):
                features = torch.tensor(las.intensity, dtype=torch.float32).unsqueeze(1)
            else:
                features = torch.ones((len(points), 1), dtype=torch.float32)

            metadata = {
                'crs': getattr(las.header, 'parse_crs', lambda: None)(),
                'bounds': las.header.bounds
            }

            return points, features, metadata

        except Exception as e:
            logger.error(f"Failed to load LAS file: {e}")
            raise

    def _load_ply(self, file_path: str):
        """Load PLY file"""
        try:
            from plyfile import PlyData
            ply = PlyData.read(file_path)
            vertex = ply['vertex']

            points = torch.tensor(
                np.column_stack([vertex['x'], vertex['y'], vertex['z']]),
                dtype=torch.float32
            )

            # Try to load features
            if 'intensity' in vertex:
                features = torch.tensor(vertex['intensity'], dtype=torch.float32).unsqueeze(1)
            else:
                features = torch.ones((len(points), 1), dtype=torch.float32)

            metadata = {'format': 'ply'}

            return points, features, metadata

        except Exception as e:
            logger.error(f"Failed to load PLY file: {e}")
            raise

    def _normalize_coordinates(self, points: torch.Tensor):
        """
        Normalize coordinates to local frame

        Args:
            points: Nx3 tensor of XYZ coordinates

        Returns:
            Tuple of (normalized_points, offset)
        """
        # Compute offset (centroid)
        offset = points.mean(dim=0)

        # Center coordinates
        points_local = points - offset

        return points_local, offset.numpy()

    def _denormalize_coordinates(self, points: np.ndarray, offset: np.ndarray):
        """Restore original coordinates"""
        return points + offset

    def _prepare_batch(self, points: torch.Tensor, features: torch.Tensor) -> Data:
        """
        Prepare data batch for model

        Args:
            points: Nx3 point positions
            features: NxF features

        Returns:
            PyTorch Geometric Data object
        """
        batch = torch.zeros(len(points), dtype=torch.long)

        data = Data(
            pos=points.to(self.device),
            x=features.to(self.device),
            batch=batch.to(self.device)
        )

        return data

    def _extract_instances(self, output) -> List[np.ndarray]:
        """
        Extract instance clusters from model output

        Args:
            output: Model output with clusters

        Returns:
            List of instance point indices
        """
        if hasattr(output, 'clusters') and output.clusters is not None:
            instances = [cluster.cpu().numpy() for cluster in output.clusters]
            return instances
        return []

    def _extract_and_save_polygons(self,
                                   points: np.ndarray,
                                   instances: List[np.ndarray],
                                   semantic: np.ndarray,
                                   method: str = "alpha_shape",
                                   crs: Optional[str] = None,
                                   output_path: Optional[str] = None,
                                   output_format: str = "geojson",
                                   base_output_path: str = "") -> Dict[str, Any]:
        """
        Extract and save 2D polygons for tree instances

        Args:
            points: Nx3 point coordinates
            instances: List of instance masks
            semantic: N semantic labels
            method: Polygon extraction method
            crs: Coordinate reference system
            output_path: Output path for polygons
            output_format: Output format
            base_output_path: Base path for deriving output path

        Returns:
            Dictionary with polygon extraction metadata
        """
        try:
            # Create instance label array
            instance_labels = np.zeros(len(points), dtype=np.int32)
            for i, instance_mask in enumerate(instances, start=1):
                instance_labels[instance_mask] = i

            # Determine output path
            if output_path is None:
                base_path = Path(base_output_path)
                output_stem = base_path.stem
                output_dir = base_path.parent / "polygons"
                output_dir.mkdir(parents=True, exist_ok=True)

                extension_map = {
                    'geojson': '.geojson',
                    'shapefile': '.shp',
                    'geopackage': '.gpkg',
                    'csv': '.csv'
                }
                extension = extension_map.get(output_format, '.geojson')
                output_path = str(output_dir / f"{output_stem}_polygons{extension}")

            # Extract polygons using convenience function
            logger.info(f"Extracting polygons using method: {method}")
            polygons = extract_tree_polygons(
                points=points,
                instance_labels=instance_labels,
                method=method,
                crs=crs,
                output_path=output_path,
                output_format=output_format
            )

            # Calculate summary statistics
            total_area = sum(p.get('area', 0) for p in polygons)

            logger.info(f"Extracted {len(polygons)} polygons, total area: {total_area:.2f} m²")

            return {
                "output_path": output_path,
                "num_polygons": len(polygons),
                "total_area": total_area,
                "method": method,
                "crs": crs
            }

        except Exception as e:
            logger.error(f"Failed to extract polygons: {e}")
            return {
                "output_path": None,
                "num_polygons": 0,
                "total_area": 0.0,
                "error": str(e)
            }

    def _save_results(self,
                      output_path: str,
                      points: np.ndarray,
                      semantic: np.ndarray,
                      instances: List[np.ndarray],
                      metadata: Dict):
        """
        Save inference results to file

        Args:
            output_path: Output file path
            points: Nx3 point coordinates
            semantic: N semantic labels
            instances: List of instance masks
            metadata: Original file metadata
        """
        # Create instance labels (0 for no instance, 1+ for instance ID)
        instance_labels = np.zeros(len(points), dtype=np.int32)
        for i, instance_mask in enumerate(instances, start=1):
            instance_labels[instance_mask] = i

        file_ext = Path(output_path).suffix.lower()

        if file_ext in ['.las', '.laz']:
            self._save_las(output_path, points, semantic, instance_labels, metadata)
        elif file_ext == '.ply':
            self._save_ply(output_path, points, semantic, instance_labels)
        else:
            logger.warning(f"Unsupported output format: {file_ext}, saving as PLY")
            self._save_ply(output_path.replace(file_ext, '.ply'), points, semantic, instance_labels)

    def _save_las(self, output_path: str, points: np.ndarray, semantic: np.ndarray,
                  instances: np.ndarray, metadata: Dict):
        """Save results to LAS file"""
        try:
            import laspy

            # Create LAS file
            header = laspy.LasHeader(version="1.4", point_format=6)
            header.offsets = points.min(axis=0)
            header.scales = [0.001, 0.001, 0.001]

            las = laspy.LasData(header)
            las.x = points[:, 0]
            las.y = points[:, 1]
            las.z = points[:, 2]

            # Add predictions as extra dimensions
            las.add_extra_dim(laspy.ExtraBytesParams(
                name="semantic",
                type=np.uint8,
                description="Semantic segmentation labels"
            ))
            las.semantic = semantic.astype(np.uint8)

            las.add_extra_dim(laspy.ExtraBytesParams(
                name="instance",
                type=np.uint16,
                description="Instance segmentation IDs"
            ))
            las.instance = instances.astype(np.uint16)

            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

            las.write(output_path)
            logger.info(f"Saved results to: {output_path}")

        except Exception as e:
            logger.error(f"Failed to save LAS file: {e}")
            raise

    def _save_ply(self, output_path: str, points: np.ndarray,
                  semantic: np.ndarray, instances: np.ndarray):
        """Save results to PLY file"""
        try:
            from plyfile import PlyData, PlyElement

            # Create vertex array with predictions
            vertex = np.array(
                list(zip(
                    points[:, 0], points[:, 1], points[:, 2],
                    semantic, instances
                )),
                dtype=[
                    ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                    ('semantic', 'u1'), ('instance', 'u2')
                ]
            )

            vertex_element = PlyElement.describe(vertex, 'vertex')
            ply_data = PlyData([vertex_element])

            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)

            ply_data.write(output_path)
            logger.info(f"Saved results to: {output_path}")

        except Exception as e:
            logger.error(f"Failed to save PLY file: {e}")
            raise

    def process_batch_spark(self,
                           input_volume_path: str,
                           output_delta_table: str,
                           file_pattern: str = "*.las",
                           output_volume_path: Optional[str] = None,
                           extract_polygons: bool = False,
                           polygon_method: str = "alpha_shape",
                           polygon_crs: Optional[str] = None,
                           polygon_output_format: str = "geojson") -> None:
        """
        Process batch of point clouds using Spark

        Args:
            input_volume_path: Unity Catalog volume path with input files
            output_delta_table: Delta table to save results metadata
            file_pattern: Glob pattern for input files
            output_volume_path: Optional UC volume for output files
            extract_polygons: If True, extract polygons for each file
            polygon_method: Polygon extraction method
            polygon_crs: CRS for polygons
            polygon_output_format: Format for polygon export
        """
        try:
            from pyspark.sql import SparkSession
            from pyspark.sql.functions import udf, col
            from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

            spark = SparkSession.builder.getOrCreate()

            # Get list of files
            files = path_manager.list_files(input_volume_path, file_pattern)
            if not files:
                logger.warning(f"No files found matching {file_pattern} in {input_volume_path}")
                return

            logger.info(f"Found {len(files)} files to process")

            # Create DataFrame with file paths
            file_df = spark.createDataFrame(
                [(str(f),) for f in files],
                ["input_path"]
            )

            # Define output path for each file
            if output_volume_path is None:
                output_volume_path = path_manager.get_volume_path("datasets", "results", "inference")

            # Define UDF for processing (schema includes polygon fields)
            result_schema = StructType([
                StructField("input_file", StringType()),
                StructField("output_file", StringType()),
                StructField("num_points", IntegerType()),
                StructField("num_instances", IntegerType()),
                StructField("status", StringType()),
                StructField("polygon_file", StringType()),
                StructField("num_polygons", IntegerType()),
                StructField("total_area", DoubleType())
            ])

            @udf(returnType=result_schema)
            def process_file_udf(input_path):
                """UDF to process single file"""
                # Generate output path
                filename = Path(input_path).name
                output_path = str(Path(output_volume_path) / filename)

                # Process file with polygon extraction
                result = self.process_file(
                    input_path,
                    output_path,
                    extract_polygons=extract_polygons,
                    polygon_method=polygon_method,
                    polygon_crs=polygon_crs,
                    polygon_output_format=polygon_output_format
                )

                return (
                    result["input_file"],
                    result["output_file"],
                    result["num_points"],
                    result["num_instances"],
                    result["status"],
                    result.get("polygon_file", None),
                    result.get("num_polygons", 0),
                    result.get("total_area", 0.0)
                )

            # Process files
            results_df = file_df.withColumn("result", process_file_udf(col("input_path")))

            # Expand result struct
            results_df = results_df.select(
                col("result.input_file"),
                col("result.output_file"),
                col("result.num_points"),
                col("result.num_instances"),
                col("result.status"),
                col("result.polygon_file"),
                col("result.num_polygons"),
                col("result.total_area")
            )

            # Save to Delta Lake
            results_df.write.format("delta").mode("overwrite").saveAsTable(output_delta_table)

            logger.info(f"Batch processing complete. Results saved to: {output_delta_table}")

        except Exception as e:
            logger.error(f"Failed to process batch with Spark: {e}")
            raise


def load_inference_pipeline(
    model_name: str = "panoptic_segmentation.models.PointGroup-PAPER",
    model_version: str = "latest",
    device: str = "cuda"
) -> DatabricksInferencePipeline:
    """
    Convenience function to load inference pipeline

    Args:
        model_name: UC model name
        model_version: Model version
        device: Compute device

    Returns:
        DatabricksInferencePipeline instance
    """
    return DatabricksInferencePipeline(
        model_name=model_name,
        model_version=model_version,
        device=device
    )
