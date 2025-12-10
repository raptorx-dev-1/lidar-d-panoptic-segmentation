"""
Polygon extraction from tree instance point clouds

This module provides tools to convert 3D point cloud instance masks into
2D geometric polygons representing tree crowns/stems with full CRS support.

Features:
- Multiple polygon extraction methods (alpha shapes, convex hull, concave hull)
- CRS transformation and projection
- Export to GeoJSON, Shapefile, GeoPackage
- Polygon metrics and attributes
- Integration with Databricks inference pipeline
"""
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Optional imports with graceful degradation
try:
    from shapely.geometry import Point, Polygon, MultiPolygon
    from shapely.ops import unary_union
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    logger.warning("Shapely not available - polygon extraction will be limited")

try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    GEOPANDAS_AVAILABLE = False
    logger.warning("GeoPandas not available - GIS export will be limited")

try:
    from scipy.spatial import ConvexHull, Delaunay
    from scipy.spatial.distance import cdist
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    logger.warning("SciPy not available - advanced polygon methods unavailable")

try:
    from pyproj import CRS, Transformer
    PYPROJ_AVAILABLE = True
except ImportError:
    PYPROJ_AVAILABLE = False
    logger.warning("PyProj not available - CRS transformations unavailable")


class TreePolygonExtractor:
    """
    Extract 2D polygons from 3D tree instance point clouds

    Supports multiple extraction methods:
    - Convex hull: Fast, simple boundary
    - Alpha shape: Detailed, concave boundary
    - Concave hull: Balance between detail and simplicity
    - Circle fit: Simple circular approximation
    """

    def __init__(self,
                 method: str = "alpha_shape",
                 alpha: float = 2.0,
                 simplify_tolerance: float = 0.1,
                 min_points: int = 3,
                 crs: Optional[str] = None):
        """
        Initialize polygon extractor

        Args:
            method: Extraction method ('alpha_shape', 'convex_hull', 'concave_hull', 'circle')
            alpha: Alpha value for alpha shapes (smaller = more detail)
            simplify_tolerance: Tolerance for polygon simplification (meters)
            min_points: Minimum points required for polygon extraction
            crs: Coordinate reference system (EPSG code or WKT)
        """
        self.method = method
        self.alpha = alpha
        self.simplify_tolerance = simplify_tolerance
        self.min_points = min_points
        self.crs = self._parse_crs(crs)

        # Validate dependencies
        if method in ['alpha_shape', 'concave_hull'] and not SCIPY_AVAILABLE:
            raise ImportError(f"Method '{method}' requires scipy")
        if not SHAPELY_AVAILABLE:
            raise ImportError("Shapely is required for polygon extraction")

    def _parse_crs(self, crs: Optional[str]) -> Optional[CRS]:
        """Parse CRS from various formats"""
        if crs is None:
            return None

        if not PYPROJ_AVAILABLE:
            logger.warning("PyProj not available - CRS ignored")
            return None

        try:
            if isinstance(crs, str):
                if crs.startswith('EPSG:') or crs.isdigit():
                    epsg_code = crs.replace('EPSG:', '')
                    return CRS.from_epsg(int(epsg_code))
                else:
                    return CRS.from_string(crs)
            return CRS.from_user_input(crs)
        except Exception as e:
            logger.error(f"Failed to parse CRS '{crs}': {e}")
            return None

    def extract_polygon(self,
                       points: np.ndarray,
                       instance_id: int,
                       attributes: Optional[Dict] = None) -> Dict:
        """
        Extract polygon from instance point cloud

        Args:
            points: Nx3 array of XYZ coordinates
            instance_id: Instance identifier
            attributes: Optional additional attributes

        Returns:
            Dictionary with polygon geometry and metadata
        """
        if len(points) < self.min_points:
            logger.warning(f"Instance {instance_id} has only {len(points)} points - skipping")
            return None

        # Project to 2D (XY plane)
        points_2d = points[:, :2]

        # Extract polygon based on method
        if self.method == 'convex_hull':
            polygon = self._convex_hull(points_2d)
        elif self.method == 'alpha_shape':
            polygon = self._alpha_shape(points_2d, alpha=self.alpha)
        elif self.method == 'concave_hull':
            polygon = self._concave_hull(points_2d)
        elif self.method == 'circle':
            polygon = self._circle_fit(points_2d)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        if polygon is None or polygon.is_empty:
            logger.warning(f"Failed to extract polygon for instance {instance_id}")
            return None

        # Simplify polygon
        if self.simplify_tolerance > 0:
            polygon = polygon.simplify(self.simplify_tolerance, preserve_topology=True)

        # Calculate metrics
        metrics = self._calculate_metrics(points, polygon)

        # Build result
        result = {
            'instance_id': instance_id,
            'geometry': polygon,
            'area': polygon.area,
            'perimeter': polygon.length,
            'num_points': len(points),
            'z_min': float(points[:, 2].min()),
            'z_max': float(points[:, 2].max()),
            'z_mean': float(points[:, 2].mean()),
            'height': float(points[:, 2].max() - points[:, 2].min()),
            'centroid_x': polygon.centroid.x,
            'centroid_y': polygon.centroid.y,
            **metrics
        }

        # Add custom attributes
        if attributes:
            result.update(attributes)

        return result

    def _convex_hull(self, points_2d: np.ndarray) -> Polygon:
        """Compute convex hull polygon"""
        if not SCIPY_AVAILABLE:
            # Fallback to Shapely's convex hull
            from shapely.geometry import MultiPoint
            return MultiPoint(points_2d).convex_hull

        try:
            hull = ConvexHull(points_2d)
            hull_points = points_2d[hull.vertices]
            return Polygon(hull_points)
        except Exception as e:
            logger.error(f"Convex hull failed: {e}")
            return None

    def _alpha_shape(self, points_2d: np.ndarray, alpha: float) -> Polygon:
        """
        Compute alpha shape (concave hull with alpha parameter)

        Alpha shapes provide detailed boundary representation.
        Smaller alpha = more detail, larger alpha = smoother boundary
        """
        if len(points_2d) < 4:
            return self._convex_hull(points_2d)

        try:
            # Delaunay triangulation
            tri = Delaunay(points_2d)

            # Find edges of triangles
            edges = set()
            edge_points = []

            for simplex in tri.simplices:
                # Calculate circumradius of triangle
                pts = points_2d[simplex]
                a, b, c = pts[0], pts[1], pts[2]

                # Circumradius calculation
                a_len = np.linalg.norm(b - c)
                b_len = np.linalg.norm(a - c)
                c_len = np.linalg.norm(a - b)

                s = (a_len + b_len + c_len) / 2.0
                area = np.sqrt(s * (s - a_len) * (s - b_len) * (s - c_len))

                if area > 1e-10:
                    circum_r = (a_len * b_len * c_len) / (4.0 * area)
                else:
                    circum_r = float('inf')

                # Keep edges if circumradius < alpha
                if circum_r < 1.0 / alpha:
                    for i in range(3):
                        edge = tuple(sorted([simplex[i], simplex[(i + 1) % 3]]))
                        edges.add(edge)

            # Build polygon from edges
            if not edges:
                return self._convex_hull(points_2d)

            # Extract boundary points
            edge_points = list(set([p for edge in edges for p in edge]))
            boundary_points = points_2d[edge_points]

            # Order points by angle from centroid
            centroid = boundary_points.mean(axis=0)
            angles = np.arctan2(boundary_points[:, 1] - centroid[1],
                              boundary_points[:, 0] - centroid[0])
            sorted_indices = np.argsort(angles)
            ordered_points = boundary_points[sorted_indices]

            polygon = Polygon(ordered_points)

            # Ensure valid polygon
            if not polygon.is_valid:
                polygon = polygon.buffer(0)  # Fix self-intersections

            return polygon if polygon.is_valid else self._convex_hull(points_2d)

        except Exception as e:
            logger.error(f"Alpha shape failed: {e}")
            return self._convex_hull(points_2d)

    def _concave_hull(self, points_2d: np.ndarray, k: int = 3) -> Polygon:
        """
        Compute concave hull using k-nearest neighbors

        Provides smoother boundary than alpha shapes
        """
        try:
            from shapely.geometry import MultiPoint

            # Start with convex hull
            multi_point = MultiPoint(points_2d)
            hull = multi_point.convex_hull

            # Iteratively remove points inside the hull
            # This is a simplified concave hull approximation
            exterior_points = []
            for point in points_2d:
                p = Point(point)
                if hull.boundary.distance(p) < 0.5:  # Near boundary
                    exterior_points.append(point)

            if len(exterior_points) < 3:
                return hull

            # Order by angle from centroid
            exterior_points = np.array(exterior_points)
            centroid = exterior_points.mean(axis=0)
            angles = np.arctan2(exterior_points[:, 1] - centroid[1],
                              exterior_points[:, 0] - centroid[0])
            sorted_indices = np.argsort(angles)
            ordered_points = exterior_points[sorted_indices]

            polygon = Polygon(ordered_points)
            return polygon if polygon.is_valid else hull

        except Exception as e:
            logger.error(f"Concave hull failed: {e}")
            return self._convex_hull(points_2d)

    def _circle_fit(self, points_2d: np.ndarray) -> Polygon:
        """Fit a circle to points (simple approximation)"""
        centroid = points_2d.mean(axis=0)
        distances = np.linalg.norm(points_2d - centroid, axis=1)
        radius = np.percentile(distances, 95)  # 95th percentile to handle outliers

        center = Point(centroid)
        circle = center.buffer(radius)
        return circle

    def _calculate_metrics(self, points_3d: np.ndarray, polygon: Polygon) -> Dict:
        """Calculate additional polygon and tree metrics"""
        metrics = {}

        # Circularity (1.0 = perfect circle)
        area = polygon.area
        perimeter = polygon.length
        if perimeter > 0:
            metrics['circularity'] = (4 * np.pi * area) / (perimeter ** 2)
        else:
            metrics['circularity'] = 0.0

        # Elongation (ratio of major to minor axis of bounding ellipse)
        bounds = polygon.bounds  # (minx, miny, maxx, maxy)
        width = bounds[2] - bounds[0]
        height = bounds[3] - bounds[1]
        if min(width, height) > 0:
            metrics['elongation'] = max(width, height) / min(width, height)
        else:
            metrics['elongation'] = 1.0

        # Point density
        metrics['point_density'] = len(points_3d) / area if area > 0 else 0

        # Crown diameter (average of max width and height)
        metrics['crown_diameter'] = (width + height) / 2.0

        # Compactness (Polsby-Popper score)
        if perimeter > 0:
            metrics['compactness'] = (4 * np.pi * area) / (perimeter ** 2)
        else:
            metrics['compactness'] = 0.0

        return metrics

    def extract_batch(self,
                     points: np.ndarray,
                     instance_labels: np.ndarray,
                     attributes: Optional[Dict[int, Dict]] = None) -> List[Dict]:
        """
        Extract polygons for multiple instances

        Args:
            points: Nx3 array of XYZ coordinates
            instance_labels: N array of instance IDs
            attributes: Optional dict mapping instance_id to attributes

        Returns:
            List of polygon dictionaries
        """
        unique_instances = np.unique(instance_labels)
        unique_instances = unique_instances[unique_instances > 0]  # Skip background

        results = []
        for instance_id in unique_instances:
            # Extract points for this instance
            mask = instance_labels == instance_id
            instance_points = points[mask]

            # Get attributes if provided
            attrs = attributes.get(instance_id, {}) if attributes else {}

            # Extract polygon
            result = self.extract_polygon(instance_points, int(instance_id), attrs)
            if result is not None:
                results.append(result)

        logger.info(f"Extracted {len(results)} polygons from {len(unique_instances)} instances")
        return results

    def transform_crs(self,
                     polygons: List[Dict],
                     target_crs: Union[str, CRS]) -> List[Dict]:
        """
        Transform polygon coordinates to different CRS

        Args:
            polygons: List of polygon dictionaries
            target_crs: Target CRS (EPSG code or WKT)

        Returns:
            List of transformed polygon dictionaries
        """
        if not PYPROJ_AVAILABLE:
            logger.error("PyProj required for CRS transformation")
            return polygons

        if self.crs is None:
            logger.error("Source CRS not defined")
            return polygons

        # Parse target CRS
        target = self._parse_crs(target_crs)
        if target is None:
            return polygons

        # Create transformer
        transformer = Transformer.from_crs(self.crs, target, always_xy=True)

        # Transform each polygon
        transformed = []
        for poly_dict in polygons:
            poly = poly_dict['geometry']

            # Transform coordinates
            coords = list(poly.exterior.coords)
            transformed_coords = [
                transformer.transform(x, y) for x, y in coords
            ]

            # Create new polygon
            new_poly = Polygon(transformed_coords)

            # Update polygon and centroid
            poly_dict = poly_dict.copy()
            poly_dict['geometry'] = new_poly
            poly_dict['centroid_x'] = new_poly.centroid.x
            poly_dict['centroid_y'] = new_poly.centroid.y
            poly_dict['area'] = new_poly.area
            poly_dict['perimeter'] = new_poly.length

            transformed.append(poly_dict)

        logger.info(f"Transformed {len(transformed)} polygons to {target.to_string()}")
        return transformed


class GISExporter:
    """Export tree polygons to GIS formats"""

    @staticmethod
    def to_geodataframe(polygons: List[Dict], crs: Optional[str] = None) -> 'gpd.GeoDataFrame':
        """
        Convert polygons to GeoDataFrame

        Args:
            polygons: List of polygon dictionaries
            crs: Coordinate reference system

        Returns:
            GeoDataFrame with polygon geometries and attributes
        """
        if not GEOPANDAS_AVAILABLE:
            raise ImportError("GeoPandas required for GeoDataFrame export")

        if not polygons:
            return gpd.GeoDataFrame()

        # Extract geometries and attributes
        geometries = [p['geometry'] for p in polygons]
        attributes = [{k: v for k, v in p.items() if k != 'geometry'}
                     for p in polygons]

        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(attributes, geometry=geometries, crs=crs)

        return gdf

    @staticmethod
    def to_geojson(polygons: List[Dict],
                   output_path: str,
                   crs: Optional[str] = None) -> None:
        """
        Export polygons to GeoJSON

        Args:
            polygons: List of polygon dictionaries
            output_path: Output file path
            crs: Coordinate reference system
        """
        gdf = GISExporter.to_geodataframe(polygons, crs)
        gdf.to_file(output_path, driver='GeoJSON')
        logger.info(f"Exported {len(polygons)} polygons to GeoJSON: {output_path}")

    @staticmethod
    def to_shapefile(polygons: List[Dict],
                    output_path: str,
                    crs: Optional[str] = None) -> None:
        """
        Export polygons to Shapefile

        Args:
            polygons: List of polygon dictionaries
            output_path: Output file path (.shp)
            crs: Coordinate reference system
        """
        gdf = GISExporter.to_geodataframe(polygons, crs)
        gdf.to_file(output_path, driver='ESRI Shapefile')
        logger.info(f"Exported {len(polygons)} polygons to Shapefile: {output_path}")

    @staticmethod
    def to_geopackage(polygons: List[Dict],
                     output_path: str,
                     layer_name: str = 'trees',
                     crs: Optional[str] = None) -> None:
        """
        Export polygons to GeoPackage

        Args:
            polygons: List of polygon dictionaries
            output_path: Output file path (.gpkg)
            layer_name: Layer name within GeoPackage
            crs: Coordinate reference system
        """
        gdf = GISExporter.to_geodataframe(polygons, crs)
        gdf.to_file(output_path, layer=layer_name, driver='GPKG')
        logger.info(f"Exported {len(polygons)} polygons to GeoPackage: {output_path}")

    @staticmethod
    def to_csv(polygons: List[Dict],
              output_path: str,
              include_wkt: bool = True) -> None:
        """
        Export polygons to CSV with WKT geometries

        Args:
            polygons: List of polygon dictionaries
            output_path: Output file path (.csv)
            include_wkt: Include WKT geometry column
        """
        import csv

        if not polygons:
            return

        # Get all unique keys
        keys = set()
        for p in polygons:
            keys.update(p.keys())
        keys.discard('geometry')
        keys = sorted(keys)

        if include_wkt:
            keys.insert(0, 'geometry_wkt')

        # Write CSV
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()

            for poly in polygons:
                row = {k: poly.get(k, '') for k in keys if k != 'geometry_wkt'}
                if include_wkt:
                    row['geometry_wkt'] = poly['geometry'].wkt
                writer.writerow(row)

        logger.info(f"Exported {len(polygons)} polygons to CSV: {output_path}")


def extract_tree_polygons(points: np.ndarray,
                         instance_labels: np.ndarray,
                         method: str = 'alpha_shape',
                         alpha: float = 2.0,
                         crs: Optional[str] = None,
                         output_path: Optional[str] = None,
                         output_format: str = 'geojson') -> List[Dict]:
    """
    Convenience function to extract tree polygons

    Args:
        points: Nx3 array of XYZ coordinates
        instance_labels: N array of instance IDs
        method: Extraction method
        alpha: Alpha parameter for alpha shapes
        crs: Coordinate reference system
        output_path: Optional output file path
        output_format: Output format ('geojson', 'shapefile', 'geopackage', 'csv')

    Returns:
        List of polygon dictionaries

    Example:
        >>> points = np.random.rand(1000, 3) * 100
        >>> labels = np.random.randint(1, 5, 1000)
        >>> polygons = extract_tree_polygons(
        ...     points, labels,
        ...     method='alpha_shape',
        ...     crs='EPSG:32633',
        ...     output_path='trees.geojson'
        ... )
    """
    # Create extractor
    extractor = TreePolygonExtractor(
        method=method,
        alpha=alpha,
        crs=crs
    )

    # Extract polygons
    polygons = extractor.extract_batch(points, instance_labels)

    # Export if requested
    if output_path and polygons:
        exporter = GISExporter()

        if output_format == 'geojson':
            exporter.to_geojson(polygons, output_path, crs)
        elif output_format == 'shapefile':
            exporter.to_shapefile(polygons, output_path, crs)
        elif output_format == 'geopackage':
            exporter.to_geopackage(polygons, output_path, crs=crs)
        elif output_format == 'csv':
            exporter.to_csv(polygons, output_path)
        else:
            raise ValueError(f"Unknown output format: {output_format}")

    return polygons
