"""
Unit tests for polygon extraction functionality

Tests cover:
- TreePolygonExtractor class
- Different extraction methods
- CRS transformation
- GIS export utilities
- Edge cases and error handling
"""
import sys
import unittest
import numpy as np
from pathlib import Path
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Optional imports with graceful degradation
SHAPELY_AVAILABLE = False
GEOPANDAS_AVAILABLE = False
PYPROJ_AVAILABLE = False

try:
    from shapely.geometry import Polygon, shape
    SHAPELY_AVAILABLE = True
except ImportError:
    pass

try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    pass

try:
    from pyproj import CRS, Transformer
    PYPROJ_AVAILABLE = True
except ImportError:
    pass

from lidar_d_panoptic_segmentation.inference.polygon_extraction import (
    TreePolygonExtractor,
    GISExporter,
    extract_tree_polygons
)


class TestTreePolygonExtractor(unittest.TestCase):
    """Test TreePolygonExtractor class"""

    def setUp(self):
        """Set up test fixtures"""
        # Create simple test point cloud (square of points)
        self.test_points_square = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0.5, 0.5, 0],  # Center point
            [0.25, 0.25, 0],
            [0.75, 0.75, 0]
        ], dtype=np.float32)

        # Create circular test point cloud
        theta = np.linspace(0, 2*np.pi, 20, endpoint=False)
        x = np.cos(theta)
        y = np.sin(theta)
        z = np.zeros_like(x)
        self.test_points_circle = np.column_stack([x, y, z]).astype(np.float32)

        # Temporary directory for output files
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_convex_hull_extraction(self):
        """Test convex hull polygon extraction"""
        extractor = TreePolygonExtractor(method='convex_hull')

        poly_dict = extractor.extract_polygon(
            self.test_points_square,
            instance_id=1
        )

        self.assertIsNotNone(poly_dict)
        self.assertEqual(poly_dict['instance_id'], 1)
        self.assertIn('geometry', poly_dict)
        self.assertIn('area', poly_dict)
        self.assertGreater(poly_dict['area'], 0)

        # Verify it's a valid polygon
        geom = shape(poly_dict['geometry'])
        self.assertTrue(geom.is_valid)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_alpha_shape_extraction(self):
        """Test alpha shape polygon extraction"""
        extractor = TreePolygonExtractor(method='alpha_shape', alpha=2.0)

        poly_dict = extractor.extract_polygon(
            self.test_points_circle,
            instance_id=2
        )

        self.assertIsNotNone(poly_dict)
        self.assertEqual(poly_dict['instance_id'], 2)
        self.assertIn('geometry', poly_dict)

        # Verify polygon is valid
        geom = shape(poly_dict['geometry'])
        self.assertTrue(geom.is_valid)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_circle_fit_extraction(self):
        """Test circle fit polygon extraction"""
        extractor = TreePolygonExtractor(method='circle', num_circle_points=16)

        poly_dict = extractor.extract_polygon(
            self.test_points_circle,
            instance_id=3
        )

        self.assertIsNotNone(poly_dict)
        self.assertEqual(poly_dict['instance_id'], 3)
        self.assertIn('crown_diameter', poly_dict)
        self.assertGreater(poly_dict['crown_diameter'], 0)

        # Circle fit should produce approximately circular polygon
        geom = shape(poly_dict['geometry'])
        self.assertGreater(poly_dict['circularity'], 0.9)  # Should be nearly circular

    def test_min_points_threshold(self):
        """Test that extraction fails with too few points"""
        extractor = TreePolygonExtractor(method='convex_hull', min_points=10)

        # Only 3 points - should fail
        few_points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)

        poly_dict = extractor.extract_polygon(few_points, instance_id=1)

        self.assertIsNone(poly_dict)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_custom_attributes(self):
        """Test that custom attributes are preserved"""
        extractor = TreePolygonExtractor(method='convex_hull')

        custom_attrs = {
            'tree_species': 'pine',
            'height': 15.5,
            'dbh': 0.35
        }

        poly_dict = extractor.extract_polygon(
            self.test_points_square,
            instance_id=1,
            attributes=custom_attrs
        )

        self.assertIsNotNone(poly_dict)
        self.assertEqual(poly_dict['tree_species'], 'pine')
        self.assertEqual(poly_dict['height'], 15.5)
        self.assertEqual(poly_dict['dbh'], 0.35)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_polygon_metrics(self):
        """Test that polygon metrics are calculated correctly"""
        extractor = TreePolygonExtractor(method='convex_hull')

        poly_dict = extractor.extract_polygon(
            self.test_points_square,
            instance_id=1
        )

        # Check that all expected metrics are present
        expected_metrics = [
            'area', 'perimeter', 'num_points', 'point_density',
            'circularity', 'elongation', 'compactness',
            'z_min', 'z_max', 'z_mean'
        ]

        for metric in expected_metrics:
            self.assertIn(metric, poly_dict)
            self.assertIsNotNone(poly_dict[metric])

    @unittest.skipIf(not PYPROJ_AVAILABLE, "PyProj not available")
    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_crs_transformation(self):
        """Test CRS transformation"""
        # Create extractor with UTM CRS
        extractor = TreePolygonExtractor(method='convex_hull', crs='EPSG:32633')

        # Extract polygon
        poly_dict = extractor.extract_polygon(
            self.test_points_square * 1000,  # Scale to meters
            instance_id=1
        )

        # Transform to WGS84
        polygons_wgs84 = extractor.transform_crs([poly_dict], 'EPSG:4326')

        self.assertEqual(len(polygons_wgs84), 1)
        self.assertEqual(polygons_wgs84[0]['crs'], 'EPSG:4326')

        # Coordinates should be different after transformation
        original_geom = shape(poly_dict['geometry'])
        transformed_geom = shape(polygons_wgs84[0]['geometry'])

        original_coords = list(original_geom.exterior.coords)
        transformed_coords = list(transformed_geom.exterior.coords)

        self.assertNotEqual(original_coords, transformed_coords)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_polygon_simplification(self):
        """Test polygon simplification"""
        # Create dense circular point cloud
        theta = np.linspace(0, 2*np.pi, 200, endpoint=False)
        x = np.cos(theta)
        y = np.sin(theta)
        z = np.zeros_like(x)
        dense_circle = np.column_stack([x, y, z]).astype(np.float32)

        # Extract with high simplification tolerance
        extractor = TreePolygonExtractor(
            method='convex_hull',
            simplify_tolerance=0.5
        )

        poly_dict = extractor.extract_polygon(dense_circle, instance_id=1)

        geom = shape(poly_dict['geometry'])
        num_vertices = len(geom.exterior.coords)

        # Simplification should reduce vertex count significantly
        self.assertLess(num_vertices, 50)


class TestGISExporter(unittest.TestCase):
    """Test GIS export utilities"""

    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()

        # Create sample polygon for export
        if SHAPELY_AVAILABLE:
            poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
            self.test_polygon = {
                'instance_id': 1,
                'geometry': poly.__geo_interface__,
                'area': 1.0,
                'perimeter': 4.0
            }
            self.test_polygons = [self.test_polygon]

    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipIf(not GEOPANDAS_AVAILABLE, "GeoPandas not available")
    def test_to_geodataframe(self):
        """Test conversion to GeoDataFrame"""
        gdf = GISExporter.to_geodataframe(self.test_polygons, crs='EPSG:32633')

        self.assertEqual(len(gdf), 1)
        self.assertEqual(gdf.crs.to_string(), 'EPSG:32633')
        self.assertEqual(gdf.loc[0, 'instance_id'], 1)
        self.assertEqual(gdf.loc[0, 'area'], 1.0)

    @unittest.skipIf(not GEOPANDAS_AVAILABLE, "GeoPandas not available")
    def test_to_geojson(self):
        """Test export to GeoJSON"""
        output_path = Path(self.temp_dir) / "test.geojson"

        GISExporter.to_geojson(
            self.test_polygons,
            str(output_path),
            crs='EPSG:32633'
        )

        self.assertTrue(output_path.exists())

        # Read back and verify
        gdf = gpd.read_file(output_path)
        self.assertEqual(len(gdf), 1)
        self.assertEqual(gdf.loc[0, 'instance_id'], 1)

    @unittest.skipIf(not GEOPANDAS_AVAILABLE, "GeoPandas not available")
    def test_to_shapefile(self):
        """Test export to Shapefile"""
        output_path = Path(self.temp_dir) / "test.shp"

        GISExporter.to_shapefile(
            self.test_polygons,
            str(output_path),
            crs='EPSG:32633'
        )

        self.assertTrue(output_path.exists())

        # Read back and verify
        gdf = gpd.read_file(output_path)
        self.assertEqual(len(gdf), 1)

    @unittest.skipIf(not GEOPANDAS_AVAILABLE, "GeoPandas not available")
    def test_to_geopackage(self):
        """Test export to GeoPackage"""
        output_path = Path(self.temp_dir) / "test.gpkg"

        GISExporter.to_geopackage(
            self.test_polygons,
            str(output_path),
            crs='EPSG:32633'
        )

        self.assertTrue(output_path.exists())

        # Read back and verify
        gdf = gpd.read_file(output_path)
        self.assertEqual(len(gdf), 1)

    @unittest.skipIf(not GEOPANDAS_AVAILABLE, "GeoPandas not available")
    def test_to_csv(self):
        """Test export to CSV with WKT"""
        output_path = Path(self.temp_dir) / "test.csv"

        GISExporter.to_csv(
            self.test_polygons,
            str(output_path),
            crs='EPSG:32633'
        )

        self.assertTrue(output_path.exists())

        # Read and verify
        import pandas as pd
        df = pd.read_csv(output_path)
        self.assertEqual(len(df), 1)
        self.assertIn('geometry_wkt', df.columns)
        self.assertEqual(df.loc[0, 'instance_id'], 1)


class TestConvenienceFunction(unittest.TestCase):
    """Test extract_tree_polygons convenience function"""

    def setUp(self):
        """Set up test fixtures"""
        # Create test point cloud with two instances
        self.points = np.array([
            # Instance 1: square
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            # Instance 2: circle
            [5, 5, 0], [6, 5, 0], [5, 6, 0], [4, 5, 0]
        ], dtype=np.float32)

        self.instance_labels = np.array([1, 1, 1, 1, 2, 2, 2, 2])
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_extract_multiple_instances(self):
        """Test extraction of multiple instances"""
        polygons = extract_tree_polygons(
            points=self.points,
            instance_labels=self.instance_labels,
            method='convex_hull'
        )

        self.assertEqual(len(polygons), 2)
        self.assertEqual(polygons[0]['instance_id'], 1)
        self.assertEqual(polygons[1]['instance_id'], 2)

    @unittest.skipIf(not GEOPANDAS_AVAILABLE, "GeoPandas not available")
    def test_extract_with_output(self):
        """Test extraction with file output"""
        output_path = Path(self.temp_dir) / "output.geojson"

        polygons = extract_tree_polygons(
            points=self.points,
            instance_labels=self.instance_labels,
            method='convex_hull',
            crs='EPSG:32633',
            output_path=str(output_path),
            output_format='geojson'
        )

        self.assertEqual(len(polygons), 2)
        self.assertTrue(output_path.exists())

        # Verify file contents
        gdf = gpd.read_file(output_path)
        self.assertEqual(len(gdf), 2)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_different_methods(self):
        """Test different extraction methods"""
        methods = ['convex_hull', 'alpha_shape', 'circle']

        for method in methods:
            with self.subTest(method=method):
                polygons = extract_tree_polygons(
                    points=self.points,
                    instance_labels=self.instance_labels,
                    method=method
                )

                self.assertEqual(len(polygons), 2)
                for poly in polygons:
                    self.assertIn('geometry', poly)
                    self.assertIn('area', poly)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_empty_points(self):
        """Test with empty point array"""
        extractor = TreePolygonExtractor(method='convex_hull')

        empty_points = np.array([], dtype=np.float32).reshape(0, 3)
        poly_dict = extractor.extract_polygon(empty_points, instance_id=1)

        self.assertIsNone(poly_dict)

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_collinear_points(self):
        """Test with collinear points (should fail or create degenerate polygon)"""
        extractor = TreePolygonExtractor(method='convex_hull', min_points=3)

        # All points on a line
        collinear = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [3, 0, 0]
        ], dtype=np.float32)

        poly_dict = extractor.extract_polygon(collinear, instance_id=1)

        # Should either be None or have very small area
        if poly_dict is not None:
            self.assertLess(poly_dict['area'], 1e-6)

    def test_invalid_method(self):
        """Test with invalid extraction method"""
        with self.assertRaises(ValueError):
            TreePolygonExtractor(method='invalid_method')

    @unittest.skipIf(not SHAPELY_AVAILABLE, "Shapely not available")
    def test_no_instances(self):
        """Test with no instances (all zeros)"""
        points = np.random.rand(100, 3).astype(np.float32)
        instance_labels = np.zeros(100, dtype=np.int32)

        polygons = extract_tree_polygons(points, instance_labels, method='convex_hull')

        self.assertEqual(len(polygons), 0)


def run_tests():
    """Run all tests"""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
