# LiDAR-D Panoptic Segmentation for Azure Databricks
#
# Databricks Cluster Initialization Script for LiDAR-D Panoptic Segmentation
#
# This script installs all required dependencies for running LiDAR-D Panoptic Segmentation
# on Azure Databricks GPU clusters.
#
# Usage: Add this script to cluster init scripts configuration
#

set -e

echo "=== LiDAR-D Panoptic Segmentation Initialization Script ==="
echo "Starting at: $(date)"

# Log function
log() {
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] $1"
}

log "Step 1: Installing system dependencies"
apt-get update
apt-get install -y --no-install-recommends \
    build-essential \
    libopenblas-dev \
    libsparsehash-dev \
    libosmesa6-dev \
    libglu1-mesa-dev \
    wget \
    git \
    gdal-bin \
    libgdal-dev \
    libgeos-dev \
    libproj-dev \
    libspatialindex-dev

log "Step 2: Verifying CUDA installation"
if ! command -v nvidia-smi &> /dev/null; then
    log "ERROR: CUDA not available - GPU cluster required"
    exit 1
fi

nvidia-smi
log "CUDA toolkit verified"

# Set CUDA environment variables
export TORCH_CUDA_ARCH_LIST="7.0;8.0;9.0"
export FORCE_CUDA=1

log "Step 3: Installing PyTorch and dependencies"
/databricks/python3/bin/pip install --no-cache-dir \
    torch==2.0.1 \
    torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118

log "Step 4: Installing PyTorch Geometric"
/databricks/python3/bin/pip install --no-cache-dir \
    torch-scatter==2.1.1 \
    torch-sparse==0.6.17 \
    torch-cluster==1.6.1 \
    torch-spline-conv==1.2.1 \
    torch-geometric==2.3.1 \
    -f https://data.pyg.org/whl/torch-2.0.1+cu118.html

log "Step 5: Installing MinkowskiEngine (this may take several minutes)"
/databricks/python3/bin/pip install --no-cache-dir \
    -U git+https://github.com/NVIDIA/MinkowskiEngine.git \
    --install-option="--blas=openblas" \
    --install-option="--force_cuda"

if [ $? -eq 0 ]; then
    log "MinkowskiEngine installed successfully"
else
    log "WARNING: MinkowskiEngine installation failed"
fi

log "Step 6: Installing TorchSparse"
/databricks/python3/bin/pip install --no-cache-dir \
    git+https://github.com/mit-han-lab/torchsparse.git@v1.4.0

if [ $? -eq 0 ]; then
    log "TorchSparse installed successfully"
else
    log "WARNING: TorchSparse installation failed"
fi

log "Step 7: Installing torch-points-kernels"
/databricks/python3/bin/pip install --no-cache-dir \
    torch-points-kernels==0.7.0

log "Step 8: Installing point cloud processing libraries"
/databricks/python3/bin/pip install --no-cache-dir \
    open3d==0.12.0 \
    laspy==2.3.0 \
    plyfile==0.7.4 \
    pykdtree==1.3.7

log "Step 9: Installing deep learning utilities"
/databricks/python3/bin/pip install --no-cache-dir \
    hydra-core==1.3.2 \
    omegaconf==2.3.0 \
    h5py==3.9.0 \
    numba==0.57.1 \
    hdbscan==0.8.33 \
    scikit-image==0.21.0 \
    pytorch-metric-learning==2.3.0

log "Step 10: Installing Databricks-specific packages"
/databricks/python3/bin/pip install --no-cache-dir \
    mlflow==2.8.1 \
    databricks-sdk==0.12.0

log "Step 11: Installing GIS libraries for polygon extraction"
/databricks/python3/bin/pip install --no-cache-dir \
    shapely>=2.0.0 \
    pyproj>=3.5.0 \
    fiona>=1.9.0 \
    geopandas>=0.13.0

if [ $? -eq 0 ]; then
    log "GIS libraries installed successfully"
else
    log "WARNING: GIS libraries installation failed - polygon extraction may not work"
fi

log "Step 12: Verifying installations"
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python3 -c "import torch_geometric; print(f'PyTorch Geometric version: {torch_geometric.__version__}')"

# Test MinkowskiEngine
if python3 -c "import MinkowskiEngine" 2>/dev/null; then
    log "✓ MinkowskiEngine import successful"
else
    log "✗ MinkowskiEngine import failed"
fi

# Test TorchSparse
if python3 -c "import torchsparse" 2>/dev/null; then
    log "✓ TorchSparse import successful"
else
    log "✗ TorchSparse import failed"
fi

# Test GIS libraries
if python3 -c "import shapely" 2>/dev/null; then
    log "✓ Shapely import successful"
else
    log "✗ Shapely import failed"
fi

if python3 -c "import geopandas" 2>/dev/null; then
    log "✓ GeoPandas import successful"
else
    log "✗ GeoPandas import failed"
fi

log "Step 13: Creating cache directories"
mkdir -p /local_disk0/tmp/torch_points_cache
chmod 777 /local_disk0/tmp/torch_points_cache

log "Step 14: Cleanup"
apt-get clean
rm -rf /var/lib/apt/lists/*
/databricks/python3/bin/pip cache purge

log "=== Initialization Complete ==="
echo "Finished at: $(date)"
echo ""
echo "Summary:"
echo "  - PyTorch: Installed"
echo "  - PyTorch Geometric: Installed"
echo "  - MinkowskiEngine: $(python3 -c 'import MinkowskiEngine; print(MinkowskiEngine.__version__)' 2>/dev/null || echo 'Failed')"
echo "  - TorchSparse: $(python3 -c 'import torchsparse; print('OK')' 2>/dev/null || echo 'Failed')"
echo "  - Point cloud libraries: Installed"
echo "  - GIS libraries: $(python3 -c 'import shapely, geopandas; print('OK')' 2>/dev/null || echo 'Failed')"
echo "  - MLflow: Installed"
echo ""
echo "Cluster is ready for LiDAR-D Panoptic Segmentation workloads with polygon extraction!"
