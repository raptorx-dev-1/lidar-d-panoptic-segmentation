#!/bin/bash
#
# Deploy SegmentAnyTree to Azure Databricks
#
# Usage: ./deploy_to_databricks.sh <workspace_url> [target_path]
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check arguments
if [ $# -lt 1 ]; then
    log_error "Usage: $0 <workspace_url> [target_path]"
    echo ""
    echo "Example:"
    echo "  $0 https://adb-1234567890123456.azuredatabricks.net"
    echo "  $0 https://adb-1234567890123456.azuredatabricks.net /Workspace/custom/path"
    exit 1
fi

WORKSPACE_URL=$1
TARGET_PATH=${2:-/Workspace/panoptic_segmentation}

log_info "Starting deployment to Databricks"
log_info "Workspace: $WORKSPACE_URL"
log_info "Target path: $TARGET_PATH"

# Check if databricks CLI is installed
if ! command -v databricks &> /dev/null; then
    log_error "Databricks CLI not found"
    echo ""
    echo "Install with: pip install databricks-cli"
    echo "Configure with: databricks configure --token"
    exit 1
fi

# Check if databricks is configured
if ! databricks workspace ls / &> /dev/null; then
    log_error "Databricks CLI not configured"
    echo ""
    echo "Configure with: databricks configure --token"
    echo "You will need:"
    echo "  - Databricks Host: $WORKSPACE_URL"
    echo "  - Token: Generate from User Settings → Access Tokens"
    exit 1
fi

log_info "Databricks CLI configured ✓"

# Create target directory
log_info "Creating workspace directory: $TARGET_PATH"
databricks workspace mkdirs "$TARGET_PATH" || log_warn "Directory may already exist"

# Upload source code
log_info "Uploading source code..."
databricks workspace import-dir --overwrite src "$TARGET_PATH/src"

# Upload notebooks
log_info "Uploading notebooks..."
databricks workspace import-dir --overwrite notebooks "$TARGET_PATH/notebooks"

# Upload deployment scripts
log_info "Uploading deployment scripts..."
databricks workspace import-dir --overwrite deployment "$TARGET_PATH/deployment"

# Upload configuration files
log_info "Uploading configuration files..."
databricks workspace import-dir --overwrite conf "$TARGET_PATH/conf"

# Upload tests
log_info "Uploading tests..."
databricks workspace import-dir --overwrite tests "$TARGET_PATH/tests"

# Upload documentation
log_info "Uploading documentation..."
databricks workspace import "$TARGET_PATH/README.md" -f SOURCE --language MD < README.md
databricks workspace import "$TARGET_PATH/README_DATABRICKS.md" -f SOURCE --language MD < README_DATABRICKS.md
databricks workspace import "$TARGET_PATH/REFACTOR_SUMMARY.md" -f SOURCE --language MD < REFACTOR_SUMMARY.md

# Upload requirements
log_info "Uploading requirements.txt..."
databricks workspace import "$TARGET_PATH/requirements.txt" -f SOURCE --language TEXT < requirements.txt

log_info ""
log_info "═══════════════════════════════════════════════════════════"
log_info "         Deployment Complete! ✓"
log_info "═══════════════════════════════════════════════════════════"
log_info ""
log_info "Next steps:"
log_info "1. Create a GPU cluster with init script:"
log_info "   $TARGET_PATH/deployment/scripts/init_panoptic_segmentation.sh"
log_info ""
log_info "2. Run setup notebook:"
log_info "   $TARGET_PATH/notebooks/01_Setup_Environment"
log_info ""
log_info "3. Start training:"
log_info "   $TARGET_PATH/notebooks/02_Training"
log_info ""
log_info "View in workspace:"
log_info "   $WORKSPACE_URL/#workspace$TARGET_PATH"
log_info ""
