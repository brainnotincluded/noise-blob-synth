#!/bin/bash
# Deploy script for noise-blob-synth
# GPU-accelerated procedural noise and morphing blob synthesis

set -e  # Exit on error

echo "=========================================="
echo "noise-blob-synth Deployment Script"
echo "=========================================="
echo ""

# Configuration
REPO_URL="https://github.com/brainnotincluded/noise-blob-synth.git"
INSTALL_DIR="${INSTALL_DIR:-/opt/noise-blob-synth}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
CREATE_VENV="${CREATE_VENV:-true}"
VENV_PATH="${VENV_PATH:-$INSTALL_DIR/venv}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Helper functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running as root (not recommended for pip install)
if [ "$EUID" -eq 0 ]; then
    log_warn "Running as root. Consider using a non-root user for security."
fi

# Detect OS
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="linux"
    if [ -f /etc/os-release ]; then
        . /etc/os-release
        DISTRO=$NAME
    fi
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macos"
    DISTRO="macOS"
else
    OS="unknown"
    DISTRO="unknown"
fi

log_info "Detected OS: $DISTRO"

# Step 1: Clone repository
echo ""
echo "=========================================="
echo "Step 1: Cloning Repository"
echo "=========================================="

if [ -d "$INSTALL_DIR" ]; then
    log_warn "Directory $INSTALL_DIR already exists."
    read -p "Remove and re-clone? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$INSTALL_DIR"
        git clone "$REPO_URL" "$INSTALL_DIR"
    else
        log_info "Using existing directory. Pulling latest changes..."
        cd "$INSTALL_DIR"
        git pull origin master || git pull origin main
    fi
else
    log_info "Cloning repository to $INSTALL_DIR..."
    git clone "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"

# Step 2: Check Python version
echo ""
echo "=========================================="
echo "Step 2: Python Environment Setup"
echo "=========================================="

PYTHON_CMD="python${PYTHON_VERSION}"
if ! command -v "$PYTHON_CMD" &> /dev/null; then
    PYTHON_CMD="python3"
    if ! command -v "$PYTHON_CMD" &> /dev/null; then
        log_error "Python not found. Please install Python ${PYTHON_VERSION} or later."
        exit 1
    fi
fi

PYTHON_VERSION_CHECK=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
log_info "Using Python: $PYTHON_VERSION_CHECK"

# Step 3: Create virtual environment
echo ""
echo "=========================================="
echo "Step 3: Virtual Environment"
echo "=========================================="

if [ "$CREATE_VENV" = "true" ]; then
    if [ -d "$VENV_PATH" ]; then
        log_warn "Virtual environment already exists at $VENV_PATH"
    else
        log_info "Creating virtual environment at $VENV_PATH..."
        $PYTHON_CMD -m venv "$VENV_PATH"
    fi
    
    # Activate virtual environment
    source "$VENV_PATH/bin/activate"
    log_info "Virtual environment activated"
else
    log_info "Skipping virtual environment creation (CREATE_VENV=false)"
fi

# Upgrade pip
log_info "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Step 4: Install PyTorch with CUDA support
echo ""
echo "=========================================="
echo "Step 4: Installing PyTorch"
echo "=========================================="

# Detect CUDA version if available
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1-2 || echo "")
    if [ -n "$CUDA_VERSION" ]; then
        log_info "Detected CUDA version: $CUDA_VERSION"
    fi
fi

# Install PyTorch with appropriate CUDA version
log_info "Installing PyTorch..."
if command -v nvidia-smi &> /dev/null; then
    log_info "Installing PyTorch with CUDA support..."
    # Try CUDA 12.1 first, fallback to CUDA 11.8
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118 2>/dev/null || \
    pip install torch torchvision
else
    log_warn "No NVIDIA GPU detected. Installing CPU-only PyTorch..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# Step 5: Install dependencies
echo ""
echo "=========================================="
echo "Step 5: Installing Dependencies"
echo "=========================================="

log_info "Installing requirements from requirements.txt..."
pip install -r requirements.txt

log_info "Installing package in editable mode..."
pip install -e .

# Step 6: GPU Testing
echo ""
echo "=========================================="
echo "Step 6: GPU Availability Test"
echo "=========================================="

log_info "Testing GPU availability..."
python3 << 'EOF'
import torch
import sys

print("\n" + "="*50)
print("GPU Information")
print("="*50)
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"GPU count: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Total memory: {props.total_memory / 1e9:.2f} GB")
        print(f"  Compute capability: {props.major}.{props.minor}")
    
    # Test GPU computation
    print("\nTesting GPU tensor operations...")
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.mm(x, y)
    print(f"✓ GPU matrix multiplication test passed: {z.shape}")
    print("\n✅ GPU is ready for noise-blob-synth!")
else:
    print("\n⚠️  WARNING: No GPU detected. Package will run on CPU.")
    print("   Performance will be significantly reduced.")
    print("   For GPU support, install NVIDIA drivers and CUDA toolkit.")

print("="*50)
EOF

# Step 7: Test package imports
echo ""
echo "=========================================="
echo "Step 7: Testing Package Imports"
echo "=========================================="

log_info "Testing package imports..."
python3 << 'EOF'
try:
    import sys
    sys.path.insert(0, 'src')
    
    # Test noise imports
    from noises.noises_01_10 import PerlinNoise, SimplexNoise
    from noises.noises_11_20 import GradientNoise, CellularNoise
    print("✓ Noise modules imported successfully")
    
    # Test blob imports
    from blobs.blobs_01_05 import Metaballs, SuperformulaBlob
    from blobs.blobs_06_10 import VoxelBlob, ParticleBlob
    print("✓ Blob modules imported successfully")
    
    # Test basic functionality
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    noise = PerlinNoise(device=device)
    result = noise.forward(64, 64)
    print(f"✓ Perlin noise test passed: {result.shape}")
    
    blob = Metaballs(64, 64, device=device)
    mask, color = blob.generate()
    print(f"✓ Metaballs test passed: {mask.shape}")
    
    print("\n✅ All package tests passed!")
    
except Exception as e:
    print(f"\n❌ Import test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

# Step 8: Create systemd service (optional)
echo ""
echo "=========================================="
echo "Step 8: Optional Service Setup"
echo "=========================================="

if [ "$OS" = "linux" ] && [ -d "/etc/systemd/system" ]; then
    read -p "Create systemd service for noise-blob-synth? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        SERVICE_FILE="/etc/systemd/system/noise-blob-synth.service"
        
        sudo tee "$SERVICE_FILE" > /dev/null <<EOF
[Unit]
Description=Noise Blob Synthesis Service
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$INSTALL_DIR
Environment=PATH=$VENV_PATH/bin
Environment=PYTHONPATH=$INSTALL_DIR/src
Environment=CUDA_VISIBLE_DEVICES=0
ExecStart=$VENV_PATH/bin/python -m noises.server
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
        
        sudo systemctl daemon-reload
        log_info "Systemd service created: noise-blob-synth.service"
        log_info "Start with: sudo systemctl start noise-blob-synth"
        log_info "Enable on boot: sudo systemctl enable noise-blob-synth"
    fi
fi

# Step 9: Summary
echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo ""
echo "Installation directory: $INSTALL_DIR"
echo "Virtual environment: $VENV_PATH"
echo ""
echo "Quick start:"
echo "  cd $INSTALL_DIR"
if [ "$CREATE_VENV" = "true" ]; then
    echo "  source $VENV_PATH/bin/activate"
fi
echo "  python -c 'from noises.noises_01_10 import PerlinNoise; print(\"Ready!\")'"
echo ""
echo "Run tests:"
echo "  make test"
echo ""
echo "GPU check:"
echo "  make gpu-check"
echo ""
echo "Documentation:"
echo "  $REPO_URL"
echo ""
log_info "Deployment completed successfully! 🎉"
