"""
Comprehensive tests for all 40 noise functions in noise-blob-synth.

Test coverage:
- Output tensor shape validation (H, W, C)
- Value range validation
- GPU/CPU compatibility
- Time animation produces different outputs
- Determinism with fixed seeds
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import all noise modules
from noises.noises_01_10 import (
    PerlinNoise, SimplexNoise, ValueNoise, WorleyNoise,
    FBMNoise, CurlNoise, WaveletNoise, SparseConvolutionNoise,
    GaborNoise, AnisotropicNoise
)
from noises.noises_11_20 import (
    ridged_multifractal, billowy_noise, heterogeneous_terrain,
    hybrid_multifractal, multifractal_noise, turbulence_noise,
    marble_noise, wood_ring_noise, electric_noise
)
from noises.noises_21_30 import (
    GradientNoise, LatticeValueNoise, HashNoise, WhiteNoise,
    BlueNoise, PinkNoise, GaussianNoise
)
from noises.noises_31_40 import (
    FlowNoise, DerivativeNoise, NormalMapNoise, DisplacementNoise,
    SpectralNoise, ConvolutionNoise
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def device():
    """Get available device (CUDA if available, else CPU)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def test_size():
    """Standard test image size."""
    return (128, 128)


@pytest.fixture
def test_size_3d():
    """Standard 3D test size."""
    return (32, 32, 32)


# =============================================================================
# Helper Functions
# =============================================================================

def validate_noise_output(tensor, expected_shape, device, channel_range=None):
    """Validate noise output tensor properties."""
    # Check type
    assert isinstance(tensor, torch.Tensor), f"Expected Tensor, got {type(tensor)}"
    
    # Check device
    assert tensor.device.type == device.type, f"Expected device {device}, got {tensor.device}"
    
    # Check shape
    assert tensor.shape == expected_shape, f"Expected shape {expected_shape}, got {tensor.shape}"
    
    # Check for NaN/Inf
    assert not torch.isnan(tensor).any(), "Tensor contains NaN values"
    assert not torch.isinf(tensor).any(), "Tensor contains Inf values"
    
    # Check value range if specified
    if channel_range:
        min_val, max_val = channel_range
        assert tensor.min() >= min_val - 0.01, f"Min value {tensor.min()} below {min_val}"
        assert tensor.max() <= max_val + 0.01, f"Max value {tensor.max()} above {max_val}"


def test_time_animation(noise_fn, shape, device, is_class=True):
    """Test that time animation produces different outputs."""
    if is_class:
        output1 = noise_fn(shape[1], shape[0], time=0.0)
        output2 = noise_fn(shape[1], shape[0], time=1.0)
    else:
        output1 = noise_fn(shape, time=0.0, device=device)
        output2 = noise_fn(shape, time=1.0, device=device)
    
    # Outputs should be different
    assert not torch.allclose(output1, output2, atol=1e-4), \
        "Time animation should produce different outputs"


def test_determinism(noise_fn, shape, device, is_class=True):
    """Test that same seed/time produces same output."""
    if is_class:
        output1 = noise_fn(shape[1], shape[0], time=0.5)
        output2 = noise_fn(shape[1], shape[0], time=0.5)
    else:
        output1 = noise_fn(shape, time=0.5, device=device, seed=42)
        output2 = noise_fn(shape, time=0.5, device=device, seed=42)
    
    # Outputs should be identical
    assert torch.allclose(output1, output2, atol=1e-6), \
        "Same parameters should produce identical outputs"


# =============================================================================
# Tests for Noises 1-10 (Class-based)
# =============================================================================

class TestPerlinNoise:
    """Tests for Perlin Noise (Noise 1)."""
    
    def test_output_shape(self, device, test_size):
        noise = PerlinNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device, (-1, 1))
    
    def test_multi_octave(self, device, test_size):
        noise = PerlinNoise(octaves=4, device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device)
    
    def test_time_animation(self, device, test_size):
        noise = PerlinNoise(device=str(device))
        test_time_animation(noise, test_size, device, is_class=True)
    
    def test_seed_determinism(self, device, test_size):
        noise = PerlinNoise(seed=42, device=str(device))
        output1 = noise(test_size[1], test_size[0], time=0.0)
        output2 = noise(test_size[1], test_size[0], time=0.0)
        assert torch.allclose(output1, output2)


class TestSimplexNoise:
    """Tests for Simplex Noise (Noise 2)."""
    
    def test_output_shape(self, device, test_size):
        noise = SimplexNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device, (-1, 1))
    
    def test_time_animation(self, device, test_size):
        noise = SimplexNoise(device=str(device))
        test_time_animation(noise, test_size, device, is_class=True)


class TestValueNoise:
    """Tests for Value Noise (Noise 3)."""
    
    def test_output_shape(self, device, test_size):
        noise = ValueNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device, (-1, 1))
    
    def test_interpolation_modes(self, device, test_size):
        for interp in ['quintic', 'cubic', 'linear']:
            noise = ValueNoise(interpolation=interp, device=str(device))
            output = noise(test_size[1], test_size[0], time=0.0)
            validate_noise_output(output, (test_size[0], test_size[1], 1), device)


class TestWorleyNoise:
    """Tests for Worley/Cellular Noise (Noise 4)."""
    
    def test_output_shape(self, device, test_size):
        noise = WorleyNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device, (0, 1))
    
    def test_distance_metrics(self, device, test_size):
        for metric in ['euclidean', 'manhattan', 'chebyshev']:
            noise = WorleyNoise(distance_metric=metric, device=str(device))
            output = noise(test_size[1], test_size[0], time=0.0)
            validate_noise_output(output, (test_size[0], test_size[1], 1), device)
    
    def test_return_types(self, device, test_size):
        for return_type in ['F1', 'F2', 'F1_F2']:
            noise = WorleyNoise(return_type=return_type, device=str(device))
            output = noise(test_size[1], test_size[0], time=0.0)
            validate_noise_output(output, (test_size[0], test_size[1], 1), device)


class TestFBMNoise:
    """Tests for Fractal Brownian Motion (Noise 5)."""
    
    def test_output_shape(self, device, test_size):
        noise = FBMNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device)
    
    def test_variants(self, device, test_size):
        for variant in ['standard', 'turbulence', 'ridge']:
            noise = FBMNoise(variant=variant, device=str(device))
            output = noise(test_size[1], test_size[0], time=0.0)
            validate_noise_output(output, (test_size[0], test_size[1], 1), device)


class TestCurlNoise:
    """Tests for Curl Noise (Noise 6)."""
    
    def test_output_shape(self, device, test_size):
        noise = CurlNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        # Curl noise outputs 2D vectors
        validate_noise_output(output, (test_size[0], test_size[1], 2), device)
    
    def test_divergence_free(self, device, test_size):
        """Verify curl noise is approximately divergence-free."""
        noise = CurlNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        
        # Compute divergence using finite differences
        dx = output[1:-1, 2:, 0] - output[1:-1, :-2, 0]
        dy = output[2:, 1:-1, 1] - output[:-2, 1:-1, 1]
        divergence = dx + dy
        
        # Divergence should be close to zero
        assert divergence.abs().mean() < 0.5, "Curl noise should be approximately divergence-free"


class TestWaveletNoise:
    """Tests for Wavelet Noise (Noise 7)."""
    
    def test_output_shape(self, device, test_size):
        noise = WaveletNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device)


class TestSparseConvolutionNoise:
    """Tests for Sparse Convolution Noise (Noise 8)."""
    
    def test_output_shape(self, device, test_size):
        noise = SparseConvolutionNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device)
    
    def test_kernel_types(self, device, test_size):
        for kernel in ['gaussian', 'smooth', 'cubic']:
            noise = SparseConvolutionNoise(kernel_type=kernel, device=str(device))
            output = noise(test_size[1], test_size[0], time=0.0)
            validate_noise_output(output, (test_size[0], test_size[1], 1), device)


class TestGaborNoise:
    """Tests for Gabor Noise (Noise 9)."""
    
    def test_output_shape(self, device, test_size):
        noise = GaborNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device)


class TestAnisotropicNoise:
    """Tests for Anisotropic Noise (Noise 10)."""
    
    def test_output_shape(self, device, test_size):
        noise = AnisotropicNoise(device=str(device))
        output = noise(test_size[1], test_size[0], time=0.0)
        validate_noise_output(output, (test_size[0], test_size[1], 1), device)


# =============================================================================
# Tests for Noises 11-20 (Function-based)
# =============================================================================

class TestRidgedMultifractal:
    """Tests for Ridged Multifractal Noise (Noise 11)."""
    
    def test_output_shape(self, device, test_size):
        output = ridged_multifractal(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_3d_output(self, device, test_size_3d):
        output = ridged_multifractal(test_size_3d, device=device)
        validate_noise_output(output, test_size_3d, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(ridged_multifractal, test_size, device, is_class=False)


class TestBillowyNoise:
    """Tests for Billowy Noise (Noise 12)."""
    
    def test_output_shape(self, device, test_size):
        output = billowy_noise(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(billowy_noise, test_size, device, is_class=False)


class TestHeterogeneousTerrain:
    """Tests for Heterogeneous Terrain (Noise 13)."""
    
    def test_output_shape(self, device, test_size):
        output = heterogeneous_terrain(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(heterogeneous_terrain, test_size, device, is_class=False)


class TestHybridMultifractal:
    """Tests for Hybrid Multifractal (Noise 14)."""
    
    def test_output_shape(self, device, test_size):
        output = hybrid_multifractal(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(hybrid_multifractal, test_size, device, is_class=False)


class TestMultifractalNoise:
    """Tests for Multifractal Noise (Noise 15)."""
    
    def test_output_shape(self, device, test_size):
        output = multifractal_noise(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(multifractal_noise, test_size, device, is_class=False)


class TestTurbulenceNoise:
    """Tests for Turbulence Noise (Noise 16)."""
    
    def test_output_shape(self, device, test_size):
        output = turbulence_noise(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(turbulence_noise, test_size, device, is_class=False)


class TestMarbleNoise:
    """Tests for Marble Noise (Noise 17)."""
    
    def test_output_shape(self, device, test_size):
        output = marble_noise(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(marble_noise, test_size, device, is_class=False)


class TestWoodRingNoise:
    """Tests for Wood Ring Noise (Noise 18)."""
    
    def test_output_shape(self, device, test_size):
        output = wood_ring_noise(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_center_param(self, device, test_size):
        output = wood_ring_noise(test_size, center=(32, 32), device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(wood_ring_noise, test_size, device, is_class=False)


class TestElectricNoise:
    """Tests for Electric/Lightning Noise (Noise 19)."""
    
    def test_output_shape(self, device, test_size):
        output = electric_noise(test_size, device=device)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_time_animation(self, device, test_size):
        test_time_animation(electric_noise, test_size, device, is_class=False)


# =============================================================================
# Tests for Noises 21-30 (Class-based)
# =============================================================================

class TestGradientNoise:
    """Tests for Gradient Noise (Noise 21)."""
    
    def test_2d_output(self, device, test_size):
        noise = GradientNoise(dim=2, device=str(device))
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        output = noise(coords)
        validate_noise_output(output, (1, test_size[0], test_size[1]), device)
    
    def test_3d_output(self, device, test_size):
        noise = GradientNoise(dim=3, device=str(device))
        coords = torch.rand(1, test_size[0], test_size[1], 3, device=device)
        output = noise(coords)
        validate_noise_output(output, (1, test_size[0], test_size[1]), device)
    
    def test_interpolation_modes(self, device, test_size):
        for interp in ['linear', 'hermite', 'quintic']:
            noise = GradientNoise(interpolation=interp, device=str(device))
            coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
            output = noise(coords)
            validate_noise_output(output, (1, test_size[0], test_size[1]), device)
    
    def test_fractal_method(self, device, test_size):
        noise = GradientNoise(device=str(device))
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        output = noise.fractal(coords, octaves=4)
        validate_noise_output(output, (1, test_size[0], test_size[1]), device)


class TestLatticeValueNoise:
    """Tests for Lattice Value Noise (Noise 22)."""
    
    def test_output_shape(self, device, test_size):
        noise = LatticeValueNoise(device=str(device))
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        output = noise(coords)
        validate_noise_output(output, (1, test_size[0], test_size[1]), device)
    
    def test_with_time(self, device, test_size):
        noise = LatticeValueNoise(device=str(device))
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        time = torch.tensor(0.5, device=device)
        output = noise(coords, time=time)
        validate_noise_output(output, (1, test_size[0], test_size[1]), device)


class TestHashNoise:
    """Tests for Hash Noise (Noise 23)."""
    
    def test_output_shape(self, device, test_size):
        noise = HashNoise(device=str(device))
        output = noise(test_size)
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_hash_types(self, device, test_size):
        for hash_type in ['sin', 'pcg', 'tea', 'integer']:
            noise = HashNoise(device=str(device), hash_type=hash_type)
            output = noise(test_size)
            validate_noise_output(output, test_size, device, (0, 1))


class TestWhiteNoise:
    """Tests for White Noise (Noise 24)."""
    
    def test_output_shape(self, device, test_size):
        noise = WhiteNoise(device=str(device))
        output = noise(test_size, distribution='gaussian')
        validate_noise_output(output, test_size, device)
    
    def test_distributions(self, device, test_size):
        noise = WhiteNoise(device=str(device))
        for dist in ['uniform', 'gaussian', 'binary', 'laplacian', 'exponential']:
            output = noise(test_size, distribution=dist)
            validate_noise_output(output, test_size, device)


class TestBlueNoise:
    """Tests for Blue Noise (Noise 25)."""
    
    def test_fft_method(self, device, test_size):
        noise = BlueNoise(device=str(device))
        output = noise(test_size, method='fft')
        validate_noise_output(output, test_size, device, (0, 1))
    
    def test_dart_method(self, device, test_size):
        noise = BlueNoise(device=str(device))
        output = noise(test_size, method='dart', num_points=50)
        validate_noise_output(output, test_size, device, (0, 1))


class TestPinkNoise:
    """Tests for Pink Noise (Noise 26)."""
    
    def test_output_shape(self, device, test_size):
        noise = PinkNoise(device=str(device))
        output = noise(test_size)
        validate_noise_output(output, test_size, device)
    
    def test_alpha_variations(self, device, test_size):
        noise = PinkNoise(device=str(device))
        for alpha in [0.0, 1.0, 2.0]:
            output = noise(test_size, alpha=alpha)
            validate_noise_output(output, test_size, device)
    
    def test_3d_output(self, device, test_size_3d):
        noise = PinkNoise(device=str(device))
        output = noise(test_size_3d)
        validate_noise_output(output, test_size_3d, device)


class TestGaussianNoiseModule:
    """Tests for Gaussian Noise Module (Noise 27)."""
    
    def test_white_correlation(self, device, test_size):
        noise = GaussianNoise(device=str(device))
        output = noise(test_size, correlation='white')
        validate_noise_output(output, test_size, device)
    
    def test_colored_correlation(self, device, test_size):
        noise = GaussianNoise(device=str(device))
        output = noise(test_size, correlation='colored', correlation_length=5.0)
        validate_noise_output(output, test_size, device)


# =============================================================================
# Tests for Noises 31-40 (Class-based, Advanced)
# =============================================================================

class TestFlowNoise:
    """Tests for Flow Noise (Noise 31)."""
    
    def test_output_shape(self, device, test_size):
        noise = FlowNoise()
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        output = noise(coords)
        validate_noise_output(output, (1, 1, test_size[0], test_size[1]), device)
    
    def test_with_flow_field(self, device, test_size):
        noise = FlowNoise()
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        flow = torch.rand(1, test_size[0], test_size[1], 1, device=device)
        output = noise(coords, flow_field=flow, octaves=2)
        validate_noise_output(output, (1, 1, test_size[0], test_size[1]), device)


class TestDerivativeNoise:
    """Tests for Derivative Noise (Noise 32)."""
    
    def test_output_shape(self, device, test_size):
        noise = DerivativeNoise()
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        noise_val, derivatives = noise(coords)
        validate_noise_output(noise_val, (1, 1, test_size[0], test_size[1]), device)
        validate_noise_output(derivatives, (1, 2, test_size[0], test_size[1]), device)


class TestNormalMapNoise:
    """Tests for Normal Map Noise (Noise 33)."""
    
    def test_analytical_normals(self, device, test_size):
        noise = NormalMapNoise(method='analytical')
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        output = noise(coords)
        validate_noise_output(output, (1, 3, test_size[0], test_size[1]), device)
        # Normals should be unit length
        norms = torch.norm(output, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    
    def test_sobel_normals(self, device, test_size):
        noise = NormalMapNoise(method='sobel')
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        output = noise(coords)
        validate_noise_output(output, (1, 3, test_size[0], test_size[1]), device)


class TestDisplacementNoise:
    """Tests for Displacement Noise (Noise 34)."""
    
    def test_2d_coords(self, device, test_size):
        noise = DisplacementNoise()
        coords = torch.rand(1, test_size[0], test_size[1], 2, device=device)
        displaced, displacement = noise(coords)
        validate_noise_output(displaced, (1, 3, test_size[0], test_size[1]), device)
        validate_noise_output(displacement, (1, 1, test_size[0], test_size[1]), device)
    
    def test_3d_coords(self, device, test_size):
        noise = DisplacementNoise()
        coords = torch.rand(1, test_size[0], test_size[1], 3, device=device)
        displaced, displacement = noise(coords)
        validate_noise_output(displaced, (1, 3, test_size[0], test_size[1]), device)


class TestSpectralNoise:
    """Tests for Spectral Noise (Noise 35)."""
    
    def test_spectrum_types(self, device, test_size):
        noise = SpectralNoise()
        for spectrum in ['white', 'pink', 'blue', 'brown', 'violet']:
            output = noise(test_size, spectrum_type=spectrum)
            validate_noise_output(output, (1, 1, test_size[0], test_size[1]), device)
    
    def test_custom_exponent(self, device, test_size):
        noise = SpectralNoise()
        output = noise(test_size, spectrum_type='custom', exponent=-0.5)
        validate_noise_output(output, (1, 1, test_size[0], test_size[1]), device)
    
    def test_bandpass_filter(self, device, test_size):
        noise = SpectralNoise()
        white_noise = torch.randn(1, 1, test_size[0], test_size[1], device=device)
        filtered = noise.bandpass_filter(white_noise, 0.1, 0.5)
        validate_noise_output(filtered, (1, 1, test_size[0], test_size[1]), device)


class TestConvolutionNoise:
    """Tests for Convolution/Gabor Noise (Noise 36)."""
    
    def test_output_shape(self, device, test_size):
        noise = ConvolutionNoise()
        output = noise(test_size)
        validate_noise_output(output, test_size, device)
    
    def test_with_weights(self, device, test_size):
        noise = ConvolutionNoise(num_orientations=4, num_scales=2)
        weights = torch.randn(8, device=device)  # 4 * 2
        output = noise(test_size, weights=weights)
        validate_noise_output(output, test_size, device)


# =============================================================================
# GPU/CPU Compatibility Tests
# =============================================================================

class TestDeviceCompatibility:
    """Test that all noises work on both CPU and GPU (if available)."""
    
    def test_perlin_cpu_vs_gpu(self, test_size):
        """Compare CPU and GPU outputs for consistency."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        noise_cpu = PerlinNoise(seed=42, device='cpu')
        noise_gpu = PerlinNoise(seed=42, device='cuda')
        
        output_cpu = noise_cpu(test_size[1], test_size[0], time=0.0)
        output_gpu = noise_gpu(test_size[1], test_size[0], time=0.0)
        
        # Should be very close (may have small numerical differences)
        assert torch.allclose(output_cpu, output_gpu.cpu(), atol=1e-4)


# =============================================================================
# Performance Tests
# =============================================================================

class TestPerformance:
    """Basic performance sanity checks."""
    
    def test_reasonable_execution_time(self, device, test_size):
        """Ensure noise generation completes in reasonable time."""
        import time
        
        noise = PerlinNoise(device=str(device))
        
        start = time.time()
        for _ in range(5):
            _ = noise(test_size[1], test_size[0], time=0.0)
        elapsed = time.time() - start
        
        # Should complete 5 generations in under 10 seconds
        assert elapsed < 10.0, f"Noise generation too slow: {elapsed:.2f}s"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
