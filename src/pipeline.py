"""
Main Video Generation Pipeline for noise-blob-synth.

This module provides the VideoGenerator class for creating procedural
videos with noise and blob layers.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
import os
from typing import Optional, Dict, Any, List, Callable, Union, Tuple
from dataclasses import dataclass

from .compositor import LayerCompositor, BlendMode
from .noises.noises_01_10 import (
    PerlinNoise, SimplexNoise, ValueNoise, WorleyNoise,
    FBMNoise, CurlNoise, WaveletNoise, SparseConvolutionNoise,
    GaborNoise, AnisotropicNoise
)
from .noises.noises_11_20 import (
    ValueGradientNoise, SpectralNoise, FourierNoise, NoiseDistance,
    GradientDistance, PeriodicNoise, LatticeNoise, CellularNoise,
    HermiteNoise, NoiseQ
)
from .noises.noises_21_30 import (
    PhasorNoise, GradientNoise2, InertialNoise, QuasiCrystal,
    RandomPhaseNoise, SpectralNoise2, InterferenceNoise, GradientNoise3,
    HarmonicNoise, InertialNoise2
)
from .noises.noises_31_40 import (
    SpectralNoise3, DistanceNoise, GradientNoise4, CellularNoise2,
    FourierNoise2, NoiseQ2, LatticeNoise2, HermiteNoise2,
    PeriodicNoise2, WaveNoise
)
from .blobs.blobs_01_05 import (
    Metaballs, SuperformulaBlob, FourierBlob, RadialBlob, LevelSetBlob
)
from .blobs.blobs_06_10 import (
    ParticleBlob, GaussianSplatBlob, DLABlob, ReactionDiffusionBlob, VoronoiBlob
)
from .blobs.blobs_11_15 import (
    SpringBlob, FluidBlob, GravityBlob, ChainBlob, ClusterBlob
)
from .blobs.blobs_16_20 import (
    ClothBlob, CellularAutomataBlob, FractalBlob, BezierBlob, NeuralSDFBlob
)


# Noise type mapping
NOISE_TYPES = {
    # noises_01_10
    'perlin': PerlinNoise,
    'simplex': SimplexNoise,
    'value': ValueNoise,
    'worley': WorleyNoise,
    'fbm': FBMNoise,
    'curl': CurlNoise,
    'wavelet': WaveletNoise,
    'sparse_convolution': SparseConvolutionNoise,
    'sparseconvolution': SparseConvolutionNoise,
    'sparse': SparseConvolutionNoise,
    'gabor': GaborNoise,
    'anisotropic': AnisotropicNoise,
    # noises_11_20
    'value_gradient': ValueGradientNoise,
    'valuegradient': ValueGradientNoise,
    'spectral': SpectralNoise,
    'fourier': FourierNoise,
    'noise_distance': NoiseDistance,
    'noisedistance': NoiseDistance,
    'gradient_distance': GradientDistance,
    'gradientdistance': GradientDistance,
    'periodic': PeriodicNoise,
    'lattice': LatticeNoise,
    'cellular': CellularNoise,
    'hermite': HermiteNoise,
    'noiseq': NoiseQ,
    # noises_21_30
    'phasor': PhasorNoise,
    'gradient2': GradientNoise2,
    'inertial': InertialNoise,
    'quasicrystal': QuasiCrystal,
    'quasi_crystal': QuasiCrystal,
    'random_phase': RandomPhaseNoise,
    'randomphase': RandomPhaseNoise,
    'spectral2': SpectralNoise2,
    'interference': InterferenceNoise,
    'gradient3': GradientNoise3,
    'harmonic': HarmonicNoise,
    'inertial2': InertialNoise2,
    # noises_31_40
    'spectral3': SpectralNoise3,
    'distance': DistanceNoise,
    'gradient4': GradientNoise4,
    'cellular2': CellularNoise2,
    'fourier2': FourierNoise2,
    'noiseq2': NoiseQ2,
    'lattice2': LatticeNoise2,
    'hermite2': HermiteNoise2,
    'periodic2': PeriodicNoise2,
    'wave': WaveNoise,
}

# Blob type mapping
BLOB_TYPES = {
    # blobs_01_05
    'metaballs': Metaballs,
    'superformula': SuperformulaBlob,
    'fourier': FourierBlob,
    'radial': RadialBlob,
    'levelset': LevelSetBlob,
    # blobs_06_10
    'particle': ParticleBlob,
    'gaussian_splat': GaussianSplatBlob,
    'gaussiansplat': GaussianSplatBlob,
    'dla': DLABlob,
    'reaction_diffusion': ReactionDiffusionBlob,
    'reactiondiffusion': ReactionDiffusionBlob,
    'voronoi': VoronoiBlob,
    # blobs_11_15
    'spring': SpringBlob,
    'fluid': FluidBlob,
    'gravity': GravityBlob,
    'chain': ChainBlob,
    'cluster': ClusterBlob,
    # blobs_16_20
    'cloth': ClothBlob,
    'cellular_automata': CellularAutomataBlob,
    'cellularautomata': CellularAutomataBlob,
    'fractal': FractalBlob,
    'bezier': BezierBlob,
    'neural_sdf': NeuralSDFBlob,
    'neuralsdf': NeuralSDFBlob,
}

# Predefined color palettes
PALETTES = {
    'ocean': [(0.0, 0.2, 0.4), (0.0, 0.5, 0.6), (0.2, 0.8, 0.8), (0.9, 1.0, 1.0)],
    'fire': [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)],
    'forest': [(0.05, 0.1, 0.05), (0.1, 0.3, 0.1), (0.2, 0.6, 0.2), (0.6, 0.9, 0.4)],
    'sunset': [(0.2, 0.0, 0.3), (0.6, 0.0, 0.4), (1.0, 0.3, 0.0), (1.0, 0.8, 0.0)],
    'grayscale': [(0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5), (0.75, 0.75, 0.75), (1.0, 1.0, 1.0)],
    'neon': [(0.0, 0.0, 0.1), (0.8, 0.0, 0.8), (0.0, 0.8, 0.8), (0.8, 0.8, 0.0)],
    'magma': [(0.0, 0.0, 0.1), (0.2, 0.0, 0.4), (0.8, 0.0, 0.2), (1.0, 0.4, 0.0), (1.0, 1.0, 0.8)],
    'viridis': [(0.05, 0.0, 0.2), (0.3, 0.1, 0.5), (0.0, 0.5, 0.5), (0.6, 0.9, 0.2), (0.9, 1.0, 0.2)],
}


@dataclass
class Layer:
    """Represents a single layer in the composition."""
    name: str
    generator: nn.Module
    blend_mode: str
    opacity: float = 1.0
    params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.params is None:
            self.params = {}


class VideoGenerator:
    """
    Main video generator for noise-blob-synth.
    
    Combines noise and blob layers to create procedural video content.
    """
    
    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        """
        Initialize video generator.
        
        Args:
            width: Output video width
            height: Output video height
            fps: Frames per second
            device: Device for computation ('cuda' or 'cpu')
            dtype: Data type for tensors
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.device = device
        self.dtype = dtype
        
        # Check CUDA availability
        if device == 'cuda' and not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
            self.device = 'cpu'
        
        self.layers: List[Layer] = []
        self.palette: Optional[List[Tuple[float, float, float]]] = None
        self.palette_tensor: Optional[torch.Tensor] = None
        
        # Initialize compositor
        self.compositor = LayerCompositor(width, height, self.device)
        
        # Background color
        self.background = torch.zeros(height, width, 3, device=self.device, dtype=self.dtype)
    
    def add_noise_layer(
        self,
        noise_type: str,
        params: Optional[Dict[str, Any]] = None,
        blend_mode: str = 'add',
        opacity: float = 1.0
    ) -> 'VideoGenerator':
        """
        Add a noise layer to the composition.
        
        Args:
            noise_type: Type of noise (e.g., 'perlin', 'fbm', 'worley')
            params: Parameters for the noise generator
            blend_mode: Blend mode ('add', 'multiply', 'screen', 'overlay', 'soft_light')
            opacity: Layer opacity (0-1)
        
        Returns:
            Self for method chaining
        """
        noise_type = noise_type.lower().replace('_', '').replace('-', '')
        
        if noise_type not in NOISE_TYPES:
            raise ValueError(f"Unknown noise type: {noise_type}. Available: {list(NOISE_TYPES.keys())}")
        
        params = params or {}
        params['device'] = self.device
        params['dtype'] = self.dtype
        
        noise_class = NOISE_TYPES[noise_type]
        generator = noise_class(**params)
        
        layer = Layer(
            name=f"noise_{noise_type}_{len(self.layers)}",
            generator=generator,
            blend_mode=blend_mode,
            opacity=opacity,
            params=params
        )
        self.layers.append(layer)
        
        return self
    
    def add_blob_layer(
        self,
        blob_type: str,
        count: int = 1,
        params: Optional[Dict[str, Any]] = None,
        blend_mode: str = 'alpha',
        opacity: float = 1.0
    ) -> 'VideoGenerator':
        """
        Add a blob layer to the composition.
        
        Args:
            blob_type: Type of blob (e.g., 'metaballs', 'superformula', 'radial')
            count: Number of blob instances
            params: Parameters for the blob generator
            blend_mode: Blend mode ('add', 'multiply', 'screen', 'overlay', 'soft_light', 'alpha')
            opacity: Layer opacity (0-1)
        
        Returns:
            Self for method chaining
        """
        blob_type = blob_type.lower().replace('_', '').replace('-', '')
        
        if blob_type not in BLOB_TYPES:
            raise ValueError(f"Unknown blob type: {blob_type}. Available: {list(BLOB_TYPES.keys())}")
        
        params = params or {}
        blob_class = BLOB_TYPES[blob_type]
        
        generators = []
        for i in range(count):
            blob_params = params.copy()
            blob_params['device'] = self.device
            generator = blob_class(self.width, self.height, **blob_params)
            generators.append(generator)
        
        layer = Layer(
            name=f"blob_{blob_type}_{len(self.layers)}",
            generator=generators,
            blend_mode=blend_mode,
            opacity=opacity,
            params={**params, 'count': count, 'type': blob_type}
        )
        self.layers.append(layer)
        
        return self
    
    def set_palette(
        self,
        palette: Union[str, List[Tuple[float, float, float]]]
    ) -> 'VideoGenerator':
        """
        Set color palette for the video.
        
        Args:
            palette: Palette name or list of RGB tuples
        
        Returns:
            Self for method chaining
        """
        if isinstance(palette, str):
            palette = palette.lower()
            if palette not in PALETTES:
                raise ValueError(f"Unknown palette: {palette}. Available: {list(PALETTES.keys())}")
            self.palette = PALETTES[palette]
        else:
            self.palette = palette
        
        # Convert to tensor
        self.palette_tensor = torch.tensor(self.palette, device=self.device, dtype=self.dtype)
        
        return self
    
    def apply_palette(self, frame: torch.Tensor) -> torch.Tensor:
        """Apply color palette to grayscale frame."""
        if self.palette_tensor is None or frame.shape[-1] == 3:
            return frame
        
        # Normalize frame to [0, 1]
        frame_norm = torch.clamp(frame, 0, 1)
        
        # Map to palette
        num_colors = len(self.palette)
        indices = (frame_norm * (num_colors - 1)).long()
        indices = torch.clamp(indices, 0, num_colors - 1)
        
        # Interpolate between palette colors
        t = frame_norm * (num_colors - 1) - indices.float()
        
        # Get surrounding colors
        color0 = self.palette_tensor[indices]
        color1 = self.palette_tensor[torch.clamp(indices + 1, 0, num_colors - 1)]
        
        # Linear interpolation
        result = color0 * (1 - t) + color1 * t
        
        return result
    
    def generate_frame(self, time: float) -> torch.Tensor:
        """
        Generate a single frame at given time.
        
        Args:
            time: Time in seconds
        
        Returns:
            Frame tensor (H, W, 3)
        """
        # Start with background
        frame = self.background.clone()
        
        # Process each layer
        for layer in self.layers:
            if layer.name.startswith('noise'):
                # Generate noise
                noise = layer.generator.forward(self.width, self.height, time)
                
                # Ensure 3 channels
                if noise.dim() == 2:
                    noise = noise.unsqueeze(-1).expand(-1, -1, 3)
                elif noise.shape[-1] == 1:
                    noise = noise.expand(-1, -1, 3)
                    noise = self.apply_palette(noise)
                
                # Apply opacity
                noise = noise * layer.opacity
                
                # Composite
                frame = self.compositor.composite(frame, noise, layer.blend_mode)
            
            elif layer.name.startswith('blob'):
                # Generate blobs
                generators = layer.generator if isinstance(layer.generator, list) else [layer.generator]
                
                for blob_gen in generators:
                    blob_gen.update(1.0 / self.fps)
                    mask, color = blob_gen.generate(time)
                    
                    # Create RGB blob
                    blob_rgb = mask.unsqueeze(-1) * color.view(1, 1, 3)
                    blob_rgb = blob_rgb * layer.opacity
                    
                    # Composite with alpha
                    frame = self.compositor.composite(frame, blob_rgb, layer.blend_mode, mask.unsqueeze(-1))
        
        # Apply post-effects
        frame = self.compositor.apply_post_effects(frame)
        
        return torch.clamp(frame, 0, 1)
    
    def generate(
        self,
        output_path: str,
        num_frames: int,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> str:
        """
        Generate video file.
        
        Args:
            output_path: Output video file path
            num_frames: Number of frames to generate
            progress_callback: Optional callback(frame_idx, total_frames)
        
        Returns:
            Path to generated video
        """
        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, self.fps, (self.width, self.height))
        
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for: {output_path}")
        
        try:
            for i in range(num_frames):
                time = i / self.fps
                
                # Generate frame
                frame_tensor = self.generate_frame(time)
                
                # Convert to numpy and BGR format for OpenCV
                frame_np = frame_tensor.cpu().numpy()
                frame_np = (frame_np * 255).astype(np.uint8)
                frame_bgr = cv2.cvtColor(frame_np, cv2.COLOR_RGB2BGR)
                
                # Write frame
                writer.write(frame_bgr)
                
                # Call progress callback
                if progress_callback is not None:
                    progress_callback(i + 1, num_frames)
                
                # Print progress every 30 frames
                if (i + 1) % 30 == 0 or i == 0:
                    print(f"Progress: {i + 1}/{num_frames} frames ({100*(i+1)/num_frames:.1f}%)")
        
        finally:
            writer.release()
        
        print(f"Video saved to: {output_path}")
        return output_path
    
    def preview_frame(self, time: float = 0.0) -> np.ndarray:
        """
        Generate a single frame for preview.
        
        Args:
            time: Time in seconds
        
        Returns:
            Frame as numpy array (H, W, 3) in RGB format
        """
        frame_tensor = self.generate_frame(time)
        frame_np = frame_tensor.cpu().numpy()
        return (frame_np * 255).astype(np.uint8)
    
    def clear_layers(self) -> 'VideoGenerator':
        """Remove all layers."""
        self.layers.clear()
        return self
    
    def get_layer_info(self) -> List[Dict[str, Any]]:
        """Get information about all layers."""
        return [
            {
                'name': layer.name,
                'type': 'noise' if layer.name.startswith('noise') else 'blob',
                'blend_mode': layer.blend_mode,
                'opacity': layer.opacity,
                'params': layer.params
            }
            for layer in self.layers
        ]
