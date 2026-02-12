"""
noise-blob-synth: Procedural Video Generation with Noise and Blob Synthesis

A GPU-accelerated procedural video generation framework using PyTorch CUDA.
Combines various noise functions with organic blob shapes to create
unique visual effects.
"""

__version__ = "0.1.0"
__author__ = "noise-blob-synth"

from .pipeline import VideoGenerator, PALETTES, NOISE_TYPES, BLOB_TYPES
from .compositor import (
    BlendMode,
    VignetteEffect,
    ColorGrading,
    LayerCompositor
)

__all__ = [
    'VideoGenerator',
    'BlendMode',
    'VignetteEffect',
    'ColorGrading',
    'LayerCompositor',
    'PALETTES',
    'NOISE_TYPES',
    'BLOB_TYPES',
]
