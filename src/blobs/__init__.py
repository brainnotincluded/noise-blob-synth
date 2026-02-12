"""
Advanced blob generation methods for organic shape synthesis.

Methods 06-10:
- ParticleBlob: Accumulative particle field systems
- GaussianSplatBlob: Anisotropic Gaussian primitives
- DLABlob: Diffusion limited aggregation
- ReactionDiffusionBlob: Gray-Scott reaction-diffusion patterns
- VoronoiBlob: Cell-based morphing
"""

from .blobs_06_10 import (
    ParticleBlob,
    GaussianSplatBlob,
    DLABlob,
    ReactionDiffusionBlob,
    VoronoiBlob,
    create_blob_generator,
)

__all__ = [
    'ParticleBlob',
    'GaussianSplatBlob',
    'DLABlob',
    'ReactionDiffusionBlob',
    'VoronoiBlob',
    'create_blob_generator',
]
