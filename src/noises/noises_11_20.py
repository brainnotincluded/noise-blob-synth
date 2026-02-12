"""
Procedural Noise Functions 11-20 for GPU Synthesis

This module implements 10 advanced procedural noise functions using PyTorch CUDA:

11. RidgedMultifractal - Sharp ridge formations for mountainous terrain
12. BillowyNoise - Puffy cloud-like formations
13. HeterogeneousTerrain - Elevation-dependent roughness
14. HybridMultifractal - Smooth valleys, rough peaks
15. MultifractalNoise - Variable fractal dimension
16. TurbulenceNoise - Sine distortion for fluid patterns
17. MarbleNoise - Periodic bands for stone/wood
18. WoodRingNoise - Concentric growth rings
19. ElectricNoise - Lightning and arc patterns
20. PlasmaNoise - Diamond-square smooth clouds

All functions support GPU tensor operations and time-based animation.
"""

import torch
import torch.nn.functional as F
import math
from typing import Tuple, Optional, Union, List


# =============================================================================
# Base Noise Helper Functions
# =============================================================================

def get_device(device: Optional[torch.device] = None) -> torch.device:
    """Get CUDA device if available, else CPU."""
    if device is not None:
        return device
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def generate_value_noise(
    shape: Tuple[int, ...],
    frequency: float,
    device: torch.device,
    seed: Optional[int] = None,
    offset: Tuple[float, ...] = None
) -> torch.Tensor:
    """
    Generate smooth value noise using random grid interpolation.
    
    Args:
        shape: Output tensor shape (H, W) or (D, H, W)
        frequency: Base frequency of the noise
        device: PyTorch device
        seed: Random seed for reproducibility
        offset: Spatial/temporal offset for animation
    
    Returns:
        Tensor of shape `shape` with smooth noise values in [-1, 1]
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    ndim = len(shape)
    
    # Calculate grid size based on frequency
    grid_sizes = [max(2, int(s * frequency)) for s in shape]
    
    # Generate random grid values
    if ndim == 2:
        gh, gw = grid_sizes
        grid = torch.rand(gh, gw, device=device) * 2 - 1
        
        # Add offset for animation
        if offset is not None:
            dy, dx = offset[0] % gh, offset[1] % gw
            grid = torch.roll(grid, shifts=(int(dy), int(dx)), dims=(0, 1))
        
        # Upsample with bicubic interpolation for smoothness
        grid = grid.unsqueeze(0).unsqueeze(0)
        result = F.interpolate(grid, size=shape, mode='bicubic', align_corners=False)
        return result.squeeze()
    
    else:  # 3D
        gd, gh, gw = grid_sizes
        grid = torch.rand(gd, gh, gw, device=device) * 2 - 1
        
        if offset is not None:
            dz, dy, dx = offset[0] % gd, offset[1] % gh, offset[2] % gw
            grid = torch.roll(grid, shifts=(int(dz), int(dy), int(dx)), dims=(0, 1, 2))
        
        # For 3D, use trilinear interpolation
        grid = grid.unsqueeze(0).unsqueeze(0)
        # Resize depth first, then spatial
        grid = F.interpolate(grid, size=(gd, gh, gw), mode='trilinear', align_corners=False)
        result = F.interpolate(grid, size=shape, mode='trilinear', align_corners=False)
        return result.squeeze()


def generate_gradient_noise(
    shape: Tuple[int, ...],
    frequency: float,
    device: torch.device,
    seed: Optional[int] = None
) -> torch.Tensor:
    """
    Generate gradient noise (improved Perlin-like) using random gradients.
    
    Args:
        shape: Output tensor shape
        frequency: Base frequency
        device: PyTorch device
        seed: Random seed
    
    Returns:
        Tensor with gradient noise in [-1, 1]
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    ndim = len(shape)
    
    # Create coordinate grids
    coords = []
    for i, s in enumerate(shape):
        coord = torch.linspace(0, frequency * 4, s, device=device)
        coords.append(coord)
    
    if ndim == 2:
        yy, xx = torch.meshgrid(coords[0], coords[1], indexing='ij')
        
        # Random gradient grid
        grid_h, grid_w = max(2, int(shape[0] * frequency)), max(2, int(shape[1] * frequency))
        angles = torch.rand(grid_h, grid_w, device=device) * 2 * math.pi
        grad_y = torch.sin(angles)
        grad_x = torch.cos(angles)
        
        # Upsample gradients
        grad_y = F.interpolate(grad_y.unsqueeze(0).unsqueeze(0), size=shape, 
                               mode='bilinear', align_corners=False).squeeze()
        grad_x = F.interpolate(grad_x.unsqueeze(0).unsqueeze(0), size=shape,
                               mode='bilinear', align_corners=False).squeeze()
        
        # Dot product with position
        noise = grad_y * yy + grad_x * xx
        
    else:  # 3D
        zz, yy, xx = torch.meshgrid(coords[0], coords[1], coords[2], indexing='ij')
        
        # Simplified 3D gradient noise using value noise with smoothing
        noise = generate_value_noise(shape, frequency, device, seed)
        # Apply smoothing to simulate gradient interpolation
        noise = F.avg_pool3d(noise.unsqueeze(0).unsqueeze(0), kernel_size=3, 
                             stride=1, padding=1).squeeze()
    
    return noise / (noise.abs().max() + 1e-8)


def fbm_base(
    shape: Tuple[int, ...],
    octaves: int,
    persistence: float,
    lacunarity: float,
    device: torch.device,
    seed: Optional[int] = None,
    time: float = 0.0,
    noise_func = None
) -> torch.Tensor:
    """
    Base fractal Brownian motion synthesis.
    
    Args:
        shape: Output dimensions
        octaves: Number of noise layers
        persistence: Amplitude decay per octave
        lacunarity: Frequency multiplier per octave
        device: PyTorch device
        seed: Random seed
        time: Time offset for animation
        noise_func: Base noise function to use
    
    Returns:
        fBm noise tensor
    """
    if noise_func is None:
        noise_func = generate_value_noise
    
    result = torch.zeros(shape, device=device)
    amplitude = 1.0
    frequency = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Calculate time-based offset for this octave
        offset = None
        if time != 0.0:
            if len(shape) == 2:
                offset = (time * frequency * 10, time * frequency * 5)
            else:
                offset = (time * frequency * 10, time * frequency * 5, time * frequency * 2)
        
        layer = noise_func(shape, frequency, device, 
                          seed if seed is None else seed + i, offset)
        result += layer * amplitude
        
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    return result / max_value


# =============================================================================
# Noise Function 11: Ridged Multifractal
# =============================================================================

def ridged_multifractal(
    shape: Tuple[int, ...],
    octaves: int = 6,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    exponent: float = 2.0,
    offset: float = 1.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Ridged Multifractal Noise with sharp ridge formations.
    
    Visual Characteristics:
    - Sharp, narrow ridges with wide valleys
    - Self-similar detail at all scales
    - Anisotropic features with directional alignment
    - High contrast between ridge crests and valleys
    - Canyon-like erosion patterns
    
    Best for: Mountainous terrain, canyon generation, cave systems, erosion patterns.
    
    Args:
        shape: Output dimensions (H, W) or (D, H, W)
        octaves: Number of fractal layers (1-16)
        persistence: Amplitude decay between octaves (0.0-1.0)
        lacunarity: Frequency multiplier between octaves (1.5-3.0)
        exponent: Ridge sharpness control (0.5-4.0), higher = sharper ridges
        offset: Ridge elevation offset, prevents artifacts (0.1-2.0)
        seed: Random seed for reproducibility
        time: Animation time offset
        device: PyTorch device (defaults to CUDA if available)
    
    Returns:
        Tensor of values in [0, 1] with ridged multifractal pattern
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Time-based offset for animation
        offset_t = None
        if time != 0.0:
            if len(shape) == 2:
                offset_t = (time * frequency * 8, time * frequency * 4)
            else:
                offset_t = (time * frequency * 8, time * frequency * 4, time * frequency * 2)
        
        # Generate base noise
        layer = generate_value_noise(shape, frequency, device, 
                                     seed if seed is None else seed + i, offset_t)
        
        # Create ridged signal: offset - abs(noise), raised to power
        ridge = offset - torch.abs(layer)
        ridge = torch.clamp(ridge, 0.0, None)
        ridge = ridge ** exponent
        
        # Weight by amplitude
        result += ridge * amplitude
        
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    # Normalize to [0, 1]
    return result / max_value


# =============================================================================
# Noise Function 12: Billowy Noise
# =============================================================================

def billowy_noise(
    shape: Tuple[int, ...],
    octaves: int = 6,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    power: float = 1.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Billowy Noise - soft, puffy cloud-like formations.
    
    Visual Characteristics:
    - Rounded, bulbous formations resembling cumulus clouds
    - Soft gradients with no sharp features
    - Cloud-like puffy appearance
    - Smooth transitions between high and low regions
    - Isotropic with no dominant direction
    
    Best for: Cloud modeling, fog and mist, lava flows, organic tissue, foam.
    
    Args:
        shape: Output dimensions
        octaves: Number of fractal layers (1-12)
        persistence: Amplitude decay between octaves (0.3-0.7)
        lacunarity: Frequency multiplier (1.8-2.5)
        power: Nonlinear distortion power (0.5-2.0), controls puffiness
        seed: Random seed
        time: Animation time offset
        device: PyTorch device
    
    Returns:
        Tensor of values in [0, 1] with billowy pattern
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Time-based drift for cloud animation
        offset = None
        if time != 0.0:
            drift_scale = 15.0
            if len(shape) == 2:
                offset = (time * drift_scale * frequency, time * drift_scale * frequency * 0.5)
            else:
                offset = (time * drift_scale * frequency, 
                         time * drift_scale * frequency * 0.5,
                         time * drift_scale * frequency * 0.2)
        
        # Generate base noise
        layer = generate_value_noise(shape, frequency, device,
                                     seed if seed is None else seed + i, offset)
        
        # Take absolute value for billowy effect (folds negative values upward)
        billow = torch.abs(layer)
        
        # Apply power for non-linear shaping
        if power != 1.0:
            billow = billow ** power
        
        result += billow * amplitude
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    return result / max_value


# =============================================================================
# Noise Function 13: Heterogeneous Terrain
# =============================================================================

def heterogeneous_terrain(
    shape: Tuple[int, ...],
    octaves: int = 8,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    offset: float = 0.5,
    h_scale: float = 1.0,
    base_height: float = 0.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Heterogeneous Terrain Noise with elevation-dependent roughness.
    
    Visual Characteristics:
    - Variable roughness across elevation ranges
    - Smoother valleys with rougher peaks
    - Natural erosion appearance
    - Anisotropic scaling based on local features
    - Geological realism in transitions
    
    Best for: Realistic terrain, river valleys, coastal regions, glacial landscapes.
    
    Args:
        shape: Output dimensions
        octaves: Number of detail layers (4-12)
        persistence: Amplitude decay (0.4-0.6)
        lacunarity: Frequency increase (2.0)
        offset: Heterogeneity control, lower = more variation (0.1-1.0)
        h_scale: Height scale factor (0.1-2.0)
        base_height: Base elevation offset (-1.0-1.0)
        seed: Random seed
        time: Animation time offset
        device: PyTorch device
    
    Returns:
        Terrain height map tensor
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Start with base terrain
    frequency = 1.0
    
    offset_t = None
    if time != 0.0:
        if len(shape) == 2:
            offset_t = (time * 5, time * 3)
        else:
            offset_t = (time * 5, time * 3, time * 1)
    
    terrain = generate_value_noise(shape, frequency, device, seed, offset_t)
    terrain = terrain * h_scale + base_height
    
    frequency *= lacunarity
    
    # Add heterogeneous detail
    for i in range(1, octaves):
        # Calculate time offset for this octave
        offset_t = None
        if time != 0.0:
            t_scale = 5 * (1 + i * 0.2)
            if len(shape) == 2:
                offset_t = (time * t_scale, time * t_scale * 0.6)
            else:
                offset_t = (time * t_scale, time * t_scale * 0.6, time * t_scale * 0.3)
        
        # Generate next octave
        noise = generate_value_noise(shape, frequency, device,
                                     seed if seed is None else seed + i, offset_t)
        
        # Calculate heterogeneity factor based on current terrain
        # Areas with high terrain get more detail added
        hetero_factor = 1.0 / (1.0 + torch.abs(terrain) * offset)
        
        # Weight by persistence and heterogeneity
        amplitude = persistence ** i
        terrain += noise * amplitude * hetero_factor
        
        frequency *= lacunarity
    
    # Normalize to [0, 1] range
    terrain_min, terrain_max = terrain.min(), terrain.max()
    if terrain_max > terrain_min:
        terrain = (terrain - terrain_min) / (terrain_max - terrain_min)
    
    return terrain


# =============================================================================
# Noise Function 14: Hybrid Multifractal
# =============================================================================

def hybrid_multifractal(
    shape: Tuple[int, ...],
    octaves: int = 8,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    offset: float = 0.5,
    gain: float = 1.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Hybrid Multifractal Noise - smooth valleys, rough peaks.
    
    Visual Characteristics:
    - Smooth valleys transitioning to sharp peaks
    - Self-modulating detail levels
    - Natural terrain appearance
    - Scale-dependent roughness
    - Balanced between order and chaos
    
    Best for: Alpine terrain, desert dunes, ocean floors, canyon systems.
    
    Args:
        shape: Output dimensions
        octaves: Number of fractal layers (4-12)
        persistence: Amplitude decay between octaves (0.4-0.6)
        lacunarity: Frequency multiplier (1.8-2.2)
        offset: Base weight offset (0.0-1.0)
        gain: Weight evolution rate (0.5-2.0)
        seed: Random seed
        time: Animation time offset
        device: PyTorch device
    
    Returns:
        Hybrid multifractal tensor
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    frequency = 1.0
    
    # Time offset for first octave
    offset_t = None
    if time != 0.0:
        if len(shape) == 2:
            offset_t = (time * 6, time * 4)
        else:
            offset_t = (time * 6, time * 4, time * 2)
    
    # First octave (no weighting)
    signal = generate_value_noise(shape, frequency, device, seed, offset_t)
    result = signal
    weight = torch.abs(signal)
    
    frequency *= lacunarity
    
    # Subsequent octaves with hybrid weighting
    for i in range(1, octaves):
        # Increase weight from previous octave
        weight = torch.clamp(weight * gain, 0.0, 1.0)
        
        # Time offset for this octave
        offset_t = None
        if time != 0.0:
            t_scale = 6 * (1 + i * 0.15)
            if len(shape) == 2:
                offset_t = (time * t_scale, time * t_scale * 0.7)
            else:
                offset_t = (time * t_scale, time * t_scale * 0.7, time * t_scale * 0.3)
        
        # Generate new octave
        signal = generate_value_noise(shape, frequency, device,
                                      seed if seed is None else seed + i, offset_t)
        
        # Add with weight (peaks get more detail)
        amplitude = persistence ** i
        result += weight * signal * amplitude
        
        # Update weight for next iteration
        weight = torch.abs(signal)
        
        frequency *= lacunarity
    
    # Normalize
    result_min, result_max = result.min(), result.max()
    if result_max > result_min:
        result = (result - result_min) / (result_max - result_min)
    
    return result


# =============================================================================
# Noise Function 15: Multifractal Noise
# =============================================================================

def multifractal_noise(
    shape: Tuple[int, ...],
    octaves: int = 8,
    base_persistence: float = 0.5,
    lacunarity: float = 2.0,
    multifractal_strength: float = 0.3,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Multifractal Noise with spatially varying fractal dimension.
    
    Visual Characteristics:
    - Variable roughness across the domain
    - Statistical heterogeneity
    - Scale-invariant but with varying dimensions
    - Natural clustering of similar features
    - Intermittency in variation
    
    Best for: Natural phenomena, texture synthesis, scientific visualization,
              weather patterns, procedural materials.
    
    Args:
        shape: Output dimensions
        octaves: Number of fractal layers (4-16)
        base_persistence: Base amplitude decay (0.3-0.7)
        lacunarity: Frequency multiplier (1.5-3.0)
        multifractal_strength: How much fractal dimension varies (0.0-1.0)
        seed: Random seed
        time: Animation time offset
        device: PyTorch device
    
    Returns:
        Multifractal noise tensor
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    
    # Generate control noise for multifractal variation
    if multifractal_strength > 0:
        offset_t = None
        if time != 0.0:
            if len(shape) == 2:
                offset_t = (time * 3, time * 2)
            else:
                offset_t = (time * 3, time * 2, time * 1)
        control_noise = generate_value_noise(shape, 0.5, device, seed, offset_t)
    else:
        control_noise = torch.zeros(shape, device=device)
    
    for i in range(octaves):
        # Spatially varying persistence
        local_persistence = base_persistence * (
            1.0 + multifractal_strength * control_noise * (i / max(octaves, 1))
        )
        local_persistence = torch.clamp(local_persistence, 0.0, 1.0)
        
        # Time offset
        offset_t = None
        if time != 0.0:
            t_scale = 4 * (1 + i * 0.1)
            if len(shape) == 2:
                offset_t = (time * t_scale, time * t_scale * 0.6)
            else:
                offset_t = (time * t_scale, time * t_scale * 0.6, time * t_scale * 0.3)
        
        # Generate noise at this frequency
        noise = generate_value_noise(shape, frequency, device,
                                     seed if seed is None else seed + i, offset_t)
        
        # Calculate amplitude with multifractal modulation
        amplitude = local_persistence ** i
        
        result += noise * amplitude
        frequency *= lacunarity
    
    # Normalize
    result_min, result_max = result.min(), result.max()
    if result_max > result_min:
        result = (result - result_min) / (result_max - result_min)
    
    return result


# =============================================================================
# Noise Function 16: Turbulence Noise
# =============================================================================

def turbulence_noise(
    shape: Tuple[int, ...],
    octaves: int = 6,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    power: float = 1.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Turbulence Noise - swirling, chaotic patterns.
    
    Visual Characteristics:
    - Sinuous, flowing patterns
    - Swirling eddies and vortices
    - Filament structures in flow
    - Chaotic yet structured appearance
    - Anisotropic following flow direction
    
    Best for: Fire and flames, smoke and fog, water surfaces, cloud dynamics,
              magical effects, abstract art.
    
    Args:
        shape: Output dimensions
        octaves: Number of turbulent layers (2-8)
        persistence: Amplitude decay (0.4-0.6)
        lacunarity: Frequency increase (1.8-2.5)
        power: Sharpness of turbulent features (0.5-2.0)
        seed: Random seed
        time: Animation time offset
        device: PyTorch device
    
    Returns:
        Turbulence noise tensor in [0, 1]
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Time offset with rotation-like effect
        offset_t = None
        if time != 0.0:
            t_scale = 8 * (1 + i * 0.25)
            phase_shift = time * 2 * math.pi * (i + 1) * 0.1
            if len(shape) == 2:
                offset_t = (time * t_scale + math.sin(phase_shift) * 2,
                           time * t_scale * 0.7 + math.cos(phase_shift) * 2)
            else:
                offset_t = (time * t_scale + math.sin(phase_shift) * 2,
                           time * t_scale * 0.7 + math.cos(phase_shift) * 2,
                           time * t_scale * 0.3)
        
        # Generate base noise
        noise = generate_value_noise(shape, frequency, device,
                                     seed if seed is None else seed + i, offset_t)
        
        # Create turbulence via sine distortion
        turbulent = torch.abs(torch.sin(noise * math.pi))
        
        # Apply power for sharpening
        if power != 1.0:
            turbulent = turbulent ** power
        
        result += turbulent * amplitude
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    return result / max_value


# =============================================================================
# Noise Function 17: Marble Noise
# =============================================================================

def marble_noise(
    shape: Tuple[int, ...],
    frequency: float = 4.0,
    distortion: float = 2.0,
    octaves: int = 4,
    vein_sharpness: float = 1.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Marble Noise - veined, stratified patterns.
    
    Visual Characteristics:
    - Periodic bands with organic distortion
    - Vein-like stratification patterns
    - Smooth gradients between bands
    - Anisotropic along distortion direction
    - Natural variation in band thickness
    
    Best for: Marble textures, wood grain, stratified rock, zebra patterns,
              contours, wavy glass, artistic effects.
    
    Args:
        shape: Output dimensions (H, W) or (D, H, W)
        frequency: Base sinusoid frequency (1.0-20.0)
        distortion: How much noise distorts the sine waves (0.0-5.0)
        octaves: Turbulence detail level (1-8)
        vein_sharpness: Power to sharpen vein edges (0.5-4.0)
        seed: Random seed
        time: Animation time offset
        device: PyTorch device
    
    Returns:
        Marble pattern tensor in [0, 1]
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Create base coordinate grid
    if len(shape) == 2:
        h, w = shape
        y = torch.linspace(0, frequency * math.pi * 2, h, device=device)
        x = torch.linspace(0, 1, w, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        base_wave = yy  # Waves propagate in Y direction
    else:
        d, h, w = shape
        z = torch.linspace(0, frequency * math.pi * 2, d, device=device)
        base_wave = z.view(-1, 1, 1).expand(shape)
    
    # Add time-based wave shift
    if time != 0.0:
        base_wave = base_wave + time * frequency * 2
    
    # Generate distortion noise (turbulence for organic look)
    distortion_noise = torch.zeros(shape, device=device)
    freq = 1.0
    amp = 1.0
    for i in range(octaves):
        offset_t = None
        if time != 0.0:
            t_scale = 5 * (1 + i * 0.2)
            if len(shape) == 2:
                offset_t = (time * t_scale, time * t_scale * 0.6)
            else:
                offset_t = (time * t_scale, time * t_scale * 0.6, time * t_scale * 0.3)
        
        distortion_noise += generate_value_noise(shape, freq, device,
                                                  seed if seed is None else seed + i, offset_t) * amp
        freq *= 2.0
        amp *= 0.5
    
    # Apply sinusoidal distortion
    distorted = base_wave + distortion_noise * distortion
    marble = torch.sin(distorted)
    
    # Sharpen veins if requested
    if vein_sharpness != 1.0:
        marble = torch.abs(marble) ** vein_sharpness * torch.sign(marble)
    
    # Normalize to [0, 1]
    return (marble + 1.0) * 0.5


# =============================================================================
# Noise Function 18: Wood Ring Noise
# =============================================================================

def wood_ring_noise(
    shape: Tuple[int, int],
    center: Optional[Tuple[float, float]] = None,
    ring_frequency: float = 20.0,
    distortion: float = 2.0,
    irregularity: float = 0.5,
    num_irregularities: int = 5,
    octaves: int = 3,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Wood Ring Noise - concentric growth ring patterns.
    
    Visual Characteristics:
    - Concentric circles with organic distortion
    - Periodic banding with varying thickness
    - Radial symmetry with local perturbations
    - Natural irregularity from growth variations
    - Knot formations (with irregularity)
    
    Best for: Wood materials, tree cross-sections, target patterns,
              planetary rings, vinyl records, organic structures.
    
    Args:
        shape: Output dimensions (H, W)
        center: Ring center point (y, x), defaults to middle
        ring_frequency: Number of rings across the image (5.0-100.0)
        distortion: Noise distortion amount (0.0-5.0)
        irregularity: Ring waviness, 0 = perfect circles (0.0-2.0)
        num_irregularities: Number of wave components (1-20)
        octaves: Detail octaves for distortion (1-6)
        seed: Random seed
        time: Animation time offset (subtle ring growth effect)
        device: PyTorch device
    
    Returns:
        Wood ring pattern tensor in [0, 1]
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    
    # Set center
    if center is None:
        cy, cx = h / 2.0, w / 2.0
    else:
        cy, cx = center
    
    # Create coordinate grids
    y = torch.arange(h, device=device).float()
    x = torch.arange(w, device=device).float()
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    # Calculate radial coordinates
    dy = yy - cy
    dx = xx - cx
    r = torch.sqrt(dx**2 + dy**2)
    theta = torch.atan2(dy, dx)
    
    # Time-based ring expansion
    if time != 0.0:
        r = r + time * 2  # Rings appear to grow outward
    
    # Generate distortion noise
    noise = torch.zeros(shape, device=device)
    freq = 1.0
    amp = 1.0
    for i in range(octaves):
        offset_t = None
        if time != 0.0:
            t_scale = 4 * (1 + i * 0.2)
            offset_t = (time * t_scale, time * t_scale * 0.7)
        
        noise += generate_value_noise(shape, freq, device,
                                      seed if seed is None else seed + i, offset_t) * amp
        freq *= 2.5
        amp *= 0.5
    
    # Add irregularity (non-circular components)
    irregular = torch.zeros_like(r)
    if num_irregularities > 0:
        # Use fixed phases based on seed for reproducibility
        torch.manual_seed(seed if seed is not None else 0)
        for i in range(1, num_irregularities + 1):
            phase = torch.rand(1, device=device).item() * 2 * math.pi
            irregular += torch.sin(theta * i + phase + time * 0.5) / i
    
    # Combine for wood pattern
    ring_pattern = torch.sin(
        r * ring_frequency / max(h, w) * 2 * math.pi +
        noise * distortion +
        irregular * irregularity
    )
    
    return (ring_pattern + 1.0) * 0.5


# =============================================================================
# Noise Function 19: Electric Noise
# =============================================================================

def electric_noise(
    shape: Tuple[int, int],
    num_bolts: int = 3,
    jaggedness: float = 0.5,
    branch_prob: float = 0.1,
    decay: float = 0.95,
    glow_radius: float = 3.0,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Electric Noise - lightning and arc patterns.
    
    Visual Characteristics:
    - Jagged, fractal branching paths
    - High intensity cores with glow falloff
    - Dendritic tree-like branching
    - Random walk with direction bias
    - Self-similar at different scales
    
    Best for: Lightning strikes, electrical sparks, plasma weapons,
              magic effects, neurons, cracked surfaces.
    
    Args:
        shape: Output dimensions (H, W)
        num_bolts: Number of main lightning paths (1-20)
        jaggedness: Random deviation in bolt path (0.1-1.0)
        branch_prob: Probability of creating a branch (0.0-0.5)
        decay: Intensity decay along bolt (0.8-0.99)
        glow_radius: Glow falloff radius in pixels (1.0-10.0)
        seed: Random seed
        time: Animation time offset (flicker effect)
        device: PyTorch device
    
    Returns:
        Electric noise tensor in [0, 1]
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    result = torch.zeros(shape, device=device)
    
    # Helper to draw line with glow
    def draw_glowing_line(y1, x1, y2, x2, intensity, width):
        """Draw a glowing line segment."""
        length = int(max(abs(y2-y1), abs(x2-x1))) + 1
        for t in range(length):
            tt = t / max(length - 1, 1)
            y = y1 + (y2 - y1) * tt
            x = x1 + (x2 - x1) * tt
            
            y_int, x_int = int(y), int(x)
            
            # Add glow around point
            gy_min = max(0, y_int - int(glow_radius))
            gy_max = min(h, y_int + int(glow_radius) + 1)
            gx_min = max(0, x_int - int(glow_radius))
            gx_max = min(w, x_int + int(glow_radius) + 1)
            
            for gy in range(gy_min, gy_max):
                for gx in range(gx_min, gx_max):
                    d = math.sqrt((gy-y)**2 + (gx-x)**2)
                    if d <= glow_radius:
                        glow_intensity = intensity * (1 - d / glow_radius) * width
                        current_val = result[gy, gx].item()
                        result[gy, gx] = max(current_val, glow_intensity)
    
    # Generate bolts
    for bolt in range(num_bolts):
        # Random start and end points
        start_y = 0
        start_x = torch.rand(1, device=device).item() * w
        
        # Bolt can end at ground or anywhere
        if torch.rand(1, device=device).item() < 0.7:
            end_y = h
            end_x = torch.rand(1, device=device).item() * w
        else:
            end_y = torch.rand(1, device=device).item() * h
            end_x = torch.rand(1, device=device).item() * w
        
        # Time-based jitter for flicker effect
        if time != 0.0:
            jitter = math.sin(time * 10 + bolt) * 0.1
            start_x = (start_x + jitter * w) % w
            end_x = (end_x + jitter * w * 0.5) % w
        
        # Draw main bolt path
        dist = math.sqrt((end_y - start_y)**2 + (end_x - start_x)**2)
        num_segments = max(int(dist / 5), 5)
        
        points_y = [start_y]
        points_x = [start_x]
        
        for i in range(1, num_segments):
            t = i / num_segments
            # Linear interpolation
            ly = start_y + (end_y - start_y) * t
            lx = start_x + (end_x - start_x) * t
            
            # Add jaggedness
            jitter = jaggedness * dist * (1 - t) * 0.1
            angle = torch.rand(1, device=device).item() * 2 * math.pi
            ly += jitter * math.sin(angle)
            lx += jitter * math.cos(angle)
            
            # Clamp to image bounds
            ly = max(0, min(h-1, ly))
            lx = max(0, min(w-1, lx))
            
            points_y.append(ly)
            points_x.append(lx)
        
        points_y.append(end_y)
        points_x.append(end_x)
        
        # Draw segments with decay
        for i in range(len(points_y) - 1):
            seg_intensity = decay ** i
            # Time-based intensity modulation for flicker
            if time != 0.0:
                seg_intensity *= (0.8 + 0.2 * math.sin(time * 20 + i + bolt * 3))
            draw_glowing_line(points_y[i], points_x[i], 
                             points_y[i+1], points_x[i+1], 
                             seg_intensity, 1.0)
    
    # Alternative field-based electric effect for smooth regions
    if num_bolts == 0 or torch.rand(1, device=device).item() < 0.3:
        # Add background field noise
        field = generate_value_noise(shape, 2.0, device, seed)
        field = torch.abs(field)
        field = (field > 0.7).float() * field * 0.3
        result = torch.maximum(result, field)
    
    return torch.clamp(result, 0, 1)


# =============================================================================
# Noise Function 20: Plasma Noise
# =============================================================================

def plasma_noise(
    shape: Tuple[int, int],
    roughness: float = 0.5,
    octaves: int = 6,
    persistence: float = 0.5,
    seed: Optional[int] = None,
    time: float = 0.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generate Plasma Noise using diamond-square / midpoint displacement principle.
    
    Visual Characteristics:
    - Smooth, organic transitions
    - Amorphous blobby formations
    - Self-similar cloud puffs at all scales
    - Soft edges without sharp transitions
    - Colorful blending (when used in RGB)
    
    Best for: Cloud layers, nebulae, fog and mist, lava lamps,
              abstract backgrounds, watercolor effects, skyboxes.
    
    Args:
        shape: Output dimensions (H, W) - best if 2^n + 1
        roughness: Surface roughness (0.0-1.0), 0 = smooth, 1 = rough
        octaves: Detail levels for fBM component (1-12)
        persistence: Detail persistence (0.3-0.7)
        seed: Random seed
        time: Animation time offset (evolution)
        device: PyTorch device
    
    Returns:
        Plasma noise tensor in [0, 1]
    """
    device = get_device(device)
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    
    # Method: Use smoothed fBM with high interpolation
    # This approximates the diamond-square algorithm efficiently on GPU
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Time-based evolution - each octave evolves differently
        offset_t = None
        if time != 0.0:
            t_scale = 3 * (1 + i * 0.15)
            # Add some rotation-like movement
            phase = time * 0.5 * (i + 1)
            offset_t = (
                time * t_scale + math.sin(phase) * 2,
                time * t_scale * 0.7 + math.cos(phase) * 2
            )
        
        # Generate smooth base layer
        layer_size = (max(2, int(h * frequency)), max(2, int(w * frequency)))
        
        # Random base grid
        base_grid = torch.rand(*layer_size, device=device)
        
        # Upsample with bicubic for smoothness
        base_grid = base_grid.unsqueeze(0).unsqueeze(0)
        layer = F.interpolate(base_grid, size=shape, mode='bicubic', 
                             align_corners=False).squeeze()
        
        # Apply time offset via rolling if specified
        if offset_t is not None:
            shift_y = int(offset_t[0] * 10) % h
            shift_x = int(offset_t[1] * 10) % w
            layer = torch.roll(layer, shifts=(shift_y, shift_x), dims=(0, 1))
        
        # Smooth the layer
        if i < 3:  # Extra smoothing for lower octaves
            layer = F.avg_pool2d(layer.unsqueeze(0).unsqueeze(0), kernel_size=3,
                                stride=1, padding=1).squeeze()
        
        result += layer * amplitude
        max_value += amplitude
        amplitude *= persistence * (1 + roughness * 0.2)
        frequency *= 2.0
    
    # Normalize
    result = result / max_value
    
    # Apply contrast for plasma blob effect
    if roughness > 0:
        contrast = 1.0 + roughness * 2
        result = torch.sigmoid((result - 0.5) * contrast * 4)
    
    return result


# =============================================================================
# Convenience Aliases
# =============================================================================

# Short aliases for common noise types
ridged = ridged_multifractal
billowy = billowy_noise
hetero_terrain = heterogeneous_terrain
hybrid_mf = hybrid_multifractal
multifractal = multifractal_noise
turbulence = turbulence_noise
marble = marble_noise
wood_ring = wood_ring_noise
electric = electric_noise
plasma = plasma_noise


# =============================================================================
# Batch Generation Utilities
# =============================================================================

def generate_noise_batch(
    noise_type: str,
    batch_size: int,
    shape: Tuple[int, ...],
    time_range: Tuple[float, float] = (0.0, 1.0),
    **kwargs
) -> torch.Tensor:
    """
    Generate a batch of noise samples with time animation.
    
    Args:
        noise_type: One of the noise function names
        batch_size: Number of frames to generate
        shape: Spatial dimensions (H, W) or (D, H, W)
        time_range: Start and end time values
        **kwargs: Additional arguments passed to the noise function
    
    Returns:
        Tensor of shape (batch_size, *shape) with animated noise
    """
    device = get_device(kwargs.pop('device', None))
    
    noise_funcs = {
        'ridged': ridged_multifractal,
        'ridged_multifractal': ridged_multifractal,
        'billowy': billowy_noise,
        'hetero_terrain': heterogeneous_terrain,
        'heterogeneous_terrain': heterogeneous_terrain,
        'hybrid_mf': hybrid_multifractal,
        'hybrid_multifractal': hybrid_multifractal,
        'multifractal': multifractal_noise,
        'turbulence': turbulence_noise,
        'marble': marble_noise,
        'wood_ring': wood_ring_noise,
        'wood_ring_noise': wood_ring_noise,
        'electric': electric_noise,
        'plasma': plasma_noise,
    }
    
    if noise_type not in noise_funcs:
        raise ValueError(f"Unknown noise type: {noise_type}. Available: {list(noise_funcs.keys())}")
    
    func = noise_funcs[noise_type]
    
    # Generate time values
    t_start, t_end = time_range
    times = torch.linspace(t_start, t_end, batch_size, device=device)
    
    # Generate each frame
    frames = []
    for t in times:
        frame = func(shape, time=t.item(), device=device, **kwargs)
        frames.append(frame)
    
    return torch.stack(frames)


# =============================================================================
# Export
# =============================================================================

__all__ = [
    # Main noise functions
    'ridged_multifractal',
    'billowy_noise',
    'heterogeneous_terrain',
    'hybrid_multifractal',
    'multifractal_noise',
    'turbulence_noise',
    'marble_noise',
    'wood_ring_noise',
    'electric_noise',
    'plasma_noise',
    # Aliases
    'ridged',
    'billowy',
    'hetero_terrain',
    'hybrid_mf',
    'multifractal',
    'turbulence',
    'marble',
    'wood_ring',
    'electric',
    'plasma',
    # Utilities
    'generate_noise_batch',
    'generate_value_noise',
    'generate_gradient_noise',
    'fbm_base',
    'get_device',
]
