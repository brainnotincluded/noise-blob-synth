# Procedural Noise Functions for GPU Synthesis (Part 2: Types 11-20)

Research documentation covering 10 advanced procedural noise functions for computer graphics and GPU-based texture synthesis.

---

## 11. Ridged Multifractal Noise

### Overview
Ridged Multifractal Noise creates sharp ridge-like formations by inverting the absolute value of noise and amplifying the result. Originally developed by F. Kenton Musgrave for terrain modeling, it produces dramatic mountainous landscapes with sharp crests and valleys.

### Mathematical Formula

```
Ridged(x) = 1 - |N(x)|

Where amplified for multiple octaves:
RidgedMF(x) = Σ (1 - |N(2^i * x)|)^exponent * amplitude_i

With amplitude_i = persistence^i / (1 + offset - |N(2^i * x)|)
```

**Key Components:**
- `N(x)`: Base noise function (Perlin/Simplex)
- `|N(x)|`: Absolute value creates valleys from peaks
- `1 - |N(x)|`: Inversion creates sharp ridges
- `exponent`: Sharpness control (typically 1.0-4.0)
- `offset`: Prevents division by zero, controls ridge sharpness

### Use Cases in Graphics
- **Mountainous Terrain**: Creates realistic alpine landscapes with sharp peaks
- **Canyon Generation**: Produces dramatic cliff faces and ravines
- **Cave Systems**: Natural-looking underground cavern formations
- **Erosion Patterns**: Simulates water-carved geological features
- **Surface Detail**: Adding ridge details to organic surfaces

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

def ridged_multifractal(
    shape, 
    octaves=6, 
    persistence=0.5, 
    lacunarity=2.0,
    exponent=2.0,
    offset=1.0,
    seed=None
):
    """
    Generate Ridged Multifractal Noise using PyTorch.
    
    Args:
        shape: Tuple of (height, width) or (depth, height, width)
        octaves: Number of noise layers to combine
        persistence: Amplitude multiplier between octaves
        lacunarity: Frequency multiplier between octaves
        exponent: Power to raise ridge values (sharpness)
        offset: Ridge offset parameter (prevents artifacts)
        seed: Random seed for reproducibility
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    noise = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Generate base Perlin/Simplex noise at current frequency
        layer = generate_perlin_octave(shape, frequency, device)
        
        # Create ridged signal: 1 - abs(noise), raised to power
        ridge = (offset - torch.abs(layer))
        ridge = torch.clamp(ridge, 0.0, None)
        ridge = ridge ** exponent
        
        # Weight by amplitude
        noise += ridge * amplitude
        
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    # Normalize
    return noise / max_value

def generate_perlin_octave(shape, frequency, device):
    """Helper to generate single Perlin octave."""
    # Grid size based on frequency
    grid_size = tuple(max(2, int(s * frequency)) for s in shape)
    
    # Random gradients
    gradients = torch.randn(*grid_size, len(shape), device=device)
    gradients = gradients / gradients.norm(dim=-1, keepdim=True)
    
    # Interpolation (simplified - use full Perlin for production)
    return torch.randn(shape, device=device)  # Placeholder
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `octaves` | 1-16 | Number of fractal layers |
| `persistence` | 0.0-1.0 | Amplitude decay per octave |
| `lacunarity` | 1.5-3.0 | Frequency increase per octave |
| `exponent` | 0.5-4.0 | Ridge sharpness control |
| `offset` | 0.1-2.0 | Ridge elevation offset |

### Visual Characteristics
- **Sharp ridges** with narrow peaks and wide valleys
- **Self-similar** detail at all scales
- **Anisotropic** - features have directional alignment
- **High contrast** between ridge crests and valleys
- **Canyon-like** erosion patterns

### Differences from Standard Perlin
| Aspect | Standard Perlin | Ridged Multifractal |
|--------|-----------------|---------------------|
| Output range | [-1, 1] | [0, 1] |
| Peak shape | Smooth, rounded | Sharp, narrow ridges |
| Valley shape | Smooth, rounded | Wide, flat basins |
| Fractal dimension | Uniform | Variable (multifractal) |
| Best for | Rolling hills, clouds | Mountains, canyons |

---

## 12. Billowy Noise

### Overview
Billowy Noise produces soft, cloud-like, puffy formations with smooth transitions. It's essentially the complement of Ridged noise, creating rounded, bulbous structures that resemble cumulus clouds or cotton-like textures.

### Mathematical Formula

```
Billowy(x) = 1 - Ridged(x)
           = |N(x)|

For multifractal version:
BillowyMF(x) = Σ |N(2^i * x)| * amplitude_i
```

The core operation is taking the absolute value of noise, which folds negative values upward, creating puffy, cloud-like structures.

### Use Cases in Graphics
- **Cloud Modeling**: Cumulus and stratocumulus cloud formations
- **Fog and Mist**: Volumetric atmospheric effects
- **Lava Flows**: Bubbling, viscous fluid surfaces
- **Organic Tissue**: Biological structures like brain matter
- **Foam and Bubbles**: Fluid surface details
- **Wool and Cotton**: Soft fabric textures

### PyTorch Implementation

```python
def billowy_noise(
    shape, 
    octaves=6,
    persistence=0.5,
    lacunarity=2.0,
    power=1.0,
    seed=None
):
    """
    Generate Billowy Noise - soft, puffy cloud-like patterns.
    
    Args:
        shape: Output tensor shape
        octaves: Number of fractal layers
        persistence: Amplitude decay between octaves
        lacunarity: Frequency multiplier between octaves
        power: Nonlinear distortion power (1.0 = linear)
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Generate base noise
        layer = generate_perlin_layer(shape, frequency, device)
        
        # Take absolute value for billowy effect
        billow = torch.abs(layer)
        
        # Apply power for non-linear shaping
        if power != 1.0:
            billow = billow ** power
        
        result += billow * amplitude
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    return result / max_value

def billowy_turbulence(shape, octaves=4, seed=None):
    """
    Billowy turbulence variant for organic flow patterns.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    x = torch.linspace(0, octaves * 4, shape[-1], device=device)
    y = torch.linspace(0, octaves * 4, shape[-2], device=device) if len(shape) > 1 else None
    
    if len(shape) == 2:
        xx, yy = torch.meshgrid(x, y, indexing='xy')
        result = torch.sin(xx + billowy_noise(shape, octaves, seed=seed))
        return torch.abs(result)
    
    return torch.abs(torch.sin(x + billowy_noise(shape, octaves, seed=seed)))
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `octaves` | 1-12 | Detail level and complexity |
| `persistence` | 0.3-0.7 | Controls puffiness decay |
| `lacunarity` | 1.8-2.5 | Frequency scaling |
| `power` | 0.5-2.0 | Puffiness intensity |

### Visual Characteristics
- **Rounded, bulbous** formations
- **Soft gradients** with no sharp features
- **Cloud-like** puffy appearance
- **Smooth transitions** between high and low regions
- **Isotropic** - no dominant direction

### Differences from Standard Perlin
| Aspect | Standard Perlin | Billowy Noise |
|--------|-----------------|---------------|
| Value range | [-1, 1] | [0, 1] |
| Negative handling | Preserved | Folded to positive |
| Appearance | Rolling waves | Puffy clouds |
| Zero crossings | Frequent | Never crosses zero |
| Best for | General terrain | Clouds, foam, organic |

---

## 13. Heterogeneous Terrain Noise

### Overview
Heterogeneous Terrain Noise (also called "Hetero Terrain") creates terrain that varies its fractal properties based on elevation. Low areas have different roughness characteristics than high areas, simulating how geological processes affect terrain differently at various elevations.

### Mathematical Formula

```
HeteroTerrain(x) = N(x) + Σ (N(2^i * x) * amplitude_i * distortion_factor)

Where:
distortion_factor = 1 / (1 + |previous_octave| * heterogeneity)

Full form:
HT(x) = base_terrain + Σ (N(2^i * x) * persistence^i / (1 + |N(2^(i-1) * x)| * offset))
```

The key innovation is the **heterogeneity parameter** that modulates each octave based on the amplitude of previous octaves.

### Use Cases in Graphics
- **Realistic Terrain**: Varied roughness based on elevation
- **River Valleys**: Smoother lowlands with rougher highlands
- **Coastal Regions**: Beach to cliff transitions
- **Glacial Landscapes**: Smoothed valleys with jagged peaks
- **Volcanic Terrain**: Different textures for lava flows vs. peaks
- **Erosion Simulation**: Natural weathering patterns

### PyTorch Implementation

```python
def heterogeneous_terrain(
    shape,
    octaves=8,
    persistence=0.5,
    lacunarity=2.0,
    offset=0.5,
    h_scale=1.0,
    base_height=0.0,
    seed=None
):
    """
    Generate Heterogeneous Terrain Noise.
    
    Creates terrain where roughness varies by elevation.
    Lower areas tend to be smoother, higher areas rougher.
    
    Args:
        shape: Output dimensions
        octaves: Number of detail layers
        persistence: Amplitude decay
        lacunarity: Frequency increase
        offset: Heterogeneity control (lower = more variation)
        h_scale: Height scale factor
        base_height: Base elevation offset
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Start with base terrain
    frequency = 1.0
    terrain = generate_perlin_layer(shape, frequency, device)
    terrain = terrain * h_scale + base_height
    
    frequency *= lacunarity
    
    # Add heterogeneous detail
    for i in range(1, octaves):
        # Generate next octave
        noise = generate_perlin_layer(shape, frequency, device)
        
        # Calculate heterogeneity factor based on current terrain
        # Areas with high terrain get more detail added
        hetero_factor = 1.0 / (1.0 + torch.abs(terrain) * offset)
        
        # Weight by persistence and heterogeneity
        amplitude = persistence ** i
        terrain += noise * amplitude * hetero_factor
        
        frequency *= lacunarity
    
    return terrain

def heterogeneous_with_erosion(shape, erosion_factor=0.5, **kwargs):
    """
    Variant with additional erosion simulation.
    """
    terrain = heterogeneous_terrain(shape, **kwargs)
    
    # Apply simple erosion via smoothing in valleys
    low_areas = torch.sigmoid(-terrain * 2)  # Mask for low terrain
    
    # Smooth low areas
    kernel = torch.ones(3, 3, device=terrain.device) / 9.0
    if len(shape) == 2:
        kernel = kernel.view(1, 1, 3, 3)
        smoothed = F.conv2d(terrain.unsqueeze(0).unsqueeze(0), 
                           kernel, padding=1).squeeze()
    
    # Blend based on elevation
    return terrain * (1 - low_areas * erosion_factor) + smoothed * low_areas * erosion_factor
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `octaves` | 4-12 | Detail levels |
| `persistence` | 0.4-0.6 | Roughness persistence |
| `lacunarity` | 2.0 | Frequency scaling |
| `offset` | 0.1-1.0 | Heterogeneity strength |
| `h_scale` | 0.1-2.0 | Height scaling |
| `base_height` | -1.0-1.0 | Starting elevation |

### Visual Characteristics
- **Variable roughness** across elevation ranges
- **Smoother valleys** with rougher peaks
- **Natural erosion** appearance
- **Anisotropic** scaling based on local features
- **Geological realism** in transitions

### Differences from Standard Perlin
| Aspect | Standard Perlin | Heterogeneous Terrain |
|--------|-----------------|----------------------|
| Fractal dimension | Constant | Varies by elevation |
| Low areas | Same roughness | Smoother |
| High areas | Same roughness | Rougher |
| Control | Uniform | Elevation-dependent |
| Realism | Generic | Geologically informed |

---

## 14. Hybrid Multifractal

### Overview
Hybrid Multifractal combines the characteristics of multiple fractal types, typically mixing fBm (fractional Brownian motion) with ridged components. It creates terrain with smooth valleys but jagged, detailed peaks, offering the best of both worlds for realistic landscape generation.

### Mathematical Formula

```
HybridMF(x) = Σ (N(2^i * x) + offset) * persistence^i * weight_i

Where weight evolves:
weight_i = |N(2^(i-1) * x)|^exponent

Complete formula:
HybridMF(x) = N(x) * weight_0 + 
              Σ (|N(2^(i-1) * x)|^exp + offset) * N(2^i * x) * persistence^i
```

The **hybrid** nature comes from using the previous octave's amplitude to weight the current octave, creating feedback between scales.

### Use Cases in Graphics
- **Alpine Terrain**: Mountains with snow-covered peaks
- **Desert Dunes**: Smooth troughs with sharp crests
- **Ocean Floors**: Abyssal plains with seamounts
- **Alien Landscapes**: Dramatic varied terrain
- **Island Chains**: Underwater mountains breaking surface
- **Canyon Systems**: Smooth riverbeds with rough walls

### PyTorch Implementation

```python
def hybrid_multifractal(
    shape,
    octaves=8,
    persistence=0.5,
    lacunarity=2.0,
    offset=0.5,
    gain=1.0,
    seed=None
):
    """
    Generate Hybrid Multifractal Noise.
    
    Combines smooth valleys with detailed peaks for realistic terrain.
    Uses previous octave amplitude to weight current octave.
    
    Args:
        shape: Output dimensions
        octaves: Number of fractal layers
        persistence: Amplitude decay between octaves
        lacunarity: Frequency multiplier between octaves
        offset: Base offset for weighting
        gain: Weight amplification factor
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    frequency = 1.0
    
    # First octave (no weighting)
    signal = generate_perlin_layer(shape, frequency, device)
    result = signal
    weight = torch.abs(signal)
    
    frequency *= lacunarity
    
    # Subsequent octaves with hybrid weighting
    for i in range(1, octaves):
        # Increase weight from previous octave
        weight = torch.clamp(weight * gain, 0.0, 1.0)
        
        # Generate new octave
        signal = generate_perlin_layer(shape, frequency, device)
        
        # Add with weight
        amplitude = persistence ** i
        result += weight * signal * amplitude
        
        # Update weight for next iteration
        weight = torch.abs(signal)
        
        frequency *= lacunarity
    
    return result

def hybrid_ridged_fbm(shape, ridge_weight=0.5, fbm_weight=0.5, **kwargs):
    """
    Explicit hybrid of ridged and fBm components.
    """
    ridged = ridged_multifractal(shape, **kwargs)
    fbm = fractional_brownian_motion(shape, **kwargs)
    
    # Blend based on elevation
    blend_mask = torch.sigmoid(ridged * 2)
    
    return ridged * blend_mask * ridge_weight + fbm * (1 - blend_mask) * fbm_weight
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `octaves` | 4-12 | Fractal detail levels |
| `persistence` | 0.4-0.6 | Amplitude decay |
| `lacunarity` | 1.8-2.2 | Frequency scaling |
| `offset` | 0.0-1.0 | Base weight offset |
| `gain` | 0.5-2.0 | Weight evolution rate |

### Visual Characteristics
- **Smooth valleys** transitioning to sharp peaks
- **Self-modulating** detail levels
- **Natural terrain** appearance
- **Scale-dependent** roughness
- **Balanced** between order and chaos

### Differences from Standard Perlin
| Aspect | Standard Perlin | Hybrid Multifractal |
|--------|-----------------|---------------------|
| Weighting | Uniform per octave | Feedback-driven |
| Valleys | Equal detail | Smoother |
| Peaks | Equal detail | More detailed |
| Fractal type | Monofractal | Multifractal |
| Realism | Generic | Enhanced terrain |

---

## 15. Multifractal Noise

### Overview
Multifractal Noise generalizes fractal Brownian motion by allowing the fractal dimension to vary across the domain. Unlike monofractals which have uniform statistical properties, multifractals exhibit different scaling behaviors at different locations, creating more natural-looking surfaces.

### Mathematical Formula

```
Multifractal(x) = Σ N(2^i * x) * amplitude_i(x)

Where amplitude varies spatially:
amplitude_i(x) = persistence^i * (1 + variance * N_var(2^i * x))

Or using Hölder exponent:
Multifractal(x, h) = Σ N(2^i * x) / 2^(i*h(x))

Where h(x) is the local Hölder exponent (0 < h < 1)
```

### Use Cases in Graphics
- **Natural Phenomena**: Clouds, terrain, water surfaces
- **Texture Synthesis**: Organic material textures
- **Scientific Visualization**: Data with varying roughness
- **Artistic Effects**: Painterly and organic looks
- **Procedural Materials**: Stone, wood, organic composites
- **Weather Patterns**: Storm systems with varying intensity

### PyTorch Implementation

```python
def multifractal_noise(
    shape,
    octaves=8,
    base_persistence=0.5,
    lacunarity=2.0,
    multifractal_strength=0.3,
    seed=None
):
    """
    Generate Multifractal Noise with spatially varying properties.
    
    Args:
        shape: Output tensor shape
        octaves: Number of fractal layers
        base_persistence: Base amplitude decay
        lacunarity: Frequency multiplier
        multifractal_strength: How much fractal dimension varies (0-1)
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    
    # Generate control noise for multifractal variation
    if multifractal_strength > 0:
        control_noise = generate_perlin_layer(shape, 0.5, device)
    else:
        control_noise = torch.zeros(shape, device=device)
    
    for i in range(octaves):
        # Spatially varying persistence
        local_persistence = base_persistence * (
            1.0 + multifractal_strength * control_noise * (i / octaves)
        )
        local_persistence = torch.clamp(local_persistence, 0.0, 1.0)
        
        # Generate noise at this frequency
        noise = generate_perlin_layer(shape, frequency, device)
        
        # Calculate amplitude with multifractal modulation
        amplitude = local_persistence ** i
        
        result += noise * amplitude
        frequency *= lacunarity
    
    return result

def multifractal_spectrum(shape, min_holder=0.3, max_holder=0.7, **kwargs):
    """
    Multifractal with explicit Hölder exponent control.
    
    Hölder exponent determines local roughness:
    - h ≈ 0: Very rough (discontinuous)
    - h ≈ 0.5: Brownian motion
    - h ≈ 1: Very smooth
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Generate Hölder exponent field
    holder_field = torch.rand(shape, device=device) * (max_holder - min_holder) + min_holder
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    
    for i in range(kwargs.get('octaves', 8)):
        noise = generate_perlin_layer(shape, frequency, device)
        
        # Amplitude depends on local Hölder exponent
        # A(x, i) = 2^(-i * h(x))
        amplitude = torch.pow(2.0, -i * holder_field)
        
        result += noise * amplitude
        frequency *= kwargs.get('lacunarity', 2.0)
    
    return result
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `octaves` | 4-16 | Fractal detail levels |
| `base_persistence` | 0.3-0.7 | Base amplitude decay |
| `lacunarity` | 1.5-3.0 | Frequency scaling |
| `multifractal_strength` | 0.0-1.0 | Variation intensity |
| `min_holder` | 0.1-0.5 | Minimum roughness |
| `max_holder` | 0.5-1.0 | Maximum smoothness |

### Visual Characteristics
- **Variable roughness** across the domain
- **Statistical heterogeneity** 
- **Scale-invariant** but with varying dimensions
- **Natural clustering** of similar features
- **Intermittency** in variation

### Differences from Standard Perlin
| Aspect | Standard Perlin | Multifractal |
|--------|-----------------|--------------|
| Fractal dim | Constant | Spatially varying |
| Statistics | Homogeneous | Heterogeneous |
| Scaling | Uniform | Location-dependent |
| Complexity | Lower | Higher |
| Naturalness | Good | Better for organic |

---

## 16. Turbulence Noise

### Overview
Turbulence Noise simulates turbulent fluid flow by summing absolute values of noise derivatives. It creates sinuous, flowing patterns with characteristic swirling and eddy formations, ideal for modeling chaotic natural phenomena like fire, smoke, and water.

### Mathematical Formula

```
Turbulence(x) = Σ |∇N(2^i * x)| * amplitude_i

Where ∇N is the gradient of noise:
∇N = (∂N/∂x, ∂N/∂y, ∂N/∂z)

Or using sine distortion:
Turbulence(x) = Σ |sin(N(2^i * x) * frequency)| / 2^i
```

The key is using **derivatives** or **sine warping** to create turbulent flow patterns.

### Use Cases in Graphics
- **Fire and Flames**: Turbulent combustion patterns
- **Smoke and Fog**: Atmospheric flow simulation
- **Water Surfaces**: Turbulent ocean waves
- **Cloud Dynamics**: Storm cloud formations
- **Lava Flows**: Viscous turbulent fluids
- **Magical Effects**: Energy and spell effects
- **Abstract Art**: Flowing organic patterns

### PyTorch Implementation

```python
def turbulence_noise(
    shape,
    octaves=6,
    persistence=0.5,
    lacunarity=2.0,
    power=1.0,
    seed=None
):
    """
    Generate Turbulence Noise - swirling, chaotic patterns.
    
    Args:
        shape: Output dimensions
        octaves: Number of turbulent layers
        persistence: Amplitude decay
        lacunarity: Frequency increase
        power: Sharpness of turbulent features
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Generate base noise
        noise = generate_perlin_layer(shape, frequency, device)
        
        # Create turbulence via sine distortion
        turbulent = torch.abs(torch.sin(noise * 3.14159))
        
        # Apply power for sharpening
        if power != 1.0:
            turbulent = turbulent ** power
        
        result += turbulent * amplitude
        max_value += amplitude
        amplitude *= persistence
        frequency *= lacunarity
    
    return result / max_value

def turbulence_gradient(
    shape,
    octaves=4,
    seed=None
):
    """
    Turbulence based on noise gradient magnitude.
    More physically accurate for fluid simulation.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Create coordinate grids
    h, w = shape[-2:]
    y = torch.linspace(-1, 1, h, device=device)
    x = torch.linspace(-1, 1, w, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    
    for i in range(octaves):
        # Noise with gradients
        noise = generate_perlin_layer(shape, frequency, device)
        
        # Compute gradients via finite differences
        dy = torch.zeros_like(noise)
        dx = torch.zeros_like(noise)
        
        dy[:-1, :] = noise[1:, :] - noise[:-1, :]
        dx[:, :-1] = noise[:, 1:] - noise[:, :-1]
        
        # Gradient magnitude creates turbulence
        gradient_mag = torch.sqrt(dx**2 + dy**2 + 1e-8)
        
        result += gradient_mag * amplitude
        amplitude *= 0.5
        frequency *= 2.0
    
    return torch.clamp(result, 0, 1)

def flow_turbulence(shape, flow_strength=1.0, octaves=4, seed=None):
    """
    Advection-based turbulence for flowing patterns.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Base flow field
    angle = generate_perlin_layer(shape, 0.5, device) * 3.14159 * 2
    flow_x = torch.cos(angle) * flow_strength
    flow_y = torch.sin(angle) * flow_strength
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    
    for i in range(octaves):
        noise = generate_perlin_layer(shape, frequency, device)
        
        # Advect coordinates
        h, w = shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing='ij'
        )
        
        # Warp coordinates by flow
        warp_x = x + flow_x * frequency
        warp_y = y + flow_y * frequency
        
        # Sample noise at warped coordinates
        warped = sample_bilinear(noise, warp_x, warp_y)
        
        result += torch.abs(warped) / (2 ** i)
        frequency *= 2.0
    
    return result

def sample_bilinear(tensor, x, y):
    """Bilinear sampling helper."""
    h, w = tensor.shape[-2:]
    x = torch.clamp(x, 0, w - 1)
    y = torch.clamp(y, 0, h - 1)
    
    x0 = x.long()
    x1 = torch.clamp(x0 + 1, 0, w - 1)
    y0 = y.long()
    y1 = torch.clamp(y0 + 1, 0, h - 1)
    
    wa = (x1.float() - x) * (y1.float() - y)
    wb = (x - x0.float()) * (y1.float() - y)
    wc = (x1.float() - x) * (y - y0.float())
    wd = (x - x0.float()) * (y - y0.float())
    
    return (tensor[..., y0, x0] * wa + 
            tensor[..., y0, x1] * wb + 
            tensor[..., y1, x0] * wc + 
            tensor[..., y1, x1] * wd)
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `octaves` | 2-8 | Turbulent detail levels |
| `persistence` | 0.4-0.6 | Feature persistence |
| `lacunarity` | 1.8-2.5 | Frequency scaling |
| `power` | 0.5-2.0 | Feature sharpness |
| `flow_strength` | 0.1-5.0 | Advection intensity |

### Visual Characteristics
- **Sinuous, flowing** patterns
- **Swirling eddies** and vortices
- **Filament structures** in flow
- **Chaotic yet structured** appearance
- **Anisotropic** following flow direction

### Differences from Standard Perlin
| Aspect | Standard Perlin | Turbulence |
|--------|-----------------|------------|
| Pattern | Smooth waves | Chaotic swirls |
| Derivatives | Continuous | Discontinuous jumps |
| Energy | Even distribution | Concentrated in features |
| Anisotropy | Isotropic | Flow-aligned |
| Best for | Terrain, clouds | Fire, smoke, fluids |

---

## 17. Marble Noise (Sinusoidal Distortion)

### Overview
Marble Noise creates characteristic veined patterns resembling natural marble stone by applying sinusoidal distortion to noise. The sine function transforms smooth noise gradients into periodic bands and veins, creating the distinctive stratified appearance of metamorphic rock.

### Mathematical Formula

```
Marble(x) = sin(x + N(x) * distortion)

For 2D/3D:
Marble(x, y) = sin(x * frequency + turbulence(x, y) * distortion)

Vein enhancement:
Marble(x) = (sin(x + N(x) * d) + 1) / 2  [0-1 range]

Sharpened veins:
Marble(x) = |sin(x + N(x) * d)|^sharpen
```

### Use Cases in Graphics
- **Marble Textures**: Natural stone materials
- **Wood Grain**: Annual ring patterns
- **Stratified Rock**: Geological layer simulation
- **Zebra Patterns**: Animal markings
- **Contours**: Topographic map lines
- **Wavy Glass**: Distorted transparent materials
- **Artistic Effects**: Psychedelic and abstract patterns

### PyTorch Implementation

```python
def marble_noise(
    shape,
    frequency=4.0,
    distortion=2.0,
    octaves=4,
    vein_sharpness=1.0,
    seed=None
):
    """
    Generate Marble Noise - veined, stratified patterns.
    
    Args:
        shape: Output dimensions (H, W) or (D, H, W)
        frequency: Base sinusoid frequency
        distortion: How much noise distorts the sine waves
        octaves: Turbulence octaves for organic variation
        vein_sharpness: Power to sharpen vein edges (1.0 = smooth)
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Create base coordinate grid
    if len(shape) == 2:
        h, w = shape
        y = torch.linspace(0, frequency * 3.14159 * 2, h, device=device)
        x = torch.linspace(0, 1, w, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        base_wave = yy  # Waves propagate in Y direction
    else:
        d, h, w = shape
        z = torch.linspace(0, frequency * 3.14159 * 2, d, device=device)
        base_wave = z.view(-1, 1, 1).expand(shape)
    
    # Generate distortion noise (turbulence for organic look)
    distortion_noise = torch.zeros(shape, device=device)
    freq = 1.0
    amp = 1.0
    for i in range(octaves):
        distortion_noise += generate_perlin_layer(shape, freq, device) * amp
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

def marble_3d_veins(
    shape,
    vein_direction=(1.0, 0.0, 0.0),
    frequency=4.0,
    distortion=1.5,
    turbulence_octaves=3,
    seed=None
):
    """
    3D marble with directional vein alignment.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    d, h, w = shape
    
    # Normalize direction
    vein_dir = torch.tensor(vein_direction, device=device, dtype=torch.float32)
    vein_dir = vein_dir / torch.norm(vein_dir)
    
    # Create projection coordinates
    z = torch.arange(d, device=device).float()
    y = torch.arange(h, device=device).float()
    x = torch.arange(w, device=device).float()
    
    zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
    
    # Project onto vein direction
    projection = (xx * vein_dir[0] + yy * vein_dir[1] + zz * vein_dir[2])
    projection = projection * frequency * 2 * 3.14159 / max(shape)
    
    # Add turbulence
    turb = turbulence_noise(shape, octaves=turbulence_octaves, seed=seed)
    
    # Distort and sine
    return (torch.sin(projection + turb * distortion) + 1.0) * 0.5

def banded_marble(shape, num_bands=8, band_width=0.1, noise_scale=2.0, seed=None):
    """
    Marble with distinct color banding.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Base banding pattern
    h, w = shape[-2:]
    y = torch.linspace(0, num_bands * 2 * 3.14159, h, device=device)
    yy = y.view(-1, 1).expand(h, w)
    
    # Noise distortion
    noise = generate_perlin_layer(shape, noise_scale, device)
    
    # Create bands with sharp transitions
    bands = torch.sin(yy + noise * noise_scale)
    
    # Sharpen bands
    bands = torch.sigmoid(bands * (1.0 / band_width))
    
    return bands
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `frequency` | 1.0-20.0 | Number of wave cycles |
| `distortion` | 0.0-5.0 | Noise influence on waves |
| `octaves` | 1-8 | Turbulence detail level |
| `vein_sharpness` | 0.5-4.0 | Edge sharpness (higher = sharper) |
| `num_bands` | 4-32 | Number of color bands |
| `band_width` | 0.01-0.5 | Relative band thickness |

### Visual Characteristics
- **Periodic bands** with organic distortion
- **Vein-like** stratification patterns
- **Smooth gradients** between bands
- **Anisotropic** along distortion direction
- **Natural variation** in band thickness

### Differences from Standard Perlin
| Aspect | Standard Perlin | Marble Noise |
|--------|-----------------|--------------|
| Pattern | Random waves | Periodic bands |
| Structure | Amorphous | Stratified layers |
| Periodicity | Aperiodic | Periodic base |
| Transitions | Smooth ramps | Sine-curved |
| Best for | Clouds, terrain | Stone, wood, patterns |

---

## 18. Wood Ring Noise

### Overview
Wood Ring Noise generates concentric ring patterns that simulate tree growth rings (annual rings). By combining radial coordinate transformation with noise perturbation, it creates the distinctive circular patterns found in cross-sections of tree trunks and branches.

### Mathematical Formula

```
WoodRing(x, y) = sin(sqrt(x² + y²) * frequency + N(x, y) * distortion)

With ring irregularity:
WoodRing(r, θ) = sin(r * f + N(r, θ) * d + a * sin(θ * n))

Where:
- r = sqrt(x² + y²) : radial distance
- θ = atan2(y, x) : angular position
- N : noise function
- f : ring frequency
- d : distortion amount
- a : irregularity amplitude
- n : number of irregularities
```

### Use Cases in Graphics
- **Wood Materials**: Tree cross-sections, lumber textures
- **Growth Patterns**: Biological ring structures
- **Target Patterns**: Bullseyes, ripples
- **Planetary Rings**: Saturn-like ring systems
- **Vinyl Records**: Groove patterns
- **Topography**: Contour-like elevation rings
- **Organic Structures**: Mushroom gills, shell interiors

### PyTorch Implementation

```python
def wood_ring_noise(
    shape,
    center=None,
    ring_frequency=20.0,
    distortion=2.0,
    irregularity=0.5,
    num_irregularities=5,
    octaves=3,
    seed=None
):
    """
    Generate Wood Ring Noise - concentric growth ring patterns.
    
    Args:
        shape: Output dimensions (H, W)
        center: Ring center point (y, x), defaults to middle
        ring_frequency: Number of rings across the image
        distortion: Noise distortion amount
        irregularity: Ring waviness (0 = perfect circles)
        num_irregularities: Number of wave components
        octaves: Detail octaves for distortion
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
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
    
    # Generate distortion noise
    noise = torch.zeros(shape, device=device)
    freq = 1.0
    amp = 1.0
    for i in range(octaves):
        noise += generate_perlin_layer(shape, freq, device) * amp
        freq *= 2.5
        amp *= 0.5
    
    # Add irregularity (non-circular components)
    irregular = torch.zeros_like(r)
    for i in range(1, num_irregularities + 1):
        phase = torch.rand(1, device=device).item() * 2 * 3.14159
        irregular += torch.sin(theta * i + phase) / i
    
    # Combine for wood pattern
    ring_pattern = torch.sin(
        r * ring_frequency / max(h, w) * 2 * 3.14159 +
        noise * distortion +
        irregular * irregularity
    )
    
    return (ring_pattern + 1.0) * 0.5

def wood_grain_3d(
    shape,
    grain_direction=(0, 0, 1),
    ring_spacing=0.1,
    grain_roughness=0.3,
    early_wood_ratio=0.7,
    seed=None
):
    """
    3D wood texture with growth rings and grain.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    d, h, w = shape
    
    # Normalize grain direction
    grain_dir = torch.tensor(grain_direction, device=device, dtype=torch.float32)
    grain_dir = grain_dir / torch.norm(grain_dir)
    
    # Coordinates
    z, y, x = torch.meshgrid(
        torch.arange(d, device=device, dtype=torch.float32),
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing='ij'
    )
    
    # Project onto grain direction for rings
    along_grain = z * grain_dir[0] + y * grain_dir[1] + x * grain_dir[2]
    
    # Perpendicular for grain variation
    perp = torch.stack([x, y, z], dim=-1)
    # Subtract parallel component
    parallel = along_grain.unsqueeze(-1) * grain_dir
    perpendicular = perp - parallel
    perp_dist = torch.norm(perpendicular, dim=-1)
    
    # Ring pattern
    rings = torch.sin(along_grain * 2 * 3.14159 / (ring_spacing * max(shape)))
    
    # Add grain noise
    grain_noise = generate_perlin_layer(shape, 4.0, device)
    grain = grain_noise * grain_roughness
    
    # Combine - rings modulated by grain
    wood = rings + grain
    
    # Early wood / late wood simulation
    # Early wood (spring) is lighter, late wood (summer/fall) is darker
    return torch.sigmoid(wood * 3.0)

def burl_wood(shape, num_knots=5, knot_size=0.15, seed=None):
    """
    Wood with burl patterns (knots and swirls).
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    
    # Base wood rings
    wood = wood_ring_noise(shape, ring_frequency=15.0, distortion=1.0, seed=seed)
    
    # Add knots (disrupted ring areas)
    for _ in range(num_knots):
        # Random knot position
        ky = torch.rand(1, device=device).item() * h
        kx = torch.rand(1, device=device).item() * w
        
        y = torch.arange(h, device=device).float()
        x = torch.arange(w, device=device).float()
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Distance from knot center
        dist = torch.sqrt((yy - ky)**2 + (xx - kx)**2)
        
        # Knot influence decreases with distance
        influence = torch.exp(-dist / (knot_size * max(h, w)))
        
        # Disrupt rings near knot (create swirl)
        swirl = torch.sin(torch.atan2(yy - ky, xx - kx) * 3 + dist * 0.1)
        
        wood = wood * (1 - influence * 0.3) + swirl * influence * 0.3
    
    return torch.clamp(wood, 0, 1)
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `ring_frequency` | 5.0-100.0 | Number of rings |
| `distortion` | 0.0-5.0 | Organic irregularity |
| `irregularity` | 0.0-2.0 | Ring waviness |
| `num_irregularities` | 1-20 | Wave complexity |
| `ring_spacing` | 0.05-0.5 | Relative ring width |
| `early_wood_ratio` | 0.3-0.9 | Light/dark band ratio |
| `num_knots` | 0-20 | Burl knot count |
| `knot_size` | 0.05-0.5 | Relative knot size |

### Visual Characteristics
- **Concentric circles** with organic distortion
- **Periodic banding** with varying thickness
- **Radial symmetry** with local perturbations
- **Natural irregularity** from growth variations
- **Knot formations** (optional burl patterns)

### Differences from Standard Perlin
| Aspect | Standard Perlin | Wood Ring |
|--------|-----------------|-----------|
| Coordinates | Cartesian | Polar/Radial |
| Pattern | Random | Concentric |
| Symmetry | None | Approximate radial |
| Structure | Amorphous | Layered rings |
| Best for | General | Wood, organic cross-sections |

---

## 19. Electric Noise

### Overview
Electric Noise generates patterns resembling lightning, electrical arcs, and plasma discharges. Using random walk techniques with branching and intensity variation, it creates the jagged, fractal-like patterns characteristic of electrical phenomena.

### Mathematical Formula

```
Electric(x) = Σ line_segments(i) * intensity(i) * decay(distance, i)

Random walk with branching:
P(i+1) = P(i) + direction + noise * jaggedness

Branch creation:
if random() < branch_prob:
    create_branch(P(i), angle + deviation)

Intensity falloff:
I(d) = I_0 * exp(-d / decay_length)
```

### Use Cases in Graphics
- **Lightning Strikes**: Storm and weather effects
- **Electrical Sparks**: Machine malfunctions, welding
- **Plasma Weapons**: Sci-fi energy weapons
- **Magic Effects**: Spells and enchantments
- **Neurons**: Biological neural networks
- **Cracked Surfaces**: Dry earth, broken glass
- **Circuit Patterns**: Electronic board traces
- **Abstract Art**: Fractal branching designs

### PyTorch Implementation

```python
def electric_noise(
    shape,
    num_bolts=3,
    jaggedness=0.5,
    branch_prob=0.1,
    decay=0.95,
    glow_radius=3.0,
    seed=None
):
    """
    Generate Electric Noise - lightning and arc patterns.
    
    Args:
        shape: Output dimensions (H, W)
        num_bolts: Number of main lightning paths
        jaggedness: Random deviation in bolt path (0-1)
        branch_prob: Probability of creating a branch (0-1)
        decay: Intensity decay along bolt (0-1)
        glow_radius: Glow falloff radius in pixels
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    result = torch.zeros(shape, device=device)
    
    def draw_bolt(start_y, start_x, end_y, end_x, intensity, width=1.0):
        """Draw a jagged lightning segment."""
        # Calculate number of segments
        dist = np.sqrt((end_y - start_y)**2 + (end_x - start_x)**2)
        num_segments = max(int(dist / 5), 5)
        
        # Generate jagged path
        points_y = [start_y]
        points_x = [start_x]
        
        for i in range(1, num_segments):
            t = i / num_segments
            # Linear interpolation
            ly = start_y + (end_y - start_y) * t
            lx = start_x + (end_x - start_x) * t
            
            # Add jaggedness
            jitter = jaggedness * dist * (1 - t)  # Less jitter near end
            angle = torch.rand(1, device=device).item() * 2 * 3.14159
            ly += jitter * np.sin(angle)
            lx += jitter * np.cos(angle)
            
            points_y.append(ly)
            points_x.append(lx)
            
            # Possibly branch
            if torch.rand(1, device=device).item() < branch_prob * (1 - t):
                branch_angle = angle + (torch.rand(1, device=device).item() - 0.5) * 2
                branch_len = dist * 0.3 * (1 - t)
                branch_end_y = ly + branch_len * np.sin(branch_angle)
                branch_end_x = lx + branch_len * np.cos(branch_angle)
                draw_bolt(ly, lx, branch_end_y, branch_end_x, intensity * 0.6, width * 0.7)
        
        points_y.append(end_y)
        points_x.append(end_x)
        
        # Draw segments with glow
        for i in range(len(points_y) - 1):
            seg_intensity = intensity * (decay ** i)
            draw_segment(points_y[i], points_x[i], 
                        points_y[i+1], points_x[i+1], 
                        seg_intensity, width, result, glow_radius)
    
    def draw_segment(y1, x1, y2, x2, intensity, width, target, glow):
        """Draw glowing line segment."""
        # Bresenham-like line drawing with glow
        length = int(max(abs(y2-y1), abs(x2-x1))) + 1
        for t in range(length):
            tt = t / max(length - 1, 1)
            y = int(y1 + (y2 - y1) * tt)
            x = int(x1 + (x2 - x1) * tt)
            
            if 0 <= y < h and 0 <= x < w:
                # Add glow around point
                gy_min, gy_max = max(0, y-int(glow)), min(h, y+int(glow)+1)
                gx_min, gx_max = max(0, x-int(glow)), min(w, x+int(glow)+1)
                
                for gy in range(gy_min, gy_max):
                    for gx in range(gx_min, gx_max):
                        d = np.sqrt((gy-y)**2 + (gx-x)**2)
                        if d <= glow:
                            glow_intensity = intensity * (1 - d / glow)
                            target[gy, gx] = max(target[gy, gx], glow_intensity)
    
    # Generate bolts
    for _ in range(num_bolts):
        start_y = 0
        start_x = torch.rand(1, device=device).item() * w
        end_y = h
        end_x = torch.rand(1, device=device).item() * w
        
        # Bolt can end anywhere, not just ground
        if torch.rand(1, device=device).item() < 0.3:
            end_y = torch.rand(1, device=device).item() * h
            end_x = torch.rand(1, device=device).item() * w
        
        draw_bolt(start_y, start_x, end_y, end_x, 1.0)
    
    return result

def electric_field(shape, num_sources=5, frequency=10.0, seed=None):
    """
    Electric noise based on field lines between charge sources.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    
    # Generate random charge sources
    sources_y = torch.rand(num_sources, device=device) * h
    sources_x = torch.rand(num_sources, device=device) * w
    charges = torch.randn(num_sources, device=device)
    
    # Create coordinate grids
    y = torch.arange(h, device=device).float().view(-1, 1)
    x = torch.arange(w, device=device).float().view(1, -1)
    
    # Calculate electric field
    field_y = torch.zeros(shape, device=device)
    field_x = torch.zeros(shape, device=device)
    
    for i in range(num_sources):
        dy = y - sources_y[i]
        dx = x - sources_x[i]
        dist_sq = dy**2 + dx**2 + 1e-8
        dist = torch.sqrt(dist_sq)
        
        # Electric field from point charge: E = k*q / r^2
        field_y += charges[i] * dy / dist / dist_sq
        field_x += charges[i] * dx / dist / dist_sq
    
    # Field magnitude
    field_mag = torch.sqrt(field_y**2 + field_x**2)
    
    # Create lightning along field lines
    # Use noise to select which field lines become visible
    noise = generate_perlin_layer(shape, frequency/10, device)
    lightning = torch.sigmoid((noise + field_mag * 0.1 - 0.5) * 10)
    
    return lightning

def plasma_arc(shape, arc_intensity=1.0, turbulence=0.5, seed=None):
    """
    Continuous plasma arc/electrical discharge.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    # Base turbulence
    turb = turbulence_noise(shape, octaves=4, seed=seed)
    
    # Threshold for arc formation
    arc_mask = torch.sigmoid((turb - 0.7) * 20)
    
    # Intensity variation
    intensity = generate_perlin_layer(shape, 2.0, device)
    intensity = (intensity + 1) / 2  # [0, 1]
    
    return arc_mask * intensity * arc_intensity
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `num_bolts` | 1-20 | Lightning path count |
| `jaggedness` | 0.1-1.0 | Path irregularity |
| `branch_prob` | 0.0-0.5 | Branching likelihood |
| `decay` | 0.8-0.99 | Intensity along bolt |
| `glow_radius` | 1.0-10.0 | Glow spread |
| `num_sources` | 2-20 | Charge sources |
| `turbulence` | 0.0-1.0 | Chaos level |

### Visual Characteristics
- **Jagged, fractal** branching paths
- **High intensity** cores with glow falloff
- **Dendritic** tree-like branching
- **Random walk** with direction bias
- **Self-similar** at different scales

### Differences from Standard Perlin
| Aspect | Standard Perlin | Electric Noise |
|--------|-----------------|----------------|
| Structure | Smooth gradients | Sharp discontinuities |
| Pattern | Continuous waves | Discrete paths |
| Topology | 2D field | 1D lines in 2D |
| Intensity | Smooth variation | Spiky, localized |
| Generation | Field-based | Particle/line-based |

---

## 20. Plasma/Cloud Noise

### Overview
Plasma Noise (also known as Cloud Fractal or Diamond-Square noise) generates smooth, cloud-like textures through recursive midpoint displacement. It produces organic, amorphous patterns ideal for clouds, fog, nebulae, and abstract backgrounds with smooth color transitions.

### Mathematical Formula

```
Diamond-Square Algorithm:
1. Initialize corners with random values
2. Diamond step: center = avg(corners) + random
3. Square step: edge centers = avg(adjacent) + random
4. Recurse with smaller step and reduced amplitude

Continuous form (Midpoint Displacement):
Plasma(x) = Σ N(2^i * x) * amplitude_i

Where amplitude decreases as: amplitude_i = initial / 2^i

Smooth plasma using interpolation:
Plasma(x) = interpolate(random_grid, x) with smooth interpolation
```

### Use Cases in Graphics
- **Cloud Layers**: Cumulus, stratus cloud formations
- **Nebulae**: Space gas clouds and cosmic dust
- **Fog and Mist**: Atmospheric volumetrics
- **Lava Lamps**: Fluid blob animations
- **Abstract Backgrounds**: Psychedelic patterns
- **Watercolor Effects**: Artistic wash textures
- **Skyboxes**: Day/night sky backgrounds
- **Transition Masks**: Smooth blend zones

### PyTorch Implementation

```python
def plasma_noise(
    shape,
    roughness=0.5,
    seed=None
):
    """
    Generate Plasma Noise using diamond-square / midpoint displacement.
    
    Args:
        shape: Output dimensions (H, W) - should be 2^n + 1 for best results
        roughness: Surface roughness (0 = smooth, 1 = rough)
        seed: Random seed
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    
    # Find power-of-2 size that covers our shape
    size = max(h, w)
    n = int(np.ceil(np.log2(size - 1)))
    full_size = 2**n + 1
    
    # Initialize grid
    grid = torch.zeros((full_size, full_size), device=device)
    
    # Set corners
    grid[0, 0] = torch.rand(1, device=device)
    grid[0, -1] = torch.rand(1, device=device)
    grid[-1, 0] = torch.rand(1, device=device)
    grid[-1, -1] = torch.rand(1, device=device)
    
    step = full_size - 1
    amplitude = 1.0
    
    while step > 1:
        half = step // 2
        
        # Diamond step
        for y in range(0, full_size - 1, step):
            for x in range(0, full_size - 1, step):
                avg = (grid[y, x] + grid[y, x + step] + 
                       grid[y + step, x] + grid[y + step, x + step]) / 4
                grid[y + half, x + half] = avg + (torch.rand(1, device=device) - 0.5) * amplitude
        
        # Square step
        for y in range(0, full_size, half):
            for x in range((y + half) % step, full_size, step):
                count = 0
                total = 0
                
                # Average of neighbors
                if y >= half:
                    total += grid[y - half, x]
                    count += 1
                if y + half < full_size:
                    total += grid[y + half, x]
                    count += 1
                if x >= half:
                    total += grid[y, x - half]
                    count += 1
                if x + half < full_size:
                    total += grid[y, x + half]
                    count += 1
                
                grid[y, x] = total / count + (torch.rand(1, device=device) - 0.5) * amplitude
        
        step //= 2
        amplitude *= roughness
    
    # Normalize and crop to requested shape
    grid = (grid - grid.min()) / (grid.max() - grid.min())
    return grid[:h, :w]

def cloud_noise(
    shape,
    octaves=6,
    persistence=0.5,
    contrast=1.0,
    seed=None
):
    """
    Generate Cloud Noise using fractal Brownian motion optimized for cloud-like appearance.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    result = torch.zeros(shape, device=device)
    frequency = 1.0
    amplitude = 1.0
    max_value = 0.0
    
    for i in range(octaves):
        # Use smooth, interpolated noise
        layer = generate_smooth_noise(shape, frequency, device)
        result += layer * amplitude
        max_value += amplitude
        amplitude *= persistence
        frequency *= 2.0
    
    # Normalize
    result = result / max_value
    
    # Apply contrast for cloud puffs
    if contrast != 1.0:
        result = torch.sigmoid((result - 0.5) * contrast * 4)
    
    return result

def generate_smooth_noise(shape, frequency, device):
    """Generate smoothly interpolated noise grid."""
    h, w = shape[-2:]
    
    # Small grid of random values
    grid_h = max(2, int(h * frequency / 4))
    grid_w = max(2, int(w * frequency / 4))
    
    grid = torch.rand(grid_h, grid_w, device=device)
    
    # Upsample with bicubic interpolation
    grid = grid.unsqueeze(0).unsqueeze(0)
    upsampled = F.interpolate(grid, size=(h, w), mode='bicubic', align_corners=False)
    
    return upsampled.squeeze()

def animated_cloud(
    shape,
    time=0.0,
    drift_speed=(0.1, 0.05),
    evolution_speed=0.2,
    **cloud_kwargs
):
    """
    Time-varying cloud noise for animation.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    h, w = shape
    
    # Create drifting coordinates
    y = torch.arange(h, device=device).float()
    x = torch.arange(w, device=device).float()
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    # Offset by time-based drift
    offset_y = time * drift_speed[0] * h
    offset_x = time * drift_speed[1] * w
    
    # Sample 3D noise (2D space + time)
    # Use evolution speed to control how much clouds change vs drift
    z_coord = time * evolution_speed * 100
    
    # Create pseudo-3D by offsetting octaves differently in time
    result = torch.zeros(shape, device=device)
    freq = 1.0
    amp = 1.0
    
    for i in range(cloud_kwargs.get('octaves', 6)):
        # Each octave drifts and evolves slightly differently
        phase_y = offset_y * freq * (1 + i * 0.1)
        phase_x = offset_x * freq * (1 + i * 0.05)
        phase_z = z_coord * (1 + i * 0.2)
        
        # Combine spatial and temporal offsets
        layer = generate_perlin_layer(
            shape, 
            freq, 
            device,
            offset=(phase_y, phase_x, phase_z)
        )
        
        result += layer * amp
        amp *= cloud_kwargs.get('persistence', 0.5)
        freq *= 2.0
    
    return torch.sigmoid(result)

def nebula_noise(
    shape,
    color_layers=3,
    density=0.5,
    seed=None
):
    """
    Multi-colored nebula cloud effect.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if seed is not None:
        torch.manual_seed(seed)
    
    h, w = shape
    
    # Generate multiple cloud layers with different seeds
    channels = []
    for i in range(color_layers):
        layer = cloud_noise((h, w), octaves=6, persistence=0.5, seed=seed+i*100)
        channels.append(layer)
    
    # Stack into color image
    nebula = torch.stack(channels, dim=0)  # C, H, W
    
    # Add density variation
    density_mask = cloud_noise((h, w), octaves=4, persistence=0.6, seed=seed+999)
    density_mask = density_mask ** (1.0 / density)
    
    return nebula * density_mask.unsqueeze(0)
```

### Parameters

| Parameter | Range | Description |
|-----------|-------|-------------|
| `roughness` | 0.0-1.0 | Surface irregularity |
| `octaves` | 1-12 | Detail levels |
| `persistence` | 0.3-0.7 | Detail persistence |
| `contrast` | 0.5-3.0 | Cloud definition |
| `drift_speed` | tuple | Animation drift (y, x) |
| `evolution_speed` | 0.0-1.0 | Morphing rate |
| `density` | 0.1-2.0 | Cloud thickness |
| `color_layers` | 1-5 | Nebula color complexity |

### Visual Characteristics
- **Smooth, organic** transitions
- **Amorphous blobby** formations
- **Self-similar** cloud puffs at all scales
- **Soft edges** without sharp transitions
- **Colorful blending** (in nebula variants)

### Differences from Standard Perlin
| Aspect | Standard Perlin | Plasma/Cloud |
|--------|-----------------|--------------|
| Algorithm | Gradient-based | Midpoint displacement |
| Smoothness | C1 continuous | C0 or smoother |
| Pattern | Directional gradients | Isotropic blobs |
| Edges | Can be sharp | Always soft |
| Best for | Terrain displacement | Volumetric clouds |

---

## Comparison Summary Table

| Noise Type | Primary Use | Key Feature | Complexity | GPU Friendly |
|------------|-------------|-------------|------------|--------------|
| Ridged Multifractal | Mountains | Sharp ridges | Medium | Yes |
| Billowy | Clouds, foam | Puffy formations | Low | Yes |
| Heterogeneous Terrain | Realistic terrain | Elevation-dependent roughness | High | Yes |
| Hybrid Multifractal | Alpine terrain | Smooth valleys, rough peaks | High | Yes |
| Multifractal | Organic surfaces | Variable fractal dimension | High | Yes |
| Turbulence | Fire, smoke | Swirling patterns | Medium | Yes |
| Marble | Stone, wood | Periodic bands | Low | Yes |
| Wood Ring | Tree cross-sections | Concentric rings | Low | Yes |
| Electric | Lightning, sparks | Jagged paths | Medium | Partial |
| Plasma/Cloud | Clouds, fog | Smooth blobs | Low | Yes |

---

## References and Further Reading

1. **Musgrave, F.K.** "Methods for Realistic Landscape Imaging" (PhD Thesis, Yale University)
2. **Ebert, D.S. et al.** "Texturing and Modeling: A Procedural Approach" (Morgan Kaufmann)
3. **Perlin, K.** "An Image Synthesizer" (SIGGRAPH 1985)
4. **Lewis, J.P.** "Generalized Stochastic Subdivision" (ACM TOG 1987)
5. **Lagae, A. et al.** "A Survey of Procedural Noise Functions" (Computer Graphics Forum 2010)

---

*Research compiled for GPU-based procedural texture synthesis. All formulas and implementations provided for educational and development purposes.*
