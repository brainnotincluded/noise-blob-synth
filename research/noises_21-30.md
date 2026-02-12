# Procedural Noise Functions for GPU Synthesis (Part 3: Noises 21-30)

This document provides detailed research on 10 additional procedural noise functions suitable for GPU synthesis, with mathematical foundations, use cases, and PyTorch implementations.

---

## 21. Gradient Noise (Various Interpolations)

### Mathematical Concept

Gradient Noise, pioneered by Ken Perlin, generates smooth pseudo-random gradients at lattice points and interpolates between them. The mathematical formulation:

```
n(p) = Σ w(||p - p_i||) · (g_i · (p - p_i))
```

Where:
- `p` is the evaluation point
- `p_i` are lattice cell corners
- `g_i` are random gradient vectors
- `w()` is the interpolation kernel

**Interpolation Variants:**

1. **Linear Interpolation**: `lerp(a, b, t) = a + t(b - a)`
   - Fast but exhibits grid artifacts

2. **Cubic Interpolation** (Perlin's original):
   ```
   f(t) = 6t⁵ - 15t⁴ + 10t³
   ```
   - Second derivative continuous
   - Eliminates first-order discontinuities

3. **Hermite Interpolation**:
   ```
   h(t) = 3t² - 2t³
   ```
   - First derivative continuous
   - Simpler than quintic

4. **Quintic Interpolation** (Improved Perlin):
   ```
   q(t) = 6t⁵ - 15t⁴ + 10t³
   ```
   - Second derivative continuous at boundaries
   - Current standard for quality gradient noise

### Use Cases

| Application | Reason |
|-------------|--------|
| Terrain Generation | Smooth, natural-looking elevation |
| Cloud Simulation | Continuous volumetric density |
| Water/Ocean Simulation | Wave height and normal perturbation |
| Texture Synthesis | Organic material appearance |
| Animation | Smooth, non-repetitive motion |
| Procedural Textures | Marble, wood, stone patterns |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F
import math

class GradientNoise(torch.nn.Module):
    """
    GPU-accelerated Gradient Noise (Perlin-style) with multiple interpolation options.
    """
    def __init__(self, dim=2, interpolation='quintic', device='cuda'):
        super().__init__()
        self.dim = dim
        self.interpolation = interpolation
        self.device = device
        
        # Permutation table for gradient lookup
        self.register_buffer('perm', 
            torch.arange(256, device=device).repeat(2))
        
    def _fade(self, t):
        """Interpolation function based on selected method."""
        if self.interpolation == 'linear':
            return t
        elif self.interpolation == 'hermite':
            return t * t * (3.0 - 2.0 * t)
        elif self.interpolation == 'quintic':
            return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        else:  # cubic/perlin
            return t * t * (3.0 - 2.0 * t)
    
    def _grad(self, hash_val, x):
        """Gradient function - returns dot product with gradient vector."""
        # Simple gradients based on hash
        h = hash_val & 15
        
        if self.dim == 2:
            u = torch.where(h < 8, x[..., 0], x[..., 1])
            v = torch.where(h < 4, x[..., 1], 
                   torch.where((h == 12) | (h == 14), x[..., 0], torch.zeros_like(x[..., 0])))
            return torch.where((h & 1) == 0, u, -u) + torch.where((h & 2) == 0, v, -v)
        else:
            # 3D implementation
            u = torch.where(h < 8, x[..., 0], x[..., 1])
            v = torch.where(h < 4, x[..., 1], 
                   torch.where((h == 12) | (h == 14), x[..., 0], x[..., 2]))
            w = torch.where(h < 4, x[..., 2], torch.zeros_like(x[..., 2]))
            return torch.where((h & 1) == 0, u, -u) + \
                   torch.where((h & 2) == 0, v, -v) + \
                   torch.where((h & 4) == 0, w, -w)
    
    def forward(self, coords, scale=1.0):
        """
        Generate gradient noise at given coordinates.
        
        Args:
            coords: Tensor of shape (..., dim) with coordinates in [0, 1]
            scale: Frequency scaling factor
            
        Returns:
            Noise values in range approximately [-1, 1]
        """
        coords = coords * scale
        
        # Integer lattice coordinates
        Pi = coords.floor().long()
        
        # Fractional part
        Pf = coords - Pi.float()
        
        # Fade curves
        fade = self._fade(Pf)
        
        # Hash coordinates
        if self.dim == 2:
            X = Pi[..., 0] & 255
            Y = Pi[..., 1] & 255
            
            # Hash the four corners
            AA = self.perm[X] + Y
            AB = self.perm[X] + Y + 1
            BA = self.perm[X + 1] + Y
            BB = self.perm[X + 1] + Y + 1
            
            AAA = self.perm[AA & 255]
            ABA = self.perm[AB & 255]
            BAA = self.perm[BA & 255]
            BBA = self.perm[BB & 255]
            
            # Gradients
            n00 = self._grad(AAA, torch.stack([Pf[..., 0], Pf[..., 1]], dim=-1))
            n01 = self._grad(ABA, torch.stack([Pf[..., 0], Pf[..., 1] - 1], dim=-1))
            n10 = self._grad(BAA, torch.stack([Pf[..., 0] - 1, Pf[..., 1]], dim=-1))
            n11 = self._grad(BBA, torch.stack([Pf[..., 0] - 1, Pf[..., 1] - 1], dim=-1))
            
            # Interpolate
            n0 = n00 + fade[..., 0] * (n10 - n00)
            n1 = n01 + fade[..., 0] * (n11 - n01)
            
            return n0 + fade[..., 1] * (n1 - n0)
        
        return torch.zeros_like(coords[..., 0])  # Fallback


def fast_gradient_noise(shape, scale=4.0, interpolation='quintic', device='cuda'):
    """
    Fast batched gradient noise generation.
    
    Args:
        shape: Output shape (B, H, W) or (H, W)
        scale: Grid scale (higher = more detailed)
        interpolation: 'linear', 'hermite', 'quintic'
        device: 'cuda' or 'cpu'
    """
    if len(shape) == 2:
        H, W = shape
        B = 1
    else:
        B, H, W = shape
        
    # Create coordinate grid
    y = torch.linspace(0, 1, H, device=device)
    x = torch.linspace(0, 1, W, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
    
    noise_gen = GradientNoise(dim=2, interpolation=interpolation, device=device)
    return noise_gen(coords, scale=scale)
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `scale` | float | > 0 | Grid frequency (cells per unit) |
| `interpolation` | str | linear/hermite/quintic | Smoothness of interpolation |
| `octaves` | int | 1-8 | Number of layered frequencies |
| `persistence` | float | 0-1 | Amplitude decay per octave |
| `lacunarity` | float | > 1 | Frequency multiplier per octave |

### Visual Characteristics

- **Linear**: Grid-aligned artifacts, visible discontinuities
- **Hermite**: Smoother transitions, minimal artifacts
- **Quintic**: Maximum smoothness, no visible grid patterns
- **Band-limited**: Approximately isotropic power spectrum
- **Zero-mean**: Balanced positive and negative regions
- **Continuous derivatives**: C² continuity with quintic

---

## 22. Lattice Value Noise

### Mathematical Concept

Lattice Value Noise (also called Value Noise) assigns random scalar values at grid points and interpolates between them. Unlike Gradient Noise which uses gradients, Value Noise uses direct values:

```
n(x) = interpolate(v(floor(x)), v(ceil(x)), frac(x))
```

Where:
- `v(i)` is the pseudo-random value at lattice point `i`
- `interpolate()` smoothly blends between values
- Values are typically precomputed or hash-derived

**Hash Function**:
```
v(i, j, k) = hash(i + hash(j + hash(k)))
```

**Mathematical Properties**:
- Maximum value at lattice points
- Zero gradient at lattice points (if using smoothstep)
- Higher frequency content than Gradient Noise

### Use Cases

| Application | Advantage |
|-------------|-----------|
| Terrain Heightmaps | Simpler than gradient noise, good base |
| Procedural Textures | Blocky, crystalline appearance |
| Cloud Shapes | Distinct cell boundaries |
| Low-frequency Details | Fewer octaves needed |
| Retro/Voxel Aesthetics | Grid-aligned patterns desirable |
| Flow Field Generation | Discrete direction regions |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class LatticeValueNoise(torch.nn.Module):
    """
    Lattice Value Noise - random values at grid points with interpolation.
    Simpler than gradient noise but with different visual characteristics.
    """
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        
        # Permutation table for value lookup
        self.register_buffer('perm', torch.randperm(256, device=device).repeat(2))
        
    def _hash22(self, p):
        """2D hash function returning float in [0, 1]."""
        p = p.long() & 255
        return self.perm[self.perm[p[..., 0]] + p[..., 1]] / 255.0
    
    def _hash33(self, p):
        """3D hash function returning float in [0, 1]."""
        p = p.long() & 255
        return self.perm[self.perm[self.perm[p[..., 0]] + p[..., 1]] + p[..., 2]] / 255.0
    
    def _smoothstep(self, t):
        """Standard smoothstep interpolation."""
        return t * t * (3.0 - 2.0 * t)
    
    def _smootherstep(self, t):
        """Ken Perlin's smootherstep."""
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    
    def forward_2d(self, coords, scale=4.0, interpolation='smooth'):
        """
        Generate 2D lattice value noise.
        
        Args:
            coords: (H, W, 2) or (B, H, W, 2) coordinates in [0, 1]
            scale: Grid frequency
            interpolation: 'linear', 'smooth', 'smoother'
            
        Returns:
            Noise values in [0, 1]
        """
        coords = coords * scale
        
        # Grid cell
        i = coords.floor()
        f = coords - i
        
        # Interpolation
        if interpolation == 'linear':
            u = f
        elif interpolation == 'smooth':
            u = self._smoothstep(f)
        else:  # smoother
            u = self._smootherstep(f)
        
        # Four corners of the cell
        i00 = i.long()
        i10 = i00 + torch.tensor([1, 0], device=self.device)
        i01 = i00 + torch.tensor([0, 1], device=self.device)
        i11 = i00 + torch.tensor([1, 1], device=self.device)
        
        # Hash values at corners
        v00 = self._hash22(i00)
        v10 = self._hash22(i10)
        v01 = self._hash22(i01)
        v11 = self._hash22(i11)
        
        # Bilinear interpolation
        v0 = v00 + u[..., 0] * (v10 - v00)
        v1 = v01 + u[..., 0] * (v11 - v01)
        
        return v0 + u[..., 1] * (v1 - v0)
    
    def forward_3d(self, coords, scale=4.0, interpolation='smooth'):
        """Generate 3D lattice value noise."""
        coords = coords * scale
        
        i = coords.floor()
        f = coords - i
        
        if interpolation == 'linear':
            u = f
        elif interpolation == 'smooth':
            u = self._smoothstep(f)
        else:
            u = self._smootherstep(f)
        
        # 8 corners of the cube
        corners = []
        for dz in [0, 1]:
            for dy in [0, 1]:
                for dx in [0, 1]:
                    corners.append(i + torch.tensor([dx, dy, dz], device=self.device))
        
        # Hash all 8 corners
        values = [self._hash33(c) for c in corners]
        
        # Trilinear interpolation
        c000, c100, c010, c110, c001, c101, c011, c111 = values
        
        c00 = c000 + u[..., 0] * (c100 - c000)
        c10 = c010 + u[..., 0] * (c110 - c010)
        c01 = c001 + u[..., 0] * (c101 - c001)
        c11 = c011 + u[..., 0] * (c111 - c011)
        
        c0 = c00 + u[..., 1] * (c10 - c00)
        c1 = c01 + u[..., 1] * (c11 - c01)
        
        return c0 + u[..., 2] * (c1 - c0)


def value_noise_fractal(shape, octaves=4, persistence=0.5, lacunarity=2.0, 
                        scale=4.0, device='cuda'):
    """
    Generate fractal (FBM) value noise with multiple octaves.
    
    Args:
        shape: (H, W) or (B, H, W) output shape
        octaves: Number of layered frequencies
        persistence: Amplitude decay (0.5 = half amplitude each octave)
        lacunarity: Frequency multiplier (2.0 = double frequency)
        scale: Base frequency
        device: Computation device
    """
    if len(shape) == 2:
        H, W = shape
        B = 1
    else:
        B, H, W = shape
    
    noise_gen = LatticeValueNoise(device=device)
    
    y = torch.linspace(0, 1, H, device=device)
    x = torch.linspace(0, 1, W, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
    
    result = torch.zeros(B, H, W, device=device)
    amplitude = 1.0
    frequency = scale
    
    for _ in range(octaves):
        result += amplitude * noise_gen.forward_2d(coords, scale=frequency)
        amplitude *= persistence
        frequency *= lacunarity
    
    # Normalize
    max_val = sum(persistence ** i for i in range(octaves))
    return result / max_val
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `scale` | float | > 0 | Grid cells per unit |
| `interpolation` | str | linear/smooth/smoother | Blend function between cells |
| `octaves` | int | 1-8 | Number of frequency layers |
| `persistence` | float | 0-1 | Amplitude ratio between octaves |
| `seed` | int | any | Random seed for reproducibility |

### Visual Characteristics

- **Cellular appearance**: Visible grid structure at low octaves
- **Maxima at lattice points**: Bright spots at grid intersections
- **Directional artifacts**: Grid-aligned features more prominent than gradient noise
- **High-frequency bias**: More detail in higher frequencies
- **Blocky transitions**: Less organic than gradient noise
- **Crystalline patterns**: Regular structure when zoomed out

---

## 23. Hash Noise (Random Hash Based)

### Mathematical Concept

Hash Noise generates pseudo-random values directly from coordinate hashes without interpolation or gradients:

```
n(x) = hash(x) ∈ [0, 1]
```

The hash function is the core component. Common approaches:

**Simple Hash**:
```
hash(x) = fract(sin(dot(x, vec2(12.9898, 78.233))) * 43758.5453)
```

**XXHash-inspired**:
```
hash(p) = ((p * 374761393) + 668265263) >> 16
```

**PCG Hash**:
```
hash(state) = ((state * 747796405u) + 2891336453u) >> 16
```

**Properties**:
- O(1) complexity per sample
- No spatial correlation (white spectrum)
- Deterministic given seed
- Uniform distribution (with good hash)

### Use Cases

| Application | Benefit |
|-------------|---------|
| Dithering | Screen-space noise without patterns |
| Monte Carlo Sampling | Uncorrelated samples |
| Cryptographic Visuals | True random appearance |
| Jittering | Random offsets without structure |
| Volumetric Rendering | Efficient 3D noise lookup |
| Particle Animation | Deterministic random motion |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class HashNoise:
    """
    GPU-accelerated hash-based noise with various hash functions.
    True O(1) random access without interpolation.
    """
    
    def __init__(self, device='cuda', hash_type='sin'):
        self.device = device
        self.hash_type = hash_type
    
    def _hash_sin_2d(self, p):
        """Sine-based hash - classic GLSL approach."""
        # p: (..., 2) coordinates
        c = torch.tensor([12.9898, 78.233], device=self.device)
        dp = (p * c).sum(dim=-1)
        return torch.frac(torch.sin(dp) * 43758.5453)
    
    def _hash_sin_3d(self, p):
        """Sine-based 3D hash."""
        c = torch.tensor([12.9898, 78.233, 37.719], device=self.device)
        dp = (p * c).sum(dim=-1)
        return torch.frac(torch.sin(dp) * 43758.5453)
    
    def _hash_pcg_2d(self, p):
        """PCG hash variant for better distribution."""
        p = p.long()
        # Mix x and y
        state = p[..., 0] * 747796405 + p[..., 1] * 668265263
        # PCG output transformation
        state = (state * 747796405 + 2891336453) & 0xFFFFFFFF
        # XSH-RR
        state = ((state ^ (state >> 16)) * 0x45d9f3b) & 0xFFFFFFFF
        state = ((state ^ (state >> 16)) * 0x45d9f3b) & 0xFFFFFFFF
        state = state ^ (state >> 16)
        return state.float() / 4294967295.0
    
    def _hash_tea_2d(self, p, n=4):
        """Tiny Encryption Algorithm hash."""
        p = p.long()
        v0 = p[..., 0]
        v1 = p[..., 1]
        s0 = torch.zeros_like(v0)
        
        for _ in range(n):
            s0 += 0x9e3779b9
            v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4)
            v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761e)
        
        return (v0 ^ v1).float() / 4294967295.0
    
    def _hash_integer_2d(self, p):
        """Pure integer hash for discrete coordinates."""
        p = p.long()
        n = p[..., 0] * 374761393 + p[..., 1] * 668265263
        n = (n ^ (n >> 13)) * 1274126177
        return ((n ^ (n >> 16)) & 0x7fffffff).float() / 2147483647.0
    
    def generate(self, shape, seed=0):
        """
        Generate hash noise for given shape.
        
        Args:
            shape: (H, W) or (B, H, W, D, ...)
            seed: Random seed offset
            
        Returns:
            Hash noise values in [0, 1]
        """
        # Create integer coordinate grid
        dims = len(shape)
        grids = []
        
        for i, s in enumerate(shape):
            idx = torch.arange(s, device=self.device)
            # Add seed to first dimension
            if i == 0:
                idx = idx + seed
            grids.append(idx)
        
        # Create meshgrid
        mesh = torch.meshgrid(*grids, indexing='ij')
        coords = torch.stack(mesh, dim=-1).float()
        
        # Apply hash based on dimensionality
        if dims == 2:
            if self.hash_type == 'sin':
                return self._hash_sin_2d(coords)
            elif self.hash_type == 'pcg':
                return self._hash_pcg_2d(coords)
            elif self.hash_type == 'tea':
                return self._hash_tea_2d(coords)
            else:  # integer
                return self._hash_integer_2d(coords)
        elif dims == 3:
            return self._hash_sin_3d(coords)
        
        return coords[..., 0] * 0  # Fallback
    
    def generate_continuous(self, coords):
        """
        Generate hash noise at continuous coordinates.
        Uses quantization for hash lookup.
        
        Args:
            coords: (..., D) continuous coordinates
            
        Returns:
            Hash values at quantized positions
        """
        # Quantize to integer grid
        quantized = (coords * 1000).long()  # Scale for precision
        
        if coords.shape[-1] == 2:
            if self.hash_type == 'sin':
                return self._hash_sin_2d(quantized.float())
            elif self.hash_type == 'pcg':
                return self._hash_pcg_2d(quantized)
            elif self.hash_type == 'tea':
                return self._hash_tea_2d(quantized)
            else:
                return self._hash_integer_2d(quantized)
        
        return coords[..., 0] * 0


def hash_dither(shape, pattern_size=4, hash_type='pcg', device='cuda'):
    """
    Generate dithering pattern using hash noise.
    
    Args:
        shape: (H, W) output shape
        pattern_size: Size of repeating dither pattern
        hash_type: Hash function type
        device: Computation device
        
    Returns:
        Dithering mask in [0, 1]
    """
    H, W = shape
    
    # Create coordinates that repeat every pattern_size
    y = torch.arange(H, device=device) % pattern_size
    x = torch.arange(W, device=device) % pattern_size
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).float()
    
    hasher = HashNoise(device=device, hash_type=hash_type)
    
    # Use integer hash for discrete positions
    return hasher._hash_pcg_2d(coords.long())
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `hash_type` | str | sin/pcg/tea/integer | Hash function variant |
| `seed` | int | any | Offset for randomization |
| `scale` | float | any | Coordinate scaling before hashing |
| `n_rounds` | int | 1-16 | TEA hash rounds (higher = better quality) |

### Visual Characteristics

- **White spectrum**: All frequencies equally present
- **No spatial correlation**: Each point independent
- **Uniform distribution**: Equal probability across [0, 1]
- **Pixelated appearance**: No interpolation between samples
- **Salt-and-pepper**: High contrast between adjacent pixels
- **Pattern-free**: No visible repetition with good hash

---

## 24. White Noise

### Mathematical Concept

White Noise is a random signal having equal intensity at all frequencies:

```
n(t) ~ N(μ, σ²)  or  U(a, b)
```

**Statistical Properties**:
- Autocorrelation: R(τ) = σ²δ(τ) (delta function)
- Power Spectral Density: S(f) = constant
- Mean: E[n(t)] = μ
- Variance: Var[n(t)] = σ²

**Mathematical Representation**:

For uniform white noise:
```
n(x) = U(0, 1)  or  n(x) = 2*U(0, 1) - 1
```

For Gaussian white noise:
```
n(x) = μ + σ * Z,  where Z ~ N(0, 1)
```

**Relationship to Other Noises**:
- White noise + low-pass filter = Colored noise
- White noise + spectral shaping = Any frequency distribution

### Use Cases

| Application | Purpose |
|-------------|---------|
| Image Denoising Training | Synthetic noise for CNN training |
| Dithering | Prevent banding in quantization |
| Jitter Sampling | Random sample offsets |
| Initialization | Neural network weight initialization |
| Testing/Calibration | Baseline randomness |
| Texture Synthesis | Grain and film effects |
| Signal Processing | Testing filter responses |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class WhiteNoise:
    """
    GPU-accelerated white noise generation with multiple distributions.
    """
    
    def __init__(self, device='cuda', generator=None):
        self.device = device
        self.generator = generator  # For reproducibility
    
    def uniform(self, shape, low=0.0, high=1.0, seed=None):
        """
        Uniform white noise.
        
        Args:
            shape: Output tensor shape
            low: Minimum value
            high: Maximum value
            seed: Optional seed for reproducibility
            
        Returns:
            Uniform white noise tensor
        """
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            return torch.rand(shape, device=self.device, generator=gen) * (high - low) + low
        return torch.rand(shape, device=self.device, generator=self.generator) * (high - low) + low
    
    def gaussian(self, shape, mean=0.0, std=1.0, seed=None):
        """
        Gaussian (normal) white noise.
        
        Args:
            shape: Output tensor shape
            mean: Distribution mean
            std: Standard deviation
            seed: Optional seed
            
        Returns:
            Gaussian white noise tensor
        """
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            return torch.randn(shape, device=self.device, generator=gen) * std + mean
        return torch.randn(shape, device=self.device, generator=self.generator) * std + mean
    
    def salt_and_pepper(self, shape, amount=0.05, salt_vs_pepper=0.5, seed=None):
        """
        Salt and pepper noise (impulse noise variant).
        
        Args:
            shape: Output shape
            amount: Proportion of corrupted pixels
            salt_vs_pepper: Ratio of salt (white) to pepper (black)
            seed: Optional seed
            
        Returns:
            Noise mask with 0, 0.5, and 1 values
        """
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
        else:
            gen = self.generator
            
        # Random mask for which pixels get noise
        mask = torch.rand(shape, device=self.device, generator=gen)
        
        # Salt vs pepper decision
        salt_mask = torch.rand(shape, device=self.device, generator=gen) < salt_vs_pepper
        
        result = torch.ones(shape, device=self.device) * 0.5  # Mid-gray
        result = torch.where(mask < amount * salt_vs_pepper, torch.ones_like(result), result)  # Salt
        result = torch.where((mask >= amount * salt_vs_pepper) & (mask < amount), 
                            torch.zeros_like(result), result)  # Pepper
        
        return result
    
    def binary(self, shape, p=0.5, seed=None):
        """
        Binary white noise (Bernoulli distribution).
        
        Args:
            shape: Output shape
            p: Probability of 1
            seed: Optional seed
            
        Returns:
            Binary tensor with values 0 or 1
        """
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
        else:
            gen = self.generator
            
        return (torch.rand(shape, device=self.device, generator=gen) < p).float()
    
    def laplacian(self, shape, mean=0.0, scale=1.0, seed=None):
        """
        Laplacian white noise (sharper peak than Gaussian).
        
        Args:
            shape: Output shape
            mean: Distribution mean
            scale: Distribution scale (b parameter)
            seed: Optional seed
        """
        # Inverse CDF method for Laplace
        u = self.uniform(shape, seed=seed) - 0.5
        return mean - scale * torch.sign(u) * torch.log(1 - 2 * torch.abs(u))
    
    def exponential(self, shape, scale=1.0, seed=None):
        """
        Exponential white noise.
        
        Args:
            shape: Output shape
            scale: Mean/scale parameter (1/lambda)
            seed: Optional seed
        """
        u = self.uniform(shape, low=0.0001, high=1.0, seed=seed)
        return -scale * torch.log(u)
    
    def cauchy(self, shape, x0=0.0, gamma=1.0, seed=None):
        """
        Cauchy (Lorentzian) white noise - heavy tails.
        
        Args:
            shape: Output shape
            x0: Location parameter
            gamma: Scale parameter
            seed: Optional seed
        """
        u = self.uniform(shape, low=0.001, high=0.999, seed=seed)
        return x0 + gamma * torch.tan(torch.pi * (u - 0.5))


def generate_spectral_white_noise(shape, band=(0.0, 1.0), device='cuda'):
    """
    Generate band-limited white noise using FFT.
    
    Args:
        shape: (H, W) or (B, H, W)
        band: (low_freq, high_freq) normalized to [0, 1]
        device: Computation device
        
    Returns:
        Band-limited white noise
    """
    if len(shape) == 2:
        H, W = shape
        B = 1
    else:
        B, H, W = shape
    
    # Generate complex white noise in frequency domain
    real = torch.randn(B, H, W, device=device)
    imag = torch.randn(B, H, W, device=device)
    noise_fft = torch.complex(real, imag)
    
    # Create frequency mask
    fy = torch.fft.fftfreq(H, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=device).view(1, -1)
    freq_mag = torch.sqrt(fy**2 + fx**2)
    
    low, high = band
    mask = ((freq_mag >= low) & (freq_mag <= high)).float()
    
    # Apply mask and inverse FFT
    filtered_fft = noise_fft * mask
    result = torch.fft.ifft2(filtered_fft).real
    
    # Normalize
    return (result - result.mean()) / (result.std() + 1e-8)
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `distribution` | str | uniform/gaussian/binary/laplace | Noise distribution type |
| `mean` | float | any | Distribution mean/center |
| `std/scale` | float | > 0 | Spread parameter |
| `seed` | int | any | Reproducibility seed |

### Visual Characteristics

- **Fine-grained texture**: No visible patterns or structures
- **Equal frequency power**: All spatial frequencies present equally
- **No correlation**: Adjacent pixels uncorrelated
- **Grainy appearance**: TV static or film grain effect
- **Uniform histogram**: Flat distribution (for uniform white noise)
- **Bell histogram**: Normal distribution (for Gaussian)

---

## 25. Blue Noise

### Mathematical Concept

Blue Noise has a power spectrum that increases with frequency, favoring high frequencies:

```
S(f) ∝ f^α,  where α > 0 (typically α = 1 or 2)
```

**Key Properties**:
- **Poisson disk characteristic**: Minimum distance between points
- **Isotropic**: Radially symmetric spectrum
- **No low-frequency content**: No visible large-scale patterns
- **Structured randomness**: Random but with constraints

**Generation Methods**:

1. **Void-and-Cluster**: 
   - Start with random pattern
   - Iteratively improve by swapping points
   - Maximize distance in voids, minimize in clusters

2. **Dart Throwing**:
   - Randomly place points with minimum distance constraint
   - Accept if far enough from existing points

3. **FFT-based**:
   - Start with white noise
   - Filter in frequency domain to boost high frequencies
   - Threshold to binary

### Use Cases

| Application | Advantage |
|-------------|-----------|
| Dithering | No visible patterns, pleasant to eye |
| Sampling | Even coverage without regularity |
| Halftoning | High-quality grayscale reproduction |
| Stippling | Artistic point distributions |
| Rendering | Low-variance Monte Carlo sampling |
| Object Placement | Natural-looking distributions |
| Texture Synthesis | Grain-free organic textures |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F
import math

class BlueNoise:
    """
    GPU-accelerated Blue Noise generation using FFT-based and 
    void-and-cluster approaches.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def generate_fft_based(self, shape, sigma=1.0, iterations=50):
        """
        Generate blue noise using FFT-based spectral shaping.
        
        Args:
            shape: (H, W) output shape
            sigma: Frequency spread control
            iterations: Refinement iterations
            
        Returns:
            Blue noise texture in [0, 1]
        """
        H, W = shape
        
        # Start with white noise
        noise = torch.randn(H, W, device=self.device)
        
        # Frequency coordinates
        fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1)
        fx = torch.fft.fftfreq(W, device=self.device).view(1, -1)
        freq_mag = torch.sqrt(fy**2 + fx**2)
        
        # Blue noise filter (proportional to frequency)
        # Avoid division by zero at DC
        blue_filter = torch.sqrt(freq_mag + 1e-8)
        
        for _ in range(iterations):
            # FFT
            noise_fft = torch.fft.fft2(noise)
            
            # Apply blue noise filter
            filtered_fft = noise_fft * blue_filter
            
            # Inverse FFT
            noise = torch.fft.ifft2(filtered_fft).real
            
            # Rank and remap to uniform distribution (blue noise property)
            flat = noise.flatten()
            ranks = torch.argsort(torch.argsort(flat))
            noise = (ranks.float() / (H * W - 1)).reshape(H, W)
            
            # Add small amount of new white noise for diversity
            noise = noise + 0.01 * torch.randn(H, W, device=self.device)
        
        return noise
    
    def generate_dart_throwing(self, shape, num_points=None, min_distance=None, 
                               max_attempts=1000):
        """
        Generate blue noise point distribution using dart throwing.
        
        Args:
            shape: (H, W) output shape
            num_points: Number of points (auto-calculated if None)
            min_distance: Minimum distance between points (auto if None)
            max_attempts: Max throws per point
            
        Returns:
            Binary mask with point locations
        """
        H, W = shape
        
        if num_points is None:
            num_points = (H * W) // 16  # Sparse distribution
        
        if min_distance is None:
            min_distance = math.sqrt(H * W / num_points) * 0.5
        
        min_dist_sq = min_distance ** 2
        
        # Output mask
        mask = torch.zeros(H, W, device=self.device)
        points = []
        
        for _ in range(num_points):
            best_point = None
            best_min_dist = 0
            
            for _ in range(max_attempts):
                # Random candidate
                y = torch.randint(0, H, (1,), device=self.device).item()
                x = torch.randint(0, W, (1,), device=self.device).item()
                
                if mask[y, x] > 0:
                    continue
                
                # Check distance to existing points
                if len(points) == 0:
                    best_point = (y, x)
                    break
                
                min_dist = float('inf')
                for py, px in points:
                    dy = min(abs(y - py), H - abs(y - py))
                    dx = min(abs(x - px), W - abs(x - px))
                    dist_sq = dy**2 + dx**2
                    min_dist = min(min_dist, dist_sq)
                
                if min_dist >= min_dist_sq and min_dist > best_min_dist:
                    best_min_dist = min_dist
                    best_point = (y, x)
            
            if best_point is not None:
                mask[best_point[0], best_point[1]] = 1.0
                points.append(best_point)
        
        return mask
    
    def generate_relaxed(self, shape, num_points=None, relaxation_steps=30):
        """
        Generate blue noise using Lloyd's relaxation algorithm.
        
        Args:
            shape: (H, W) output shape
            num_points: Number of points
            relaxation_steps: Lloyd relaxation iterations
            
        Returns:
            Point locations tensor (N, 2)
        """
        H, W = shape
        
        if num_points is None:
            num_points = (H * W) // 20
        
        # Initialize with random points
        points = torch.rand(num_points, 2, device=self.device)
        points[:, 0] *= H
        points[:, 1] *= W
        
        # Create grid for Voronoi approximation
        y = torch.arange(H, device=self.device).float()
        x = torch.arange(W, device=self.device).float()
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        grid = torch.stack([yy, xx], dim=-1)  # (H, W, 2)
        
        for step in range(relaxation_steps):
            # Assign each grid point to nearest seed
            # Compute distances efficiently
            dists = torch.cdist(grid.view(-1, 2), points)  # (H*W, N)
            nearest = dists.argmin(dim=1)  # (H*W,)
            
            # Compute centroids
            new_points = []
            for i in range(num_points):
                mask = (nearest == i).view(H, W)
                if mask.sum() > 0:
                    centroid_y = (yy * mask).sum() / mask.sum()
                    centroid_x = (xx * mask).sum() / mask.sum()
                    new_points.append([centroid_y, centroid_x])
                else:
                    # Re-randomize orphaned points
                    new_points.append([
                        torch.rand(1, device=self.device).item() * H,
                        torch.rand(1, device=self.device).item() * W
                    ])
            
            points = torch.tensor(new_points, device=self.device)
        
        return points


def generate_tiled_blue_noise(tile_size=64, num_tiles=8, device='cuda'):
    """
    Generate tileable blue noise texture.
    
    Args:
        tile_size: Size of each tile
        num_tiles: Number of tiles to average
        device: Computation device
        
    Returns:
        Tileable blue noise texture
    """
    blue = BlueNoise(device=device)
    
    # Generate multiple tiles
    tiles = []
    for _ in range(num_tiles):
        tile = blue.generate_fft_based((tile_size, tile_size))
        tiles.append(tile)
    
    # Average for smoother tiling
    result = torch.stack(tiles).mean(dim=0)
    
    # Ensure perfect tiling by blending edges
    blend_size = tile_size // 8
    for i in range(blend_size):
        alpha = i / blend_size
        # Blend right-left
        result[:, i] = result[:, i] * (1 - alpha) + result[:, -blend_size + i] * alpha
        result[:, -blend_size + i] = result[:, -blend_size + i] * (1 - alpha) + result[:, i] * alpha
        # Blend top-bottom
        result[i, :] = result[i, :] * (1 - alpha) + result[-blend_size + i, :] * alpha
        result[-blend_size + i, :] = result[-blend_size + i, :] * (1 - alpha) + result[i, :] * alpha
    
    return result


def blue_noise_dither(image, blue_noise_tile, threshold=0.5):
    """
    Apply blue noise dithering to an image.
    
    Args:
        image: Input image tensor (H, W) or (C, H, W)
        blue_noise_tile: Blue noise pattern
        threshold: Dithering threshold
        
    Returns:
        Dithered binary image
    """
    C = 1 if len(image.shape) == 2 else image.shape[0]
    H, W = image.shape[-2:]
    
    # Tile the blue noise to match image size
    tile_h, tile_w = blue_noise_tile.shape
    
    # Calculate number of tiles needed
    n_tiles_y = (H + tile_h - 1) // tile_h
    n_tiles_x = (W + tile_w - 1) // tile_w
    
    # Create tiled pattern
    tiled = blue_noise_tile.repeat(n_tiles_y, n_tiles_x)
    pattern = tiled[:H, :W]
    
    if C > 1:
        pattern = pattern.unsqueeze(0).repeat(C, 1, 1)
    
    # Apply dithering
    return (image > (1.0 - pattern)).float()
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `sigma` | float | > 0 | Frequency spread control |
| `min_distance` | float | > 0 | Minimum point separation |
| `iterations` | int | > 0 | Optimization iterations |
| `num_points` | int | > 0 | Point count for point-based generation |

### Visual Characteristics

- **Pleasant grain**: Fine, even texture without patterns
- **No low-frequency blobs**: Uniform coverage at all scales
- **Isotropic**: No directional bias
- **Structured randomness**: Random but with constraints
- **Point-like distribution**: Distinct features without clumping
- **Film-like quality**: Resembles photographic grain

---

## 26. Pink Noise (1/f)

### Mathematical Concept

Pink Noise (1/f noise) has a power spectral density inversely proportional to frequency:

```
S(f) ∝ 1/f^α,  where α ≈ 1
```

**Mathematical Properties**:
- Power per octave is constant
- Self-similar across scales
- Fractal-like properties
- Found in many natural phenomena

**Relationship to Other Colors**:
- White noise: S(f) ∝ f⁰ (constant)
- Pink noise: S(f) ∝ f⁻¹
- Brown/Red noise: S(f) ∝ f⁻²
- Blue noise: S(f) ∝ f¹

**Generation Methods**:

1. **Voss-McCartney Algorithm**:
   - Multiple white noise sources at different update rates
   - Sum to create 1/f spectrum

2. **FFT-based**:
   - Generate white noise
   - Filter with 1/sqrt(f) in frequency domain

3. **Fractal Brownian Motion (FBM)**:
   - Sum of octaves with 1/f amplitude scaling

### Use Cases

| Application | Reason |
|-------------|--------|
| Procedural Terrain | Natural-looking landscapes |
| Audio Synthesis | Natural sound textures |
| Texture Synthesis | Organic surface details |
| Cloud Simulation | Realistic cloud formations |
| Fluid Simulation | Turbulent flow patterns |
| Network Traffic | Realistic load simulation |
| Scientific Modeling | Many natural processes exhibit 1/f |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F
import math

class PinkNoise:
    """
    GPU-accelerated Pink Noise (1/f noise) generation.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def generate_fft(self, shape, alpha=1.0, seed=None):
        """
        Generate pink noise using FFT-based spectral shaping.
        
        Args:
            shape: (H, W) or (H, W, D) output shape
            alpha: Spectral exponent (1.0 = pink, 2.0 = brown, 0.0 = white)
            seed: Random seed
            
        Returns:
            Pink noise tensor
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        if len(shape) == 2:
            H, W = shape
            
            # Generate white noise
            white = torch.randn(H, W, device=self.device)
            
            # FFT
            white_fft = torch.fft.fft2(white)
            
            # Frequency coordinates
            fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1)
            fx = torch.fft.fftfreq(W, device=self.device).view(1, -1)
            freq_mag = torch.sqrt(fy**2 + fx**2)
            
            # Pink noise filter: 1/f^(alpha/2)
            # alpha/2 because power is amplitude squared
            filter_mask = 1.0 / (freq_mag ** (alpha / 2) + 1e-8)
            filter_mask[0, 0] = 0  # Remove DC component
            
            # Apply filter
            pink_fft = white_fft * filter_mask
            
            # Inverse FFT
            pink = torch.fft.ifft2(pink_fft).real
            
        elif len(shape) == 3:
            H, W, D = shape
            
            # Generate white noise
            white = torch.randn(H, W, D, device=self.device)
            
            # FFT
            white_fft = torch.fft.fftn(white)
            
            # Frequency coordinates
            fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1, 1)
            fx = torch.fft.fftfreq(W, device=self.device).view(1, -1, 1)
            fz = torch.fft.fftfreq(D, device=self.device).view(1, 1, -1)
            freq_mag = torch.sqrt(fy**2 + fx**2 + fz**2)
            
            # Pink filter
            filter_mask = 1.0 / (freq_mag ** (alpha / 2) + 1e-8)
            filter_mask[0, 0, 0] = 0
            
            # Apply filter
            pink_fft = white_fft * filter_mask
            
            # Inverse FFT
            pink = torch.fft.ifftn(pink_fft).real
        
        # Normalize
        pink = (pink - pink.mean()) / (pink.std() + 1e-8)
        
        return pink
    
    def generate_voss_mccartney(self, length, num_sources=16):
        """
        Generate 1D pink noise using Voss-McCartney algorithm.
        Efficient for audio-length sequences.
        
        Args:
            length: Output sequence length
            num_sources: Number of white noise sources (more = better quality)
            
        Returns:
            1D pink noise signal
        """
        # Initialize sources
        sources = torch.zeros(num_sources, device=self.device)
        
        # Pre-allocate output
        output = torch.zeros(length, device=self.device)
        
        for i in range(length):
            # Determine which sources to update
            # Source n updates every 2^n samples
            update_mask = (i & ((1 << torch.arange(num_sources, device=self.device)) - 1)) == 0
            update_mask = update_mask & (torch.arange(num_sources, device=self.device) < 32)
            
            # Update sources
            sources[update_mask[:num_sources]] = torch.randn(update_mask[:num_sources].sum(), 
                                                              device=self.device)
            
            # Sum sources
            output[i] = sources.sum()
        
        # Normalize
        return (output - output.mean()) / (output.std() + 1e-8)
    
    def generate_fbm(self, shape, octaves=8, persistence=0.5, lacunarity=2.0, 
                     base_scale=1.0):
        """
        Generate pink noise using Fractal Brownian Motion.
        Amplitudes follow 1/f scaling.
        
        Args:
            shape: (H, W) output shape
            octaves: Number of frequency octaves
            persistence: Amplitude scaling (0.5 = 1/f)
            lacunarity: Frequency scaling
            base_scale: Base frequency
        """
        H, W = shape
        
        result = torch.zeros(H, W, device=self.device)
        amplitude = 1.0
        frequency = base_scale
        
        for i in range(octaves):
            # Generate octave using value noise
            octave = self._single_octave((H, W), frequency)
            result += amplitude * octave
            
            amplitude *= persistence
            frequency *= lacunarity
        
        # Normalize
        max_amplitude = sum(persistence ** i for i in range(octaves))
        return result / max_amplitude
    
    def _single_octave(self, shape, frequency):
        """Generate a single noise octave."""
        H, W = shape
        
        # Create grid
        y = torch.linspace(0, 1, H, device=self.device) * frequency
        x = torch.linspace(0, 1, W, device=self.device) * frequency
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Use sine-based hash for randomness
        noise = torch.sin(yy * 12.9898 + xx * 78.233) * 43758.5453
        noise = noise - noise.floor()
        
        return noise
    
    def generate_colored(self, shape, color='pink'):
        """
        Generate noise with specific color/spectral characteristics.
        
        Args:
            shape: Output shape
            color: 'white', 'pink', 'brown', 'blue'
            
        Returns:
            Colored noise tensor
        """
        color_alphas = {
            'white': 0.0,
            'pink': 1.0,
            'brown': 2.0,
            'blue': -1.0,  # Note: blue is f^1, so alpha = -1
        }
        
        alpha = color_alphas.get(color, 1.0)
        return self.generate_fft(shape, alpha=alpha)


def pink_noise_filter_bank(shape, num_bands=8, device='cuda'):
    """
    Generate pink noise decomposed into frequency bands.
    
    Args:
        shape: (H, W) output shape
        num_bands: Number of frequency bands
        device: Computation device
        
    Returns:
        List of band-limited pink noise tensors
    """
    H, W = shape
    
    # Generate full pink noise
    pink = PinkNoise(device=device)
    full = pink.generate_fft((H, W), alpha=1.0)
    
    # Decompose into bands
    bands = []
    full_fft = torch.fft.fft2(full)
    
    # Frequency coordinates
    fy = torch.fft.fftfreq(H, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=device).view(1, -1)
    freq_mag = torch.sqrt(fy**2 + fx**2)
    
    # Create octave bands
    max_freq = 0.5
    for i in range(num_bands):
        low_freq = max_freq / (2 ** (num_bands - i))
        high_freq = max_freq / (2 ** (num_bands - i - 1))
        
        # Band-pass filter
        band_mask = ((freq_mag >= low_freq) & (freq_mag < high_freq)).float()
        
        # Apply filter
        band_fft = full_fft * band_mask
        band = torch.fft.ifft2(band_fft).real
        
        bands.append(band)
    
    return bands
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `alpha` | float | 0-2 | Spectral exponent (1=pink, 2=brown, 0=white) |
| `octaves` | int | 1-16 | Number of frequency layers for FBM |
| `persistence` | float | 0-1 | Amplitude ratio (0.5 = 1/f) |
| `seed` | int | any | Random seed |

### Visual Characteristics

- **Natural appearance**: Resembles clouds, terrain, fluids
- **Self-similar**: Similar detail at all scales
- **Fractal-like**: Statistical self-similarity
- **Soft transitions**: No sharp features or high-frequency spikes
- **Cloud-like**: Billowy, organic patterns
- **Brownian motion**: Random walk characteristics

---

## 27. Gaussian Noise

### Mathematical Concept

Gaussian Noise follows the normal (Gaussian) probability distribution:

```
p(x) = (1/√(2πσ²)) * exp(-(x-μ)²/(2σ²))
```

Where:
- μ = mean (center)
- σ = standard deviation (spread)
- σ² = variance

**Key Properties**:
- **Central Limit Theorem**: Sum of random variables tends to Gaussian
- **Maximum entropy**: Most "random" distribution given mean and variance
- **Linear invariance**: Linear transformations preserve Gaussianity
- **Independence**: Uncorrelated Gaussians are independent

**Multivariate Gaussian**:
```
p(x) = (1/√((2π)^d |Σ|)) * exp(-½(x-μ)^T Σ^(-1) (x-μ))
```

Where Σ is the covariance matrix.

### Use Cases

| Application | Purpose |
|-------------|---------|
| Image Denoising | Realistic sensor noise model |
| Neural Network Init | He/Xavier initialization |
| Data Augmentation | Realistic training noise |
| Signal Processing | Additive White Gaussian Noise (AWGN) |
| Computer Vision | Photorealistic noise simulation |
| Scientific Simulation | Thermal noise modeling |
| Generative Models | VAE latent spaces, diffusion models |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class GaussianNoise:
    """
    GPU-accelerated Gaussian noise with various correlation structures.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def white(self, shape, mean=0.0, std=1.0, seed=None):
        """
        Generate white Gaussian noise (uncorrelated).
        
        Args:
            shape: Output tensor shape
            mean: Distribution mean
            std: Standard deviation
            seed: Optional random seed
            
        Returns:
            White Gaussian noise
        """
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            return torch.randn(shape, device=self.device, generator=gen) * std + mean
        return torch.randn(shape, device=self.device) * std + mean
    
    def colored(self, shape, mean=0.0, std=1.0, correlation_length=10.0, seed=None):
        """
        Generate spatially correlated (colored) Gaussian noise.
        
        Args:
            shape: (H, W) or (B, H, W)
            mean: Distribution mean
            std: Standard deviation
            correlation_length: Spatial correlation distance
            seed: Optional seed
            
        Returns:
            Spatially correlated Gaussian noise
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        if len(shape) == 2:
            H, W = shape
            B = 1
        else:
            B, H, W = shape
        
        # Generate white noise
        white = torch.randn(B, H, W, device=self.device)
        
        # Apply Gaussian smoothing for correlation
        kernel_size = int(correlation_length * 6) | 1  # Odd size
        sigma = correlation_length
        
        # Create Gaussian kernel
        x = torch.arange(kernel_size, device=self.device).float() - kernel_size // 2
        kernel = torch.exp(-x**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        
        # 2D separable convolution
        kernel_h = kernel.view(1, 1, -1, 1)
        kernel_w = kernel.view(1, 1, 1, -1)
        
        # Apply smoothing
        smoothed = F.conv2d(white.unsqueeze(1), kernel_h, padding=kernel_size//2)
        smoothed = F.conv2d(smoothed, kernel_w, padding=kernel_size//2)
        
        result = smoothed.squeeze(1)
        
        # Normalize and scale
        result = (result - result.mean()) / (result.std() + 1e-8)
        result = result * std + mean
        
        if len(shape) == 2:
            return result[0]
        return result
    
    def anisotropic(self, shape, mean=0.0, std=1.0, angle=0.0, 
                    scale_x=1.0, scale_y=10.0, seed=None):
        """
        Generate anisotropic Gaussian noise (directional correlation).
        
        Args:
            shape: (H, W) output shape
            mean: Distribution mean
            std: Standard deviation
            angle: Correlation direction in radians
            scale_x, scale_y: Anisotropy scales
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        H, W = shape
        
        # Generate white noise
        white = torch.randn(H, W, device=self.device)
        
        # FFT
        white_fft = torch.fft.fft2(white)
        
        # Create anisotropic filter
        fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1)
        fx = torch.fft.fftfreq(W, device=self.device).view(1, -1)
        
        # Rotate coordinates
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        fx_rot = fx * cos_a - fy * sin_a
        fy_rot = fx * sin_a + fy * cos_a
        
        # Anisotropic Gaussian filter
        filter_mask = torch.exp(-(fx_rot**2 * scale_x + fy_rot**2 * scale_y))
        
        # Apply filter
        filtered_fft = white_fft * filter_mask
        result = torch.fft.ifft2(filtered_fft).real
        
        # Normalize and scale
        result = (result - result.mean()) / (result.std() + 1e-8)
        return result * std + mean
    
    def multivariate(self, shape, mean=None, cov=None, seed=None):
        """
        Generate multivariate Gaussian noise with covariance structure.
        
        Args:
            shape: (N, D) where N is samples, D is dimensions
            mean: (D,) mean vector
            cov: (D, D) covariance matrix
            seed: Optional seed
            
        Returns:
            Multivariate Gaussian samples
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        N, D = shape
        
        if mean is None:
            mean = torch.zeros(D, device=self.device)
        if cov is None:
            cov = torch.eye(D, device=self.device)
        
        # Cholesky decomposition for sampling
        L = torch.linalg.cholesky(cov)
        
        # Generate standard normal samples
        z = torch.randn(N, D, device=self.device)
        
        # Transform to desired covariance
        samples = z @ L.T + mean
        
        return samples
    
    def speckle(self, image, std=0.1, seed=None):
        """
        Generate multiplicative (speckle) noise.
        Common in SAR/radar imagery.
        
        Args:
            image: Input image tensor
            std: Noise standard deviation
            seed: Optional seed
            
        Returns:
            Image with speckle noise
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        noise = torch.randn_like(image) * std + 1.0
        return image * noise
    
    def perlin_gaussian(self, shape, scale=10.0, amplitude=0.1, seed=None):
        """
        Generate Perlin-noise-modulated Gaussian noise.
        Creates noise with spatially varying variance.
        
        Args:
            shape: Output shape
            scale: Perlin noise frequency
            amplitude: Modulation strength
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Generate base Gaussian noise
        base = torch.randn(shape, device=self.device)
        
        # Generate Perlin noise for modulation (simplified)
        # In practice, use a proper Perlin implementation
        H, W = shape[-2:]
        y = torch.linspace(0, 1, H, device=self.device) * scale
        x = torch.linspace(0, 1, W, device=self.device) * scale
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        modulation = torch.sin(yy) * torch.cos(xx) * amplitude + 1.0
        
        if len(shape) == 3:
            modulation = modulation.unsqueeze(0).repeat(shape[0], 1, 1)
        
        return base * modulation


def add_gaussian_noise_to_batch(images, std_range=(0.0, 0.1), 
                                 per_image_std=True, device='cuda'):
    """
    Add Gaussian noise to a batch of images (data augmentation).
    
    Args:
        images: (B, C, H, W) image tensor
        std_range: Range of noise standard deviations
        per_image_std: Different std for each image
        device: Computation device
        
    Returns:
        Noisy images
    """
    B = images.shape[0]
    
    if per_image_std:
        # Random std for each image
        stds = torch.rand(B, 1, 1, 1, device=device) * \
               (std_range[1] - std_range[0]) + std_range[0]
    else:
        # Same std for all
        std = torch.rand(1, device=device) * (std_range[1] - std_range[0]) + std_range[0]
        stds = std
    
    noise = torch.randn_like(images) * stds
    return images + noise
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `mean` | float | any | Distribution center |
| `std` | float | ≥ 0 | Standard deviation |
| `correlation_length` | float | > 0 | Spatial correlation distance |
| `seed` | int | any | Random seed |

### Visual Characteristics

- **Bell curve histogram**: Classic normal distribution
- **Unbounded range**: Theoretically infinite, practically ±3σ
- **Smooth transitions** (colored): No sharp boundaries
- **Isotropic** (standard): No directional bias
- **Additive**: Combines linearly with signals
- **Photorealistic**: Matches real sensor noise

---

## 28. Poisson Noise

### Mathematical Concept

Poisson Noise (photon/shot noise) models discrete counting processes:

```
P(k; λ) = (λ^k * e^(-λ)) / k!
```

Where:
- λ = expected count (mean and variance)
- k = observed count (non-negative integer)

**Key Properties**:
- Variance equals mean: Var(X) = E[X] = λ
- Additive for independent processes
- Approaches Gaussian as λ → ∞ (Central Limit Theorem)
- Models photon counting in imaging

**Scaling for Images**:
```
λ = I * α
```
Where I is image intensity and α is photon gain.

### Use Cases

| Application | Purpose |
|-------------|---------|
| Low-light Photography | Simulate real sensor behavior |
| Medical Imaging | CT, PET scan noise modeling |
| Astrophotography | Photon counting simulation |
| Microscopy | Fluorescence imaging noise |
| Nuclear Physics | Radiation detection |
| Network Traffic | Call arrival modeling |
| Queueing Theory | Event arrival simulation |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F
import math

class PoissonNoise:
    """
    GPU-accelerated Poisson noise for realistic photon counting simulation.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def add_noise(self, image, photon_gain=100.0, clip=True):
        """
        Add Poisson noise to an image.
        
        Args:
            image: Input image tensor in [0, 1]
            photon_gain: Expected photons per unit intensity
            clip: Clip output to [0, 1]
            
        Returns:
            Image with Poisson noise
        """
        # Convert to expected photon counts
        lambda_vals = image * photon_gain
        
        # Generate Poisson samples
        # PyTorch doesn't have native Poisson, use approximation
        noisy_counts = self._poisson_sample(lambda_vals)
        
        # Convert back to intensity
        noisy_image = noisy_counts / photon_gain
        
        if clip:
            noisy_image = torch.clamp(noisy_image, 0.0, 1.0)
        
        return noisy_image
    
    def _poisson_sample(self, lam):
        """
        Generate Poisson-distributed samples given rate parameters.
        Uses the Knuth method for small λ and Gaussian approximation for large λ.
        
        Args:
            lam: Rate parameter (λ) tensor
            
        Returns:
            Poisson samples
        """
        # Split based on lambda values
        small_mask = lam < 30.0
        large_mask = ~small_mask
        
        result = torch.zeros_like(lam)
        
        # For small lambda: Knuth method
        if small_mask.any():
            lam_small = lam[small_mask]
            # Use numpy-like approach with torch
            samples_small = self._knuth_poisson(lam_small)
            result[small_mask] = samples_small
        
        # For large lambda: Gaussian approximation
        if large_mask.any():
            lam_large = lam[large_mask]
            # Poisson approaches N(λ, λ) for large λ
            samples_large = torch.randn_like(lam_large) * torch.sqrt(lam_large) + lam_large
            result[large_mask] = torch.round(samples_large).clamp(min=0.0)
        
        return result
    
    def _knuth_poisson(self, lam):
        """
        Knuth's method for Poisson sampling (for small λ).
        """
        samples = torch.zeros_like(lam)
        
        # Vectorized approach using uniform randoms
        # P = e^-λ, k = 0, p = 1
        # While p > P: p *= uniform(0,1), k += 1
        
        max_iters = 100  # Safety limit
        remaining = torch.ones_like(lam, dtype=torch.bool)
        p = torch.ones_like(lam)
        
        for _ in range(max_iters):
            if not remaining.any():
                break
            
            # Update remaining samples
            u = torch.rand_like(lam[remaining])
            p[remaining] *= u
            samples[remaining] += 1
            
            # Check condition
            threshold = torch.exp(-lam[remaining])
            remaining[remaining.clone()] = p[remaining] > threshold
        
        return samples
    
    def generate_pure(self, shape, lam=10.0, seed=None):
        """
        Generate pure Poisson noise with constant rate.
        
        Args:
            shape: Output shape
            lam: Rate parameter (mean count)
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        lam_tensor = torch.full(shape, lam, device=self.device)
        return self._poisson_sample(lam_tensor)
    
    def compound(self, shape, gamma_shape=2.0, gamma_scale=5.0, seed=None):
        """
        Generate compound Poisson-Gamma noise (negative binomial).
        Models overdispersed count data.
        
        Args:
            shape: Output shape
            gamma_shape: Gamma distribution shape
            gamma_scale: Gamma distribution scale
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Sample lambda from Gamma
        # PyTorch uses shape and rate (1/scale)
        lam = torch._standard_gamma(torch.full(shape, gamma_shape, device=self.device))
        lam = lam * gamma_scale
        
        # Sample Poisson with those rates
        return self._poisson_sample(lam)
    
    def skellam(self, shape, mu1=10.0, mu2=10.0, seed=None):
        """
        Generate Skellam noise (difference of two Poissons).
        Can be negative, useful for differential measurements.
        
        Args:
            shape: Output shape
            mu1, mu2: Rates for the two Poissons
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        lam1 = torch.full(shape, mu1, device=self.device)
        lam2 = torch.full(shape, mu2, device=self.device)
        
        p1 = self._poisson_sample(lam1)
        p2 = self._poisson_sample(lam2)
        
        return p1 - p2
    
    def realistic_sensor(self, image, read_noise_std=0.01, photon_gain=100.0, 
                         dark_current=0.001):
        """
        Simulate realistic camera sensor noise.
        Combines photon shot noise, read noise, and dark current.
        
        Args:
            image: Input image [0, 1]
            read_noise_std: Standard deviation of read noise (electrons)
            photon_gain: Photons per unit intensity
            dark_current: Dark current in electrons/pixel
        """
        # Add dark current
        signal = image * photon_gain + dark_current
        
        # Photon shot noise (Poisson)
        noisy_signal = self._poisson_sample(signal)
        
        # Read noise (Gaussian)
        read_noise = torch.randn_like(image) * read_noise_std
        
        # Total electrons
        total_electrons = noisy_signal + read_noise
        
        # Convert back to intensity
        return torch.clamp(total_electrons / photon_gain, 0.0, 1.0)


def estimate_poisson_parameters(image, mask=None):
    """
    Estimate Poisson noise parameters from an image.
    
    Args:
        image: Image tensor
        mask: Optional region mask
        
    Returns:
        Estimated photon gain
    """
    if mask is not None:
        image = image[mask]
    
    # For Poisson: variance ≈ mean * gain
    # We can estimate gain by looking at local statistics
    
    # Compute local mean and variance
    kernel = torch.ones(3, 3, device=image.device) / 9
    kernel = kernel.view(1, 1, 3, 3)
    
    local_mean = F.conv2d(image.unsqueeze(0).unsqueeze(0), kernel, 
                          padding=1).squeeze()
    local_sq_mean = F.conv2d((image**2).unsqueeze(0).unsqueeze(0), kernel,
                             padding=1).squeeze()
    local_var = local_sq_mean - local_mean**2
    
    # Fit variance = gain * mean
    # gain ≈ variance / mean
    valid = local_mean > 0.01
    if valid.sum() > 0:
        gain_estimate = (local_var[valid] / local_mean[valid]).median()
        return gain_estimate.item()
    
    return 100.0  # Default
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `photon_gain` | float | > 0 | Photons per unit intensity |
| `read_noise_std` | float | ≥ 0 | Gaussian read noise std |
| `dark_current` | float | ≥ 0 | Dark current in electrons |
| `lam` | float | > 0 | Poisson rate parameter |

### Visual Characteristics

- **Signal-dependent variance**: More noise in bright areas
- **Integer counts**: Discrete photon detection
- **Grainy texture**: Fine speckled appearance
- **Bright-biased**: Noise more visible in highlights
- **Non-Gaussian**: Asymmetric distribution for low counts
- **Photorealistic**: Matches actual sensor behavior

---

## 29. Impulse Noise (Salt & Pepper)

### Mathematical Concept

Impulse Noise corrupts pixels with extreme values:

```
P(noise) = d  (noise density)
P(salt | noise) = s  (salt ratio)
P(pepper | noise) = 1-s  (pepper ratio)
```

**Mathematical Model**:
```
y(i,j) = { 1      with probability d * s    (salt)
         { 0      with probability d * (1-s) (pepper)
         { x(i,j) with probability 1 - d    (unchanged)
```

**Variants**:

1. **Fixed Values**: Salt = 1.0, Pepper = 0.0
2. **Random Values**: Salt/Pepper from uniform distributions
3. **Unipolar**: Only salt or only pepper
4. **Adaptive**: Noise density varies by local image statistics

**Probabilistic Properties**:
- Binary/Bernoulli corruption at pixel level
- Independent across pixels (i.i.d.)
- Salt and pepper mutually exclusive

### Use Cases

| Application | Purpose |
|-------------|---------|
| Robust Algorithm Testing | Evaluate denoising on extreme corruption |
| Data Augmentation | Training for degraded image restoration |
| Image Processing Pipelines | Test median filters, morphological ops |
| Document Degradation | Simulate fax/scan artifacts |
| Transmission Errors | Bit error simulation |
| Defect Simulation | Dead pixel modeling |
| Stress Testing | Algorithm robustness evaluation |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class ImpulseNoise:
    """
    GPU-accelerated Impulse (Salt & Pepper) noise generation.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def add_noise(self, image, amount=0.05, salt_vs_pepper=0.5, 
                  salt_value=1.0, pepper_value=0.0, seed=None):
        """
        Add salt and pepper noise to an image.
        
        Args:
            image: Input image tensor
            amount: Proportion of pixels to corrupt (0-1)
            salt_vs_pepper: Ratio of salt to total noise (0-1)
            salt_value: Value for salt pixels
            pepper_value: Value for pepper pixels
            seed: Optional random seed
            
        Returns:
            Image with impulse noise
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Create noise mask
        noise_mask = torch.rand_like(image)
        
        # Salt mask: pixels to be corrupted AND become salt
        salt_mask = noise_mask < amount * salt_vs_pepper
        
        # Pepper mask: pixels to be corrupted AND become pepper
        pepper_mask = (noise_mask >= amount * salt_vs_pepper) & \
                      (noise_mask < amount)
        
        # Apply noise
        noisy = image.clone()
        noisy = torch.where(salt_mask, torch.full_like(image, salt_value), noisy)
        noisy = torch.where(pepper_mask, torch.full_like(image, pepper_value), noisy)
        
        return noisy
    
    def add_random_value(self, image, amount=0.05, seed=None):
        """
        Add random-value impulse noise (pixels set to random values).
        
        Args:
            image: Input image tensor
            amount: Noise proportion
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Mask for corrupted pixels
        mask = torch.rand_like(image) < amount
        
        # Random values for corrupted pixels
        random_values = torch.rand_like(image)
        
        return torch.where(mask, random_values, image)
    
    def add_clustered(self, image, amount=0.05, cluster_size=3, 
                      salt_vs_pepper=0.5, seed=None):
        """
        Add clustered impulse noise (groups of corrupted pixels).
        Simulates burst errors or defect clusters.
        
        Args:
            image: Input image tensor (C, H, W) or (H, W)
            amount: Proportion of clusters
            cluster_size: Size of each cluster
            salt_vs_pepper: Salt ratio
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        is_2d = len(image.shape) == 2
        if is_2d:
            H, W = image.shape
            C = 1
            img = image.unsqueeze(0)
        else:
            C, H, W = image.shape
            img = image
        
        # Calculate number of clusters
        total_pixels = H * W
        pixels_to_corrupt = int(total_pixels * amount)
        num_clusters = max(1, pixels_to_corrupt // (cluster_size ** 2))
        
        # Random cluster centers
        centers_y = torch.randint(0, H, (num_clusters,), device=self.device)
        centers_x = torch.randint(0, W, (num_clusters,), device=self.device)
        
        # Create noise mask
        mask = torch.zeros(C, H, W, device=self.device)
        
        half_cluster = cluster_size // 2
        
        for cy, cx in zip(centers_y, centers_x):
            y1 = max(0, cy - half_cluster)
            y2 = min(H, cy + half_cluster + 1)
            x1 = max(0, cx - half_cluster)
            x2 = min(W, cx + half_cluster + 1)
            
            # Randomly decide salt or pepper for this cluster
            if torch.rand(1, device=self.device) < salt_vs_pepper:
                mask[:, y1:y2, x1:x2] = 1.0  # Salt marker
            else:
                mask[:, y1:y2, x1:x2] = -1.0  # Pepper marker
        
        # Apply noise
        noisy = img.clone()
        noisy = torch.where(mask > 0, torch.ones_like(img), noisy)    # Salt
        noisy = torch.where(mask < 0, torch.zeros_like(img), noisy)  # Pepper
        
        if is_2d:
            return noisy.squeeze(0)
        return noisy
    
    def add_adaptive(self, image, base_amount=0.02, edge_multiplier=3.0, 
                     seed=None):
        """
        Add adaptive impulse noise with higher density at edges.
        Simulates some real-world transmission artifacts.
        
        Args:
            image: Input image tensor
            base_amount: Base noise density
            edge_multiplier: Additional noise at edges
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        # Detect edges using gradient magnitude
        if len(image.shape) == 3:
            gray = image.mean(dim=0, keepdim=True)
        else:
            gray = image.unsqueeze(0)
        
        # Sobel edge detection
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               device=self.device).float().view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               device=self.device).float().view(1, 1, 3, 3)
        
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        
        edge_magnitude = torch.sqrt(gx**2 + gy**2)
        
        # Normalize
        edge_magnitude = edge_magnitude / (edge_magnitude.max() + 1e-8)
        
        # Create probability map
        prob_map = base_amount + edge_magnitude * base_amount * edge_multiplier
        prob_map = torch.clamp(prob_map, 0, 0.5)
        
        # Expand to match image channels
        if len(image.shape) == 3:
            prob_map = prob_map.repeat(image.shape[0], 1, 1)
        else:
            prob_map = prob_map.squeeze(0)
        
        # Sample noise
        noise_mask = torch.rand_like(image) < prob_map
        
        # Random salt/pepper
        salt_mask = noise_mask & (torch.rand_like(image) < 0.5)
        pepper_mask = noise_mask & ~salt_mask
        
        noisy = image.clone()
        noisy = torch.where(salt_mask, torch.ones_like(image), noisy)
        noisy = torch.where(pepper_mask, torch.zeros_like(image), noisy)
        
        return noisy
    
    def add_burst(self, image, num_bursts=5, burst_length=20, 
                  salt_vs_pepper=0.5, seed=None):
        """
        Add burst impulse noise (line patterns).
        Simulates transmission line errors.
        
        Args:
            image: Input image tensor
            num_bursts: Number of burst lines
            burst_length: Length of each burst
            salt_vs_pepper: Salt ratio
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        C = 1 if len(image.shape) == 2 else image.shape[0]
        H, W = image.shape[-2:]
        
        noisy = image.clone()
        
        for _ in range(num_bursts):
            # Random start position
            horizontal = torch.rand(1, device=self.device) < 0.5
            
            if horizontal:
                y = torch.randint(0, H, (1,), device=self.device).item()
                x_start = torch.randint(0, W - burst_length, (1,), device=self.device).item()
                
                # Salt or pepper
                value = 1.0 if torch.rand(1, device=self.device) < salt_vs_pepper else 0.0
                
                if C == 1:
                    noisy[y, x_start:x_start+burst_length] = value
                else:
                    noisy[:, y, x_start:x_start+burst_length] = value
            else:
                x = torch.randint(0, W, (1,), device=self.device).item()
                y_start = torch.randint(0, H - burst_length, (1,), device=self.device).item()
                
                value = 1.0 if torch.rand(1, device=self.device) < salt_vs_pepper else 0.0
                
                if C == 1:
                    noisy[y_start:y_start+burst_length, x] = value
                else:
                    noisy[:, y_start:y_start+burst_length, x] = value
        
        return noisy


def impulse_noise_batch(images, amount_range=(0.0, 0.1), 
                        salt_vs_pepper_range=(0.3, 0.7), seed=None):
    """
    Add random impulse noise to a batch of images (data augmentation).
    
    Args:
        images: (B, C, H, W) tensor
        amount_range: Range of noise amounts
        salt_vs_pepper_range: Range of salt ratio
        seed: Optional seed
        
    Returns:
        Noisy images
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    B = images.shape[0]
    impulse = ImpulseNoise(device=images.device)
    
    noisy_batch = []
    for i in range(B):
        amount = torch.rand(1).item() * (amount_range[1] - amount_range[0]) + amount_range[0]
        svp = torch.rand(1).item() * (salt_vs_pepper_range[1] - salt_vs_pepper_range[0]) + \
              salt_vs_pepper_range[0]
        
        noisy = impulse.add_noise(images[i], amount=amount, salt_vs_pepper=svp)
        noisy_batch.append(noisy)
    
    return torch.stack(noisy_batch)
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `amount` | float | 0-1 | Proportion of corrupted pixels |
| `salt_vs_pepper` | float | 0-1 | Ratio of salt to total noise |
| `salt_value` | float | any | Value for salt pixels |
| `pepper_value` | float | any | Value for pepper pixels |
| `cluster_size` | int | ≥ 1 | Size of noise clusters |

### Visual Characteristics

- **Sparse corruption**: Isolated bright/dark pixels
- **Extreme values**: Maximum contrast from original
- **Salt**: Bright white spots
- **Pepper**: Dark black spots
- **Binary appearance**: No intermediate values
- **Visually striking**: Immediately noticeable

---

## 30. Periodic Noise (Tiling)

### Mathematical Concept

Periodic Noise creates seamlessly tileable patterns using periodic boundary conditions:

```
n(x + L) = n(x)  for all x
```

Where L is the period in each dimension.

**Mathematical Approaches**:

1. **Periodic Lattice**:
```
n(x) = f(x mod L)
```

2. **Fourier Synthesis**:
```
n(x) = Σ A_k * exp(2πi * k · x / L)
```
Where k are integer wave numbers.

3. **Periodic Distance**:
```
d(x, y) = min(|x - y|, L - |x - y|)  # Toroidal distance
```

**Tiling Conditions**:
- Value continuity: n(0) = n(L)
- Derivative continuity: n'(0) = n'(L)
- Higher-order continuity for smoothness

### Use Cases

| Application | Benefit |
|-------------|---------|
| Game Textures | Infinite terrain without seams |
| Web Backgrounds | Seamless repeating patterns |
| 3D Materials | UV-mapped without borders |
| Wallpaper | Pattern repetition without visible seams |
| Texture Atlases | Efficient memory usage |
| Procedural Textures | Infinite detail with finite storage |
| Animation | Looping noise for cycles |

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F
import math

class PeriodicNoise:
    """
    GPU-accelerated seamlessly tileable (periodic) noise generation.
    """
    
    def __init__(self, device='cuda'):
        self.device = device
    
    def generate_value(self, shape, scale=4.0, seed=None):
        """
        Generate tileable value noise using periodic boundary conditions.
        
        Args:
            shape: (H, W) output shape
            scale: Grid frequency
            seed: Optional seed
            
        Returns:
            Tileable noise texture
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        H, W = shape
        
        # Create periodic grid
        y = torch.linspace(0, 1, H, device=self.device) * scale
        x = torch.linspace(0, 1, W, device=self.device) * scale
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Integer cell coordinates (with periodic wrap)
        yi = yy.floor().long() % scale
        xi = xx.floor().long() % scale
        
        # Fractional part
        yf = yy - yy.floor()
        xf = xx - xx.floor()
        
        # Hash values at corners (periodic)
        corners = [
            (yi % scale, xi % scale),
            (yi % scale, (xi + 1) % scale),
            ((yi + 1) % scale, xi % scale),
            ((yi + 1) % scale, (xi + 1) % scale),
        ]
        
        # Generate hash values
        def hash2d(y_idx, x_idx):
            return ((y_idx * 374761393 + x_idx * 668265263) % 1000) / 1000.0
        
        v00 = hash2d(corners[0][0], corners[0][1])
        v01 = hash2d(corners[1][0], corners[1][1])
        v10 = hash2d(corners[2][0], corners[2][1])
        v11 = hash2d(corners[3][0], corners[3][1])
        
        # Smoothstep interpolation
        u = yf * yf * (3 - 2 * yf)
        v = xf * xf * (3 - 2 * xf)
        
        # Bilinear interpolation
        result = v00 + u * (v10 - v00) + v * (v01 - v00 + u * (v11 - v01 - v10 + v00))
        
        return result
    
    def generate_gradient(self, shape, scale=4.0, seed=None):
        """
        Generate tileable gradient (Perlin-style) noise.
        
        Args:
            shape: (H, W) output shape
            scale: Grid frequency
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        H, W = shape
        
        # Permutation table (periodic)
        perm_size = int(scale) + 1
        perm = torch.randperm(perm_size, device=self.device)
        perm = torch.cat([perm, perm])  # Double for safe indexing
        
        # Coordinate grid
        y = torch.linspace(0, 1, H, device=self.device, dtype=torch.float32) * scale
        x = torch.linspace(0, 1, W, device=self.device, dtype=torch.float32) * scale
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Cell coordinates
        yi = yy.floor().long()
        xi = xx.floor().long()
        yf = yy - yi.float()
        xf = xx - xi.float()
        
        # Fade curves
        u = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
        v = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
        
        # Hash corners (periodic)
        def grad(hash_val, x, y):
            """Gradient function."""
            h = hash_val & 3
            u_grad = torch.where(h < 2, x, y)
            v_grad = torch.where(h < 2, y, x)
            return torch.where((h & 1) == 0, u_grad, -u_grad) + \
                   torch.where((h & 2) == 0, v_grad, -v_grad)
        
        # Sample corners with periodic wrapping
        def get_hash(i, j):
            return perm[(perm[i % perm_size] + j) % perm_size]
        
        n00 = grad(get_hash(yi, xi), xf, yf)
        n01 = grad(get_hash(yi, xi + 1), xf - 1, yf)
        n10 = grad(get_hash(yi + 1, xi), xf, yf - 1)
        n11 = grad(get_hash(yi + 1, xi + 1), xf - 1, yf - 1)
        
        # Interpolate
        x1 = n00 + u * (n10 - n00)
        x2 = n01 + u * (n11 - n01)
        
        return x1 + v * (x2 - x1)
    
    def generate_fourier(self, shape, min_freq=1, max_freq=8, 
                         amplitude_decay=1.0, seed=None):
        """
        Generate tileable noise using Fourier synthesis.
        Guarantees perfect tiling.
        
        Args:
            shape: (H, W) output shape
            min_freq: Minimum frequency (in cycles per period)
            max_freq: Maximum frequency
            amplitude_decay: Amplitude decay with frequency
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        H, W = shape
        
        # Generate random Fourier coefficients
        # Only need coefficients for positive frequencies (real output)
        fft_shape = (H, W // 2 + 1)
        
        # Random phases and amplitudes
        amplitudes = torch.randn(*fft_shape, device=self.device)
        phases = torch.randn(*fft_shape, device=self.device)
        
        # Create frequency mask
        fy = torch.arange(H, device=self.device).view(-1, 1)
        fx = torch.arange(W // 2 + 1, device=self.device).view(1, -1)
        
        # Distance from DC (with periodic consideration for fy)
        fy_wrapped = torch.min(fy, H - fy)
        freq_mag = torch.sqrt(fy_wrapped.float()**2 + fx.float()**2)
        
        # Apply frequency range mask
        freq_mask = ((freq_mag >= min_freq) & (freq_mag <= max_freq)).float()
        
        # Apply amplitude decay
        amplitude_weights = 1.0 / (1.0 + freq_mag ** amplitude_decay)
        
        # Combine
        coefficients = (amplitudes + 1j * phases) * freq_mask * amplitude_weights
        
        # Ensure Hermitian symmetry for real output
        # For tileability, we need integer frequencies only
        # (which we already have with FFT grid)
        
        # Inverse FFT
        result = torch.fft.irfft2(coefficients, s=(H, W))
        
        # Normalize
        return (result - result.mean()) / (result.std() + 1e-8)
    
    def generate_wang(self, shape, num_tiles=4, seed=None):
        """
        Generate Wang tile-based noise for aperiodic tiling.
        Creates patterns that never visibly repeat.
        
        Args:
            shape: (H, W) output shape
            num_tiles: Number of unique Wang tiles
            seed: Optional seed
        """
        if seed is not None:
            torch.manual_seed(seed)
        
        H, W = shape
        
        # Tile size
        tile_h = H // 4
        tile_w = W // 4
        
        # Generate Wang tile set
        # Each tile has colored edges (0-3)
        tiles = []
        for _ in range(num_tiles ** 4):  # All combinations
            tile = torch.randn(3, tile_h, tile_w, device=self.device)
            tiles.append(tile)
        
        # Place tiles with matching edges
        grid_h = (H + tile_h - 1) // tile_h
        grid_w = (W + tile_w - 1) // tile_w
        
        # Random edge colors for placement
        edge_colors = torch.randint(0, num_tiles, (grid_h + 1, grid_w + 1), 
                                    device=self.device)
        
        # Assemble output
        output = torch.zeros(3, grid_h * tile_h, grid_w * tile_w, device=self.device)
        
        for i in range(grid_h):
            for j in range(grid_w):
                # Find matching tile
                top = edge_colors[i, j]
                right = edge_colors[i, j + 1]
                bottom = edge_colors[i + 1, j]
                left = edge_colors[i, j]
                
                # Simple hash to select tile
                tile_idx = (top * num_tiles**3 + right * num_tiles**2 + 
                           bottom * num_tiles + left) % len(tiles)
                
                y1, y2 = i * tile_h, (i + 1) * tile_h
                x1, x2 = j * tile_w, (j + 1) * tile_w
                output[:, y1:y2, x1:x2] = tiles[tile_idx]
        
        return output[:, :H, :W]
    
    def blend_tiles(self, tile, num_tiles=(2, 2), blend_width=16):
        """
        Blend multiple tiles together with smooth transitions.
        
        Args:
            tile: Base tile (C, H, W)
            num_tiles: Number of tiles in each dimension
            blend_width: Width of blend region
        """
        C, H, W = tile.shape
        ny, nx = num_tiles
        
        # Create output canvas
        output = torch.zeros(C, H * ny, W * nx, device=self.device)
        
        # Place tiles with offsets
        for i in range(ny):
            for j in range(nx):
                # Random offset for each tile (still tileable)
                offset_y = torch.randint(0, H, (1,), device=self.device).item()
                offset_x = torch.randint(0, W, (1,), device=self.device).item()
                
                # Create offset tile (periodic)
                y_indices = (torch.arange(H, device=self.device) + offset_y) % H
                x_indices = (torch.arange(W, device=self.device) + offset_x) % W
                
                offset_tile = tile[:, y_indices][:, :, x_indices]
                
                y1, y2 = i * H, (i + 1) * H
                x1, x2 = j * W, (j + 1) * W
                
                # Simple placement (without blending for now)
                output[:, y1:y2, x1:x2] = offset_tile
        
        return output


def create_tileable_texture(shape, noise_type='gradient', octaves=4, 
                            persistence=0.5, device='cuda'):
    """
    Create a complete tileable texture with fractal detail.
    
    Args:
        shape: (H, W) output shape
        noise_type: 'value', 'gradient', 'fourier'
        octaves: Number of fractal octaves
        persistence: Amplitude decay per octave
        device: Computation device
    """
    H, W = shape
    periodic = PeriodicNoise(device=device)
    
    result = torch.zeros(H, W, device=device)
    amplitude = 1.0
    frequency = 1.0
    
    for _ in range(octaves):
        if noise_type == 'value':
            octave = periodic.generate_value((H, W), scale=frequency * 4)
        elif noise_type == 'gradient':
            octave = periodic.generate_gradient((H, W), scale=frequency * 4)
        else:  # fourier
            octave = periodic.generate_fourier((H, W), 
                                               min_freq=int(frequency),
                                               max_freq=int(frequency * 4))
        
        result += amplitude * octave
        amplitude *= persistence
        frequency *= 2
    
    # Normalize
    max_amp = sum(persistence ** i for i in range(octaves))
    return result / max_amp
```

### Parameters

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `scale` | float | > 0 | Grid frequency |
| `min_freq` | int | ≥ 1 | Minimum Fourier frequency |
| `max_freq` | int | > min_freq | Maximum Fourier frequency |
| `amplitude_decay` | float | ≥ 0 | Frequency amplitude decay |
| `octaves` | int | ≥ 1 | Number of fractal layers |

### Visual Characteristics

- **Seamless tiling**: No visible edges when repeated
- **Continuous derivatives**: Smooth at boundaries (with proper method)
- **Periodic patterns**: Repeating structure at tile boundaries
- **Fractal detail**: Self-similar across scales
- **Isotropic**: No directional bias in tiling
- **Memory efficient**: Infinite detail from finite texture

---

## Summary Comparison Table

| Noise Type | Spectrum | Continuity | Best For | GPU Performance |
|------------|----------|------------|----------|-----------------|
| Gradient (21) | Band-limited | C² | Terrain, clouds | ★★★★☆ |
| Lattice Value (22) | High-freq | C² | Crystalline patterns | ★★★★☆ |
| Hash (23) | White | Discontinuous | Dithering, sampling | ★★★★★ |
| White (24) | White | Discontinuous | Testing, grain | ★★★★★ |
| Blue (25) | High-pass | Varies | Dithering, stippling | ★★★☆☆ |
| Pink (26) | 1/f | Continuous | Natural textures | ★★★★☆ |
| Gaussian (27) | Variable | Varies | Sensor simulation | ★★★★★ |
| Poisson (28) | Signal-dep | Discrete | Photon counting | ★★★☆☆ |
| Impulse (29) | Impulse | Discontinuous | Robustness testing | ★★★★★ |
| Periodic (30) | Variable | Continuous | Tileable textures | ★★★★☆ |

---

## References

1. Perlin, K. (1985). An image synthesizer. ACM SIGGRAPH Computer Graphics.
2. Lagae, A., et al. (2010). A survey of procedural noise functions. Computer Graphics Forum.
3. Cook, R. L. (1986). Stochastic sampling in computer graphics. ACM TOG.
4. Ulichney, R. (1988). Dithering with blue noise. Proceedings of the IEEE.
5. McGuire, M. (2011). Noise-based computer graphics. NVIDIA Technical Report.
