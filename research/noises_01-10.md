# Procedural Noise Functions for GPU Synthesis

A comprehensive reference guide to 10 fundamental noise functions used in computer graphics and procedural content generation, with focus on GPU-accelerated PyTorch implementations.

---

## Table of Contents

1. [Perlin Noise (Classic Gradient Noise)](#1-perlin-noise)
2. [Simplex Noise (Improved Perlin)](#2-simplex-noise)
3. [Value Noise (Lattice-based)](#3-value-noise)
4. [Worley Noise (Cellular/Voronoi)](#4-worley-noise)
5. [Fractional Brownian Motion (fBm)](#5-fractional-brownian-motion)
6. [Curl Noise (Divergence-free)](#6-curl-noise)
7. [Wavelet Noise](#7-wavelet-noise)
8. [Sparse Convolution Noise](#8-sparse-convolution-noise)
9. [Gabor Noise](#9-gabor-noise)
10. [Anisotropic Noise](#10-anisotropic-noise)

---

## 1. Perlin Noise

### Overview
**Perlin Noise** is the seminal gradient noise function developed by Ken Perlin in 1982 at Mathematical Applications Group (MAGI) for the movie Tron. It received an Academy Award for Technical Achievement in 1997. Perlin noise creates smooth, continuous, pseudo-random patterns that mimic natural phenomena.

### Mathematical Formula

The core concept involves:

1. **Grid Definition**: Define an n-dimensional grid with random gradient vectors at each intersection
2. **Dot Product Calculation**: For any point P, find its containing cell and compute:
   
   $$v_i = g_i \cdot (P - c_i)$$
   
   where $g_i$ is the gradient at corner $c_i$

3. **Smooth Interpolation**: Use the quintic fade curve:
   
   $$f(t) = 6t^5 - 15t^4 + 10t^3$$

4. **Final Value**: Trilinear interpolation (3D) or bilinear (2D) of the dot products

**Mathematical expression for 2D:**

$$N(x,y) = \sum_{i=0}^{1}\sum_{j=0}^{1} f(1-|x-x_i|) \cdot f(1-|y-y_j|) \cdot g_{ij} \cdot (x-x_i, y-y_j)$$

where $f$ is the smoothstep interpolation function.

### Visual Characteristics
- **Appearance**: Smooth, organic patterns with no sharp discontinuities
- **Range**: [-1, 1] or [0, 1] after normalization
- **Features**: Zero crossings at grid points, smooth gradients between cells
- **Artifacts**: Slight directional bias (axis-aligned) visible in some patterns

### Use Cases in Graphics
| Application | Usage Pattern |
|-------------|---------------|
| **Terrain Generation** | Heightmap displacement for natural landscapes |
| **Cloud/Fog Simulation** | Density volume generation |
| **Procedural Textures** | Marble, wood grain, stone patterns |
| **Animation** | Organic movement patterns, wind simulation |
| **VFX** | Fire, smoke, water surface displacement |

### PyTorch Implementation

```python
import torch
import torch.nn as nn
import numpy as np

class PerlinNoise(nn.Module):
    """
    GPU-accelerated Perlin Noise generator using PyTorch.
    """
    def __init__(self, dim=2, seed=None):
        super().__init__()
        self.dim = dim
        
        # Permutation table (256 values, duplicated for overflow safety)
        if seed is not None:
            torch.manual_seed(seed)
        
        # Classic Perlin permutation table
        p = torch.arange(256, dtype=torch.int32)
        p = p[torch.randperm(256)]
        self.register_buffer('perm', torch.cat([p, p]))  # 512 values
        
        # Gradient vectors for 2D/3D
        if dim == 2:
            # 8 gradient directions for 2D (simplified)
            gradients = torch.tensor([
                [1,1], [-1,1], [1,-1], [-1,-1],
                [1,0], [-1,0], [0,1], [0,-1]
            ], dtype=torch.float32) / np.sqrt(2)
        else:  # 3D
            # 12 gradient vectors for 3D
            gradients = torch.tensor([
                [1,1,0], [-1,1,0], [1,-1,0], [-1,-1,0],
                [1,0,1], [-1,0,1], [1,0,-1], [-1,0,-1],
                [0,1,1], [0,-1,1], [0,1,-1], [0,-1,-1]
            ], dtype=torch.float32) / np.sqrt(2)
        
        self.register_buffer('gradients', gradients)
    
    def fade(self, t):
        """Quintic interpolation curve: 6t^5 - 15t^4 + 10t^3"""
        return t * t * t * (t * (t * 6 - 15) + 10)
    
    def lerp(self, t, a, b):
        """Linear interpolation"""
        return a + t * (b - a)
    
    def grad(self, hash_val, x, y, z=None):
        """Select gradient based on hash"""
        if z is None:
            g = self.gradients[hash_val % 8]
            return g[..., 0] * x + g[..., 1] * y
        else:
            g = self.gradients[hash_val % 12]
            return g[..., 0] * x + g[..., 1] * y + g[..., 2] * z
    
    def forward(self, coords, frequency=1.0):
        """
        Generate Perlin noise at given coordinates.
        
        Args:
            coords: (..., dim) tensor of coordinates
            frequency: Frequency multiplier
        
        Returns:
            Noise values in range approximately [-1, 1]
        """
        coords = coords * frequency
        
        if self.dim == 2:
            return self._noise_2d(coords)
        return self._noise_3d(coords)
    
    def _noise_2d(self, coords):
        X, Y = coords[..., 0], coords[..., 1]
        
        # Integer coordinates
        xi = X.floor().long() & 255
        yi = Y.floor().long() & 255
        
        # Fractional part
        xf = X - X.floor()
        yf = Y - Y.floor()
        
        # Fade curves
        u = self.fade(xf)
        v = self.fade(yf)
        
        # Hash coordinates
        A = self.perm[xi] + yi
        AA = self.perm[A & 255]
        AB = self.perm[(A + 1) & 255]
        B = self.perm[(xi + 1) & 255] + yi
        BA = self.perm[B & 255]
        BB = self.perm[(B + 1) & 255]
        
        # Calculate gradients
        g1 = self.grad(AA, xf, yf)
        g2 = self.grad(BA, xf - 1, yf)
        g3 = self.grad(AB, xf, yf - 1)
        g4 = self.grad(BB, xf - 1, yf - 1)
        
        # Interpolate
        return self.lerp(v, self.lerp(u, g1, g2), self.lerp(u, g3, g4))

# Usage example
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    noise_gen = PerlinNoise(dim=2).to(device)
    
    # Create coordinate grid
    x = torch.linspace(0, 4, 512)
    y = torch.linspace(0, 4, 512)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
    coords = torch.stack([grid_x, grid_y], dim=-1).to(device)
    
    # Generate noise
    noise = noise_gen(coords, frequency=2.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Frequency** | f | 1.0 | Spatial frequency of the noise pattern |
| **Octaves** | N | 1 | Number of叠加 layers for fractal patterns |
| **Lacunarity** | λ | 2.0 | Frequency multiplier per octave |
| **Persistence** | p | 0.5 | Amplitude multiplier per octave |
| **Seed** | - | None | Random seed for reproducibility |

---

## 2. Simplex Noise

### Overview
**Simplex Noise** was developed by Ken Perlin in 2001 as an improved alternative to classic Perlin noise. It uses a simplex grid (triangular in 2D, tetrahedral in 3D) instead of a hypercube grid, reducing computational complexity from $O(n \cdot 2^n)$ to $O(n^2)$.

### Mathematical Formula

1. **Coordinate Skewing**: Transform input coordinates:
   
   $$x' = x + (x + y + ...) \cdot F$$
   
   where $F = \frac{\sqrt{n+1} - 1}{n}$

2. **Simplicial Subdivision**: Determine which simplex contains the point by sorting coordinates

3. **Kernel Summation**: Use radially symmetric kernel:
   
   $$N(P) = \sum_{i=0}^{n} \max(0, r^2 - d_i^2)^4 \cdot (\vec{\Delta}_i \cdot \vec{g}_i)$$
   
   where $r^2$ is typically 0.5 or 0.6, $d_i$ is distance to vertex, and $\vec{g}_i$ is the gradient

4. **Unskewing**: Transform back with $G = \frac{1 - 1/\sqrt{n+1}}{n}$

### Visual Characteristics
- **Appearance**: Smoother than Perlin noise with reduced directional artifacts
- **Range**: [-1, 1]
- **Features**: More isotropic (directionally uniform) than Perlin
- **Artifacts**: Virtually no visible grid alignment issues

### Use Cases in Graphics
| Application | Advantage over Perlin |
|-------------|----------------------|
| **4D/5D Noise** | Feasible computation for animated 3D volumes |
| **High-Quality Textures** | Reduced directional artifacts |
| **Procedural Animation** | Smoother temporal evolution |
| **Medical Visualization** | Better quality 3D texture slicing |

### PyTorch Implementation

```python
import torch
import torch.nn as nn
import math

class SimplexNoise(nn.Module):
    """
    GPU-accelerated Simplex Noise generator.
    Based on the 2001 Ken Perlin paper and Stefan Gustavson's implementation.
    """
    def __init__(self, dim=2, seed=None):
        super().__init__()
        self.dim = dim
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Skewing and unskewing factors
        if dim == 2:
            self.F = (math.sqrt(3.0) - 1.0) / 2.0
            self.G = (3.0 - math.sqrt(3.0)) / 6.0
        else:  # 3D
            self.F = 1.0 / 3.0
            self.G = 1.0 / 6.0
        
        # Permutation table
        perm = torch.arange(256, dtype=torch.int32)
        perm = perm[torch.randperm(256)]
        self.register_buffer('perm', torch.cat([perm, perm]))
        
        # Gradients
        if dim == 2:
            grad3 = torch.tensor([
                [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
                [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]
            ], dtype=torch.float32)
            self.register_buffer('grad3', grad3)
    
    def forward(self, coords, frequency=1.0):
        coords = coords * frequency
        
        if self.dim == 2:
            return self._noise_2d(coords)
        return self._noise_3d(coords)
    
    def _noise_2d(self, coords):
        x, y = coords[..., 0], coords[..., 1]
        
        # Skew the input space
        s = (x + y) * self.F
        i = (x + s).floor()
        j = (y + s).floor()
        
        t = (i + j) * self.G
        X0 = i - t
        Y0 = j - t
        x0 = x - X0
        y0 = y - Y0
        
        # Determine which simplex
        i1 = (x0 > y0).float()
        j1 = 1.0 - i1
        
        # Offsets for middle corner
        x1 = x0 - i1 + self.G
        y1 = y0 - j1 + self.G
        
        # Offsets for last corner
        x2 = x0 - 1.0 + 2.0 * self.G
        y2 = y0 - 1.0 + 2.0 * self.G
        
        # Hash coordinates
        ii = i.long() & 255
        jj = j.long() & 255
        
        gi0 = self.perm[ii + self.perm[jj & 255]] % 12
        gi1 = self.perm[ii + i1.long() + self.perm[(jj + j1.long()) & 255]] % 12
        gi2 = self.perm[ii + 1 + self.perm[(jj + 1) & 255]] % 12
        
        # Calculate contributions
        def calc_contrib(x, y, gi):
            t = 0.5 - x * x - y * y
            t = torch.clamp(t, min=0.0)
            t = t * t * t * t
            g = self.grad3[gi]
            return t * (g[..., 0] * x + g[..., 1] * y)
        
        n0 = calc_contrib(x0, y0, gi0)
        n1 = calc_contrib(x1, y1, gi1)
        n2 = calc_contrib(x2, y2, gi2)
        
        # Scale to [-1, 1] range
        return 70.0 * (n0 + n1 + n2)

# Usage
# noise_gen = SimplexNoise(dim=2)
# result = noise_gen(coordinates, frequency=4.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Frequency** | f | 1.0 | Spatial frequency |
| **Octaves** | N | 1 | Number of fractal layers |
| **Lacunarity** | λ | 2.0 | Frequency ratio between octaves |
| **Gain** | g | 0.5 | Amplitude ratio between octaves |

---

## 3. Value Noise

### Overview
**Value Noise** (also called Lattice Noise) is the simplest lattice-based noise. Instead of interpolating gradient dot products like Perlin noise, it interpolates random values assigned to grid points. It's computationally cheaper but produces less smooth results.

### Mathematical Formula

1. **Value Assignment**: Each lattice point $i$ has random value $v_i \in [0, 1]$ or $[-1, 1]$

2. **Interpolation**: For point $P$ with fractional offset $f$:

   $$N(P) = \sum_{i=0}^{2^n-1} w_i(f) \cdot v_i$$

   where $w_i$ are interpolation weights

3. **Smooth Interpolation**: Use Hermite or quintic curve:
   
   $$h(t) = 3t^2 - 2t^3 \quad \text{(cubic)}$$
   $$h(t) = 6t^5 - 15t^4 + 10t^3 \quad \text{(quintic)}$$

### Visual Characteristics
- **Appearance**: More "blocky" or "terraced" than gradient noise
- **Range**: [0, 1] or [-1, 1] depending on implementation
- **Features**: Values pass through grid points (zero derivatives there)
- **Artifacts**: Visible grid structure, less organic than Perlin

### Use Cases in Graphics
| Application | Rationale |
|-------------|-----------|
| **Retro/Voxel Games** | Blocky aesthetic matches pixel art |
| **Quick Prototyping** | Fast computation for previews |
| **Low-Frequency Patterns** | Base layer for multi-octave synthesis |
| **Displacement Maps** | When sharp transitions are acceptable |

### PyTorch Implementation

```python
import torch
import torch.nn as nn

class ValueNoise(nn.Module):
    """
    GPU-accelerated Value Noise generator.
    Interpolates random values at lattice points.
    """
    def __init__(self, dim=2, seed=None, interpolation='quintic'):
        super().__init__()
        self.dim = dim
        self.interpolation = interpolation
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Create a value lattice (can be extended for higher resolution)
        lattice_size = 256
        if dim == 2:
            values = torch.rand(lattice_size, lattice_size)
        else:
            values = torch.rand(lattice_size, lattice_size, lattice_size)
        
        self.register_buffer('values', values)
        self.lattice_size = lattice_size
    
    def fade(self, t):
        """Smooth interpolation function"""
        if self.interpolation == 'quintic':
            return t * t * t * (t * (t * 6 - 15) + 10)
        else:  # cubic
            return t * t * (3 - 2 * t)
    
    def forward(self, coords, frequency=1.0):
        coords = coords * frequency
        
        if self.dim == 2:
            return self._noise_2d(coords)
        return self._noise_3d(coords)
    
    def _noise_2d(self, coords):
        x, y = coords[..., 0], coords[..., 1]
        
        # Integer lattice coordinates
        xi = x.floor().long() % self.lattice_size
        yi = y.floor().long() % self.lattice_size
        
        # Fractional parts
        xf = x - x.floor()
        yf = y - y.floor()
        
        # Smooth interpolation
        u = self.fade(xf)
        v = self.fade(yf)
        
        # Get corner values
        x0, x1 = xi, (xi + 1) % self.lattice_size
        y0, y1 = yi, (yi + 1) % self.lattice_size
        
        c00 = self.values[x0, y0]
        c10 = self.values[x1, y0]
        c01 = self.values[x0, y1]
        c11 = self.values[x1, y1]
        
        # Bilinear interpolation with smoothstep
        x0_val = c00 + u * (c10 - c00)
        x1_val = c01 + u * (c11 - c01)
        
        return x0_val + v * (x1_val - x0_val)
    
    def _noise_3d(self, coords):
        x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
        
        xi = x.floor().long() % self.lattice_size
        yi = y.floor().long() % self.lattice_size
        zi = z.floor().long() % self.lattice_size
        
        xf = x - x.floor()
        yf = y - y.floor()
        zf = z - y.floor()
        
        u = self.fade(xf)
        v = self.fade(yf)
        w = self.fade(zf)
        
        # Trilinear interpolation (8 corners)
        x0, x1 = xi, (xi + 1) % self.lattice_size
        y0, y1 = yi, (yi + 1) % self.lattice_size
        z0, z1 = zi, (zi + 1) % self.lattice_size
        
        # Get 8 corner values
        c000 = self.values[x0, y0, z0]
        c100 = self.values[x1, y0, z0]
        c010 = self.values[x0, y1, z0]
        c110 = self.values[x1, y1, z0]
        c001 = self.values[x0, y0, z1]
        c101 = self.values[x1, y0, z1]
        c011 = self.values[x0, y1, z1]
        c111 = self.values[x1, y1, z1]
        
        # Interpolate
        c00 = c000 + u * (c100 - c000)
        c10 = c010 + u * (c110 - c010)
        c01 = c001 + u * (c101 - c001)
        c11 = c011 + u * (c111 - c011)
        
        c0 = c00 + v * (c10 - c00)
        c1 = c01 + v * (c11 - c01)
        
        return c0 + w * (c1 - c0)

# Usage
# noise_gen = ValueNoise(dim=2, interpolation='quintic')
# result = noise_gen(coordinates, frequency=2.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Frequency** | f | 1.0 | Spatial frequency |
| **Octaves** | N | 1 | Number of叠加 layers |
| **Interpolation** | - | 'quintic' | 'linear', 'cubic', or 'quintic' |
| **Lattice Size** | - | 256 | Resolution of value lattice |

---

## 4. Worley Noise

### Overview
**Worley Noise** (also known as Cellular Noise or Voronoi Noise) was introduced by Steven Worley in 1996. Unlike lattice-based noises, Worley noise places random feature points in space and computes distances to them, creating cell-like patterns similar to Voronoi diagrams.

### Mathematical Formula

1. **Feature Point Distribution**: Place random points using grid-based hashing

2. **Distance Calculation**: For query point $P$, find distances to nearest feature points:
   
   $$F_n(P) = \text{distance to } n\text{-th nearest feature point}$$

3. **Noise Output**: Common variants:
   - $W_1 = F_1$ (distance to nearest)
   - $W_2 = F_2 - F_1$ (difference between 2nd and 1st nearest)
   - $W_{1,2} = F_2 - F_1$ (cell borders)

**Distance metrics:**
- Euclidean: $d = \sqrt{\Delta x^2 + \Delta y^2}$
- Manhattan: $d = |\Delta x| + |\Delta y|$
- Chebyshev: $d = \max(|\Delta x|, |\Delta y|)$

### Visual Characteristics
- **Appearance**: Organic cell-like structures, cracked mud, veins
- **Range**: [0, ∞), typically normalized to [0, 1]
- **Features**: Sharp ridges at cell boundaries, smooth interiors
- **Artifacts**: Grid alignment if hashing is poor

### Use Cases in Graphics
| Application | Pattern |
|-------------|---------|
| **Cracked Earth/Mud** | F2 - F1 pattern |
| **Vein Networks** | Distance to 2nd nearest |
| **Cellular Materials** | Organic/biological textures |
| **Stone/Marble** | Combining multiple distance functions |
| **Caustics** | Light patterns through water |
| **Biological Patterns** | Animal skin, leaf venation |

### PyTorch Implementation

```python
import torch
import torch.nn as nn

class WorleyNoise(nn.Module):
    """
    GPU-accelerated Worley (Cellular) Noise generator.
    """
    def __init__(self, dim=2, seed=None, distance_metric='euclidean'):
        super().__init__()
        self.dim = dim
        self.distance_metric = distance_metric
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # For hashing
        self.register_buffer('perm', torch.randperm(256))
    
    def hash22(self, p):
        """2D hash function for feature point generation"""
        n = torch.sin(p[..., 0] * 12.9898 + p[..., 1] * 78.233) * 43758.5453
        return n - n.floor()
    
    def hash33(self, p):
        """3D hash function"""
        n = torch.sin(
            p[..., 0] * 12.9898 + 
            p[..., 1] * 78.233 + 
            p[..., 2] * 53.539
        ) * 43758.5453
        return n - n.floor()
    
    def distance(self, a, b):
        """Calculate distance based on selected metric"""
        diff = a - b
        
        if self.distance_metric == 'euclidean':
            return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
        elif self.distance_metric == 'manhattan':
            return torch.abs(diff).sum(dim=-1)
        elif self.distance_metric == 'chebyshev':
            return torch.abs(diff).max(dim=-1)[0]
        else:
            return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
    
    def forward(self, coords, frequency=1.0, n_closest=1, return_type='F1'):
        """
        Generate Worley noise.
        
        Args:
            coords: Input coordinates
            frequency: Frequency of cells
            n_closest: Number of closest points to track (1, 2, or 3)
            return_type: 'F1', 'F2', 'F1_F2' (difference)
        """
        coords = coords * frequency
        
        if self.dim == 2:
            return self._noise_2d(coords, n_closest, return_type)
        return self._noise_3d(coords, n_closest, return_type)
    
    def _noise_2d(self, coords, n_closest, return_type):
        x, y = coords[..., 0], coords[..., 1]
        
        # Current cell
        cell_x = x.floor()
        cell_y = y.floor()
        
        # Local coordinates within cell
        local_x = x - cell_x
        local_y = y - cell_y
        
        # Track nearest distances
        min_dist = [torch.ones_like(x) * 1e10 for _ in range(n_closest)]
        
        # Check neighboring cells (3x3 grid)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                # Neighbor cell
                nx = cell_x + dx
                ny = cell_y + dy
                
                # Hash to get feature point offset in this cell
                cell_coords = torch.stack([nx, ny], dim=-1)
                random_offset = self.hash22(cell_coords)
                
                # Feature point position in [0,1] within cell
                fx = dx + random_offset[..., 0]
                fy = dy + random_offset[..., 1]
                
                # Distance to this feature point
                dist = torch.sqrt((local_x - fx) ** 2 + (local_y - fy) ** 2)
                
                # Update nearest distances
                for i in range(n_closest):
                    mask = dist < min_dist[i]
                    # Shift previous distances
                    for j in range(n_closest - 1, i, -1):
                        min_dist[j] = torch.where(mask, min_dist[j-1], min_dist[j])
                    min_dist[i] = torch.where(mask, dist, min_dist[i])
        
        # Return based on type
        if return_type == 'F1':
            return min_dist[0]
        elif return_type == 'F2':
            return min_dist[1] if len(min_dist) > 1 else min_dist[0]
        elif return_type == 'F1_F2':
            if len(min_dist) > 1:
                return min_dist[1] - min_dist[0]
            return min_dist[0]
        else:
            return min_dist[0]

# Usage
# noise_gen = WorleyNoise(dim=2, distance_metric='euclidean')
# cells = noise_gen(coords, frequency=4.0, return_type='F1_F2')
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Frequency** | f | 1.0 | Cell density |
| **Distance Metric** | - | 'euclidean' | 'euclidean', 'manhattan', 'chebyshev' |
| **Return Type** | - | 'F1' | 'F1', 'F2', 'F1_F2' |
| **Jitter** | J | 1.0 | Feature point randomness within cells |

---

## 5. Fractional Brownian Motion (fBm)

### Overview
**Fractional Brownian Motion** (fBm) is not a noise function itself, but a method for combining multiple octaves of any base noise to create fractal patterns. It's named after mathematician Benoit Mandelbrot's work on fractals and Brownian motion.

### Mathematical Formula

fBm is defined as the summation of progressively higher-frequency, lower-amplitude noise:

$$\text{fBm}(x) = \sum_{i=0}^{N-1} \text{persistence}^i \cdot \text{noise}(\text{lacunarity}^i \cdot x)$$

Or equivalently:

$$\text{fBm}(x) = \sum_{i=0}^{N-1} \frac{\text{noise}(\lambda^i \cdot x)}{g^i}$$

where:
- $N$ = number of octaves
- $\lambda$ (lacunarity) = frequency multiplier per octave (typically 2.0)
- $g$ (persistence/gain) = amplitude multiplier per octave (typically 0.5)

**Hurst Exponent** ($H$): Controls roughness
- $H = 0.5$: Standard Brownian motion
- $H < 0.5$: Rougher, more jagged
- $H > 0.5$: Smoother, more correlated

### Variants

1. **Turbulence**: $\sum |\text{noise}|$ (creates sharp valleys)
2. **Ridge**: $\sum (1 - |\text{noise}|)^2$ (creates sharp ridges)
3. **Multifractal**: Persistence varies based on lower frequencies

### Visual Characteristics
- **Appearance**: Self-similar across scales, fractal-like detail
- **Range**: Depends on base noise and persistence
- **Features**: Increasing detail with more octaves
- **Artifacts**: Aliasing if too many high-frequency octaves

### Use Cases in Graphics
| Application | Octaves | Persistence |
|-------------|---------|-------------|
| **Terrain (Mountains)** | 8-12 | 0.5-0.6 |
| **Clouds** | 4-6 | 0.5 |
| **Water/Ocean** | 4-8 | 0.4-0.5 |
| **Wood Grain** | 2-4 | 0.5 |
| **Rust/Corrosion** | 6-8 | 0.4 |

### PyTorch Implementation

```python
import torch
import torch.nn as nn

class FractalBrownianMotion(nn.Module):
    """
    fBm generator that can wrap any base noise function.
    """
    def __init__(self, base_noise_fn, octaves=4, lacunarity=2.0, 
                 persistence=0.5, variant='standard'):
        super().__init__()
        self.base_noise = base_noise_fn
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.persistence = persistence
        self.variant = variant
    
    def forward(self, coords, frequency=1.0):
        """
        Generate fBm noise.
        
        Args:
            coords: Input coordinates
            frequency: Base frequency
        
        Returns:
            Fractal noise pattern
        """
        value = torch.zeros_like(coords[..., 0])
        amplitude = 1.0
        f = frequency
        
        max_value = 0.0  # For normalization
        
        for i in range(self.octaves):
            # Get base noise at current frequency
            noise_val = self.base_noise(coords, frequency=f)
            
            if self.variant == 'turbulence':
                # Sharp valleys
                noise_val = torch.abs(noise_val)
            elif self.variant == 'ridge':
                # Sharp ridges
                noise_val = 1.0 - torch.abs(noise_val)
                noise_val = noise_val * noise_val
            
            value += amplitude * noise_val
            max_value += amplitude
            
            # Update for next octave
            amplitude *= self.persistence
            f *= self.lacunarity
        
        # Normalize
        return value / max_value if max_value > 0 else value

class CompleteFBM(nn.Module):
    """
    Complete fBm implementation with multiple base noise options.
    """
    def __init__(self, noise_type='perlin', dim=2, octaves=4, 
                 lacunarity=2.0, persistence=0.5):
        super().__init__()
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.persistence = persistence
        self.noise_type = noise_type
        
        # Import would happen here in practice
        # For now, assume base noise module exists
    
    def perlin_2d(self, coords, freq):
        """Simple Perlin-like function for demonstration"""
        x, y = coords[..., 0] * freq, coords[..., 1] * freq
        # Simple sine-based approximation
        return (torch.sin(x) + torch.cos(y) + 
                0.5 * torch.sin(2*x + y) + 
                0.3 * torch.cos(x - 2*y)) / 2.8
    
    def forward(self, coords, frequency=1.0):
        value = torch.zeros_like(coords[..., 0])
        amplitude = 1.0
        f = frequency
        max_val = 0.0
        
        for i in range(self.octaves):
            noise = self.perlin_2d(coords, f)
            value += amplitude * noise
            max_val += amplitude
            
            amplitude *= self.persistence
            f *= self.lacunarity
        
        return value / max_val

# Usage
# fbm = CompleteFBM(noise_type='perlin', octaves=8, persistence=0.5)
# terrain = fbm(coords, frequency=1.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Octaves** | N | 4 | Number of叠加 noise layers |
| **Lacunarity** | λ | 2.0 | Frequency multiplier per octave |
| **Persistence** | p | 0.5 | Amplitude multiplier per octave |
| **Base Frequency** | $f_0$ | 1.0 | Starting frequency |
| **Variant** | - | 'standard' | 'standard', 'turbulence', 'ridge' |

---

## 6. Curl Noise

### Overview
**Curl Noise** was introduced by Robert Bridson, Jim Hourihan, and Marcus Nordenstam at SIGGRAPH 2007. It generates divergence-free velocity fields (incompressible flow) by taking the curl of a potential field, making it ideal for fluid simulation and particle advection without numerical dissipation.

### Mathematical Formula

Given a scalar potential field $\psi(x, y, z)$, the curl noise velocity field is:

**2D** (from scalar potential):
$$\vec{v} = \nabla \times \psi = \left( \frac{\partial \psi}{\partial y}, -\frac{\partial \psi}{\partial x} \right)$$

**3D** (from vector potential):
$$\vec{v} = \nabla \times \vec{\psi}$$

where $\vec{\psi} = (\psi_x, \psi_y, \psi_z)$ and each component is a noise function.

For practical implementation, use finite differences:

$$v_x = \frac{\psi(x, y + \epsilon) - \psi(x, y - \epsilon)}{2\epsilon}$$
$$v_y = -\frac{\psi(x + \epsilon, y) - \psi(x - \epsilon, y)}{2\epsilon}$$

**Properties**:
- Divergence-free: $\nabla \cdot \vec{v} = 0$
- No sources or sinks
- Volume-preserving advection

### Visual Characteristics
- **Appearance**: Swirling, eddy-like flow patterns
- **Range**: Vector field (can be normalized)
- **Features**: Closed streamlines, vortices
- **Artifacts**: None (analytically divergence-free)

### Use Cases in Graphics
| Application | Benefit |
|-------------|---------|
| **Particle Advection** | No compression/expansion artifacts |
| **Smoke/Fire Simulation** | Natural turbulent motion |
| **Procedural Fluids** | Animate without fluid solver |
| **Motion Graphics** | Organic swirling patterns |
| **Neural Flow** | Stable training with incompressible prior |

### PyTorch Implementation

```python
import torch
import torch.nn as nn

class CurlNoise(nn.Module):
    """
    Divergence-free noise generator using curl of potential field.
    Based on Bridson et al. 2007 "Curl-Noise for Procedural Fluid Flow"
    """
    def __init__(self, potential_noise_fn=None, dim=2, epsilon=0.01):
        super().__init__()
        self.dim = dim
        self.epsilon = epsilon
        
        # Default: use Perlin-like sine approximation
        self.potential_fn = potential_noise_fn or self._default_potential
    
    def _default_potential(self, coords, freq=1.0):
        """Simple potential function using sine waves"""
        if self.dim == 2:
            x, y = coords[..., 0] * freq, coords[..., 1] * freq
            return (torch.sin(x) * torch.cos(y) + 
                    0.5 * torch.sin(2*x + 1) * torch.cos(2*y))
        else:
            x = coords[..., 0] * freq
            y = coords[..., 1] * freq
            z = coords[..., 2] * freq
            return (torch.sin(x) * torch.cos(y) * torch.sin(z) +
                    0.5 * torch.sin(2*x) * torch.cos(2*z))
    
    def forward(self, coords, frequency=1.0):
        """
        Generate curl noise velocity field.
        
        Returns:
            Vector field of same dimension as input
        """
        if self.dim == 2:
            return self._curl_2d(coords, frequency)
        return self._curl_3d(coords, frequency)
    
    def _curl_2d(self, coords, frequency):
        """2D curl: returns vector field [v_x, v_y]"""
        eps = self.epsilon
        
        # Compute potential at offset positions
        # dpsi/dy
        coords_y_plus = coords.clone()
        coords_y_plus[..., 1] += eps
        coords_y_minus = coords.clone()
        coords_y_minus[..., 1] -= eps
        
        psi_y_plus = self.potential_fn(coords_y_plus, frequency)
        psi_y_minus = self.potential_fn(coords_y_minus, frequency)
        dpsi_dy = (psi_y_plus - psi_y_minus) / (2 * eps)
        
        # dpsi/dx
        coords_x_plus = coords.clone()
        coords_x_plus[..., 0] += eps
        coords_x_minus = coords.clone()
        coords_x_minus[..., 0] -= eps
        
        psi_x_plus = self.potential_fn(coords_x_plus, frequency)
        psi_x_minus = self.potential_fn(coords_x_minus, frequency)
        dpsi_dx = (psi_x_plus - psi_x_minus) / (2 * eps)
        
        # Curl in 2D: v = (dpsi/dy, -dpsi/dx)
        v_x = dpsi_dy
        v_y = -dpsi_dx
        
        return torch.stack([v_x, v_y], dim=-1)
    
    def _curl_3d(self, coords, frequency):
        """
        3D curl: returns vector field [v_x, v_y, v_z]
        curl(A) where A is vector potential
        """
        eps = self.epsilon
        
        # Vector potential components
        # A = (Ax, Ay, Az), each from different noise
        def get_A(c):
            x, y, z = c[..., 0], c[..., 1], c[..., 2]
            Ax = torch.sin(y * frequency) * torch.cos(z * frequency)
            Ay = torch.sin(z * frequency) * torch.cos(x * frequency)
            Az = torch.sin(x * frequency) * torch.cos(y * frequency)
            return Ax, Ay, Az
        
        # Compute partial derivatives using finite differences
        def partial_deriv(comp_fn, dim_idx):
            c_plus = coords.clone()
            c_plus[..., dim_idx] += eps
            c_minus = coords.clone()
            c_minus[..., dim_idx] -= eps
            return (comp_fn(c_plus) - comp_fn(c_minus)) / (2 * eps)
        
        Ax, Ay, Az = get_A(coords)
        
        # dAz/dy - dAy/dz
        dAz_dy = partial_deriv(lambda c: get_A(c)[2], 1)
        dAy_dz = partial_deriv(lambda c: get_A(c)[1], 2)
        v_x = dAz_dy - dAy_dz
        
        # dAx/dz - dAz/dx
        dAx_dz = partial_deriv(lambda c: get_A(c)[0], 2)
        dAz_dx = partial_deriv(lambda c: get_A(c)[2], 0)
        v_y = dAx_dz - dAz_dx
        
        # dAy/dx - dAx/dy
        dAy_dx = partial_deriv(lambda c: get_A(c)[1], 0)
        dAx_dy = partial_deriv(lambda c: get_A(c)[0], 1)
        v_z = dAy_dx - dAx_dy
        
        return torch.stack([v_x, v_y, v_z], dim=-1)

# Particle advection example
class ParticleAdvector(nn.Module):
    """Advect particles using curl noise"""
    def __init__(self, curl_noise):
        super().__init__()
        self.curl = curl_noise
    
    def forward(self, particles, dt=0.01, steps=10):
        """Advect particles through curl field"""
        traj = [particles.clone()]
        
        for _ in range(steps):
            velocity = self.curl(particles)
            particles = particles + velocity * dt
            traj.append(particles.clone())
        
        return torch.stack(traj, dim=0)

# Usage
# curl = CurlNoise(dim=2)
# velocity_field = curl(coords, frequency=2.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Frequency** | f | 1.0 | Frequency of underlying potential |
| **Epsilon** | ε | 0.01 | Finite difference step size |
| **Octaves** | N | 1 | Octaves for fBm-style curl |
| **Time** | t | 0 | 4th dimension for animated flow |

---

## 7. Wavelet Noise

### Overview
**Wavelet Noise** was developed by Cook and DeRose at Pixar in 2005. It addresses aliasing issues in standard noise by constructing band-limited noise with minimal energy outside the desired frequency band, making it ideal for high-quality texture synthesis and rendering.

### Mathematical Formula

Wavelet noise is constructed using the **B-spline wavelet**:

1. **Mother Wavelet**: 
   $$\psi(x) = \frac{1}{12}|x|^3 - \frac{1}{2}|x|^2 + \frac{2}{3}|x| - \frac{1}{6} \quad \text{for } |x| < 1$$

2. **Noise Construction**:
   $$N(x) = \sum_i w_i \cdot \psi(2^j x - i)$$

   where $w_i$ are random wavelet coefficients

3. **Band-limiting Property**: Energy concentrated in frequency band $[f/2, 2f]$

**Key insight**: Standard noise has energy at all frequencies, causing aliasing when sampled. Wavelet noise is pre-filtered.

### Visual Characteristics
- **Appearance**: Similar to Perlin but with better spectral properties
- **Range**: [-1, 1]
- **Features**: Sharp frequency cutoff, minimal aliasing
- **Artifacts**: None (designed to be band-limited)

### Use Cases in Graphics
| Application | Benefit |
|-------------|---------|
| **High-Quality Rendering** | No aliasing even at distance |
| **Displacement Mapping** | Clean detail at all scales |
| **Animation** | Stable temporal sampling |
| **Texture Synthesis** | Controllable frequency content |
| **Film Production** | Pixar's standard for production |

### PyTorch Implementation

```python
import torch
import torch.nn as nn
import math

class WaveletNoise(nn.Module):
    """
    Wavelet Noise generator based on Cook & DeRose 2005.
    Uses B-spline wavelet for band-limited noise.
    """
    def __init__(self, dim=2, tile_size=64, seed=None):
        super().__init__()
        self.dim = dim
        self.tile_size = tile_size
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Generate wavelet coefficients (tiling texture)
        if dim == 2:
            self._init_2d()
        else:
            self._init_3d()
    
    def _init_2d(self):
        """Initialize 2D wavelet noise tile"""
        # Start with white noise
        noise = torch.randn(self.tile_size, self.tile_size)
        
        # Upsample and filter to create wavelet bands
        # This is a simplified version - full implementation uses
        # lifting scheme for B-spline wavelets
        
        # Create multi-resolution pyramid
        self.register_buffer('noise_tile', noise)
        
        # B-spline wavelet filter coefficients
        # For quadratic B-spline
        self.register_buffer('wavelet_filter', torch.tensor([
            1/16, 1/4, 3/8, 1/4, 1/16
        ], dtype=torch.float32))
    
    def _init_3d(self):
        """Initialize 3D wavelet noise tile"""
        noise = torch.randn(self.tile_size, self.tile_size, self.tile_size)
        self.register_buffer('noise_tile', noise)
        
        self.register_buffer('wavelet_filter', torch.tensor([
            1/16, 1/4, 3/8, 1/4, 1/16
        ], dtype=torch.float32))
    
    def wavelet_contribution(self, x, y, z=None):
        """Calculate wavelet contribution at point"""
        if self.dim == 2:
            return self._wavelet_2d(x, y)
        return self._wavelet_3d(x, y, z)
    
    def _wavelet_2d(self, x, y):
        """Evaluate 2D wavelet noise"""
        # Wrap coordinates for tiling
        x = x % self.tile_size
        y = y % self.tile_size
        
        # Integer and fractional parts
        xi = x.long()
        yi = y.long()
        xf = x - x.floor()
        yf = y - y.floor()
        
        # B-spline basis function (quadratic)
        def bspline(t):
            """Quadratic B-spline basis"""
            t = torch.abs(t)
            result = torch.zeros_like(t)
            mask = t < 1.5
            t_m = t[mask]
            result[mask] = (0.5 * t_m - 1.5) * t_m * t_m + 1.125
            mask2 = t < 0.5
            result[mask2] = 0.75 - t[mask2] * t[mask2]
            return result
        
        # Collect contributions from neighboring grid points
        value = torch.zeros_like(x)
        
        for dy in range(-1, 3):
            for dx in range(-1, 3):
                nx = (xi + dx) % self.tile_size
                ny = (yi + dy) % self.tile_size
                
                coeff = self.noise_tile[nx, ny]
                wx = bspline(xf - dx)
                wy = bspline(yf - dy)
                
                value += coeff * wx * wy
        
        return value
    
    def _wavelet_3d(self, x, y, z):
        """Evaluate 3D wavelet noise"""
        x = x % self.tile_size
        y = y % self.tile_size
        z = z % self.tile_size
        
        xi = x.long()
        yi = y.long()
        zi = z.long()
        xf = x - x.floor()
        yf = y - y.floor()
        zf = z - z.floor()
        
        def bspline(t):
            t = torch.abs(t)
            result = torch.zeros_like(t)
            mask = t < 1.5
            t_m = t[mask]
            result[mask] = (0.5 * t_m - 1.5) * t_m * t_m + 1.125
            mask2 = t < 0.5
            result[mask2] = 0.75 - t[mask2] * t[mask2]
            return result
        
        value = torch.zeros_like(x)
        
        for dz in range(-1, 3):
            for dy in range(-1, 3):
                for dx in range(-1, 3):
                    nx = (xi + dx) % self.tile_size
                    ny = (yi + dy) % self.tile_size
                    nz = (zi + dz) % self.tile_size
                    
                    coeff = self.noise_tile[nx, ny, nz]
                    wx = bspline(xf - dx)
                    wy = bspline(yf - dy)
                    wz = bspline(zf - dz)
                    
                    value += coeff * wx * wy * wz
        
        return value
    
    def forward(self, coords, frequency=1.0):
        """
        Generate wavelet noise.
        
        Args:
            coords: Input coordinates
            frequency: Frequency multiplier
        """
        coords = coords * frequency
        
        if self.dim == 2:
            return self._wavelet_2d(coords[..., 0], coords[..., 1])
        return self._wavelet_3d(coords[..., 0], coords[..., 1], coords[..., 2])

# Usage
# wavelet = WaveletNoise(dim=2, tile_size=64)
# band_limited = wavelet(coords, frequency=4.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Tile Size** | - | 64 | Size of tiling noise texture |
| **Frequency** | f | 1.0 | Spatial frequency |
| **Band** | - | 'medium' | 'low', 'medium', 'high' frequency band |
| **Octaves** | N | 1 | For multi-band synthesis |

---

## 8. Sparse Convolution Noise

### Overview
**Sparse Convolution Noise** (also known as **Spot Noise**) was introduced by Lewis in 1986 and later refined. Instead of lattice-based approaches, it convolves a sparse set of random impulses (kernels) over space. This allows for arbitrary kernel shapes and anisotropic patterns.

### Mathematical Formula

The general sparse convolution noise is:

$$N(x) = \sum_{k \in K} a_k \cdot K(x - x_k)$$

where:
- $x_k$ are random kernel center positions
- $a_k$ are random amplitudes
- $K$ is the kernel function

**Poisson Disk Sampling**: Kernels are distributed so no two are closer than minimum distance $r_{min}$

**Common kernels:**
- Gaussian: $K(r) = e^{-r^2 / 2\sigma^2}$
- Mitchell-Netravali: Smooth, tunable filter
- Custom: Any user-defined kernel

### Visual Characteristics
- **Appearance**: Smooth "blobby" patterns, can be anisotropic
- **Range**: [-1, 1] or [0, 1]
- **Features**: No lattice artifacts, kernel-shape determines look
- **Artifacts**: Sparse artifacts if too few kernels

### Use Cases in Graphics
| Application | Kernel Type |
|-------------|-------------|
| **Stains/Splatter** | Irregular, asymmetric |
| **Skin Pores** | Small Gaussian spots |
| **Leather Texture** | Elongated, directional |
| **Galaxy Distribution** | Large-scale Gaussian |
| **Camouflage Patterns** | Irregular spot shapes |

### PyTorch Implementation

```python
import torch
import torch.nn as nn

class SparseConvolutionNoise(nn.Module):
    """
    Sparse Convolution (Spot) Noise generator.
    Based on Lewis 1986 and van Wijk 1991.
    """
    def __init__(self, dim=2, n_kernels=100, kernel_type='gaussian', 
                 kernel_radius=0.1, seed=None):
        super().__init__()
        self.dim = dim
        self.n_kernels = n_kernels
        self.kernel_radius = kernel_radius
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Generate random kernel positions and amplitudes
        if dim == 2:
            positions = torch.rand(n_kernels, 2)
        else:
            positions = torch.rand(n_kernels, 3)
        
        amplitudes = torch.randn(n_kernels) * 0.5
        
        self.register_buffer('positions', positions)
        self.register_buffer('amplitudes', amplitudes)
        self.kernel_type = kernel_type
    
    def kernel(self, r):
        """Evaluate kernel function at distance r"""
        if self.kernel_type == 'gaussian':
            return torch.exp(-r * r / (2 * self.kernel_radius ** 2))
        elif self.kernel_type == 'smooth':
            # Smoothstep-like kernel
            t = torch.clamp(r / self.kernel_radius, 0, 1)
            return (1 - t) * (1 - t) * (1 - t) * (3 * t * t + 1)
        elif self.kernel_type == 'cubic':
            # Mitchell-Netravali-like cubic
            t = torch.abs(r) / self.kernel_radius
            result = torch.zeros_like(t)
            mask = t < 1
            result[mask] = 1 - 2.5 * t[mask]**2 + 1.5 * t[mask]**3
            mask2 = (t >= 1) & (t < 2)
            t_m = t[mask2]
            result[mask2] = 2 - 4 * t_m + 2.5 * t_m**2 - 0.5 * t_m**3
            return result
        else:
            return torch.exp(-r * r / (2 * self.kernel_radius ** 2))
    
    def forward(self, coords, frequency=1.0):
        """
        Generate sparse convolution noise.
        
        Args:
            coords: Input coordinates (N, ..., dim)
            frequency: Frequency multiplier
        """
        coords = coords * frequency
        
        if self.dim == 2:
            return self._noise_2d(coords)
        return self._noise_3d(coords)
    
    def _noise_2d(self, coords):
        x = coords[..., 0]
        y = coords[..., 1]
        
        # Flatten for batch processing
        orig_shape = x.shape
        x_flat = x.reshape(-1, 1)
        y_flat = y.reshape(-1, 1)
        
        # Query points: (N_points, 1)
        # Kernel centers: (1, n_kernels)
        px = self.positions[:, 0].unsqueeze(0)
        py = self.positions[:, 1].unsqueeze(0)
        
        # Compute distances
        dx = x_flat - px
        dy = y_flat - py
        dist_sq = dx * dx + dy * dy
        
        # Evaluate kernels
        kernel_vals = self.kernel(torch.sqrt(dist_sq))
        
        # Weight by amplitudes and sum
        amplitudes = self.amplitudes.unsqueeze(0)
        values = (kernel_vals * amplitudes).sum(dim=1)
        
        return values.reshape(orig_shape)
    
    def _noise_3d(self, coords):
        x = coords[..., 0]
        y = coords[..., 1]
        z = coords[..., 2]
        
        orig_shape = x.shape
        x_flat = x.reshape(-1, 1)
        y_flat = y.reshape(-1, 1)
        z_flat = z.reshape(-1, 1)
        
        px = self.positions[:, 0].unsqueeze(0)
        py = self.positions[:, 1].unsqueeze(0)
        pz = self.positions[:, 2].unsqueeze(0)
        
        dx = x_flat - px
        dy = y_flat - py
        dz = z_flat - pz
        dist = torch.sqrt(dx * dx + dy * dy + dz * dz)
        
        kernel_vals = self.kernel(dist)
        amplitudes = self.amplitudes.unsqueeze(0)
        values = (kernel_vals * amplitudes).sum(dim=1)
        
        return values.reshape(orig_shape)

# Usage
# sparse = SparseConvolutionNoise(dim=2, n_kernels=200, kernel_type='gaussian')
# spots = sparse(coords, frequency=4.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Kernel Count** | N | 100 | Number of spot kernels |
| **Kernel Radius** | r | 0.1 | Influence radius of each kernel |
| **Kernel Type** | - | 'gaussian' | 'gaussian', 'smooth', 'cubic' |
| **Distribution** | - | 'uniform' | 'uniform', 'poisson' for Poisson disk |

---

## 9. Gabor Noise

### Overview
**Gabor Noise** was introduced by Lagae et al. in 2009. It uses Gabor kernels (Gaussian-windowed complex exponentials) as the fundamental building block. This provides explicit control over frequency, orientation, and bandwidth - making it ideal for texture-by-example and pattern synthesis.

### Mathematical Formula

The Gabor kernel is defined as:

$$K(x) = e^{-\pi \|x\|^2 / \sigma^2} \cdot e^{2\pi i \cdot F_0 \cdot x}$$

where:
- $\sigma$ controls the Gaussian envelope width
- $F_0$ is the center frequency (complex exponential)

**Sparse Gabor Convolution**:

$$N(x) = \text{Re}\left( \sum_{k} a_k \cdot e^{-\pi \|x - x_k\|^2 / \sigma^2} \cdot e^{2\pi i (F_0 \cdot (x - x_k) + \phi_k)} \right)$$

**Properties:**
- Bandwidth: $\Delta f \approx 1/\sigma$
- Isotropic when summing random orientations
- Anisotropic with fixed orientation

### Visual Characteristics
- **Appearance**: Oriented stripe-like or granular patterns
- **Range**: [-1, 1]
- **Features**: Explicit spectral control, can match example textures
- **Artifacts**: None if properly band-limited

### Use Cases in Graphics
| Application | Configuration |
|-------------|---------------|
| **Texture Synthesis by Example** | Match power spectrum |
| **Hair/Fur Direction** | Fixed orientation |
| **Fabric Weave** | Multiple orientations |
| **Scratch Patterns** | High frequency, single orientation |
| **Noise Filtering** | Gaussian bandpass |

### PyTorch Implementation

```python
import torch
import torch.nn as nn
import math

class GaborNoise(nn.Module):
    """
    Gabor Noise generator using sparse convolution.
    Based on Lagae et al. 2009 "Procedural Noise using Sparse Gabor Convolution"
    """
    def __init__(self, dim=2, n_kernels=64, frequency=10.0, 
                 bandwidth=1.0, isotropic=True, seed=None):
        super().__init__()
        self.dim = dim
        self.n_kernels = n_kernels
        self.frequency = frequency
        self.bandwidth = bandwidth
        self.isotropic = isotropic
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Kernel positions (uniform in [0,1])
        if dim == 2:
            positions = torch.rand(n_kernels, 2)
        else:
            positions = torch.rand(n_kernels, 3)
        
        # Random phases
        phases = torch.rand(n_kernels) * 2 * math.pi
        
        # Random amplitudes (complex)
        amplitudes = torch.randn(n_kernels) + 1j * torch.randn(n_kernels)
        amplitudes = amplitudes / math.sqrt(2)
        
        # Orientations
        if isotropic:
            # Random orientations for isotropic noise
            if dim == 2:
                orientations = torch.rand(n_kernels) * 2 * math.pi
                freq_vectors = torch.stack([
                    frequency * torch.cos(orientations),
                    frequency * torch.sin(orientations)
                ], dim=1)
            else:
                # Random 3D orientations
                theta = torch.rand(n_kernels) * 2 * math.pi
                phi = torch.rand(n_kernels) * math.pi
                freq_vectors = torch.stack([
                    frequency * torch.sin(phi) * torch.cos(theta),
                    frequency * torch.sin(phi) * torch.sin(theta),
                    frequency * torch.cos(phi)
                ], dim=1)
        else:
            # Fixed orientation (e.g., horizontal stripes)
            if dim == 2:
                freq_vectors = torch.zeros(n_kernels, 2)
                freq_vectors[:, 0] = frequency
            else:
                freq_vectors = torch.zeros(n_kernels, 3)
                freq_vectors[:, 0] = frequency
        
        # Gaussian width (from bandwidth)
        sigma = math.sqrt(2 * math.log(2)) / (math.pi * bandwidth)
        
        self.register_buffer('positions', positions)
        self.register_buffer('phases', phases)
        self.register_buffer('amplitudes', torch.view_as_real(amplitudes))
        self.register_buffer('freq_vectors', freq_vectors)
        self.register_buffer('sigma', torch.tensor(sigma))
    
    def gabor_kernel(self, x, pos, freq, phase, amplitude):
        """
        Evaluate Gabor kernel.
        
        Returns complex value.
        """
        # Distance from kernel center
        diff = x - pos
        
        # Gaussian envelope
        dist_sq = (diff ** 2).sum(dim=-1)
        gaussian = torch.exp(-math.pi * dist_sq / (self.sigma ** 2))
        
        # Complex exponential (carrier)
        # freq · diff
        projection = (freq * diff).sum(dim=-1)
        carrier_real = torch.cos(2 * math.pi * projection + phase)
        carrier_imag = torch.sin(2 * math.pi * projection + phase)
        
        # Amplitude is complex
        amp_real = amplitude[..., 0]
        amp_imag = amplitude[..., 1]
        
        # Complex multiplication
        real = gaussian * (amp_real * carrier_real - amp_imag * carrier_imag)
        imag = gaussian * (amp_real * carrier_imag + amp_imag * carrier_real)
        
        return torch.stack([real, imag], dim=-1)
    
    def forward(self, coords, frequency=None):
        """
        Generate Gabor noise.
        
        Args:
            coords: Input coordinates
            frequency: Optional frequency override
        """
        if frequency is not None:
            coords = coords * (frequency / self.frequency)
        
        if self.dim == 2:
            return self._noise_2d(coords)
        return self._noise_3d(coords)
    
    def _noise_2d(self, coords):
        x = coords[..., 0]
        y = coords[..., 1]
        
        orig_shape = x.shape
        points = torch.stack([x.flatten(), y.flatten()], dim=1)
        
        # Sum contributions from all kernels
        result = torch.zeros(points.shape[0], 2, device=coords.device)
        
        for i in range(self.n_kernels):
            contrib = self.gabor_kernel(
                points,
                self.positions[i],
                self.freq_vectors[i],
                self.phases[i],
                self.amplitudes[i]
            )
            result += contrib
        
        # Take real part and normalize
        noise = result[:, 0].reshape(orig_shape)
        
        # Normalize by sqrt(N) for unit variance
        noise = noise / math.sqrt(self.n_kernels)
        
        return noise
    
    def _noise_3d(self, coords):
        x = coords[..., 0]
        y = coords[..., 1]
        z = coords[..., 2]
        
        orig_shape = x.shape
        points = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=1)
        
        result = torch.zeros(points.shape[0], 2, device=coords.device)
        
        for i in range(self.n_kernels):
            contrib = self.gabor_kernel(
                points,
                self.positions[i],
                self.freq_vectors[i],
                self.phases[i],
                self.amplitudes[i]
            )
            result += contrib
        
        noise = result[:, 0].reshape(orig_shape)
        noise = noise / math.sqrt(self.n_kernels)
        
        return noise

# Usage
# gabor_iso = GaborNoise(dim=2, n_kernels=64, frequency=10, isotropic=True)
# gabor_aniso = GaborNoise(dim=2, n_kernels=64, frequency=10, isotropic=False)
# stripes = gabor_aniso(coords)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Center Frequency** | $F_0$ | 10.0 | Frequency of Gabor carrier |
| **Bandwidth** | $\Delta f$ | 1.0 | Gaussian envelope bandwidth |
| **Kernel Count** | N | 64 | Number of Gabor kernels |
| **Isotropic** | - | True | Random orientations if True |
| **Kernel Width** | $\sigma$ | computed | $\sigma = \sqrt{2\ln 2}/(\pi \Delta f)$ |

---

## 10. Anisotropic Noise

### Overview
**Anisotropic Noise** refers to noise functions where statistical properties vary with direction. Unlike isotropic noise (statistically identical in all directions), anisotropic noise can model directional patterns like wood grain, brushed metal, or flowing water.

### Mathematical Formula

General approach: Transform coordinates by an anisotropy matrix before noise evaluation:

$$N_{aniso}(x) = N_{iso}(M \cdot x)$$

where $M$ is a transformation matrix encoding directional scaling.

**For directional noise along vector $\hat{d}$ with scale factors $s_{\parallel}$ and $s_{\perp}$:**

$$M = R \cdot S \cdot R^T$$

where:
- $R$ = rotation to align with direction
- $S = \text{diag}(s_{\parallel}, s_{\perp}, s_{\perp})$ (scaling matrix)

**Anisotropic Gabor** (specific formulation):

$$K(x) = e^{-\pi x^T \Sigma^{-1} x} \cdot e^{2\pi i \cdot F_0 \cdot x}$$

where $\Sigma$ is an anisotropic covariance matrix.

### Visual Characteristics
- **Appearance**: Directional streaks, elongated features
- **Range**: Depends on base noise
- **Features**: Preferential direction, varying roughness by axis
- **Artifacts**: Can reveal underlying grid if not careful

### Use Cases in Graphics
| Application | Anisotropy Pattern |
|-------------|-------------------|
| **Wood Grain** | Parallel lines, slight waviness |
| **Brushed Metal** | Consistent directional scratches |
| **Hair/Fur** | Direction field following surface |
| **Water Flow** | Velocity-field aligned |
| **Strata/Rock Layers** | Horizontal or tilted lines |
| **Fabric** | Woven directional patterns |

### PyTorch Implementation

```python
import torch
import torch.nn as nn
import math

class AnisotropicNoise(nn.Module):
    """
    Anisotropic Noise generator that transforms coordinates
    before evaluating base noise.
    """
    def __init__(self, base_noise_fn, dim=2, direction=None, 
                 scale_parallel=1.0, scale_perpendicular=4.0):
        super().__init__()
        self.base_noise = base_noise_fn
        self.dim = dim
        self.scale_parallel = scale_parallel
        self.scale_perpendicular = scale_perpendicular
        
        # Set default direction if not provided
        if direction is None:
            if dim == 2:
                direction = torch.tensor([1.0, 0.0])
            else:
                direction = torch.tensor([1.0, 0.0, 0.0])
        else:
            direction = torch.tensor(direction, dtype=torch.float32)
        
        # Normalize direction
        direction = direction / torch.norm(direction)
        self.register_buffer('direction', direction)
        
        # Build transformation matrix
        self._build_transform()
    
    def _build_transform(self):
        """Build anisotropic transformation matrix"""
        if self.dim == 2:
            # 2D anisotropy matrix
            theta = torch.atan2(self.direction[1], self.direction[0])
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            
            # Rotation matrix
            R = torch.tensor([
                [cos_t, -sin_t],
                [sin_t, cos_t]
            ])
            
            # Scaling matrix (anisotropic)
            S = torch.diag(torch.tensor([self.scale_parallel, self.scale_perpendicular]))
            
            # Combined: M = R * S * R^T
            self.register_buffer('transform', R @ S @ R.T)
        else:
            # 3D anisotropy (simpler: just scale along direction)
            # Full 3D rotation is more complex
            S = torch.eye(3)
            # Scale along direction
            for i in range(3):
                S[i, i] = self.scale_perpendicular
            # Additional scale in direction
            S += (self.scale_parallel - self.scale_perpendicular) * \
                 torch.outer(self.direction, self.direction)
            self.register_buffer('transform', S)
    
    def forward(self, coords, frequency=1.0):
        """
        Generate anisotropic noise.
        
        Args:
            coords: Input coordinates
            frequency: Base frequency
        """
        # Apply anisotropic transformation
        # coords: (..., dim)
        # transform: (dim, dim)
        original_shape = coords.shape
        coords_flat = coords.reshape(-1, self.dim)
        
        # Matrix multiplication
        transformed = (self.transform @ coords_flat.T).T
        transformed = transformed.reshape(original_shape)
        
        # Evaluate base noise with transformed coordinates
        return self.base_noise(transformed, frequency)

class DirectionalFBM(nn.Module):
    """
    Directional fBm combining multiple oriented noise layers.
    """
    def __init__(self, dim=2, n_directions=4, base_octaves=4):
        super().__init__()
        self.dim = dim
        self.n_directions = n_directions
        
        # Create anisotropic noises in different directions
        self.noises = nn.ModuleList()
        for i in range(n_directions):
            angle = 2 * math.pi * i / n_directions
            if dim == 2:
                direction = [math.cos(angle), math.sin(angle)]
            else:
                # Random 3D direction for variety
                theta = 2 * math.pi * i / n_directions
                phi = math.pi * i / n_directions
                direction = [
                    math.sin(phi) * math.cos(theta),
                    math.sin(phi) * math.sin(theta),
                    math.cos(phi)
                ]
            
            # Create simple base noise
            base_noise = self._create_base_noise(dim)
            aniso = AnisotropicNoise(
                base_noise, dim=dim, direction=direction,
                scale_parallel=1.0, scale_perpendicular=3.0
            )
            self.noises.append(aniso)
    
    def _create_base_noise(self, dim):
        """Create a simple base noise function"""
        class SimpleNoise:
            def __call__(self, coords, freq):
                if dim == 2:
                    x, y = coords[..., 0] * freq, coords[..., 1] * freq
                    return torch.sin(x) * torch.cos(y)
                else:
                    x = coords[..., 0] * freq
                    y = coords[..., 1] * freq
                    z = coords[..., 2] * freq
                    return torch.sin(x) * torch.cos(y) * torch.sin(z)
        return SimpleNoise()
    
    def forward(self, coords, frequency=1.0):
        """Combine directional noises"""
        result = torch.zeros_like(coords[..., 0])
        
        for noise in self.noises:
            result += noise(coords, frequency)
        
        return result / self.n_directions

# Specific anisotropic pattern generators
class WoodGrainNoise(nn.Module):
    """Specialized wood grain pattern using anisotropic noise"""
    def __init__(self, ring_frequency=20.0, grain_strength=0.3):
        super().__init__()
        self.ring_freq = ring_frequency
        self.grain_strength = grain_strength
    
    def forward(self, coords):
        x, y = coords[..., 0], coords[..., 1]
        
        # Base ring pattern
        r = torch.sqrt(x*x + y*y)
        rings = torch.sin(r * self.ring_freq)
        
        # Add anisotropic grain (wobble)
        grain = torch.sin(y * 50) * self.grain_strength
        
        # Modulate rings with grain
        wobble_y = y + grain
        r_wobble = torch.sqrt(x*x + wobble_y*wobble_y)
        
        return torch.sin(r_wobble * self.ring_freq)

# Usage
# base_noise = PerlinNoise(dim=2)
# aniso = AnisotropicNoise(base_noise, direction=[1, 0.3], 
#                          scale_parallel=1, scale_perpendicular=5)
# directional = aniso(coords, frequency=2.0)
```

### Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| **Direction** | $\hat{d}$ | [1, 0] | Primary anisotropy direction |
| **Parallel Scale** | $s_{\parallel}$ | 1.0 | Scale along direction |
| **Perpendicular Scale** | $s_{\perp}$ | 4.0 | Scale perpendicular to direction |
| **Rotation** | $\theta$ | 0 | Rotation angle (2D) |
| **Frequency Ratio** | - | 1:4 | Ratio of frequencies by axis |

---

## Comparison Table

| Noise Type | Speed | Quality | Control | Best For |
|------------|-------|---------|---------|----------|
| **Perlin** | ★★★★☆ | ★★★☆☆ | ★★★☆☆ | General purpose, legacy code |
| **Simplex** | ★★★★★ | ★★★★☆ | ★★★☆☆ | Real-time, 4D+ dimensions |
| **Value** | ★★★★★ | ★★☆☆☆ | ★★☆☆☆ | Fast prototyping, blocky aesthetic |
| **Worley** | ★★★☆☆ | ★★★★☆ | ★★★★☆ | Cellular patterns, organic textures |
| **fBm** | ★★★☆☆ | ★★★★☆ | ★★★★☆ | Terrain, fractal patterns |
| **Curl** | ★★★☆☆ | ★★★★★ | ★★★☆☆ | Fluid flow, particle advection |
| **Wavelet** | ★★★☆☆ | ★★★★★ | ★★★★☆ | Anti-aliased rendering, film |
| **Sparse Conv** | ★★☆☆☆ | ★★★★☆ | ★★★★★ | Custom kernel shapes |
| **Gabor** | ★★☆☆☆ | ★★★★★ | ★★★★★ | Texture-by-example, orientation |
| **Anisotropic** | ★★★☆☆ | ★★★★☆ | ★★★★★ | Directional patterns, materials |

## GPU Optimization Tips

### For PyTorch Implementation:

1. **Use torch.jit.script**: Compile noise functions for faster execution
2. **Batch Processing**: Process multiple coordinates simultaneously
3. **Texture Lookup**: Precompute and store in 2D/3D textures for repeated access
4. **Mixed Precision**: Use `torch.float16` for coordinate calculations on Ampere+
5. **Kernel Fusion**: Combine multiple noise operations into single kernels

```python
# Example: JIT-compiled noise
@torch.jit.script
def fast_value_noise_2d(coords: torch.Tensor, 
                        values: torch.Tensor,
                        frequency: float) -> torch.Tensor:
    """JIT-compiled value noise for maximum speed"""
    coords = coords * frequency
    x = coords[..., 0]
    y = coords[..., 1]
    
    xi = x.floor().long()
    yi = y.floor().long()
    xf = x - x.floor()
    yf = y - y.floor()
    
    # Quintic fade
    u = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
    v = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
    
    # Simplified interpolation (omitted for brevity)
    return u * v  # Placeholder
```

## References

1. **Perlin, K. (1985)**. An Image Synthesizer. ACM SIGGRAPH.
2. **Perlin, K. (2002)**. Improving Noise. ACM SIGGRAPH.
3. **Worley, S. (1996)**. A Cellular Texture Basis Function. ACM SIGGRAPH.
4. **Bridson, R., Hourihan, J., Nordenstam, M. (2007)**. Curl-Noise for Procedural Fluid Flow. ACM SIGGRAPH.
5. **Cook, R., DeRose, T. (2005)**. Wavelet Noise. ACM SIGGRAPH.
6. **Lagae, A. et al. (2009)**. Procedural Noise using Sparse Gabor Convolution. ACM SIGGRAPH.
7. **Lewis, J.P. (1989)**. Algorithms for Solid Noise Synthesis. ACM SIGGRAPH.
8. **Ebert, D. et al. (2002)**. Texturing and Modeling: A Procedural Approach. Morgan Kaufmann.

---

*Document Version: 1.0*  
*Last Updated: 2026-02-12*  
*Author: Research Assistant*
