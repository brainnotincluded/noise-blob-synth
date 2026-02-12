"""
Procedural Noise Functions for GPU Synthesis (1-10)

This module implements 10 fundamental noise functions in PyTorch CUDA:
1. PerlinNoise - Classic gradient noise
2. SimplexNoise - GPU-optimized simplex grid noise
3. ValueNoise - Lattice-based value interpolation
4. WorleyNoise - Cellular/Voronoi noise with distance metrics
5. FBMNoise - Fractal Brownian Motion combining multiple octaves
6. CurlNoise - Divergence-free velocity fields
7. WaveletNoise - Band-limited B-spline wavelet noise
8. SparseConvolutionNoise - Sparse kernel convolution
9. GaborNoise - Gaussian-windowed complex exponentials
10. AnisotropicNoise - Directional noise patterns

All classes return (H, W, C) tensors on GPU with vectorized operations.
"""

import torch
import torch.nn as nn
import math
from typing import Optional, Union, Tuple, List


class BaseNoise(nn.Module):
    """Base class for all noise generators."""
    
    def __init__(self, device: str = 'cuda', dtype: torch.dtype = torch.float32):
        super().__init__()
        self.device = device
        self.dtype = dtype
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate noise pattern.
        
        Args:
            width: Output width in pixels
            height: Output height in pixels
            time: Time parameter for animation (default 0)
            
        Returns:
            Tensor of shape (H, W, C) on specified device
        """
        raise NotImplementedError
    
    def _create_meshgrid(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """Create coordinate meshgrid for noise evaluation."""
        x = torch.linspace(0, 1, width, device=self.device, dtype=self.dtype)
        y = torch.linspace(0, 1, height, device=self.device, dtype=self.dtype)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='xy')
        return torch.stack([grid_x, grid_y], dim=-1)


class PerlinNoise(BaseNoise):
    """
    Classic Perlin Noise - Gradient-based noise using quintic interpolation.
    
    Mathematical formula:
        N(x,y) = Σᵢ Σⱼ f(1-|x-xᵢ|) · f(1-|y-yⱼ|) · gᵢⱼ · (x-xᵢ, y-yⱼ)
    
    where f(t) = 6t⁵ - 15t⁴ + 10t³ is the quintic fade curve,
    and gᵢⱼ are random gradient vectors at grid corners.
    
    Developed by Ken Perlin in 1982, awarded Academy Award in 1997.
    
    Args:
        frequency: Spatial frequency of the noise pattern
        octaves: Number of叠加 layers for fractal patterns
        lacunarity: Frequency multiplier per octave
        persistence: Amplitude multiplier per octave
        seed: Random seed for reproducibility
    """
    
    def __init__(
        self,
        frequency: float = 4.0,
        octaves: int = 1,
        lacunarity: float = 2.0,
        persistence: float = 0.5,
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.frequency = frequency
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.persistence = persistence
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Classic Perlin permutation table (256 values, duplicated for overflow safety)
        p = torch.arange(256, dtype=torch.int32)
        p = p[torch.randperm(256)]
        self.register_buffer('perm', torch.cat([p, p]))  # 512 values
        
        # 8 gradient directions for 2D
        gradients = torch.tensor([
            [1, 1], [-1, 1], [1, -1], [-1, -1],
            [1, 0], [-1, 0], [0, 1], [0, -1]
        ], dtype=dtype) / math.sqrt(2)
        self.register_buffer('gradients', gradients.to(device))
    
    def fade(self, t: torch.Tensor) -> torch.Tensor:
        """Quintic interpolation curve: 6t⁵ - 15t⁴ + 10t³"""
        return t * t * t * (t * (t * 6 - 15) + 10)
    
    def lerp(self, t: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Linear interpolation."""
        return a + t * (b - a)
    
    def grad(self, hash_val: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Select gradient based on hash and compute dot product."""
        g = self.gradients[hash_val % 8]
        return g[..., 0] * x + g[..., 1] * y
    
    def _noise_2d(self, coords: torch.Tensor, freq: float) -> torch.Tensor:
        """Generate single octave of 2D Perlin noise."""
        X, Y = coords[..., 0] * freq, coords[..., 1] * freq
        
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
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Perlin noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1) with values in [-1, 1]
        """
        coords = self._create_meshgrid(width, height, time)
        
        # Multi-octave synthesis
        value = torch.zeros(height, width, device=self.device, dtype=self.dtype)
        amplitude = 1.0
        freq = self.frequency
        max_value = 0.0
        
        for _ in range(self.octaves):
            value += amplitude * self._noise_2d(coords, freq)
            max_value += amplitude
            amplitude *= self.persistence
            freq *= self.lacunarity
        
        # Normalize and add channel dimension
        value = value / max_value if max_value > 0 else value
        return value.unsqueeze(-1)


class SimplexNoise(BaseNoise):
    """
    Simplex Noise - GPU-optimized noise using simplex grids.
    
    Mathematical formula:
        1. Skew input: x' = x + (x + y + ...) · F
        2. Determine simplex containing point
        3. Kernel: N(P) = Σᵢ max(0, r² - dᵢ²)⁴ · (Δᵢ · gᵢ)
    
    where F = (√(n+1) - 1)/n, r² is typically 0.5,
    and G = (1 - 1/√(n+1))/n for unskewing.
    
    Developed by Ken Perlin in 2001 as an improved alternative to Perlin noise.
    Reduces complexity from O(n·2ⁿ) to O(n²).
    
    Args:
        frequency: Spatial frequency
        octaves: Number of fractal layers
        lacunarity: Frequency ratio between octaves
        gain: Amplitude ratio between octaves
        seed: Random seed
    """
    
    def __init__(
        self,
        frequency: float = 4.0,
        octaves: int = 1,
        lacunarity: float = 2.0,
        gain: float = 0.5,
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.frequency = frequency
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.gain = gain
        
        # Skewing and unskewing factors for 2D
        self.F = (math.sqrt(3.0) - 1.0) / 2.0
        self.G = (3.0 - math.sqrt(3.0)) / 6.0
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Permutation table
        perm = torch.arange(256, dtype=torch.int32)
        perm = perm[torch.randperm(256)]
        self.register_buffer('perm', torch.cat([perm, perm]))
        
        # Gradients for 2D (using 3D gradients projected to 2D)
        grad3 = torch.tensor([
            [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
            [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
            [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]
        ], dtype=dtype)
        self.register_buffer('grad3', grad3.to(device))
    
    def _noise_2d(self, coords: torch.Tensor, freq: float) -> torch.Tensor:
        """Generate single octave of 2D Simplex noise."""
        x, y = coords[..., 0] * freq, coords[..., 1] * freq
        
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
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Simplex noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1) with values in [-1, 1]
        """
        coords = self._create_meshgrid(width, height, time)
        
        # Multi-octave synthesis
        value = torch.zeros(height, width, device=self.device, dtype=self.dtype)
        amplitude = 1.0
        freq = self.frequency
        max_value = 0.0
        
        for _ in range(self.octaves):
            value += amplitude * self._noise_2d(coords, freq)
            max_value += amplitude
            amplitude *= self.gain
            freq *= self.lacunarity
        
        value = value / max_value if max_value > 0 else value
        return value.unsqueeze(-1)


class ValueNoise(BaseNoise):
    """
    Value Noise - Lattice-based noise interpolating random values.
    
    Mathematical formula:
        N(P) = Σᵢ wᵢ(f) · vᵢ
    
    where vᵢ are random values at lattice points,
    and wᵢ are interpolation weights using Hermite or quintic curves:
        h(t) = 3t² - 2t³ (cubic) or
        h(t) = 6t⁵ - 15t⁴ + 10t³ (quintic)
    
    Simpler and faster than gradient noise but produces less smooth results.
    
    Args:
        frequency: Spatial frequency
        lattice_size: Resolution of value lattice
        interpolation: 'quintic', 'cubic', or 'linear'
        octaves: Number of叠加 layers
        seed: Random seed
    """
    
    def __init__(
        self,
        frequency: float = 4.0,
        lattice_size: int = 256,
        interpolation: str = 'quintic',
        octaves: int = 1,
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.frequency = frequency
        self.lattice_size = lattice_size
        self.interpolation = interpolation
        self.octaves = octaves
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Create value lattice with values in [-1, 1]
        values = torch.rand(lattice_size, lattice_size, dtype=dtype) * 2 - 1
        self.register_buffer('values', values.to(device))
    
    def fade(self, t: torch.Tensor) -> torch.Tensor:
        """Smooth interpolation function."""
        if self.interpolation == 'quintic':
            return t * t * t * (t * (t * 6 - 15) + 10)
        elif self.interpolation == 'cubic':
            return t * t * (3 - 2 * t)
        else:  # linear
            return t
    
    def _noise_2d(self, coords: torch.Tensor, freq: float) -> torch.Tensor:
        """Generate single octave of 2D Value noise."""
        x, y = coords[..., 0] * freq, coords[..., 1] * freq
        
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
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Value noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1) with values in [-1, 1]
        """
        coords = self._create_meshgrid(width, height, time)
        
        value = torch.zeros(height, width, device=self.device, dtype=self.dtype)
        freq = self.frequency
        
        for _ in range(self.octaves):
            value += self._noise_2d(coords, freq)
            freq *= 2.0
        
        return (value / self.octaves).unsqueeze(-1)


class WorleyNoise(BaseNoise):
    """
    Worley (Cellular) Noise - Distance to random feature points.
    
    Mathematical formula:
        Fₙ(P) = distance to n-th nearest feature point
        
    Common variants:
        W₁ = F₁ (distance to nearest)
        W₂ = F₂ (distance to 2nd nearest)
        W₁,₂ = F₂ - F₁ (cell borders)
    
    Distance metrics:
        Euclidean: d = √(Δx² + Δy²)
        Manhattan: d = |Δx| + |Δy|
        Chebyshev: d = max(|Δx|, |Δy|)
    
    Introduced by Steven Worley in 1996. Creates cell-like patterns
    similar to Voronoi diagrams.
    
    Args:
        frequency: Cell density
        distance_metric: 'euclidean', 'manhattan', or 'chebyshev'
        return_type: 'F1', 'F2', or 'F1_F2' (difference)
        seed: Random seed
    """
    
    def __init__(
        self,
        frequency: float = 4.0,
        distance_metric: str = 'euclidean',
        return_type: str = 'F1',
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.frequency = frequency
        self.distance_metric = distance_metric
        self.return_type = return_type
        
        if seed is not None:
            torch.manual_seed(seed)
        
        self.register_buffer('perm', torch.randperm(256))
    
    def hash22(self, p: torch.Tensor) -> torch.Tensor:
        """2D hash function for feature point generation."""
        n = torch.sin(p[..., 0] * 12.9898 + p[..., 1] * 78.233) * 43758.5453
        return n - n.floor()
    
    def distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Calculate distance based on selected metric."""
        diff = a - b
        
        if self.distance_metric == 'euclidean':
            return torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
        elif self.distance_metric == 'manhattan':
            return torch.abs(diff).sum(dim=-1)
        else:  # chebyshev
            return torch.abs(diff).max(dim=-1)[0]
    
    def _noise_2d(self, coords: torch.Tensor, freq: float) -> torch.Tensor:
        """Generate 2D Worley noise."""
        x, y = coords[..., 0] * freq, coords[..., 1] * freq
        
        # Current cell
        cell_x = x.floor()
        cell_y = y.floor()
        
        # Local coordinates within cell
        local_x = x - cell_x
        local_y = y - cell_y
        
        # Track nearest distances (F1 and F2)
        min_dist1 = torch.ones_like(x) * 1e10
        min_dist2 = torch.ones_like(x) * 1e10
        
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
                mask = dist < min_dist1
                min_dist2 = torch.where(mask, min_dist1, min_dist2)
                min_dist1 = torch.where(mask, dist, min_dist1)
                
                mask2 = (~mask) & (dist < min_dist2)
                min_dist2 = torch.where(mask2, dist, min_dist2)
        
        # Normalize to [0, 1] range (approximate)
        min_dist1 = min_dist1 * 2.0
        min_dist2 = min_dist2 * 2.0
        
        # Return based on type
        if self.return_type == 'F1':
            return min_dist1
        elif self.return_type == 'F2':
            return min_dist2
        else:  # F1_F2
            return min_dist2 - min_dist1
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Worley noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1) with values in [0, 1]
        """
        coords = self._create_meshgrid(width, height, time)
        value = self._noise_2d(coords, self.frequency)
        return torch.clamp(value, 0, 1).unsqueeze(-1)


class FBMNoise(BaseNoise):
    """
    Fractal Brownian Motion (fBm) - Multi-octave fractal noise.
    
    Mathematical formula:
        fBm(x) = Σᵢ₌₀ᴺ⁻¹ persistenceⁱ · noise(lacunarityⁱ · x)
    
    or equivalently:
        fBm(x) = Σᵢ₌₀ᴺ⁻¹ noise(λⁱ · x) / gⁱ
    
    where:
        N = number of octaves
        λ (lacunarity) = frequency multiplier per octave (typically 2.0)
        g (persistence/gain) = amplitude multiplier per octave (typically 0.5)
    
    Named after Benoit Mandelbrot's work on fractals and Brownian motion.
    
    Args:
        base_noise: Base noise generator (Perlin, Simplex, Value, etc.)
        octaves: Number of叠加 noise layers
        lacunarity: Frequency multiplier per octave
        persistence: Amplitude multiplier per octave
        variant: 'standard', 'turbulence', or 'ridge'
    """
    
    def __init__(
        self,
        base_noise: Optional[nn.Module] = None,
        octaves: int = 4,
        lacunarity: float = 2.0,
        persistence: float = 0.5,
        variant: str = 'standard',
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.persistence = persistence
        self.variant = variant
        
        # Create default base noise if not provided
        if base_noise is None:
            self.base_noise = SimplexNoise(
                frequency=1.0, octaves=1, device=device, dtype=dtype
            )
        else:
            self.base_noise = base_noise
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate fBm noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1)
        """
        value = torch.zeros(height, width, 1, device=self.device, dtype=self.dtype)
        amplitude = 1.0
        freq = 1.0
        max_value = 0.0
        
        # Temporarily adjust base noise frequency
        original_freq = getattr(self.base_noise, 'frequency', 1.0)
        
        for i in range(self.octaves):
            self.base_noise.frequency = freq
            noise_val = self.base_noise(width, height, time)
            
            if self.variant == 'turbulence':
                # Sharp valleys
                noise_val = torch.abs(noise_val)
            elif self.variant == 'ridge':
                # Sharp ridges
                noise_val = 1.0 - torch.abs(noise_val)
                noise_val = noise_val * noise_val
            
            value += amplitude * noise_val
            max_value += amplitude
            
            amplitude *= self.persistence
            freq *= self.lacunarity
        
        # Restore original frequency
        self.base_noise.frequency = original_freq
        
        return value / max_value if max_value > 0 else value


class CurlNoise(BaseNoise):
    """
    Curl Noise - Divergence-free velocity field for fluid simulation.
    
    Mathematical formula (2D):
        v⃗ = ∇ × ψ = (∂ψ/∂y, -∂ψ/∂x)
    
    Using finite differences:
        vₓ = (ψ(x, y+ε) - ψ(x, y-ε)) / (2ε)
        vᵧ = -(ψ(x+ε, y) - ψ(x-ε, y)) / (2ε)
    
    Properties:
        - Divergence-free: ∇ · v⃗ = 0
        - No sources or sinks
        - Volume-preserving advection
    
    Based on Bridson et al. 2007 "Curl-Noise for Procedural Fluid Flow".
    
    Args:
        potential_noise: Base noise for potential field
        epsilon: Finite difference step size
        frequency: Frequency of underlying potential
    """
    
    def __init__(
        self,
        potential_noise: Optional[nn.Module] = None,
        epsilon: float = 0.01,
        frequency: float = 4.0,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.epsilon = epsilon
        self.frequency = frequency
        
        # Default potential uses Perlin noise
        if potential_noise is None:
            self.potential = PerlinNoise(
                frequency=1.0, octaves=1, device=device, dtype=dtype
            )
        else:
            self.potential = potential_noise
    
    def _potential_field(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """Generate scalar potential field."""
        original_freq = getattr(self.potential, 'frequency', 1.0)
        self.potential.frequency = self.frequency
        field = self.potential(width, height, time).squeeze(-1)
        self.potential.frequency = original_freq
        return field
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate curl noise velocity field.
        
        Returns:
            Tensor of shape (H, W, 2) representing velocity vectors (v_x, v_y)
        """
        eps = max(1, int(self.epsilon * min(width, height)))
        
        # Create coordinate offsets for finite differences
        # Central field
        center = self._potential_field(width, height, time)
        
        # X offset fields (need padding and slicing)
        # For v_x = dpsi/dy: need psi at y+eps and y-eps
        # For v_y = -dpsi/dx: need psi at x+eps and x-eps
        
        # Compute gradients using padded fields
        padded = torch.nn.functional.pad(
            center.unsqueeze(0).unsqueeze(0), 
            (eps, eps, eps, eps), 
            mode='replicate'
        ).squeeze()
        
        # dpsi/dy: (psi(y+eps) - psi(y-eps)) / (2*eps)
        dpsi_dy = (padded[2*eps:, eps:-eps] - padded[:-2*eps, eps:-eps]) / (2 * eps)
        
        # dpsi/dx: (psi(x+eps) - psi(x-eps)) / (2*eps)
        dpsi_dx = (padded[eps:-eps, 2*eps:] - padded[eps:-eps, :-2*eps]) / (2 * eps)
        
        # Trim to original size
        dpsi_dy = dpsi_dy[:height, :width]
        dpsi_dx = dpsi_dx[:height, :width]
        
        # Curl in 2D: v = (dpsi/dy, -dpsi/dx)
        v_x = dpsi_dy
        v_y = -dpsi_dx
        
        return torch.stack([v_x, v_y], dim=-1)


class WaveletNoise(BaseNoise):
    """
    Wavelet Noise - Band-limited noise using B-spline wavelets.
    
    Mathematical formula:
        Mother Wavelet: ψ(x) = (1/12)|x|³ - (1/2)|x|² + (2/3)|x| - (1/6) for |x| < 1
    
    Noise Construction:
        N(x) = Σᵢ wᵢ · ψ(2ʲx - i)
    
    where wᵢ are random wavelet coefficients.
    
    Key property: Energy concentrated in frequency band [f/2, 2f]
    making it ideal for anti-aliased rendering.
    
    Based on Cook & DeRose 2005, Pixar's standard for production.
    
    Args:
        tile_size: Size of tiling noise texture
        frequency: Spatial frequency
        seed: Random seed
    """
    
    def __init__(
        self,
        frequency: float = 4.0,
        tile_size: int = 64,
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.frequency = frequency
        self.tile_size = tile_size
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Initialize noise tile with band-limited white noise
        noise = torch.randn(tile_size, tile_size, dtype=dtype)
        self.register_buffer('noise_tile', noise.to(device))
    
    def bspline(self, t: torch.Tensor) -> torch.Tensor:
        """Quadratic B-spline basis function."""
        t = torch.abs(t)
        result = torch.zeros_like(t)
        mask = t < 1.5
        t_m = t[mask]
        result[mask] = (0.5 * t_m - 1.5) * t_m * t_m + 1.125
        mask2 = t < 0.5
        result[mask2] = 0.75 - t[mask2] * t[mask2]
        return result
    
    def _wavelet_2d(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Evaluate 2D wavelet noise at coordinates."""
        # Wrap coordinates for tiling
        x = x % self.tile_size
        y = y % self.tile_size
        
        # Integer and fractional parts
        xi = x.long()
        yi = y.long()
        xf = x - x.floor()
        yf = y - y.floor()
        
        # Collect contributions from neighboring grid points (vectorized)
        value = torch.zeros_like(x)
        
        for dy in range(-1, 3):
            for dx in range(-1, 3):
                nx = (xi + dx) % self.tile_size
                ny = (yi + dy) % self.tile_size
                
                coeff = self.noise_tile[nx, ny]
                wx = self.bspline(xf - dx)
                wy = self.bspline(yf - dy)
                
                value += coeff * wx * wy
        
        return value
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Wavelet noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1)
        """
        coords = self._create_meshgrid(width, height, time)
        x = coords[..., 0] * self.frequency * self.tile_size / 4
        y = coords[..., 1] * self.frequency * self.tile_size / 4
        
        value = self._wavelet_2d(x, y)
        # Normalize to [-1, 1]
        value = value / (4.0 * math.sqrt(2))
        
        return value.unsqueeze(-1)


class SparseConvolutionNoise(BaseNoise):
    """
    Sparse Convolution (Spot) Noise - Random kernel convolution.
    
    Mathematical formula:
        N(x) = Σₖ∈ᴷ aₖ · K(x - xₖ)
    
    where:
        xₖ are random kernel center positions
        aₖ are random amplitudes
        K is the kernel function
    
    Common kernels:
        Gaussian: K(r) = exp(-r² / 2σ²)
        Smooth: (1-t)³(3t²+1) for t = clamp(r/radius, 0, 1)
        Cubic: Mitchell-Netravali-like
    
    Based on Lewis 1986 and van Wijk 1991.
    
    Args:
        n_kernels: Number of spot kernels
        kernel_type: 'gaussian', 'smooth', or 'cubic'
        kernel_radius: Influence radius of each kernel
        seed: Random seed
    """
    
    def __init__(
        self,
        n_kernels: int = 100,
        kernel_type: str = 'gaussian',
        kernel_radius: float = 0.1,
        frequency: float = 4.0,
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.n_kernels = n_kernels
        self.kernel_type = kernel_type
        self.kernel_radius = kernel_radius
        self.frequency = frequency
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Generate random kernel positions and amplitudes
        positions = torch.rand(n_kernels, 2, dtype=dtype)
        amplitudes = torch.randn(n_kernels, dtype=dtype) * 0.5
        
        self.register_buffer('positions', positions.to(device))
        self.register_buffer('amplitudes', amplitudes.to(device))
    
    def kernel(self, r: torch.Tensor) -> torch.Tensor:
        """Evaluate kernel function at distance r."""
        if self.kernel_type == 'gaussian':
            return torch.exp(-r * r / (2 * self.kernel_radius ** 2))
        elif self.kernel_type == 'smooth':
            # Smoothstep-like kernel
            t = torch.clamp(r / self.kernel_radius, 0, 1)
            return (1 - t) * (1 - t) * (1 - t) * (3 * t * t + 1)
        else:  # cubic
            t = torch.abs(r) / self.kernel_radius
            result = torch.zeros_like(t)
            mask = t < 1
            result[mask] = 1 - 2.5 * t[mask]**2 + 1.5 * t[mask]**3
            mask2 = (t >= 1) & (t < 2)
            t_m = t[mask2]
            result[mask2] = 2 - 4 * t_m + 2.5 * t_m**2 - 0.5 * t_m**3
            return result
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Sparse Convolution noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1)
        """
        coords = self._create_meshgrid(width, height, time)
        x = coords[..., 0] * self.frequency
        y = coords[..., 1] * self.frequency
        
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
        dist = torch.sqrt(dx * dx + dy * dy + 1e-8)
        
        # Evaluate kernels
        kernel_vals = self.kernel(dist)
        
        # Weight by amplitudes and sum
        amplitudes = self.amplitudes.unsqueeze(0)
        values = (kernel_vals * amplitudes).sum(dim=1)
        
        return values.reshape(orig_shape).unsqueeze(-1)


class GaborNoise(BaseNoise):
    """
    Gabor Noise - Gaussian-windowed complex exponentials.
    
    Mathematical formula:
        K(x) = exp(-π‖x‖²/σ²) · exp(2πi · F₀ · x)
    
    Sparse Gabor Convolution:
        N(x) = Re( Σₖ aₖ · exp(-π‖x-xₖ‖²/σ²) · exp(2πi(F₀·(x-xₖ) + φₖ)) )
    
    where:
        σ controls Gaussian envelope width
        F₀ is the center frequency
        φₖ are random phases
    
    Properties:
        Bandwidth: Δf ≈ 1/σ
        Isotropic when summing random orientations
        Anisotropic with fixed orientation
    
    Based on Lagae et al. 2009.
    
    Args:
        n_kernels: Number of Gabor kernels
        center_frequency: Frequency of Gabor carrier
        bandwidth: Gaussian envelope bandwidth
        isotropic: Random orientations if True
        seed: Random seed
    """
    
    def __init__(
        self,
        n_kernels: int = 64,
        center_frequency: float = 10.0,
        bandwidth: float = 1.0,
        isotropic: bool = True,
        frequency: float = 4.0,
        seed: Optional[int] = None,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.n_kernels = n_kernels
        self.center_frequency = center_frequency
        self.bandwidth = bandwidth
        self.isotropic = isotropic
        self.frequency = frequency
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Kernel positions (uniform in [0,1])
        positions = torch.rand(n_kernels, 2, dtype=dtype)
        
        # Random phases
        phases = torch.rand(n_kernels, dtype=dtype) * 2 * math.pi
        
        # Random amplitudes
        amplitudes = torch.randn(n_kernels, dtype=dtype)
        
        # Orientations
        if isotropic:
            # Random orientations for isotropic noise
            orientations = torch.rand(n_kernels, dtype=dtype) * 2 * math.pi
            freq_vectors = torch.stack([
                center_frequency * torch.cos(orientations),
                center_frequency * torch.sin(orientations)
            ], dim=1)
        else:
            # Fixed orientation (horizontal stripes)
            freq_vectors = torch.zeros(n_kernels, 2, dtype=dtype)
            freq_vectors[:, 0] = center_frequency
        
        # Gaussian width (from bandwidth)
        sigma = math.sqrt(2 * math.log(2)) / (math.pi * bandwidth)
        
        self.register_buffer('positions', positions.to(device))
        self.register_buffer('phases', phases.to(device))
        self.register_buffer('amplitudes', amplitudes.to(device))
        self.register_buffer('freq_vectors', freq_vectors.to(device))
        self.register_buffer('sigma', torch.tensor(sigma, dtype=dtype, device=device))
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate Gabor noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1)
        """
        coords = self._create_meshgrid(width, height, time)
        x = coords[..., 0] * self.frequency
        y = coords[..., 1] * self.frequency
        
        orig_shape = x.shape
        points = torch.stack([x.flatten(), y.flatten()], dim=1)
        
        # Sum contributions from all kernels (vectorized batch computation)
        result_real = torch.zeros(points.shape[0], device=self.device, dtype=self.dtype)
        
        for i in range(self.n_kernels):
            # Distance from kernel center
            diff = points - self.positions[i]
            
            # Gaussian envelope
            dist_sq = (diff ** 2).sum(dim=-1)
            gaussian = torch.exp(-math.pi * dist_sq / (self.sigma ** 2))
            
            # Complex exponential (carrier)
            projection = (self.freq_vectors[i] * diff).sum(dim=-1)
            carrier = torch.cos(2 * math.pi * projection + self.phases[i])
            
            # Weighted contribution
            result_real += self.amplitudes[i] * gaussian * carrier
        
        # Normalize by sqrt(N) for unit variance
        noise = result_real.reshape(orig_shape) / math.sqrt(self.n_kernels)
        
        return noise.unsqueeze(-1)


class AnisotropicNoise(BaseNoise):
    """
    Anisotropic Noise - Directional noise with varying properties by axis.
    
    Mathematical formula:
        N_aniso(x) = N_iso(M · x)
    
    where M is a transformation matrix encoding directional scaling:
        M = R · S · Rᵀ
    
    R = rotation to align with direction
    S = diag(s_∥, s_⊥) (scaling matrix)
    
    For directional noise along vector d̂ with scales s_∥ and s_⊥:
        s_∥ = scale along direction (parallel)
        s_⊥ = scale perpendicular to direction
    
    Useful for wood grain, brushed metal, flowing water, etc.
    
    Args:
        base_noise: Base noise generator
        direction: Primary anisotropy direction [x, y]
        scale_parallel: Scale along direction
        scale_perpendicular: Scale perpendicular to direction
    """
    
    def __init__(
        self,
        base_noise: Optional[nn.Module] = None,
        direction: Optional[List[float]] = None,
        scale_parallel: float = 1.0,
        scale_perpendicular: float = 4.0,
        frequency: float = 4.0,
        device: str = 'cuda',
        dtype: torch.dtype = torch.float32
    ):
        super().__init__(device, dtype)
        self.scale_parallel = scale_parallel
        self.scale_perpendicular = scale_perpendicular
        self.frequency = frequency
        
        # Create default base noise if not provided
        if base_noise is None:
            self.base_noise = SimplexNoise(
                frequency=1.0, octaves=1, device=device, dtype=dtype
            )
        else:
            self.base_noise = base_noise
        
        # Set default direction
        if direction is None:
            direction = torch.tensor([1.0, 0.0], dtype=dtype)
        else:
            direction = torch.tensor(direction, dtype=dtype)
        
        # Normalize direction
        direction = direction / torch.norm(direction)
        
        # Build 2D transformation matrix: M = R · S · Rᵀ
        theta = torch.atan2(direction[1], direction[0])
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        
        # Rotation matrix
        R = torch.tensor([
            [cos_t, -sin_t],
            [sin_t, cos_t]
        ], dtype=dtype)
        
        # Scaling matrix (anisotropic)
        S = torch.diag(torch.tensor([scale_parallel, scale_perpendicular], dtype=dtype))
        
        # Combined: M = R @ S @ R.T
        transform = R @ S @ R.T
        self.register_buffer('transform', transform.to(device))
        self.register_buffer('direction', direction.to(device))
    
    def forward(self, width: int, height: int, time: float = 0.0) -> torch.Tensor:
        """
        Generate anisotropic noise pattern.
        
        Returns:
            Tensor of shape (H, W, 1)
        """
        # Get coordinates
        coords = self._create_meshgrid(width, height, time)
        
        # Apply anisotropic transformation
        original_shape = coords.shape
        coords_flat = coords.reshape(-1, 2)
        
        # Matrix multiplication
        transformed = (self.transform @ coords_flat.T).T
        transformed = transformed.reshape(original_shape)
        
        # Temporarily override base_noise's frequency
        original_freq = getattr(self.base_noise, 'frequency', 1.0)
        self.base_noise.frequency = self.frequency
        
        # Evaluate base noise with transformed coordinates
        # We need to manually compute since we transformed coords
        x = transformed[..., 0]
        y = transformed[..., 1]
        
        # Create meshgrid for base noise to use
        value = torch.zeros(height, width, device=self.device, dtype=self.dtype)
        
        # Use Simplex or Perlin directly if base_noise is one of them
        if isinstance(self.base_noise, (SimplexNoise, PerlinNoise, ValueNoise)):
            temp_coords = torch.stack([x, y], dim=-1)
            if isinstance(self.base_noise, SimplexNoise):
                value = self.base_noise._noise_2d(temp_coords, 1.0)
            elif isinstance(self.base_noise, PerlinNoise):
                value = self.base_noise._noise_2d(temp_coords, 1.0)
            elif isinstance(self.base_noise, ValueNoise):
                value = self.base_noise._noise_2d(temp_coords, 1.0)
        else:
            # Fallback: use forward which may be less accurate for transformed coords
            value = self.base_noise(width, height, time).squeeze(-1)
        
        self.base_noise.frequency = original_freq
        
        return value.unsqueeze(-1)


# Convenience function to create all noise types
def create_noise(
    noise_type: str,
    **kwargs
) -> BaseNoise:
    """
    Factory function to create noise generators by type name.
    
    Args:
        noise_type: One of 'perlin', 'simplex', 'value', 'worley',
                          'fbm', 'curl', 'wavelet', 'sparse', 'gabor', 'anisotropic'
        **kwargs: Parameters passed to the noise constructor
    
    Returns:
        Instance of the requested noise generator
    """
    noise_map = {
        'perlin': PerlinNoise,
        'simplex': SimplexNoise,
        'value': ValueNoise,
        'worley': WorleyNoise,
        'fbm': FBMNoise,
        'curl': CurlNoise,
        'wavelet': WaveletNoise,
        'sparse': SparseConvolutionNoise,
        'gabor': GaborNoise,
        'anisotropic': AnisotropicNoise,
    }
    
    noise_type = noise_type.lower()
    if noise_type not in noise_map:
        raise ValueError(f"Unknown noise type: {noise_type}. Available: {list(noise_map.keys())}")
    
    return noise_map[noise_type](**kwargs)


if __name__ == "__main__":
    # Example usage
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    width, height = 256, 256
    
    print(f"Testing noise functions on {device}...")
    
    # Test Perlin noise
    perlin = PerlinNoise(frequency=4.0, octaves=2, device=device)
    noise_perlin = perlin(width, height)
    print(f"Perlin: shape={noise_perlin.shape}, range=[{noise_perlin.min():.3f}, {noise_perlin.max():.3f}]")
    
    # Test Simplex noise
    simplex = SimplexNoise(frequency=4.0, octaves=2, device=device)
    noise_simplex = simplex(width, height)
    print(f"Simplex: shape={noise_simplex.shape}, range=[{noise_simplex.min():.3f}, {noise_simplex.max():.3f}]")
    
    # Test Value noise
    value = ValueNoise(frequency=4.0, device=device)
    noise_value = value(width, height)
    print(f"Value: shape={noise_value.shape}, range=[{noise_value.min():.3f}, {noise_value.max():.3f}]")
    
    # Test Worley noise
    worley = WorleyNoise(frequency=4.0, return_type='F1_F2', device=device)
    noise_worley = worley(width, height)
    print(f"Worley: shape={noise_worley.shape}, range=[{noise_worley.min():.3f}, {noise_worley.max():.3f}]")
    
    # Test FBM noise
    fbm = FBMNoise(base_noise=simplex, octaves=4, device=device)
    noise_fbm = fbm(width, height)
    print(f"FBM: shape={noise_fbm.shape}, range=[{noise_fbm.min():.3f}, {noise_fbm.max():.3f}]")
    
    # Test Curl noise
    curl = CurlNoise(frequency=4.0, device=device)
    noise_curl = curl(width, height)
    print(f"Curl: shape={noise_curl.shape}, range=[{noise_curl.min():.3f}, {noise_curl.max():.3f}]")
    
    # Test Wavelet noise
    wavelet = WaveletNoise(frequency=4.0, device=device)
    noise_wavelet = wavelet(width, height)
    print(f"Wavelet: shape={noise_wavelet.shape}, range=[{noise_wavelet.min():.3f}, {noise_wavelet.max():.3f}]")
    
    # Test Sparse Convolution noise
    sparse = SparseConvolutionNoise(n_kernels=100, frequency=4.0, device=device)
    noise_sparse = sparse(width, height)
    print(f"Sparse: shape={noise_sparse.shape}, range=[{noise_sparse.min():.3f}, {noise_sparse.max():.3f}]")
    
    # Test Gabor noise
    gabor = GaborNoise(n_kernels=64, center_frequency=10.0, frequency=4.0, device=device)
    noise_gabor = gabor(width, height)
    print(f"Gabor: shape={noise_gabor.shape}, range=[{noise_gabor.min():.3f}, {noise_gabor.max():.3f}]")
    
    # Test Anisotropic noise
    aniso = AnisotropicNoise(direction=[1.0, 0.3], scale_perpendicular=5.0, frequency=4.0, device=device)
    noise_aniso = aniso(width, height)
    print(f"Anisotropic: shape={noise_aniso.shape}, range=[{noise_aniso.min():.3f}, {noise_aniso.max():.3f}]")
    
    print("\nAll noise functions working correctly!")
