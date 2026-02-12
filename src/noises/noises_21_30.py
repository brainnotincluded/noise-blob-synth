"""
GPU-Accelerated Procedural Noise Functions (Noises 21-30)

This module implements 10 noise functions as PyTorch nn.Module classes:
21. GradientNoise - Perlin-style gradient noise with various interpolations
22. LatticeValueNoise - Value noise on a lattice grid
23. HashNoise - O(1) hash-based random access noise
24. WhiteNoise - Various white noise distributions
25. BlueNoise - Poisson disk / high-frequency noise
26. PinkNoise - 1/f spectral noise
27. GaussianNoise - Additive White Gaussian Noise (AWGN)
28. PoissonNoise - Photon counting noise
29. ImpulseNoise - Salt & pepper noise
30. PeriodicNoise - Seamlessly tileable noise

All functions support:
- GPU vectorized computation (CUDA)
- Time animation support
- Batched processing
- Configurable parameters
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Union, List


class GradientNoise(nn.Module):
    """
    GPU-accelerated Gradient Noise (Perlin-style) with multiple interpolation options.
    
    Generates smooth pseudo-random gradients at lattice points and interpolates between them.
    Supports time animation through 3D sampling (2D space + 1D time).
    
    Args:
        dim: Dimensionality (2 or 3)
        interpolation: Interpolation method ('linear', 'hermite', 'quintic')
        device: Computation device ('cuda' or 'cpu')
    """
    
    def __init__(self, dim: int = 2, interpolation: str = 'quintic', device: str = 'cuda'):
        super().__init__()
        self.dim = dim
        self.interpolation = interpolation
        self.device = device
        
        # Permutation table for gradient lookup (classic Perlin permutation)
        perm = torch.tensor([
            151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225,
            140, 36, 103, 30, 69, 142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148,
            247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32,
            57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
            74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122,
            60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54,
            65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169,
            200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64,
            52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212,
            207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213,
            119, 248, 152, 2, 44, 154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9,
            129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104,
            218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241,
            81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157,
            184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93,
            222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180
        ], dtype=torch.long, device=device)
        
        self.register_buffer('perm', torch.cat([perm, perm]))
        
        # Gradient vectors for 2D
        self.register_buffer('grad2d', torch.tensor([
            [1, 1], [-1, 1], [1, -1], [-1, -1],
            [1, 0], [-1, 0], [1, 0], [-1, 0],
            [0, 1], [0, -1], [0, 1], [0, -1]
        ], dtype=torch.float32, device=device))
        
        # Gradient vectors for 3D
        self.register_buffer('grad3d', torch.tensor([
            [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
            [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
            [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
            [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1]
        ], dtype=torch.float32, device=device))
    
    def _fade(self, t: torch.Tensor) -> torch.Tensor:
        """Interpolation function based on selected method."""
        if self.interpolation == 'linear':
            return t
        elif self.interpolation == 'hermite':
            return t * t * (3.0 - 2.0 * t)
        else:  # quintic (default)
            return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    
    def _hash(self, coords: torch.Tensor) -> torch.Tensor:
        """Hash coordinates to permutation table index."""
        return self.perm[coords & 255]
    
    def _grad2d_dot(self, hash_val: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute gradient dot product for 2D."""
        h = hash_val & 11
        gx = self.grad2d[h, 0]
        gy = self.grad2d[h, 1]
        return gx * x + gy * y
    
    def _grad3d_dot(self, hash_val: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Compute gradient dot product for 3D."""
        h = hash_val & 15
        gx = self.grad3d[h, 0]
        gy = self.grad3d[h, 1]
        gz = self.grad3d[h, 2]
        return gx * x + gy * y + gz * z
    
    def forward(self, coords: torch.Tensor, time: Optional[torch.Tensor] = None, 
                scale: float = 1.0) -> torch.Tensor:
        """
        Generate gradient noise at given coordinates.
        
        Args:
            coords: Tensor of shape (..., dim) with coordinates in [0, 1]
            time: Optional time parameter for animation, shape (..., 1) or scalar
            scale: Frequency scaling factor
            
        Returns:
            Noise values in range approximately [-1, 1]
        """
        # Add time as third dimension if provided
        if time is not None and self.dim == 2:
            # Expand coords to 3D with time
            if time.dim() == 0:
                time = time.unsqueeze(0)
            if time.shape[-1] != 1:
                time = time.unsqueeze(-1)
            coords = torch.cat([coords, time.expand(coords.shape[:-1] + (1,))], dim=-1)
            effective_dim = 3
        else:
            effective_dim = self.dim
        
        coords = coords * scale
        
        if effective_dim == 2:
            return self._noise_2d(coords)
        else:
            return self._noise_3d(coords)
    
    def _noise_2d(self, coords: torch.Tensor) -> torch.Tensor:
        """2D gradient noise implementation."""
        # Integer lattice coordinates
        Pi = coords.floor().long()
        Pf = coords - Pi.float()
        
        # Fade curves
        fade = self._fade(Pf)
        
        X = Pi[..., 0]
        Y = Pi[..., 1]
        
        # Hash the four corners
        AA = self._hash(X) + Y
        AB = AA + 1
        BA = self._hash(X + 1) + Y
        BB = BA + 1
        
        AAA = self._hash(AA)
        ABA = self._hash(AB)
        BAA = self._hash(BA)
        BBA = self._hash(BB)
        
        x = Pf[..., 0]
        y = Pf[..., 1]
        
        # Gradients at corners
        n00 = self._grad2d_dot(AAA, x, y)
        n01 = self._grad2d_dot(ABA, x, y - 1)
        n10 = self._grad2d_dot(BAA, x - 1, y)
        n11 = self._grad2d_dot(BBA, x - 1, y - 1)
        
        # Interpolate
        n0 = n00 + fade[..., 0] * (n10 - n00)
        n1 = n01 + fade[..., 0] * (n11 - n01)
        
        return n0 + fade[..., 1] * (n1 - n0)
    
    def _noise_3d(self, coords: torch.Tensor) -> torch.Tensor:
        """3D gradient noise implementation."""
        Pi = coords.floor().long()
        Pf = coords - Pi.float()
        fade = self._fade(Pf)
        
        X = Pi[..., 0]
        Y = Pi[..., 1]
        Z = Pi[..., 2]
        
        # Hash 8 corners
        A = self._hash(X) + Y
        AA = self._hash(A) + Z
        AB = AA + 1
        B = self._hash(X + 1) + Y
        BA = self._hash(B) + Z
        BB = BA + 1
        
        x, y, z = Pf[..., 0], Pf[..., 1], Pf[..., 2]
        
        # Gradients at 8 corners
        n000 = self._grad3d_dot(self._hash(AA), x, y, z)
        n001 = self._grad3d_dot(self._hash(AB), x, y, z - 1)
        n010 = self._grad3d_dot(self._hash(AA + 1), x, y - 1, z)
        n011 = self._grad3d_dot(self._hash(AB + 1), x, y - 1, z - 1)
        n100 = self._grad3d_dot(self._hash(BA), x - 1, y, z)
        n101 = self._grad3d_dot(self._hash(BB), x - 1, y, z - 1)
        n110 = self._grad3d_dot(self._hash(BA + 1), x - 1, y - 1, z)
        n111 = self._grad3d_dot(self._hash(BB + 1), x - 1, y - 1, z - 1)
        
        # Trilinear interpolation
        n00 = n000 + fade[..., 0] * (n100 - n000)
        n01 = n001 + fade[..., 0] * (n101 - n001)
        n10 = n010 + fade[..., 0] * (n110 - n010)
        n11 = n011 + fade[..., 0] * (n111 - n011)
        
        n0 = n00 + fade[..., 1] * (n10 - n00)
        n1 = n01 + fade[..., 1] * (n11 - n01)
        
        return n0 + fade[..., 2] * (n1 - n0)
    
    def fractal(self, coords: torch.Tensor, time: Optional[torch.Tensor] = None,
                scale: float = 1.0, octaves: int = 4, persistence: float = 0.5,
                lacunarity: float = 2.0) -> torch.Tensor:
        """
        Generate fractal Brownian motion using gradient noise.
        
        Args:
            coords: Spatial coordinates (..., dim)
            time: Optional time for animation
            scale: Base frequency
            octaves: Number of frequency layers
            persistence: Amplitude decay per octave
            lacunarity: Frequency multiplier per octave
            
        Returns:
            Fractal noise values
        """
        result = torch.zeros(coords.shape[:-1], device=self.device)
        amplitude = 1.0
        frequency = scale
        
        for _ in range(octaves):
            result += amplitude * self.forward(coords, time, frequency)
            amplitude *= persistence
            frequency *= lacunarity
        
        # Normalize
        max_amp = sum(persistence ** i for i in range(octaves))
        return result / max_amp


class LatticeValueNoise(nn.Module):
    """
    Lattice Value Noise - random values at grid points with interpolation.
    Simpler than gradient noise but with distinct visual characteristics.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
        
        # Permutation table for value lookup
        perm = torch.randperm(256, device=device)
        self.register_buffer('perm', perm.repeat(2))
    
    def _hash22(self, p: torch.Tensor) -> torch.Tensor:
        """2D hash function returning float in [0, 1]."""
        p = p.long() & 255
        return self.perm[self.perm[p[..., 0]] + p[..., 1]] / 255.0
    
    def _hash33(self, p: torch.Tensor) -> torch.Tensor:
        """3D hash function returning float in [0, 1]."""
        p = p.long() & 255
        return self.perm[self.perm[self.perm[p[..., 0]] + p[..., 1]] + p[..., 2]] / 255.0
    
    def _smoothstep(self, t: torch.Tensor) -> torch.Tensor:
        """Standard smoothstep interpolation."""
        return t * t * (3.0 - 2.0 * t)
    
    def _smootherstep(self, t: torch.Tensor) -> torch.Tensor:
        """Ken Perlin's smootherstep."""
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    
    def forward(self, coords: torch.Tensor, time: Optional[torch.Tensor] = None,
                scale: float = 4.0, interpolation: str = 'smooth') -> torch.Tensor:
        """
        Generate lattice value noise.
        
        Args:
            coords: (..., 2) or (..., 3) coordinates in [0, 1]
            time: Optional time for animation (appended as extra dimension)
            scale: Grid frequency
            interpolation: 'linear', 'smooth', or 'smoother'
            
        Returns:
            Noise values in [0, 1]
        """
        # Add time as extra dimension if provided
        if time is not None:
            if time.dim() == 0:
                time = time.unsqueeze(0)
            time_expanded = time.expand(coords.shape[:-1] + (1,))
            coords = torch.cat([coords, time_expanded], dim=-1)
        
        coords = coords * scale
        
        if coords.shape[-1] == 2:
            return self._noise_2d(coords, interpolation)
        else:
            return self._noise_3d(coords, interpolation)
    
    def _noise_2d(self, coords: torch.Tensor, interpolation: str) -> torch.Tensor:
        """2D value noise."""
        i = coords.floor()
        f = coords - i
        
        if interpolation == 'linear':
            u = f
        elif interpolation == 'smooth':
            u = self._smoothstep(f)
        else:
            u = self._smootherstep(f)
        
        i00 = i.long()
        i10 = i00 + torch.tensor([1, 0], device=self.device)
        i01 = i00 + torch.tensor([0, 1], device=self.device)
        i11 = i00 + torch.tensor([1, 1], device=self.device)
        
        v00 = self._hash22(i00)
        v10 = self._hash22(i10)
        v01 = self._hash22(i01)
        v11 = self._hash22(i11)
        
        v0 = v00 + u[..., 0] * (v10 - v00)
        v1 = v01 + u[..., 0] * (v11 - v01)
        
        return v0 + u[..., 1] * (v1 - v0)
    
    def _noise_3d(self, coords: torch.Tensor, interpolation: str) -> torch.Tensor:
        """3D value noise."""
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
        
        values = [self._hash33(c) for c in corners]
        c000, c100, c010, c110, c001, c101, c011, c111 = values
        
        c00 = c000 + u[..., 0] * (c100 - c000)
        c10 = c010 + u[..., 0] * (c110 - c010)
        c01 = c001 + u[..., 0] * (c101 - c001)
        c11 = c011 + u[..., 0] * (c111 - c011)
        
        c0 = c00 + u[..., 1] * (c10 - c00)
        c1 = c01 + u[..., 1] * (c11 - c01)
        
        return c0 + u[..., 2] * (c1 - c0)
    
    def fractal(self, coords: torch.Tensor, time: Optional[torch.Tensor] = None,
                scale: float = 4.0, octaves: int = 4, persistence: float = 0.5,
                lacunarity: float = 2.0, interpolation: str = 'smooth') -> torch.Tensor:
        """Generate fractal (FBM) value noise."""
        result = torch.zeros(coords.shape[:-1], device=self.device)
        amplitude = 1.0
        frequency = scale
        
        for _ in range(octaves):
            result += amplitude * self.forward(coords, time, frequency, interpolation)
            amplitude *= persistence
            frequency *= lacunarity
        
        max_val = sum(persistence ** i for i in range(octaves))
        return result / max_val


class HashNoise(nn.Module):
    """
    O(1) hash-based noise with various hash functions.
    Provides true random access without interpolation or gradients.
    
    Args:
        device: Computation device
        hash_type: Hash function type ('sin', 'pcg', 'tea', 'integer')
    """
    
    def __init__(self, device: str = 'cuda', hash_type: str = 'pcg'):
        super().__init__()
        self.device = device
        self.hash_type = hash_type
    
    def _hash_sin_2d(self, p: torch.Tensor) -> torch.Tensor:
        """Sine-based hash - classic GLSL approach."""
        c = torch.tensor([12.9898, 78.233], device=self.device)
        dp = (p * c).sum(dim=-1)
        return (torch.sin(dp) * 43758.5453).frac()
    
    def _hash_sin_3d(self, p: torch.Tensor) -> torch.Tensor:
        """Sine-based 3D hash."""
        c = torch.tensor([12.9898, 78.233, 37.719], device=self.device)
        dp = (p * c).sum(dim=-1)
        return (torch.sin(dp) * 43758.5453).frac()
    
    def _hash_pcg_2d(self, p: torch.Tensor) -> torch.Tensor:
        """PCG hash variant for better distribution."""
        p = p.long()
        state = p[..., 0] * 747796405 + p[..., 1] * 668265263
        state = (state * 747796405 + 2891336453) & 0xFFFFFFFF
        state = ((state ^ (state >> 16)) * 0x45d9f3b) & 0xFFFFFFFF
        state = ((state ^ (state >> 16)) * 0x45d9f3b) & 0xFFFFFFFF
        state = state ^ (state >> 16)
        return state.float() / 4294967295.0
    
    def _hash_tea_2d(self, p: torch.Tensor, n: int = 4) -> torch.Tensor:
        """Tiny Encryption Algorithm hash."""
        p = p.long()
        v0 = p[..., 0]
        v1 = p[..., 1]
        s0 = torch.zeros_like(v0)
        
        for _ in range(n):
            s0 += 0x9e3779b9
            v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4)
            v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761e)
        
        return ((v0 ^ v1) & 0x7FFFFFFF).float() / 2147483647.0
    
    def _hash_integer_2d(self, p: torch.Tensor) -> torch.Tensor:
        """Pure integer hash for discrete coordinates."""
        p = p.long()
        n = p[..., 0] * 374761393 + p[..., 1] * 668265263
        n = (n ^ (n >> 13)) * 1274126177
        return ((n ^ (n >> 16)) & 0x7FFFFFFF).float() / 2147483647.0
    
    def forward(self, shape: Tuple[int, ...], time: Optional[torch.Tensor] = None,
                seed: int = 0, scale: float = 1.0) -> torch.Tensor:
        """
        Generate hash noise for given shape.
        
        Args:
            shape: Output shape (H, W) or (B, H, W) or (B, C, H, W)
            time: Optional time offset for animation
            seed: Random seed offset
            scale: Coordinate scaling before hashing
            
        Returns:
            Hash noise values in [0, 1]
        """
        # Create integer coordinate grid
        dims = len(shape)
        grids = []
        
        for i, s in enumerate(shape):
            idx = torch.arange(s, device=self.device)
            if i == 0 and dims <= 3:
                idx = idx + seed
            grids.append(idx)
        
        mesh = torch.meshgrid(*grids, indexing='ij')
        coords = torch.stack(mesh, dim=-1).float() * scale
        
        # Add time offset if provided
        if time is not None:
            coords[..., 0] = coords[..., 0] + time * 100
        
        # Apply hash based on dimensionality
        if coords.shape[-1] >= 2:
            if self.hash_type == 'sin':
                return self._hash_sin_2d(coords[..., :2])
            elif self.hash_type == 'pcg':
                return self._hash_pcg_2d(coords[..., :2])
            elif self.hash_type == 'tea':
                return self._hash_tea_2d(coords[..., :2])
            else:
                return self._hash_integer_2d(coords[..., :2])
        
        return coords[..., 0] * 0
    
    def generate_continuous(self, coords: torch.Tensor, 
                           time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate hash noise at continuous coordinates.
        Uses quantization for hash lookup.
        
        Args:
            coords: (..., D) continuous coordinates
            time: Optional time for animation
            
        Returns:
            Hash values at quantized positions
        """
        if time is not None:
            time_expanded = time.expand(coords.shape[:-1] + (1,)) * 100
            coords = torch.cat([coords, time_expanded], dim=-1)
        
        quantized = (coords * 1000).long()
        
        if coords.shape[-1] >= 2:
            if self.hash_type == 'sin':
                return self._hash_sin_2d(quantized[..., :2].float())
            elif self.hash_type == 'pcg':
                return self._hash_pcg_2d(quantized[..., :2])
            elif self.hash_type == 'tea':
                return self._hash_tea_2d(quantized[..., :2])
            else:
                return self._hash_integer_2d(quantized[..., :2])
        
        return coords[..., 0] * 0


class WhiteNoise(nn.Module):
    """
    White noise generation with multiple distributions.
    Statistical white noise has equal power at all frequencies.
    
    Args:
        device: Computation device
        generator: Optional torch.Generator for reproducibility
    """
    
    def __init__(self, device: str = 'cuda', generator: Optional[torch.Generator] = None):
        super().__init__()
        self.device = device
        self.generator = generator
    
    def uniform(self, shape: Tuple[int, ...], low: float = 0.0, high: float = 1.0,
                time: Optional[torch.Tensor] = None, seed: Optional[int] = None) -> torch.Tensor:
        """Uniform white noise."""
        gen = self._get_generator(seed, time)
        noise = torch.rand(shape, device=self.device, generator=gen)
        return noise * (high - low) + low
    
    def gaussian(self, shape: Tuple[int, ...], mean: float = 0.0, std: float = 1.0,
                 time: Optional[torch.Tensor] = None, seed: Optional[int] = None) -> torch.Tensor:
        """Gaussian (normal) white noise."""
        gen = self._get_generator(seed, time)
        noise = torch.randn(shape, device=self.device, generator=gen)
        return noise * std + mean
    
    def binary(self, shape: Tuple[int, ...], p: float = 0.5,
               time: Optional[torch.Tensor] = None, seed: Optional[int] = None) -> torch.Tensor:
        """Binary white noise (Bernoulli distribution)."""
        gen = self._get_generator(seed, time)
        return (torch.rand(shape, device=self.device, generator=gen) < p).float()
    
    def laplacian(self, shape: Tuple[int, ...], mean: float = 0.0, scale: float = 1.0,
                  time: Optional[torch.Tensor] = None, seed: Optional[int] = None) -> torch.Tensor:
        """Laplacian white noise (sharper peak than Gaussian)."""
        u = self.uniform(shape, seed=seed) - 0.5
        if time is not None:
            u = u + time * 0.1
        return mean - scale * torch.sign(u) * torch.log(1 - 2 * torch.abs(u))
    
    def exponential(self, shape: Tuple[int, ...], scale: float = 1.0,
                    time: Optional[torch.Tensor] = None, seed: Optional[int] = None) -> torch.Tensor:
        """Exponential white noise."""
        gen = self._get_generator(seed, time)
        u = torch.rand(shape, device=self.device, generator=gen).clamp_min(0.0001)
        return -scale * torch.log(u)
    
    def salt_and_pepper(self, shape: Tuple[int, ...], amount: float = 0.05,
                        salt_vs_pepper: float = 0.5, time: Optional[torch.Tensor] = None,
                        seed: Optional[int] = None) -> torch.Tensor:
        """Salt and pepper noise (impulse noise variant)."""
        gen = self._get_generator(seed, time)
        mask = torch.rand(shape, device=self.device, generator=gen)
        salt_mask = torch.rand(shape, device=self.device, generator=gen) < salt_vs_pepper
        
        result = torch.ones(shape, device=self.device) * 0.5
        result = torch.where(mask < amount * salt_vs_pepper, torch.ones_like(result), result)
        result = torch.where((mask >= amount * salt_vs_pepper) & (mask < amount),
                            torch.zeros_like(result), result)
        return result
    
    def _get_generator(self, seed: Optional[int], time: Optional[torch.Tensor]) -> Optional[torch.Generator]:
        """Get generator with optional seed and time offset."""
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            if time is not None:
                # Advance generator based on time for animation
                for _ in range(int(time.item() * 10) % 100):
                    gen.manual_seed(gen.initial_seed() + 1)
            return gen
        return self.generator
    
    def forward(self, shape: Tuple[int, ...], distribution: str = 'gaussian',
                time: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        """
        Generate white noise with specified distribution.
        
        Args:
            shape: Output tensor shape
            distribution: 'uniform', 'gaussian', 'binary', 'laplacian', 'exponential', 'salt_and_pepper'
            time: Optional time for animated noise
            **kwargs: Distribution-specific parameters
            
        Returns:
            White noise tensor
        """
        if distribution == 'uniform':
            return self.uniform(shape, time=time, **kwargs)
        elif distribution == 'binary':
            return self.binary(shape, time=time, **kwargs)
        elif distribution == 'laplacian':
            return self.laplacian(shape, time=time, **kwargs)
        elif distribution == 'exponential':
            return self.exponential(shape, time=time, **kwargs)
        elif distribution == 'salt_and_pepper':
            return self.salt_and_pepper(shape, time=time, **kwargs)
        else:  # gaussian (default)
            return self.gaussian(shape, time=time, **kwargs)


class BlueNoise(nn.Module):
    """
    Blue noise generation using FFT-based spectral shaping and dart throwing.
    Blue noise has high-frequency bias with minimal low-frequency content.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
    
    def forward(self, shape: Tuple[int, int], time: Optional[torch.Tensor] = None,
                method: str = 'fft', iterations: int = 50, 
                num_points: Optional[int] = None) -> torch.Tensor:
        """
        Generate blue noise.
        
        Args:
            shape: (H, W) output shape
            time: Optional time for animation (modulates phase)
            method: 'fft' or 'dart'
            iterations: Refinement iterations for FFT method
            num_points: Number of points for dart throwing method
            
        Returns:
            Blue noise texture
        """
        if method == 'fft':
            return self._generate_fft_based(shape, time, iterations)
        else:
            return self._generate_dart_throwing(shape, time, num_points)
    
    def _generate_fft_based(self, shape: Tuple[int, int], 
                           time: Optional[torch.Tensor] = None,
                           iterations: int = 50) -> torch.Tensor:
        """Generate blue noise using FFT-based spectral shaping."""
        H, W = shape
        
        # Seed based on time for animation
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        noise = torch.randn(H, W, device=self.device)
        
        # Frequency coordinates
        fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1)
        fx = torch.fft.fftfreq(W, device=self.device).view(1, -1)
        freq_mag = torch.sqrt(fy**2 + fx**2)
        
        # Blue noise filter (proportional to frequency)
        blue_filter = torch.sqrt(freq_mag + 1e-8)
        
        for _ in range(iterations):
            noise_fft = torch.fft.fft2(noise)
            filtered_fft = noise_fft * blue_filter
            noise = torch.fft.ifft2(filtered_fft).real
            
            # Rank and remap to uniform distribution
            flat = noise.flatten()
            ranks = torch.argsort(torch.argsort(flat))
            noise = (ranks.float() / (H * W - 1)).reshape(H, W)
            
            # Add small amount of new white noise for diversity
            noise = noise + 0.01 * torch.randn(H, W, device=self.device)
        
        return noise
    
    def _generate_dart_throwing(self, shape: Tuple[int, int],
                               time: Optional[torch.Tensor] = None,
                               num_points: Optional[int] = None,
                               max_attempts: int = 1000) -> torch.Tensor:
        """Generate blue noise point distribution using dart throwing."""
        H, W = shape
        
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        if num_points is None:
            num_points = (H * W) // 16
        
        min_distance = math.sqrt(H * W / num_points) * 0.5
        min_dist_sq = min_distance ** 2
        
        mask = torch.zeros(H, W, device=self.device)
        points = []
        
        for _ in range(num_points):
            best_point = None
            best_min_dist = 0
            
            for _ in range(max_attempts):
                y = torch.randint(0, H, (1,), device=self.device).item()
                x = torch.randint(0, W, (1,), device=self.device).item()
                
                if mask[y, x] > 0:
                    continue
                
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
    
    def generate_tiled(self, tile_size: int = 64, num_tiles: int = 8,
                       time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Generate tileable blue noise texture."""
        tiles = []
        for i in range(num_tiles):
            t = time + i * 0.1 if time is not None else None
            tile = self._generate_fft_based((tile_size, tile_size), t, iterations=30)
            tiles.append(tile)
        
        result = torch.stack(tiles).mean(dim=0)
        
        # Blend edges for perfect tiling
        blend_size = tile_size // 8
        for i in range(blend_size):
            alpha = i / blend_size
            result[:, i] = result[:, i] * (1 - alpha) + result[:, -blend_size + i] * alpha
            result[:, -blend_size + i] = result[:, -blend_size + i] * (1 - alpha) + result[:, i] * alpha
            result[i, :] = result[i, :] * (1 - alpha) + result[-blend_size + i, :] * alpha
            result[-blend_size + i, :] = result[-blend_size + i, :] * (1 - alpha) + result[i, :] * alpha
        
        return result


class PinkNoise(nn.Module):
    """
    Pink Noise (1/f noise) generation with power spectral density inversely 
    proportional to frequency. Natural-looking fractal noise.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
    
    def forward(self, shape: Tuple[int, ...], time: Optional[torch.Tensor] = None,
                alpha: float = 1.0, seed: Optional[int] = None) -> torch.Tensor:
        """
        Generate pink noise using FFT-based spectral shaping.
        
        Args:
            shape: (H, W) or (H, W, D) output shape
            time: Optional time for animation
            alpha: Spectral exponent (1.0 = pink, 2.0 = brown, 0.0 = white)
            seed: Random seed
            
        Returns:
            Pink noise tensor
        """
        if seed is not None:
            torch.manual_seed(seed)
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        if len(shape) == 2:
            return self._generate_2d(shape, alpha)
        elif len(shape) == 3:
            return self._generate_3d(shape, alpha)
        else:
            raise ValueError("Shape must be 2D or 3D")
    
    def _generate_2d(self, shape: Tuple[int, int], alpha: float) -> torch.Tensor:
        """Generate 2D pink noise."""
        H, W = shape
        white = torch.randn(H, W, device=self.device)
        white_fft = torch.fft.fft2(white)
        
        fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1)
        fx = torch.fft.fftfreq(W, device=self.device).view(1, -1)
        freq_mag = torch.sqrt(fy**2 + fx**2)
        
        filter_mask = 1.0 / (freq_mag ** (alpha / 2) + 1e-8)
        filter_mask[0, 0] = 0
        
        pink_fft = white_fft * filter_mask
        pink = torch.fft.ifft2(pink_fft).real
        
        return (pink - pink.mean()) / (pink.std() + 1e-8)
    
    def _generate_3d(self, shape: Tuple[int, int, int], alpha: float) -> torch.Tensor:
        """Generate 3D pink noise."""
        H, W, D = shape
        white = torch.randn(H, W, D, device=self.device)
        white_fft = torch.fft.fftn(white)
        
        fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1, 1)
        fx = torch.fft.fftfreq(W, device=self.device).view(1, -1, 1)
        fz = torch.fft.fftfreq(D, device=self.device).view(1, 1, -1)
        freq_mag = torch.sqrt(fy**2 + fx**2 + fz**2)
        
        filter_mask = 1.0 / (freq_mag ** (alpha / 2) + 1e-8)
        filter_mask[0, 0, 0] = 0
        
        pink_fft = white_fft * filter_mask
        pink = torch.fft.ifftn(pink_fft).real
        
        return (pink - pink.mean()) / (pink.std() + 1e-8)
    
    def generate_fbm(self, shape: Tuple[int, int], time: Optional[torch.Tensor] = None,
                     octaves: int = 8, persistence: float = 0.5,
                     lacunarity: float = 2.0) -> torch.Tensor:
        """
        Generate pink noise using Fractal Brownian Motion.
        
        Args:
            shape: (H, W) output shape
            time: Optional time for animation
            octaves: Number of frequency octaves
            persistence: Amplitude scaling (0.5 = 1/f)
            lacunarity: Frequency scaling
        """
        H, W = shape
        result = torch.zeros(H, W, device=self.device)
        amplitude = 1.0
        frequency = 1.0
        
        for i in range(octaves):
            if time is not None:
                t = time + i * 0.1
                torch.manual_seed(int(t.item() * 1000) % 2**31)
            
            y = torch.linspace(0, 1, H, device=self.device) * frequency
            x = torch.linspace(0, 1, W, device=self.device) * frequency
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            
            noise = (torch.sin(yy * 12.9898 + xx * 78.233) * 43758.5453).frac()
            result += amplitude * noise
            
            amplitude *= persistence
            frequency *= lacunarity
        
        max_amplitude = sum(persistence ** i for i in range(octaves))
        return result / max_amplitude
    
    def generate_colored(self, shape: Tuple[int, int], color: str = 'pink',
                         time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Generate noise with specific color characteristics."""
        color_alphas = {
            'white': 0.0,
            'pink': 1.0,
            'brown': 2.0,
            'blue': -1.0,
        }
        alpha = color_alphas.get(color, 1.0)
        return self.forward(shape, time=time, alpha=alpha)


class GaussianNoise(nn.Module):
    """
    Gaussian Noise (AWGN) with various correlation structures.
    Models additive white and colored Gaussian noise.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
    
    def forward(self, shape: Tuple[int, ...], time: Optional[torch.Tensor] = None,
                mean: float = 0.0, std: float = 1.0, correlation: str = 'white',
                seed: Optional[int] = None, **kwargs) -> torch.Tensor:
        """
        Generate Gaussian noise.
        
        Args:
            shape: Output tensor shape
            time: Optional time for animation
            mean: Distribution mean
            std: Standard deviation
            correlation: 'white', 'colored', or 'anisotropic'
            seed: Random seed
            **kwargs: Additional parameters for correlation types
            
        Returns:
            Gaussian noise tensor
        """
        if seed is not None:
            torch.manual_seed(seed)
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        if correlation == 'white':
            return self._white(shape, mean, std)
        elif correlation == 'colored':
            return self._colored(shape, mean, std, **kwargs)
        elif correlation == 'anisotropic':
            return self._anisotropic(shape, mean, std, **kwargs)
        else:
            return self._white(shape, mean, std)
    
    def _white(self, shape: Tuple[int, ...], mean: float, std: float) -> torch.Tensor:
        """White Gaussian noise."""
        return torch.randn(shape, device=self.device) * std + mean
    
    def _colored(self, shape: Tuple[int, ...], mean: float, std: float,
                 correlation_length: float = 10.0) -> torch.Tensor:
        """Spatially correlated Gaussian noise."""
        if len(shape) == 2:
            H, W = shape
            B = 1
        else:
            B, H, W = shape[:3]
        
        white = torch.randn(B, 1, H, W, device=self.device)
        
        # Gaussian smoothing kernel
        kernel_size = int(correlation_length * 6) | 1
        sigma = correlation_length
        x = torch.arange(kernel_size, device=self.device).float() - kernel_size // 2
        kernel = torch.exp(-x**2 / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        
        kernel_h = kernel.view(1, 1, -1, 1)
        kernel_w = kernel.view(1, 1, 1, -1)
        
        smoothed = F.conv2d(white, kernel_h, padding=kernel_size//2)
        smoothed = F.conv2d(smoothed, kernel_w, padding=kernel_size//2)
        
        result = smoothed.squeeze(1)
        result = (result - result.mean()) / (result.std() + 1e-8)
        result = result * std + mean
        
        if len(shape) == 2:
            return result[0]
        return result.view(shape)
    
    def _anisotropic(self, shape: Tuple[int, int], mean: float, std: float,
                     angle: float = 0.0, scale_x: float = 1.0, 
                     scale_y: float = 10.0) -> torch.Tensor:
        """Anisotropic Gaussian noise with directional correlation."""
        H, W = shape
        white = torch.randn(H, W, device=self.device)
        white_fft = torch.fft.fft2(white)
        
        fy = torch.fft.fftfreq(H, device=self.device).view(-1, 1)
        fx = torch.fft.fftfreq(W, device=self.device).view(1, -1)
        
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        fx_rot = fx * cos_a - fy * sin_a
        fy_rot = fx * sin_a + fy * cos_a
        
        filter_mask = torch.exp(-(fx_rot**2 * scale_x + fy_rot**2 * scale_y))
        filtered_fft = white_fft * filter_mask
        result = torch.fft.ifft2(filtered_fft).real
        
        result = (result - result.mean()) / (result.std() + 1e-8)
        return result * std + mean
    
    def speckle(self, image: torch.Tensor, std: float = 0.1,
                time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate multiplicative (speckle) noise.
        Common in SAR/radar imagery.
        """
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        noise = torch.randn_like(image) * std + 1.0
        return image * noise


class PoissonNoise(nn.Module):
    """
    Poisson Noise for realistic photon counting simulation.
    Models discrete counting processes with variance equal to mean.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
    
    def forward(self, image: torch.Tensor, time: Optional[torch.Tensor] = None,
                photon_gain: float = 100.0, clip: bool = True) -> torch.Tensor:
        """
        Add Poisson noise to an image.
        
        Args:
            image: Input image tensor in [0, 1]
            time: Optional time for animation
            photon_gain: Expected photons per unit intensity
            clip: Clip output to [0, 1]
            
        Returns:
            Image with Poisson noise
        """
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        lambda_vals = image * photon_gain
        noisy_counts = self._poisson_sample(lambda_vals)
        noisy_image = noisy_counts / photon_gain
        
        if clip:
            noisy_image = torch.clamp(noisy_image, 0.0, 1.0)
        
        return noisy_image
    
    def _poisson_sample(self, lam: torch.Tensor) -> torch.Tensor:
        """
        Generate Poisson-distributed samples.
        Uses Gaussian approximation for large lambda.
        """
        small_mask = lam < 30.0
        large_mask = ~small_mask
        
        result = torch.zeros_like(lam)
        
        if small_mask.any():
            # Use PyTorch's Poisson sampling if available
            lam_small = lam[small_mask]
            if hasattr(torch.distributions, 'Poisson'):
                dist = torch.distributions.Poisson(lam_small)
                result[small_mask] = dist.sample()
            else:
                # Fallback: Normal approximation with continuity correction
                result[small_mask] = torch.round(
                    torch.randn_like(lam_small) * torch.sqrt(lam_small) + lam_small
                ).clamp(min=0.0)
        
        if large_mask.any():
            lam_large = lam[large_mask]
            samples_large = torch.randn_like(lam_large) * torch.sqrt(lam_large) + lam_large
            result[large_mask] = torch.round(samples_large).clamp(min=0.0)
        
        return result
    
    def generate_pure(self, shape: Tuple[int, ...], lam: float = 10.0,
                      time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Generate pure Poisson noise with constant rate."""
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        lam_tensor = torch.full(shape, lam, device=self.device)
        return self._poisson_sample(lam_tensor)
    
    def realistic_sensor(self, image: torch.Tensor, time: Optional[torch.Tensor] = None,
                         read_noise_std: float = 0.01, photon_gain: float = 100.0,
                         dark_current: float = 0.001) -> torch.Tensor:
        """
        Simulate realistic camera sensor noise.
        Combines photon shot noise, read noise, and dark current.
        """
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        signal = image * photon_gain + dark_current
        noisy_signal = self._poisson_sample(signal)
        read_noise = torch.randn_like(image) * read_noise_std
        total_electrons = noisy_signal + read_noise
        
        return torch.clamp(total_electrons / photon_gain, 0.0, 1.0)


class ImpulseNoise(nn.Module):
    """
    Impulse (Salt & Pepper) noise generation.
    Corrupts pixels with extreme values.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
    
    def forward(self, image: torch.Tensor, time: Optional[torch.Tensor] = None,
                amount: float = 0.05, salt_vs_pepper: float = 0.5,
                salt_value: float = 1.0, pepper_value: float = 0.0,
                mode: str = 'standard') -> torch.Tensor:
        """
        Add impulse noise to an image.
        
        Args:
            image: Input image tensor
            time: Optional time for animation (affects noise pattern)
            amount: Proportion of pixels to corrupt (0-1)
            salt_vs_pepper: Ratio of salt to total noise (0-1)
            salt_value: Value for salt pixels
            pepper_value: Value for pepper pixels
            mode: 'standard', 'random_value', or 'adaptive'
            
        Returns:
            Image with impulse noise
        """
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        if mode == 'random_value':
            return self._add_random_value(image, amount)
        elif mode == 'adaptive':
            return self._add_adaptive(image, amount, salt_vs_pepper)
        else:
            return self._add_standard(image, amount, salt_vs_pepper, 
                                     salt_value, pepper_value)
    
    def _add_standard(self, image: torch.Tensor, amount: float,
                      salt_vs_pepper: float, salt_value: float,
                      pepper_value: float) -> torch.Tensor:
        """Standard salt and pepper noise."""
        noise_mask = torch.rand_like(image)
        salt_mask = noise_mask < amount * salt_vs_pepper
        pepper_mask = (noise_mask >= amount * salt_vs_pepper) & (noise_mask < amount)
        
        noisy = image.clone()
        noisy = torch.where(salt_mask, torch.full_like(image, salt_value), noisy)
        noisy = torch.where(pepper_mask, torch.full_like(image, pepper_value), noisy)
        
        return noisy
    
    def _add_random_value(self, image: torch.Tensor, amount: float) -> torch.Tensor:
        """Random-value impulse noise."""
        mask = torch.rand_like(image) < amount
        random_values = torch.rand_like(image)
        return torch.where(mask, random_values, image)
    
    def _add_adaptive(self, image: torch.Tensor, base_amount: float,
                      salt_vs_pepper: float, edge_multiplier: float = 3.0) -> torch.Tensor:
        """Adaptive impulse noise with higher density at edges."""
        # Edge detection
        if len(image.shape) == 3:
            gray = image.mean(dim=0, keepdim=True)
        else:
            gray = image.unsqueeze(0)
        
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               device=self.device).float().view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               device=self.device).float().view(1, 1, 3, 3)
        
        gx = F.conv2d(gray.unsqueeze(0), sobel_x, padding=1)
        gy = F.conv2d(gray.unsqueeze(0), sobel_y, padding=1)
        edge_magnitude = torch.sqrt(gx**2 + gy**2).squeeze(0)
        
        if len(image.shape) == 3:
            edge_magnitude = edge_magnitude.repeat(image.shape[0], 1, 1)
        else:
            edge_magnitude = edge_magnitude.squeeze(0)
        
        edge_magnitude = edge_magnitude / (edge_magnitude.max() + 1e-8)
        prob_map = base_amount + edge_magnitude * base_amount * edge_multiplier
        prob_map = torch.clamp(prob_map, 0, 0.5)
        
        noise_mask = torch.rand_like(image) < prob_map
        salt_mask = noise_mask & (torch.rand_like(image) < salt_vs_pepper)
        pepper_mask = noise_mask & ~salt_mask
        
        noisy = image.clone()
        noisy = torch.where(salt_mask, torch.ones_like(image), noisy)
        noisy = torch.where(pepper_mask, torch.zeros_like(image), noisy)
        
        return noisy
    
    def add_burst(self, image: torch.Tensor, time: Optional[torch.Tensor] = None,
                  num_bursts: int = 5, burst_length: int = 20,
                  salt_vs_pepper: float = 0.5) -> torch.Tensor:
        """Add burst impulse noise (line patterns)."""
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        C = 1 if len(image.shape) == 2 else image.shape[0]
        H, W = image.shape[-2:]
        noisy = image.clone()
        
        for _ in range(num_bursts):
            horizontal = torch.rand(1, device=self.device) < 0.5
            value = 1.0 if torch.rand(1, device=self.device) < salt_vs_pepper else 0.0
            
            if horizontal:
                y = torch.randint(0, H, (1,), device=self.device).item()
                x_start = torch.randint(0, W - burst_length, (1,), device=self.device).item()
                if C == 1:
                    noisy[y, x_start:x_start+burst_length] = value
                else:
                    noisy[:, y, x_start:x_start+burst_length] = value
            else:
                x = torch.randint(0, W, (1,), device=self.device).item()
                y_start = torch.randint(0, H - burst_length, (1,), device=self.device).item()
                if C == 1:
                    noisy[y_start:y_start+burst_length, x] = value
                else:
                    noisy[:, y_start:y_start+burst_length, x] = value
        
        return noisy


class PeriodicNoise(nn.Module):
    """
    Seamlessly tileable (periodic) noise generation.
    Creates patterns that can be repeated without visible seams.
    
    Args:
        device: Computation device
    """
    
    def __init__(self, device: str = 'cuda'):
        super().__init__()
        self.device = device
        
        # Permutation table
        perm = torch.randperm(256, device=device)
        self.register_buffer('perm', perm.repeat(2))
    
    def forward(self, shape: Tuple[int, int], time: Optional[torch.Tensor] = None,
                scale: float = 4.0, method: str = 'gradient') -> torch.Tensor:
        """
        Generate tileable noise.
        
        Args:
            shape: (H, W) output shape
            time: Optional time for animation
            scale: Grid frequency
            method: 'value', 'gradient', or 'fourier'
            
        Returns:
            Tileable noise texture
        """
        if time is not None:
            torch.manual_seed(int(time.item() * 1000) % 2**31)
        
        if method == 'value':
            return self._generate_value(shape, scale)
        elif method == 'fourier':
            return self._generate_fourier(shape)
        else:
            return self._generate_gradient(shape, scale)
    
    def _generate_value(self, shape: Tuple[int, int], scale: float) -> torch.Tensor:
        """Generate tileable value noise."""
        H, W = shape
        scale_int = max(1, int(scale))
        
        y = torch.linspace(0, 1, H, device=self.device) * scale
        x = torch.linspace(0, 1, W, device=self.device) * scale
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        yi = yy.floor().long() % scale_int
        xi = xx.floor().long() % scale_int
        yf = yy - yy.floor()
        xf = xx - xx.floor()
        
        def hash2d(y_idx, x_idx):
            y_idx = y_idx & 255
            x_idx = x_idx & 255
            return self.perm[self.perm[y_idx] + x_idx] / 255.0
        
        v00 = hash2d(yi, xi)
        v01 = hash2d(yi, (xi + 1) % scale_int)
        v10 = hash2d((yi + 1) % scale_int, xi)
        v11 = hash2d((yi + 1) % scale_int, (xi + 1) % scale_int)
        
        u = yf * yf * (3 - 2 * yf)
        v = xf * xf * (3 - 2 * xf)
        
        result = v00 + u * (v10 - v00) + v * (v01 - v00 + u * (v11 - v01 - v10 + v00))
        return result
    
    def _generate_gradient(self, shape: Tuple[int, int], scale: float) -> torch.Tensor:
        """Generate tileable gradient (Perlin-style) noise."""
        H, W = shape
        scale_int = max(1, int(scale))
        perm_size = scale_int + 1
        
        # Create periodic permutation
        perm = torch.randperm(perm_size, device=self.device)
        perm = torch.cat([perm, perm])
        
        y = torch.linspace(0, 1, H, device=self.device) * scale
        x = torch.linspace(0, 1, W, device=self.device) * scale
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        yi = yy.floor().long()
        xi = xx.floor().long()
        yf = yy - yi.float()
        xf = xx - xi.float()
        
        u = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
        v = xf * xf * xf * (xf * (xf * 6 - 15) + 10)
        
        def grad(hash_val, x, y):
            h = hash_val & 3
            u_grad = torch.where(h < 2, x, y)
            v_grad = torch.where(h < 2, y, x)
            return torch.where((h & 1) == 0, u_grad, -u_grad) + \
                   torch.where((h & 2) == 0, v_grad, -v_grad)
        
        def get_hash(i, j):
            return perm[(perm[i % perm_size] + j) % perm_size]
        
        n00 = grad(get_hash(yi, xi), xf, yf)
        n01 = grad(get_hash(yi, xi + 1), xf - 1, yf)
        n10 = grad(get_hash(yi + 1, xi), xf, yf - 1)
        n11 = grad(get_hash(yi + 1, xi + 1), xf - 1, yf - 1)
        
        x1 = n00 + u * (n10 - n00)
        x2 = n01 + u * (n11 - n01)
        
        return x1 + v * (x2 - x1)
    
    def _generate_fourier(self, shape: Tuple[int, int], min_freq: int = 1,
                          max_freq: int = 8, amplitude_decay: float = 1.0) -> torch.Tensor:
        """Generate tileable noise using Fourier synthesis."""
        H, W = shape
        
        fft_shape = (H, W // 2 + 1)
        amplitudes = torch.randn(*fft_shape, device=self.device)
        phases = torch.randn(*fft_shape, device=self.device)
        
        fy = torch.arange(H, device=self.device).view(-1, 1)
        fx = torch.arange(W // 2 + 1, device=self.device).view(1, -1)
        
        fy_wrapped = torch.min(fy, H - fy)
        freq_mag = torch.sqrt(fy_wrapped.float()**2 + fx.float()**2)
        
        freq_mask = ((freq_mag >= min_freq) & (freq_mag <= max_freq)).float()
        amplitude_weights = 1.0 / (1.0 + freq_mag ** amplitude_decay)
        
        coefficients = (amplitudes + 1j * phases) * freq_mask * amplitude_weights
        result = torch.fft.irfft2(coefficients, s=(H, W))
        
        return (result - result.mean()) / (result.std() + 1e-8)
    
    def fractal(self, shape: Tuple[int, int], time: Optional[torch.Tensor] = None,
                method: str = 'gradient', octaves: int = 4,
                persistence: float = 0.5) -> torch.Tensor:
        """Generate fractal tileable texture."""
        result = torch.zeros(shape, device=self.device)
        amplitude = 1.0
        frequency = 1.0
        
        for i in range(octaves):
            if time is not None:
                t = time + i * 0.1
                torch.manual_seed(int(t.item() * 1000) % 2**31)
            
            if method == 'value':
                octave = self._generate_value(shape, frequency * 4)
            elif method == 'fourier':
                octave = self._generate_fourier(shape, int(frequency), int(frequency * 4))
            else:
                octave = self._generate_gradient(shape, frequency * 4)
            
            result += amplitude * octave
            amplitude *= persistence
            frequency *= 2
        
        max_amp = sum(persistence ** i for i in range(octaves))
        return result / max_amp


# Convenience functions for quick generation
def gradient_noise(shape: Tuple[int, ...], scale: float = 4.0, 
                   time: Optional[float] = None, device: str = 'cuda',
                   **kwargs) -> torch.Tensor:
    """Quick gradient noise generation."""
    if len(shape) == 2:
        H, W = shape
        B = 1
    else:
        B, H, W = shape
    
    y = torch.linspace(0, 1, H, device=device)
    x = torch.linspace(0, 1, W, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
    
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = GradientNoise(dim=2, device=device)
    return noise_gen(coords, time=t, scale=scale)


def value_noise(shape: Tuple[int, ...], scale: float = 4.0,
                time: Optional[float] = None, device: str = 'cuda',
                **kwargs) -> torch.Tensor:
    """Quick lattice value noise generation."""
    if len(shape) == 2:
        H, W = shape
        B = 1
    else:
        B, H, W = shape
    
    y = torch.linspace(0, 1, H, device=device)
    x = torch.linspace(0, 1, W, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([yy, xx], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)
    
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = LatticeValueNoise(device=device)
    return noise_gen(coords, time=t, scale=scale)


def white_noise(shape: Tuple[int, ...], distribution: str = 'gaussian',
                time: Optional[float] = None, device: str = 'cuda',
                **kwargs) -> torch.Tensor:
    """Quick white noise generation."""
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = WhiteNoise(device=device)
    return noise_gen(shape, distribution=distribution, time=t, **kwargs)


def pink_noise(shape: Tuple[int, int], alpha: float = 1.0,
               time: Optional[float] = None, device: str = 'cuda',
               **kwargs) -> torch.Tensor:
    """Quick pink noise generation."""
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = PinkNoise(device=device)
    return noise_gen(shape, time=t, alpha=alpha)


def blue_noise(shape: Tuple[int, int], method: str = 'fft',
               time: Optional[float] = None, device: str = 'cuda',
               **kwargs) -> torch.Tensor:
    """Quick blue noise generation."""
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = BlueNoise(device=device)
    return noise_gen(shape, time=t, method=method, **kwargs)


def gaussian_noise(shape: Tuple[int, ...], std: float = 1.0,
                   time: Optional[float] = None, device: str = 'cuda',
                   **kwargs) -> torch.Tensor:
    """Quick Gaussian noise generation."""
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = GaussianNoise(device=device)
    return noise_gen(shape, time=t, std=std, **kwargs)


def periodic_noise(shape: Tuple[int, int], scale: float = 4.0,
                   time: Optional[float] = None, device: str = 'cuda',
                   **kwargs) -> torch.Tensor:
    """Quick periodic noise generation."""
    t = torch.tensor(time, device=device) if time is not None else None
    noise_gen = PeriodicNoise(device=device)
    return noise_gen(shape, time=t, scale=scale, **kwargs)


# Export all classes and functions
__all__ = [
    'GradientNoise',
    'LatticeValueNoise',
    'HashNoise',
    'WhiteNoise',
    'BlueNoise',
    'PinkNoise',
    'GaussianNoise',
    'PoissonNoise',
    'ImpulseNoise',
    'PeriodicNoise',
    'gradient_noise',
    'value_noise',
    'white_noise',
    'pink_noise',
    'blue_noise',
    'gaussian_noise',
    'periodic_noise',
]
