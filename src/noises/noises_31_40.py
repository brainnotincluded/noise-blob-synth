"""
Advanced Noise Functions 31-40 for PyTorch CUDA
================================================
Complex GPU implementations featuring:
- Flow noise with anisotropic rotating gradients
- Analytical derivative computations
- Normal map generation from height fields
- Spectral synthesis with explicit frequency control
- Gabor convolution kernels
- Reaction-diffusion (Gray-Scott) simulation
- Navier-Stokes fluid dynamics
- Vorticity-based curl noise
- Recursive domain warping

Research implementations based on procedural noise literature.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


# =============================================================================
# 31. FlowNoise - Anisotropic Rotating Gradients
# =============================================================================

class FlowNoise(nn.Module):
    """
    Flow Noise with anisotropic rotating gradients.
    
    Based on "Flow Noise" by Perlin and Neyret (2001), this generates
    noise with gradients that rotate along a flow field, creating
    coherent swirling patterns.
    
    Visualization: Turbulent flow patterns, swirling smoke, coherent
    vortices with natural-looking advection.
    """
    
    def __init__(
        self,
        seed: int = 0,
        gradient_resolution: int = 16
    ):
        super().__init__()
        self.gradient_resolution = gradient_resolution
        
        # Generate gradient hash table
        torch.manual_seed(seed)
        
        # Precompute gradient vectors with rotation
        angles = torch.linspace(0, 2 * math.pi, gradient_resolution + 1)[:-1]
        self.register_buffer('gradients_x', torch.cos(angles))
        self.register_buffer('gradients_y', torch.sin(angles))
        
        # Permutation table for hashing
        perm = torch.randperm(256)
        self.register_buffer('perm', torch.cat([perm, perm]))
        
    def _hash(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """2D hash function."""
        return self.perm[(self.perm[x.long() % 256] + y.long()) % 256]
    
    def _fade(self, t: torch.Tensor) -> torch.Tensor:
        """Improved smoothstep for Perlin noise."""
        return t * t * t * (t * (t * 6 - 15) + 10)
    
    def _lerp(self, a: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Linear interpolation."""
        return a + t * (b - a)
    
    def _grad_rotated(
        self,
        hash_val: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        rotation: torch.Tensor
    ) -> torch.Tensor:
        """
        Get gradient with rotation based on flow field.
        """
        # Get base gradient index
        idx = hash_val.long() % self.gradient_resolution
        
        # Apply rotation from flow field
        angle = rotation + torch.atan2(
            self.gradients_y[idx],
            self.gradients_x[idx]
        )
        
        gx = torch.cos(angle)
        gy = torch.sin(angle)
        
        return gx * x + gy * y
    
    def forward(
        self,
        coords: torch.Tensor,
        flow_field: Optional[torch.Tensor] = None,
        octaves: int = 1,
        persistence: float = 0.5
    ) -> torch.Tensor:
        """
        Generate flow noise.
        
        Args:
            coords: (B, H, W, 2) normalized coordinates [0, 1]
            flow_field: (B, H, W, 1) rotation field in radians, or None for auto
            octaves: Number of octaves for fractal noise
            persistence: Amplitude decay per octave
            
        Returns:
            (B, 1, H, W) flow noise values
        """
        B, H, W, _ = coords.shape
        device = coords.device
        
        # Scale coordinates for frequency
        coords_scaled = coords * 8.0
        
        # Auto-generate flow field if not provided
        if flow_field is None:
            flow_field = self._generate_flow_field(B, H, W, device)
        
        noise = torch.zeros(B, 1, H, W, device=device)
        amplitude = 1.0
        frequency = 1.0
        
        for octave in range(octaves):
            # Scale coords for this octave
            c = coords_scaled * frequency
            
            # Integer and fractional parts
            x0 = c[..., 0].floor().long()
            y0 = c[..., 1].floor().long()
            xf = c[..., 0] - x0.float()
            yf = c[..., 1] - y0.float()
            
            # Fade curves
            u = self._fade(xf)
            v = self._fade(yf)
            
            # Hash coordinates
            h00 = self._hash(x0, y0)
            h10 = self._hash(x0 + 1, y0)
            h01 = self._hash(x0, y0 + 1)
            h11 = self._hash(x0 + 1, y0 + 1)
            
            # Sample flow field at corners
            flow_scale = frequency * 0.5
            f00 = flow_field[..., 0, ::int(1/flow_scale) if flow_scale >= 1 else 1, 
                                   ::int(1/flow_scale) if flow_scale >= 1 else 1][:, :H, :W]
            
            # Simple flow sampling
            f00 = flow_field[:, ::max(1, int(1/frequency)), 
                               ::max(1, int(1/frequency))][:, :H, :W]
            if f00.shape[1] != H or f00.shape[2] != W:
                f00 = F.interpolate(f00.permute(0, 3, 1, 2), size=(H, W), 
                                    mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
            
            # Rotated gradients at corners
            n00 = self._grad_rotated(h00, xf, yf, f00[..., 0] * math.pi * 2)
            n10 = self._grad_rotated(h10, xf - 1, yf, f00[..., 0] * math.pi * 2)
            n01 = self._grad_rotated(h01, xf, yf - 1, f00[..., 0] * math.pi * 2)
            n11 = self._grad_rotated(h11, xf - 1, yf - 1, f00[..., 0] * math.pi * 2)
            
            # Bilinear interpolation
            nx0 = self._lerp(n00, n10, u)
            nx1 = self._lerp(n01, n11, u)
            n = self._lerp(nx0, nx1, v)
            
            # Accumulate
            noise[:, 0] += n * amplitude
            
            amplitude *= persistence
            frequency *= 2.0
        
        # Normalize
        max_val = sum(persistence ** i for i in range(octaves))
        return noise / max_val
    
    def _generate_flow_field(
        self,
        B: int,
        H: int,
        W: int,
        device: torch.device
    ) -> torch.Tensor:
        """Generate a simple flow field for rotation."""
        y = torch.linspace(-1, 1, H, device=device)
        x = torch.linspace(-1, 1, W, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Swirl pattern
        angle = torch.atan2(yy, xx) * 2
        flow = angle.unsqueeze(0).unsqueeze(-1).expand(B, H, W, 1)
        return flow


# =============================================================================
# 32. DerivativeNoise - Analytical Gradients
# =============================================================================

class DerivativeNoise(nn.Module):
    """
    Analytical derivative noise for accurate gradient computation.
    
    Computes noise values and analytical derivatives simultaneously,
    enabling accurate normal computation and flow analysis without
    finite differences.
    
    Visualization: Height maps with correct normals, slope analysis,
    curvature visualization, erosion simulation inputs.
    """
    
    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        
        # Permutation table
        perm = torch.randperm(256)
        self.register_buffer('perm', torch.cat([perm, perm]))
        
        # Gradient vectors for 3D simplex noise
        grads = torch.tensor([
            [1,1,0], [-1,1,0], [1,-1,0], [-1,-1,0],
            [1,0,1], [-1,0,1], [1,0,-1], [-1,0,-1],
            [0,1,1], [0,-1,1], [0,1,-1], [0,-1,-1],
            [1,1,0], [-1,1,0], [1,-1,0], [-1,-1,0],
        ], dtype=torch.float32)
        self.register_buffer('gradients', grads)
        
    def _hash(self, x: torch.Tensor) -> torch.Tensor:
        """Hash function."""
        return self.perm[x.long() % 256]
    
    def forward(
        self,
        coords: torch.Tensor,
        octaves: int = 4,
        persistence: float = 0.5,
        lacunarity: float = 2.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate noise with analytical derivatives.
        
        Args:
            coords: (B, H, W, 2) normalized coordinates
            octaves: Number of octaves
            persistence: Amplitude decay
            lacunarity: Frequency multiplier
            
        Returns:
            (noise, derivatives): (B, 1, H, W), (B, 2, H, W)
                noise: Scalar noise values
                derivatives: (dF/dx, dF/dy) gradients
        """
        B, H, W, _ = coords.shape
        device = coords.device
        
        noise = torch.zeros(B, 1, H, W, device=device)
        derivatives = torch.zeros(B, 2, H, W, device=device)
        
        amplitude = 1.0
        frequency = 4.0
        
        for i in range(octaves):
            # Scale coordinates
            c = coords * frequency
            
            # Simplex noise with derivatives
            n, d = self._simplex_2d_derivative(c)
            
            noise += n * amplitude
            derivatives += d * amplitude * frequency  # Chain rule for derivatives
            
            amplitude *= persistence
            frequency *= lacunarity
        
        # Normalize
        max_val = sum(persistence ** i for i in range(octaves))
        return noise / max_val, derivatives / max_val
    
    def _simplex_2d_derivative(
        self,
        coords: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        2D Simplex noise with analytical derivatives.
        
        Returns:
            noise: (B, 1, H, W)
            derivatives: (B, 2, H, W) -> (dx, dy)
        """
        B, H, W, _ = coords.shape
        
        # Skew and unskew factors
        F2 = 0.5 * (math.sqrt(3.0) - 1.0)
        G2 = (3.0 - math.sqrt(3.0)) / 6.0
        
        x = coords[..., 0]
        y = coords[..., 1]
        
        # Skew input space
        s = (x + y) * F2
        i = (x + s).floor()
        j = (y + s).floor()
        
        # Unskew back
        t = (i + j) * G2
        X0 = i - t
        Y0 = j - t
        x0 = x - X0
        y0 = y - Y0
        
        # Determine which simplex we're in
        i1 = (x0 > y0).float()
        j1 = 1.0 - i1
        
        # Offsets for middle corner
        x1 = x0 - i1 + G2
        y1 = y0 - j1 + G2
        
        # Offsets for last corner
        x2 = x0 - 1.0 + 2.0 * G2
        y2 = y0 - 1.0 + 2.0 * G2
        
        # Hash corner coordinates
        ii = i.long() & 255
        jj = j.long() & 255
        
        gi0 = self._hash(ii + self._hash(jj)) % 12
        gi1 = self._hash((ii + i1.long()) + self._hash((jj + j1.long()))) % 12
        gi2 = self._hash((ii + 1) + self._hash((jj + 1))) % 12
        
        # Calculate contributions
        def contrib(x: torch.Tensor, y: torch.Tensor, gi: torch.Tensor):
            """Calculate noise contribution and derivative."""
            t = 0.5 - x * x - y * y
            t = torch.clamp(t, min=0.0)
            t2 = t * t
            t4 = t2 * t2
            
            # Gradient lookup
            gx = self.gradients[gi, 0]
            gy = self.gradients[gi, 1]
            
            # Value
            val = t4 * (gx * x + gy * y)
            
            # Analytical derivative using product rule
            # d/dx [t^4 * (gx*x + gy*y)] = 4*t^3 * dt/dx * (gx*x + gy*y) + t^4 * gx
            # where dt/dx = -2*x
            dt_dx = -2.0 * x
            dt_dy = -2.0 * y
            
            grad_x = 4.0 * t2 * t * dt_dx * (gx * x + gy * y) + t4 * gx
            grad_y = 4.0 * t2 * t * dt_dy * (gx * x + gy * y) + t4 * gy
            
            return val, grad_x, grad_y
        
        # Calculate for all three corners
        n0, dx0, dy0 = contrib(x0, y0, gi0)
        n1, dx1, dy1 = contrib(x1, y1, gi1)
        n2, dx2, dy2 = contrib(x2, y2, gi2)
        
        # Sum contributions
        noise = 70.0 * (n0 + n1 + n2)
        dx = 70.0 * (dx0 + dx1 + dx2)
        dy = 70.0 * (dy0 + dy1 + dy2)
        
        return (
            noise.unsqueeze(1),
            torch.stack([dx, dy], dim=1)
        )


# =============================================================================
# 33. NormalMapNoise - Height to Normal
# =============================================================================

class NormalMapNoise(nn.Module):
    """
    Height field to normal map conversion with procedural generation.
    
    Generates height-based noise and converts to tangent-space normals
    for bump mapping. Supports multiple derivative computation methods.
    
    Visualization: Surface detail normals, bump maps, displacement
    preview, terrain normal maps, material surface details.
    """
    
    def __init__(
        self,
        method: str = "analytical",
        height_scale: float = 1.0
    ):
        super().__init__()
        self.method = method
        self.height_scale = height_scale
        
        # Use derivative noise for analytical method
        if method == "analytical":
            self.noise_gen = DerivativeNoise()
        else:
            # Simple noise generator
            self.noise_gen = None
    
    def forward(
        self,
        coords: torch.Tensor,
        strength: float = 1.0,
        octaves: int = 4,
        persistence: float = 0.5
    ) -> torch.Tensor:
        """
        Generate normal map from procedural height.
        
        Args:
            coords: (B, H, W, 2) normalized coordinates
            strength: Normal intensity (bump strength)
            octaves: Noise octaves
            persistence: Amplitude decay
            
        Returns:
            (B, 3, H, W) normal map in tangent space
                RGB = (X, Y, Z) normal components
                Range: [-1, 1] for X/Y, [0, 1] for Z
        """
        if self.method == "analytical":
            return self._analytical_normals(
                coords, strength, octaves, persistence
            )
        else:
            return self._sobel_normals(
                coords, strength, octaves, persistence
            )
    
    def _analytical_normals(
        self,
        coords: torch.Tensor,
        strength: float,
        octaves: int,
        persistence: float
    ) -> torch.Tensor:
        """Compute normals using analytical derivatives."""
        # Get height and derivatives
        height, derivatives = self.noise_gen(
            coords, octaves, persistence
        )
        
        # Derivatives give us surface tangents
        # dF/dx = slope in X, dF/dy = slope in Y
        dx = derivatives[:, 0:1] * strength * self.height_scale
        dy = derivatives[:, 1:2] * strength * self.height_scale
        
        # Normal = normalize(cross(tangent_x, tangent_y))
        # tangent_x = (1, 0, dx), tangent_y = (0, 1, dy)
        # cross = (-dx, -dy, 1)
        normal_x = -dx
        normal_y = -dy
        normal_z = torch.ones_like(dx)
        
        # Normalize
        normal = torch.cat([normal_x, normal_y, normal_z], dim=1)
        normal = F.normalize(normal, dim=1)
        
        return normal
    
    def _sobel_normals(
        self,
        coords: torch.Tensor,
        strength: float,
        octaves: int,
        persistence: float
    ) -> torch.Tensor:
        """Compute normals using Sobel filter (finite differences)."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        # Generate height field using simple noise
        height = self._generate_height(
            coords, octaves, persistence
        )
        
        # Sobel kernels for edge detection
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        # Apply Sobel filters
        dx = F.conv2d(
            F.pad(height, (1, 1, 1, 1), mode='replicate'),
            sobel_x,
            padding=0
        ) * strength * self.height_scale
        
        dy = F.conv2d(
            F.pad(height, (1, 1, 1, 1), mode='replicate'),
            sobel_y,
            padding=0
        ) * strength * self.height_scale
        
        # Construct normal
        normal_x = -dx
        normal_y = -dy
        normal_z = torch.ones_like(dx)
        
        normal = torch.cat([normal_x, normal_y, normal_z], dim=1)
        normal = F.normalize(normal, dim=1)
        
        return normal
    
    def _generate_height(
        self,
        coords: torch.Tensor,
        octaves: int,
        persistence: float
    ) -> torch.Tensor:
        """Generate height field using value noise."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        height = torch.zeros(B, 1, H, W, device=device)
        amplitude = 1.0
        frequency = 4.0
        
        for _ in range(octaves):
            # Simple value noise
            c = coords * frequency
            xi = (c[..., 0] * (W - 1)).long().clamp(0, W - 2)
            yi = (c[..., 1] * (H - 1)).long().clamp(0, H - 2)
            
            xf = (c[..., 0] * (W - 1)) - xi.float()
            yf = (c[..., 1] * (H - 1)) - yi.float()
            
            # Random values at grid points
            torch.manual_seed(42)  # Consistent noise
            grid = torch.randn(B, H + 10, W + 10, device=device)
            
            # Bilinear interpolation
            n00 = grid[:, yi, xi]
            n10 = grid[:, yi, xi + 1]
            n01 = grid[:, yi + 1, xi]
            n11 = grid[:, yi + 1, xi + 1]
            
            # Smoothstep
            u = xf * xf * (3 - 2 * xf)
            v = yf * yf * (3 - 2 * yf)
            
            nx0 = n00 + u * (n10 - n00)
            nx1 = n01 + u * (n11 - n01)
            n = nx0 + v * (nx1 - nx0)
            
            height[:, 0] += n * amplitude
            
            amplitude *= persistence
            frequency *= 2.0
        
        # Normalize
        max_val = sum(persistence ** i for i in range(octaves))
        return height / max_val


# =============================================================================
# 34. DisplacementNoise
# =============================================================================

class DisplacementNoise(nn.Module):
    """
    3D displacement mapping with procedural generation.
    
    Generates displacement values that can offset surface positions
    in the normal direction, useful for parallax mapping and true
    geometric displacement.
    
    Visualization: Surface displacement, parallax occlusion mapping,
    true 3D surface detail, geometric subdivision displacement.
    """
    
    def __init__(
        self,
        method: str = "simplex",
        displacement_scale: float = 0.1
    ):
        super().__init__()
        self.method = method
        self.displacement_scale = displacement_scale
    
    def forward(
        self,
        coords: torch.Tensor,
        normals: Optional[torch.Tensor] = None,
        octaves: int = 4,
        persistence: float = 0.5,
        height_offset: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate displaced positions.
        
        Args:
            coords: (B, H, W, 3) 3D positions or (B, H, W, 2) UV coords
            normals: (B, 3, H, W) surface normals (auto-computed if None)
            octaves: Noise octaves
            persistence: Amplitude decay
            height_offset: Base height offset
            
        Returns:
            (displaced_coords, displacement):
                displaced_coords: (B, 3, H, W) new positions
                displacement: (B, 1, H, W) displacement magnitude
        """
        B, H, W, D = coords.shape
        device = coords.device
        
        # Generate height/displacement
        if D == 2:
            # UV coordinates - need to sample 3D noise at fixed Z
            coords_3d = torch.cat([
                coords,
                torch.zeros(B, H, W, 1, device=device)
            ], dim=-1)
        else:
            coords_3d = coords
        
        # Generate multi-octave displacement
        displacement = self._generate_displacement(
            coords_3d, octaves, persistence
        )
        
        # Add offset
        displacement = displacement + height_offset
        
        # Scale
        displacement = displacement * self.displacement_scale
        
        # Compute or use provided normals
        if normals is None:
            normals = self._estimate_normals(coords_3d)
        
        # Displace along normal
        displaced = coords_3d.permute(0, 3, 1, 2)  # (B, 3, H, W)
        displaced = displaced + normals * displacement
        
        return displaced, displacement
    
    def _generate_displacement(
        self,
        coords: torch.Tensor,
        octaves: int,
        persistence: float
    ) -> torch.Tensor:
        """Generate 3D simplex-based displacement."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        displacement = torch.zeros(B, 1, H, W, device=device)
        amplitude = 1.0
        frequency = 2.0
        
        for _ in range(octaves):
            c = coords * frequency
            
            # Simple 3D value noise approximation
            noise = self._value_noise_3d(c)
            displacement += noise * amplitude
            
            amplitude *= persistence
            frequency *= 2.0
        
        # Normalize
        max_val = sum(persistence ** i for i in range(octaves))
        return displacement / max_val
    
    def _value_noise_3d(self, coords: torch.Tensor) -> torch.Tensor:
        """3D value noise."""
        B, H, W, _ = coords.shape
        
        # Hash-based random values
        x = coords[..., 0]
        y = coords[..., 1]
        z = coords[..., 2]
        
        # Floor for grid
        xi = x.floor().long()
        yi = y.floor().long()
        zi = z.floor().long()
        
        xf = x - xi.float()
        yf = y - yi.float()
        zf = z - zi.float()
        
        # Smoothstep interpolation
        u = xf * xf * (3 - 2 * xf)
        v = yf * yf * (3 - 2 * yf)
        w = zf * zf * (3 - 2 * zf)
        
        # Simple hash for pseudo-random values
        def hash3(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)
            return (h % 256).float() / 128.0 - 1.0
        
        # 8 corners
        c000 = hash3(xi, yi, zi)
        c100 = hash3(xi + 1, yi, zi)
        c010 = hash3(xi, yi + 1, zi)
        c110 = hash3(xi + 1, yi + 1, zi)
        c001 = hash3(xi, yi, zi + 1)
        c101 = hash3(xi + 1, yi, zi + 1)
        c011 = hash3(xi, yi + 1, zi + 1)
        c111 = hash3(xi + 1, yi + 1, zi + 1)
        
        # Trilinear interpolation
        c00 = c000 + u * (c100 - c000)
        c10 = c010 + u * (c110 - c010)
        c01 = c001 + u * (c101 - c001)
        c11 = c011 + u * (c111 - c011)
        
        c0 = c00 + v * (c10 - c00)
        c1 = c01 + v * (c11 - c01)
        
        return (c0 + w * (c1 - c0)).unsqueeze(1)
    
    def _estimate_normals(self, coords: torch.Tensor) -> torch.Tensor:
        """Estimate normals from coordinate grid."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        # Compute partial derivatives using finite differences
        coords_padded = F.pad(
            coords.permute(0, 3, 1, 2),
            (1, 1, 1, 1),
            mode='replicate'
        ).permute(0, 2, 3, 1)
        
        # Central differences
        dx = coords_padded[:, 1:-1, 2:, :] - coords_padded[:, 1:-1, :-2, :]
        dy = coords_padded[:, 2:, 1:-1, :] - coords_padded[:, :-2, 1:-1, :]
        
        # Cross product for normal
        normal = torch.cross(dx, dy, dim=-1)
        normal = F.normalize(normal.permute(0, 3, 1, 2), dim=1)
        
        return normal


# =============================================================================
# 35. SpectralNoise - Explicit Frequency Control
# =============================================================================

class SpectralNoise(nn.Module):
    """
    Spectral synthesis with explicit frequency control.
    
    Directly manipulates the frequency spectrum to create noise with
    specific power spectral density characteristics. Supports pink,
    blue, and custom spectral profiles.
    
    Visualization: Texture synthesis with controlled frequency content,
    artistic noise with specific frequency emphasis, sound-like textures.
    """
    
    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
    
    def forward(
        self,
        size: Tuple[int, int],
        spectrum_type: str = "pink",
        exponent: float = 1.0,
        cutoff_low: float = 0.0,
        cutoff_high: float = 1.0,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate spectrally-controlled noise.
        
        Args:
            size: (H, W) output size
            spectrum_type: "white", "pink" (1/f), "blue" (f), "custom"
            exponent: Power law exponent for custom spectrum
            cutoff_low: Low frequency cutoff (0-1)
            cutoff_high: High frequency cutoff (0-1)
            seed: Random seed for phase
            
        Returns:
            (1, 1, H, W) spectrally synthesized noise
        """
        H, W = size
        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device('cpu')
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Create frequency grid
        freq_y = torch.fft.fftfreq(H, device=device)
        freq_x = torch.fft.fftfreq(W, device=device)
        fy, fx = torch.meshgrid(freq_y, freq_x, indexing='ij')
        
        # Radial frequency
        f_radial = torch.sqrt(fx ** 2 + fy ** 2)
        f_radial[0, 0] = 1e-8  # Avoid division by zero
        
        # Compute amplitude spectrum based on type
        if spectrum_type == "white":
            amplitude = torch.ones_like(f_radial)
        elif spectrum_type == "pink":
            amplitude = 1.0 / f_radial  # 1/f
        elif spectrum_type == "blue":
            amplitude = f_radial  # f
        elif spectrum_type == "brown":
            amplitude = 1.0 / (f_radial ** 2)  # 1/f^2
        elif spectrum_type == "violet":
            amplitude = f_radial ** 2  # f^2
        elif spectrum_type == "custom":
            amplitude = f_radial ** exponent
        else:
            amplitude = torch.ones_like(f_radial)
        
        # Apply frequency cutoffs
        f_norm = f_radial / f_radial.max()
        mask = (f_norm >= cutoff_low) & (f_norm <= cutoff_high)
        amplitude = amplitude * mask.float()
        
        # Normalize amplitude
        amplitude = amplitude / amplitude.sum()
        
        # Random phase
        phase = torch.rand(H, W, device=device) * 2 * math.pi
        
        # Construct complex spectrum
        spectrum = amplitude * torch.exp(1j * phase)
        
        # Inverse FFT to get spatial domain
        noise = torch.fft.ifft2(spectrum).real
        
        # Normalize output
        noise = (noise - noise.mean()) / (noise.std() + 1e-8)
        
        return noise.unsqueeze(0).unsqueeze(0)
    
    def bandpass_filter(
        self,
        noise: torch.Tensor,
        freq_min: float,
        freq_max: float
    ) -> torch.Tensor:
        """
        Apply bandpass filter to existing noise.
        
        Args:
            noise: (B, C, H, W) input noise
            freq_min: Minimum frequency (0-1)
            freq_max: Maximum frequency (0-1)
            
        Returns:
            Filtered noise
        """
        B, C, H, W = noise.shape
        
        # FFT
        spectrum = torch.fft.fft2(noise, dim=(-2, -1))
        
        # Create frequency mask
        freq_y = torch.fft.fftfreq(H, device=noise.device).view(-1, 1)
        freq_x = torch.fft.fftfreq(W, device=noise.device).view(1, -1)
        fy, fx = torch.meshgrid(freq_y.squeeze(), freq_x.squeeze(), indexing='ij')
        f_radial = torch.sqrt(fx ** 2 + fy ** 2)
        
        # Normalize and mask
        f_norm = f_radial / f_radial.max()
        mask = ((f_norm >= freq_min) & (f_norm <= freq_max)).float()
        
        # Apply mask
        spectrum_filtered = spectrum * mask.unsqueeze(0).unsqueeze(0)
        
        # Inverse FFT
        return torch.fft.ifft2(spectrum_filtered, dim=(-2, -1)).real


# =============================================================================
# 36. ConvolutionNoise - Gabor Kernels
# =============================================================================

class ConvolutionNoise(nn.Module):
    """
    Gabor kernel-based convolution noise.
    
    Uses Gabor filters (Gaussian-modulated sinusoids) to create
    oriented texture patterns. Excellent for material synthesis.
    
    Visualization: Oriented patterns, wood grain, fabric weaves,
    brushed metal, directional textures, fingerprint-like patterns.
    """
    
    def __init__(
        self,
        num_orientations: int = 8,
        num_scales: int = 4,
        kernel_size: int = 31
    ):
        super().__init__()
        self.num_orientations = num_orientations
        self.num_scales = num_scales
        self.kernel_size = kernel_size
        
        # Generate Gabor kernel bank
        kernels = self._create_gabor_bank()
        # (num_orientations * num_scales, 1, kernel_size, kernel_size)
        self.register_buffer('kernels', kernels)
    
    def _create_gabor_bank(self) -> torch.Tensor:
        """Create bank of Gabor filters."""
        kernels = []
        
        for scale_idx in range(self.num_scales):
            # Scale parameter (frequency)
            wavelength = 4.0 * (2 ** scale_idx)
            freq = 2 * math.pi / wavelength
            
            # Gaussian envelope sigma
            sigma = wavelength / math.sqrt(2)
            
            for orient_idx in range(self.num_orientations):
                # Orientation angle
                theta = orient_idx * math.pi / self.num_orientations
                
                # Create kernel
                kernel = self._gabor_kernel(
                    self.kernel_size,
                    sigma,
                    theta,
                    freq
                )
                kernels.append(kernel)
        
        return torch.stack(kernels, dim=0).unsqueeze(1)
    
    def _gabor_kernel(
        self,
        size: int,
        sigma: float,
        theta: float,
        freq: float
    ) -> torch.Tensor:
        """
        Create single Gabor kernel.
        
        Gabor(x,y) = exp(-(x'^2 + gamma^2*y'^2)/(2*sigma^2)) * cos(2*pi*f*x')
        where (x', y') are rotated coordinates
        """
        # Create coordinate grid
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, size),
            torch.linspace(-1, 1, size),
            indexing='ij'
        )
        
        # Rotate coordinates
        x_rot = x * math.cos(theta) + y * math.sin(theta)
        y_rot = -x * math.sin(theta) + y * math.cos(theta)
        
        # Gaussian envelope
        gamma = 0.5  # Aspect ratio
        gaussian = torch.exp(-(x_rot ** 2 + (gamma * y_rot) ** 2) / (2 * sigma ** 2))
        
        # Cosine carrier
        cosine = torch.cos(freq * x_rot)
        
        # Gabor filter
        kernel = gaussian * cosine
        
        # Normalize
        kernel = kernel - kernel.mean()
        kernel = kernel / (kernel.abs().sum() + 1e-8)
        
        return kernel
    
    def forward(
        self,
        size: Tuple[int, int],
        weights: Optional[torch.Tensor] = None,
        seed: int = 0
    ) -> torch.Tensor:
        """
        Generate Gabor convolution noise.
        
        Args:
            size: (H, W) output size
            weights: (num_orientations * num_scales,) kernel weights, or None for random
            seed: Random seed for base noise
            
        Returns:
            (1, 1, H, W) Gabor noise
        """
        H, W = size
        device = self.kernels.device
        
        torch.manual_seed(seed)
        
        # Generate base white noise
        base_noise = torch.randn(1, 1, H, W, device=device)
        
        # Random weights if not provided
        if weights is None:
            num_kernels = self.num_orientations * self.num_scales
            weights = torch.randn(num_kernels, device=device)
        
        # Convolve with each Gabor kernel
        responses = F.conv2d(
            F.pad(base_noise, (self.kernel_size // 2,) * 4, mode='replicate'),
            self.kernels,
            padding=0
        )
        
        # Weighted sum of responses
        output = (responses * weights.view(-1, 1, 1, 1)).sum(dim=0, keepdim=True)
        
        # Normalize
        output = output / (weights.abs().sum() + 1e-8)
        
        return output.unsqueeze(0)
    
    def analyze(
        self,
        image: torch.Tensor
    ) -> torch.Tensor:
        """
        Analyze image with Gabor filter bank.
        
        Args:
            image: (B, C, H, W) input image
            
        Returns:
            (B, num_orientations*num_scales, H, W) responses
        """
        B, C, H, W = image.shape
        
        # Handle multi-channel
        if C > 1:
            image = image.mean(dim=1, keepdim=True)
        
        # Convolve
        responses = F.conv2d(
            F.pad(image, (self.kernel_size // 2,) * 4, mode='replicate'),
            self.kernels,
            padding=0
        )
        
        return responses


# =============================================================================
# 37. ReactionDiffusionNoise - Gray-Scott Model
# =============================================================================

class ReactionDiffusionNoise(nn.Module):
    """
    Gray-Scott reaction-diffusion simulation.
    
    Simulates the interaction of two chemical substances (U and V)
    that react and diffuse, creating organic patterns like spots,
    stripes, and complex structures.
    
    Visualization: Coral patterns, animal coats, cell structures,
    organic textures, Turing patterns, chemical reaction simulations.
    """
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (256, 256)
    ):
        super().__init__()
        self.grid_size = grid_size
        
        # Initialize chemical concentrations
        self.reset()
    
    def reset(self):
        """Reset simulation state."""
        H, W = self.grid_size
        
        # U: substrate (high concentration)
        # V: activator (low concentration)
        self.U = torch.ones(1, 1, H, W)
        self.V = torch.zeros(1, 1, H, W)
        
        # Add seed perturbation
        center_y, center_x = H // 2, W // 2
        size = 10
        self.V[:, :, center_y-size:center_y+size, center_x-size:center_x+size] = 0.5
    
    def forward(
        self,
        num_iterations: int = 5000,
        dt: float = 1.0,
        Du: float = 0.16,
        Dv: float = 0.08,
        F: float = 0.035,
        k: float = 0.06,
        record_interval: int = 100
    ) -> torch.Tensor:
        """
        Run Gray-Scott reaction-diffusion simulation.
        
        Args:
            num_iterations: Simulation steps
            dt: Time step
            Du: U diffusion rate
            Dv: V diffusion rate
            F: Feed rate
            k: Kill rate
            record_interval: How often to record frames
            
        Returns:
            (N, 1, H, W) recorded frames or final state
        """
        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device('cpu')
        
        self.U = self.U.to(device)
        self.V = self.V.to(device)
        
        # Laplacian kernel
        laplacian = torch.tensor([
            [0.05, 0.2, 0.05],
            [0.2, -1.0, 0.2],
            [0.05, 0.2, 0.05]
        ], dtype=torch.float32, device=device).view(1, 1, 3, 3)
        
        frames = []
        
        for i in range(num_iterations):
            # Compute Laplacian
            Lu = F.conv2d(
                F.pad(self.U, (1, 1, 1, 1), mode='circular'),
                laplacian,
                padding=0
            )
            Lv = F.conv2d(
                F.pad(self.V, (1, 1, 1, 1), mode='circular'),
                laplacian,
                padding=0
            )
            
            # Reaction term
            UVV = self.U * self.V * self.V
            
            # Update equations
            dU = Du * Lu - UVV + F * (1.0 - self.U)
            dV = Dv * Lv + UVV - (F + k) * self.V
            
            self.U = self.U + dt * dU
            self.V = self.V + dt * dV
            
            # Clip to valid range
            self.U = torch.clamp(self.U, 0.0, 1.0)
            self.V = torch.clamp(self.V, 0.0, 1.0)
            
            # Record frame
            if i % record_interval == 0:
                frames.append(self.V.clone())
        
        if len(frames) > 0:
            return torch.cat(frames, dim=0)
        return self.V
    
    def get_pattern_params(self, pattern_name: str) -> dict:
        """Get parameters for known patterns."""
        patterns = {
            "spots": {"F": 0.035, "k": 0.065, "Du": 0.16, "Dv": 0.08},
            "stripes": {"F": 0.035, "k": 0.06, "Du": 0.16, "Dv": 0.08},
            "coral": {"F": 0.0545, "k": 0.062, "Du": 0.16, "Dv": 0.08},
            "fingerprint": {"F": 0.037, "k": 0.06, "Du": 0.16, "Dv": 0.08},
            "worms": {"F": 0.058, "k": 0.065, "Du": 0.16, "Dv": 0.08},
            "chaos": {"F": 0.026, "k": 0.053, "Du": 0.16, "Dv": 0.08},
            "mitosis": {"F": 0.034, "k": 0.064, "Du": 0.16, "Dv": 0.08},
        }
        return patterns.get(pattern_name, patterns["spots"])


# =============================================================================
# 38. NavierStokesNoise - Stable Fluids
# =============================================================================

class NavierStokesNoise(nn.Module):
    """
    Navier-Stokes fluid simulation (Stable Fluids).
    
    Based on Jos Stam's "Stable Fluids" method, simulates 2D
    incompressible fluid flow with advection, diffusion, and
    projection to maintain divergence-free velocity fields.
    
    Visualization: Smoke, fire, ink diffusion, fluid motion,
    vortices, turbulent flow patterns.
    """
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (256, 256)
    ):
        super().__init__()
        self.grid_size = grid_size
        self.reset()
    
    def reset(self):
        """Reset fluid state."""
        H, W = self.grid_size
        
        # Velocity field (u, v components)
        self.velocity = torch.zeros(1, 2, H, W)
        
        # Density field (for visualization)
        self.density = torch.zeros(1, 1, H, W)
        
        # Pressure field
        self.pressure = torch.zeros(1, 1, H, W)
    
    def forward(
        self,
        num_iterations: int = 100,
        dt: float = 0.1,
        viscosity: float = 0.001,
        diffusion: float = 0.0001,
        force_position: Optional[Tuple[float, float]] = None,
        force_vector: Tuple[float, float] = (0.0, 10.0),
        density_source: Optional[torch.Tensor] = None,
        record_interval: int = 10
    ) -> torch.Tensor:
        """
        Run Navier-Stokes fluid simulation.
        
        Args:
            num_iterations: Simulation steps
            dt: Time step
            viscosity: Kinematic viscosity
            diffusion: Density diffusion rate
            force_position: (y, x) normalized force position [0, 1]
            force_vector: (fy, fx) force direction
            density_source: Optional (1, 1, H, W) density injection
            record_interval: How often to record frames
            
        Returns:
            (N, 1, H, W) recorded density frames
        """
        device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device('cpu')
        
        self.velocity = self.velocity.to(device)
        self.density = self.density.to(device)
        self.pressure = self.pressure.to(device)
        
        H, W = self.grid_size
        
        frames = []
        
        for step in range(num_iterations):
            # Add forces
            if force_position is not None:
                fy, fx = int(force_position[0] * H), int(force_position[1] * W)
                if 0 <= fy < H and 0 <= fx < W:
                    self.velocity[0, 0, fy, fx] += force_vector[0] * dt
                    self.velocity[0, 1, fy, fx] += force_vector[1] * dt
            
            # Add density source
            if density_source is not None:
                self.density = self.density + density_source * dt
            
            # Velocity step
            self.velocity = self._velocity_step(
                self.velocity, viscosity, dt
            )
            
            # Density step
            self.density = self._density_step(
                self.density, self.velocity, diffusion, dt
            )
            
            # Record frame
            if step % record_interval == 0:
                frames.append(self.density.clone())
        
        return torch.cat(frames, dim=0) if frames else self.density
    
    def _velocity_step(
        self,
        velocity: torch.Tensor,
        viscosity: float,
        dt: float
    ) -> torch.Tensor:
        """Perform velocity update."""
        # Self-advection
        velocity = self._advect(velocity, velocity, dt)
        
        # Diffusion (multiple iterations for stability)
        velocity = self._diffuse(velocity, viscosity, dt, iterations=20)
        
        # Project to divergence-free
        velocity = self._project(velocity)
        
        return velocity
    
    def _density_step(
        self,
        density: torch.Tensor,
        velocity: torch.Tensor,
        diffusion: float,
        dt: float
    ) -> torch.Tensor:
        """Perform density update."""
        # Diffusion
        density = self._diffuse(density, diffusion, dt, iterations=20)
        
        # Advection
        density = self._advect(density, velocity, dt)
        
        return torch.clamp(density, 0.0, 1.0)
    
    def _advect(
        self,
        field: torch.Tensor,
        velocity: torch.Tensor,
        dt: float
    ) -> torch.Tensor:
        """Semi-Lagrangian advection."""
        B, C, H, W = field.shape
        
        # Create coordinate grid
        y = torch.linspace(-1, 1, H, device=field.device)
        x = torch.linspace(-1, 1, W, device=field.device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        grid = torch.stack([xx, yy], dim=-1).unsqueeze(0)  # (1, H, W, 2)
        
        # Backtrace: find where particles came from
        # velocity is in grid units per time, convert to normalized coords
        vx = velocity[:, 1:2] * 2.0 / W * dt
        vy = velocity[:, 0:1] * 2.0 / H * dt
        velocity_norm = torch.cat([vx, vy], dim=1).permute(0, 2, 3, 1)
        
        # Backward trace
        back_pos = grid - velocity_norm
        
        # Sample field at backtraced positions
        field_perm = field.permute(0, 2, 3, 1) if C > 1 else field.permute(0, 2, 3, 1)
        advected = F.grid_sample(
            field,
            back_pos,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        
        return advected
    
    def _diffuse(
        self,
        field: torch.Tensor,
        diff: float,
        dt: float,
        iterations: int = 20
    ) -> torch.Tensor:
        """Gauss-Seidel relaxation for diffusion."""
        B, C, H, W = field.shape
        a = dt * diff * H * W  # Diffusion coefficient
        
        result = field.clone()
        
        # Laplacian kernel for diffusion
        for _ in range(iterations):
            result = (
                field +
                a * F.avg_pool2d(
                    F.pad(result, (1, 1, 1, 1), mode='replicate'),
                    3,
                    stride=1,
                    padding=0,
                    count_include_pad=False
                ) * 9  # Scale back from average
            ) / (1 + 4 * a)
        
        return result
    
    def _project(self, velocity: torch.Tensor) -> torch.Tensor:
        """Project velocity field to be divergence-free."""
        B, C, H, W = velocity.shape
        
        # Compute divergence
        # div = du/dx + dv/dy
        u = velocity[:, 1:2]  # x component
        v = velocity[:, 0:1]  # y component
        
        # Central differences for divergence
        u_pad = F.pad(u, (1, 1, 0, 0), mode='replicate')
        v_pad = F.pad(v, (0, 0, (1, 1),), mode='replicate')
        
        div_x = (u_pad[:, :, :, 2:] - u_pad[:, :, :, :-2]) * 0.5 * W / 2
        div_y = (v_pad[:, :, 2:, :] - v_pad[:, :, :-2, :]) * 0.5 * H / 2
        
        # Upsample to match size
        div_x = F.interpolate(div_x, size=(H, W), mode='bilinear', align_corners=True)
        div_y = F.interpolate(div_y, size=(H, W), mode='bilinear', align_corners=True)
        
        div = div_x + div_y
        
        # Solve Poisson equation for pressure
        p = torch.zeros_like(self.pressure)
        
        for _ in range(40):  # Gauss-Seidel iterations
            p = (
                F.avg_pool2d(
                    F.pad(p, (1, 1, 1, 1), mode='replicate'),
                    3,
                    stride=1,
                    padding=0,
                    count_include_pad=False
                ) * 9 - div
            ) / 4.0
        
        self.pressure = p
        
        # Subtract pressure gradient from velocity
        # grad_p_x = dp/dx, grad_p_y = dp/dy
        p_pad_x = F.pad(p, (1, 1, 0, 0), mode='replicate')
        p_pad_y = F.pad(p, (0, 0, 1, 1), mode='replicate')
        
        grad_px = (p_pad_x[:, :, :, 2:] - p_pad_x[:, :, :, :-2]) * 0.5 * W / 2
        grad_py = (p_pad_y[:, :, 2:, :] - p_pad_y[:, :, :-2, :]) * 0.5 * H / 2
        
        grad_px = F.interpolate(grad_px, size=(H, W), mode='bilinear', align_corners=True)
        grad_py = F.interpolate(grad_py, size=(H, W), mode='bilinear', align_corners=True)
        
        velocity[:, 1:2] = velocity[:, 1:2] - grad_px
        velocity[:, 0:1] = velocity[:, 0:1] - grad_py
        
        return velocity


# =============================================================================
# 39. VorticityNoise - Curl of Potential
# =============================================================================

class VorticityNoise(nn.Module):
    """
    Vorticity-based curl noise for divergence-free flow.
    
    Generates divergence-free velocity fields by taking the curl
    of a scalar potential. Essential for fluid-like motion without
    compression artifacts.
    
    Visualization: Incompressible flow, smoke motion, particle
    advection, fluid simulations, flow field visualization.
    """
    
    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
    
    def forward(
        self,
        coords: torch.Tensor,
        octaves: int = 3,
        persistence: float = 0.5,
        amplitude: float = 1.0
    ) -> torch.Tensor:
        """
        Generate curl noise (divergence-free velocity field).
        
        Args:
            coords: (B, H, W, 2) normalized coordinates
            octaves: Noise octaves for potential
            persistence: Amplitude decay
            amplitude: Velocity amplitude
            
        Returns:
            (B, 2, H, W) velocity field (vx, vy)
                Guaranteed divergence-free: div(v) = 0
        """
        B, H, W, _ = coords.shape
        device = coords.device
        
        # Generate potential field (scalar)
        potential = self._generate_potential(
            coords, octaves, persistence
        )
        
        # Compute curl: v = curl(0, 0, potential) = (dp/dy, -dp/dx)
        # In 2D: vx = dp/dy, vy = -dp/dx
        
        # Compute gradients using finite differences
        potential_padded = F.pad(potential, (1, 1, 1, 1), mode='replicate')
        
        # dp/dy
        dp_dy = (potential_padded[:, :, 2:, 1:-1] - 
                 potential_padded[:, :, :-2, 1:-1]) * 0.5 * H
        
        # dp/dx
        dp_dx = (potential_padded[:, :, 1:-1, 2:] - 
                 potential_padded[:, :, 1:-1, :-2]) * 0.5 * W
        
        # Curl: (dp/dy, -dp/dx)
        velocity_x = dp_dy * amplitude
        velocity_y = -dp_dx * amplitude
        
        velocity = torch.cat([velocity_x, velocity_y], dim=1)
        
        return velocity
    
    def _generate_potential(
        self,
        coords: torch.Tensor,
        octaves: int,
        persistence: float
    ) -> torch.Tensor:
        """Generate scalar potential using simplex-like noise."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        potential = torch.zeros(B, 1, H, W, device=device)
        amplitude = 1.0
        frequency = 4.0
        
        for _ in range(octaves):
            # Scaled coordinates
            c = coords * frequency
            
            # Simple noise
            noise = self._value_noise(c)
            potential += noise * amplitude
            
            amplitude *= persistence
            frequency *= 2.0
        
        # Normalize
        max_val = sum(persistence ** i for i in range(octaves))
        return potential / max_val
    
    def _value_noise(self, coords: torch.Tensor) -> torch.Tensor:
        """Simple 2D value noise."""
        B, H, W, _ = coords.shape
        
        x = coords[..., 0]
        y = coords[..., 1]
        
        xi = x.floor().long()
        yi = y.floor().long()
        xf = x - xi.float()
        yf = y - yi.float()
        
        # Smoothstep
        u = xf * xf * (3 - 2 * xf)
        v = yf * yf * (3 - 2 * yf)
        
        # Hash
        def hash2(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            h = (x * 73856093) ^ (y * 19349663)
            return (h % 256).float() / 128.0 - 1.0
        
        c00 = hash2(xi, yi)
        c10 = hash2(xi + 1, yi)
        c01 = hash2(xi, yi + 1)
        c11 = hash2(xi + 1, yi + 1)
        
        nx0 = c00 + u * (c10 - c00)
        nx1 = c01 + u * (c11 - c01)
        n = nx0 + v * (nx1 - nx0)
        
        return n.unsqueeze(1)
    
    def divergence(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        Compute divergence of velocity field (should be ~0 for curl noise).
        
        Args:
            velocity: (B, 2, H, W) velocity field
            
        Returns:
            (B, 1, H, W) divergence field
        """
        B, _, H, W = velocity.shape
        
        vx = velocity[:, 0:1]
        vy = velocity[:, 1:2]
        
        # dvx/dx
        vx_pad = F.pad(vx, (1, 1, 0, 0), mode='replicate')
        dvx_dx = (vx_pad[:, :, :, 2:] - vx_pad[:, :, :, :-2]) * 0.5 * W
        dvx_dx = F.interpolate(dvx_dx, size=(H, W), mode='bilinear', align_corners=True)
        
        # dvy/dy
        vy_pad = F.pad(vy, (0, 0, 1, 1), mode='replicate')
        dvy_dy = (vy_pad[:, :, 2:, :] - vy_pad[:, :, :-2, :]) * 0.5 * H
        dvy_dy = F.interpolate(dvy_dy, size=(H, W), mode='bilinear', align_corners=True)
        
        return dvx_dx + dvy_dy
    
    def vorticity(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        Compute vorticity (curl magnitude) of velocity field.
        
        Args:
            velocity: (B, 2, H, W) velocity field
            
        Returns:
            (B, 1, H, W) vorticity field
        """
        B, _, H, W = velocity.shape
        
        vx = velocity[:, 0:1]
        vy = velocity[:, 1:2]
        
        # dvx/dy
        vx_pad = F.pad(vx, (0, 0, 1, 1), mode='replicate')
        dvx_dy = (vx_pad[:, :, 2:, :] - vx_pad[:, :, :-2, :]) * 0.5 * H
        dvx_dy = F.interpolate(dvx_dy, size=(H, W), mode='bilinear', align_corners=True)
        
        # dvy/dx
        vy_pad = F.pad(vy, (1, 1, 0, 0), mode='replicate')
        dvy_dx = (vy_pad[:, :, :, 2:] - vy_pad[:, :, :, :-2]) * 0.5 * W
        dvy_dx = F.interpolate(dvy_dx, size=(H, W), mode='bilinear', align_corners=True)
        
        # Vorticity = dvy/dx - dvx/dy
        return dvy_dx - dvx_dy


# =============================================================================
# 40. DomainWarpNoise - Recursive Distortion
# =============================================================================

class DomainWarpNoise(nn.Module):
    """
    Recursive domain warping noise.
    
    Applies multiple layers of domain distortion to create complex,
    turbulent patterns. Based on Inigo Quilez's domain warping techniques.
    
    Visualization: Turbulent clouds, marble, lava, psychedelic patterns,
    organic distortions, artistic displacement effects.
    """
    
    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        
        # Permutation table for noise
        perm = torch.randperm(256)
        self.register_buffer('perm', torch.cat([perm, perm]))
    
    def _hash(self, x: torch.Tensor) -> torch.Tensor:
        """Hash function."""
        return self.perm[x.long() % 256]
    
    def forward(
        self,
        coords: torch.Tensor,
        warps: int = 3,
        warp_strength: float = 0.5,
        base_frequency: float = 4.0,
        detail_octaves: int = 4
    ) -> torch.Tensor:
        """
        Generate domain-warped noise.
        
        Args:
            coords: (B, H, W, 2) normalized coordinates
            warps: Number of recursive warping iterations
            warp_strength: Strength of each warp
            base_frequency: Base noise frequency
            detail_octaves: Octaves for final noise
            
        Returns:
            (B, 1, H, W) warped noise
        """
        B, H, W, _ = coords.shape
        device = coords.device
        
        # Start with original coordinates
        warped_coords = coords.clone()
        
        # Apply recursive warping
        for i in range(warps):
            # Generate displacement from warped coordinates
            displacement = self._displacement_noise(
                warped_coords,
                frequency=base_frequency * (2 ** i),
                amplitude=warp_strength
            )
            
            # Apply displacement
            warped_coords = warped_coords + displacement
        
        # Sample final noise at warped coordinates
        final_noise = self._fractal_noise(
            warped_coords,
            frequency=base_frequency,
            octaves=detail_octaves
        )
        
        return final_noise
    
    def _displacement_noise(
        self,
        coords: torch.Tensor,
        frequency: float,
        amplitude: float
    ) -> torch.Tensor:
        """Generate displacement vector at coordinates."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        c = coords * frequency
        
        # Use two offset noise fields for displacement
        offset1 = self._simplex_noise(c, 12.34) * amplitude
        offset2 = self._simplex_noise(c, 56.78) * amplitude
        
        return torch.stack([offset1, offset2], dim=-1)
    
    def _simplex_noise(
        self,
        coords: torch.Tensor,
        seed_offset: float = 0.0
    ) -> torch.Tensor:
        """Simplified simplex noise."""
        B, H, W, _ = coords.shape
        
        x = coords[..., 0] + seed_offset
        y = coords[..., 1] + seed_offset
        
        # Skew
        F2 = 0.5 * (math.sqrt(3.0) - 1.0)
        G2 = (3.0 - math.sqrt(3.0)) / 6.0
        
        s = (x + y) * F2
        i = (x + s).floor()
        j = (y + s).floor()
        
        t = (i + j) * G2
        X0 = i - t
        Y0 = j - t
        x0 = x - X0
        y0 = y - Y0
        
        # Simplex selection
        i1 = (x0 > y0).float()
        j1 = 1.0 - i1
        
        x1 = x0 - i1 + G2
        y1 = y0 - j1 + G2
        x2 = x0 - 1.0 + 2.0 * G2
        y2 = y0 - 1.0 + 2.0 * G2
        
        # Corners
        ii = i.long() & 255
        jj = j.long() & 255
        
        # Gradient dot products
        def grad_dot(x: torch.Tensor, y: torch.Tensor, gi: int):
            """Simplified gradient dot product."""
            angles = [0, math.pi/2, math.pi, 3*math.pi/2]
            angle = angles[gi % 4]
            return x * math.cos(angle) + y * math.sin(angle)
        
        gi0 = (self._hash(ii + self._hash(jj)) % 4).long()
        gi1 = (self._hash((ii + i1.long()) + self._hash((jj + j1.long()))) % 4).long()
        gi2 = (self._hash((ii + 1) + self._hash((jj + 1))) % 4).long()
        
        # Contributions
        t0 = 0.5 - x0 * x0 - y0 * y0
        n0 = torch.where(t0 > 0, (t0 ** 4) * torch.stack([
            grad_dot(x0[b], y0[b], gi0[b]) for b in range(x0.shape[0])
        ], dim=0) if x0.dim() > 2 else grad_dot(x0, y0, gi0), torch.zeros_like(x0))
        
        # Simplified: use value noise approximation
        xi = coords[..., 0].floor().long()
        yi = coords[..., 1].floor().long()
        xf = coords[..., 0] - xi.float()
        yf = coords[..., 1] - yi.float()
        
        u = xf * xf * (3 - 2 * xf)
        v = yf * yf * (3 - 2 * yf)
        
        def hash2(x, y):
            h = (x * 73856093) ^ (y * 19349663)
            return ((h + int(seed_offset * 1000)) % 256).float() / 128.0 - 1.0
        
        c00 = hash2(xi, yi)
        c10 = hash2(xi + 1, yi)
        c01 = hash2(xi, yi + 1)
        c11 = hash2(xi + 1, yi + 1)
        
        nx0 = c00 + u * (c10 - c00)
        nx1 = c01 + u * (c11 - c01)
        
        return nx0 + v * (nx1 - nx0)
    
    def _fractal_noise(
        self,
        coords: torch.Tensor,
        frequency: float,
        octaves: int
    ) -> torch.Tensor:
        """Generate multi-octave fractal noise."""
        B, H, W, _ = coords.shape
        device = coords.device
        
        noise = torch.zeros(B, 1, H, W, device=device)
        amplitude = 1.0
        freq = frequency
        
        for _ in range(octaves):
            n = self._simplex_noise(coords * freq).unsqueeze(1)
            noise += n * amplitude
            amplitude *= 0.5
            freq *= 2.0
        
        # Normalize
        max_val = sum(0.5 ** i for i in range(octaves))
        return noise / max_val


# =============================================================================
# Utility Functions
# =============================================================================

def create_coordinate_grid(
    height: int,
    width: int,
    device: torch.device = torch.device('cpu'),
    batch_size: int = 1
) -> torch.Tensor:
    """
    Create normalized coordinate grid.
    
    Args:
        height: Grid height
        width: Grid width
        device: PyTorch device
        batch_size: Batch size
        
    Returns:
        (B, H, W, 2) coordinate grid in [0, 1]
    """
    y = torch.linspace(0, 1, height, device=device)
    x = torch.linspace(0, 1, width, device=device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    coords = torch.stack([xx, yy], dim=-1)
    return coords.unsqueeze(0).expand(batch_size, -1, -1, -1)


def visualize_flow(
    velocity: torch.Tensor,
    magnitude_scale: float = 1.0
) -> torch.Tensor:
    """
    Convert velocity field to RGB visualization.
    
    Args:
        velocity: (B, 2, H, W) velocity field
        magnitude_scale: Scale factor for magnitude
        
    Returns:
        (B, 3, H, W) RGB visualization
    """
    B, _, H, W = velocity.shape
    device = velocity.device
    
    vx = velocity[:, 0]
    vy = velocity[:, 1]
    
    # Angle for hue
    angle = torch.atan2(vy, vx)  # [-pi, pi]
    hue = (angle + math.pi) / (2 * math.pi)  # [0, 1]
    
    # Magnitude for saturation/value
    magnitude = torch.sqrt(vx ** 2 + vy ** 2) * magnitude_scale
    magnitude = torch.clamp(magnitude, 0, 1)
    
    # HSV to RGB conversion
    h = hue
    s = torch.ones_like(h)
    v = magnitude
    
    # Simple HSV to RGB
    c = v * s
    x = c * (1 - torch.abs((h * 6) % 2 - 1))
    m = v - c
    
    h_idx = (h * 6).long()
    
    rgb = torch.zeros(B, 3, H, W, device=device)
    
    for b in range(B):
        for i in range(H):
            for j in range(W):
                hi = h_idx[b, i, j].item()
                if hi == 0:
                    rgb[b, :, i, j] = torch.tensor([c[b,i,j], x[b,i,j], 0], device=device)
                elif hi == 1:
                    rgb[b, :, i, j] = torch.tensor([x[b,i,j], c[b,i,j], 0], device=device)
                elif hi == 2:
                    rgb[b, :, i, j] = torch.tensor([0, c[b,i,j], x[b,i,j]], device=device)
                elif hi == 3:
                    rgb[b, :, i, j] = torch.tensor([0, x[b,i,j], c[b,i,j]], device=device)
                elif hi == 4:
                    rgb[b, :, i, j] = torch.tensor([x[b,i,j], 0, c[b,i,j]], device=device)
                else:
                    rgb[b, :, i, j] = torch.tensor([c[b,i,j], 0, x[b,i,j]], device=device)
    
    return rgb + m.unsqueeze(1)


# =============================================================================
# Module exports
# =============================================================================

__all__ = [
    'FlowNoise',           # 31
    'DerivativeNoise',     # 32
    'NormalMapNoise',      # 33
    'DisplacementNoise',   # 34
    'SpectralNoise',       # 35
    'ConvolutionNoise',    # 36
    'ReactionDiffusionNoise',  # 37
    'NavierStokesNoise',   # 38
    'VorticityNoise',      # 39
    'DomainWarpNoise',     # 40
    'create_coordinate_grid',
    'visualize_flow',
]
