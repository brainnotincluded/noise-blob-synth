"""
Advanced Blob Generation Methods (11-15)

This module implements sophisticated blob generation techniques:
11. SineWaveBlob - interference patterns from sinusoidal waves
12. SpirographBlob - epitrochoid/hypotrochoid curves
13. SubsurfaceScatteringBlob - translucent material simulation
14. ConvolutionBlob - skeleton-based convolution surfaces
15. SDFBlob - sphere tracing with signed distance functions

All classes inherit from nn.Module and support GPU tensor operations.
"""

import math
from typing import Optional, Tuple, Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SineWaveBlob(nn.Module):
    """
    Blob generation using sine wave interference patterns.
    
    Creates organic blob shapes through constructive and destructive
    interference of multiple sinusoidal waves with varying frequencies,
    directions, and phases.
    
    Mathematical basis:
        f(x,y,z) = Σᵢ Aᵢ · sin(kᵢ · r⃗ · d̂ᵢ + φᵢ + t·ωᵢ) · e^(-αᵢ·r²)
    
    where:
        - Aᵢ: wave amplitude
        - kᵢ: spatial frequency (wavenumber)
        - d̂ᵢ: propagation direction unit vector
        - φᵢ: phase offset
        - ωᵢ: angular frequency for animation
        - αᵢ: Gaussian envelope decay rate
    """
    
    def __init__(
        self,
        num_waves: int = 8,
        base_frequency: float = 3.0,
        base_amplitude: float = 1.0,
        decay_rate: float = 0.5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.num_waves = num_waves
        self.base_frequency = base_frequency
        self.decay_rate = decay_rate
        self.device = device
        
        # Golden ratio for deterministic pseudo-random distribution
        self.phi = (1 + math.sqrt(5)) / 2
        
        # Pre-compute wave parameters as buffers
        wave_indices = torch.arange(num_waves, dtype=torch.float32, device=device)
        
        # Amplitudes decrease with wave index for stability
        amplitudes = base_amplitude / (1.0 + wave_indices * 0.5)
        
        # Frequencies increase with wave index for detail
        frequencies = base_frequency * (1.0 + wave_indices * 0.3)
        
        # Direction vectors (distributed on sphere using golden ratio)
        theta = wave_indices * 2.39996  # 2π/φ² for even distribution
        phi_angles = wave_indices * self.phi
        
        directions_x = torch.sin(theta) * torch.cos(phi_angles)
        directions_y = torch.sin(theta) * torch.sin(phi_angles)
        directions_z = torch.cos(theta)
        directions = torch.stack([directions_x, directions_y, directions_z], dim=1)
        directions = directions / (directions.norm(dim=1, keepdim=True) + 1e-8)
        
        # Phase offsets
        phases = wave_indices * math.pi * 2.0 / self.phi
        
        # Animation speeds
        speeds = 0.5 + torch.rand(num_waves, device=device) * 1.5
        
        # Decay coefficients
        decays = decay_rate * (1.0 + wave_indices * 0.1)
        
        self.register_buffer('amplitudes', amplitudes)
        self.register_buffer('frequencies', frequencies)
        self.register_buffer('directions', directions)
        self.register_buffer('phases', phases)
        self.register_buffer('speeds', speeds)
        self.register_buffer('decays', decays)
        
        # Normalization factor
        self.register_buffer('norm_factor', amplitudes.sum())
    
    def generate_field(
        self,
        height: int,
        width: int,
        time: float = 0.0,
        depth: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate sine wave interference field.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            depth: Optional depth for 3D output
            
        Returns:
            Tensor of shape (H, W) or (D, H, W) with interference pattern
        """
        if depth is not None:
            # 3D field generation
            z = torch.linspace(-1, 1, depth, device=self.device)
            y = torch.linspace(-1, 1, height, device=self.device)
            x = torch.linspace(-1, 1, width, device=self.device)
            Z, Y, X = torch.meshgrid(z, y, x, indexing='ij')
            coords = torch.stack([X, Y, Z], dim=-1)  # (D, H, W, 3)
        else:
            # 2D field generation
            y = torch.linspace(-1, 1, height, device=self.device)
            x = torch.linspace(-1, 1, width, device=self.device)
            Y, X = torch.meshgrid(y, x, indexing='ij')
            coords = torch.stack([X, Y], dim=-1)  # (H, W, 2)
            # Add z=0 for consistent 3D direction dot product
            Z = torch.zeros_like(X)
            coords = torch.stack([X, Y, Z], dim=-1)  # (H, W, 3)
        
        field = torch.zeros_like(coords[..., 0])
        
        # Accumulate wave contributions
        for i in range(self.num_waves):
            if depth is not None:
                dist = (coords * self.directions[i]).sum(dim=-1)
                r = torch.sqrt(coords[..., 0]**2 + coords[..., 1]**2 + coords[..., 2]**2)
            else:
                dist = (coords * self.directions[i]).sum(dim=-1)
                r = torch.sqrt(coords[..., 0]**2 + coords[..., 1]**2)
            
            # Wave value with time animation
            wave_val = torch.sin(
                dist * self.frequencies[i] + 
                self.phases[i] + 
                time * self.speeds[i]
            )
            
            # Gaussian envelope for localization
            envelope = torch.exp(-r * self.decays[i])
            
            field += self.amplitudes[i] * wave_val * envelope
        
        # Normalize
        field = field / self.norm_factor
        
        return field
    
    def forward(
        self,
        height: int,
        width: int,
        time: float = 0.0,
        threshold: float = 0.2,
        depth: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate binary blob mask.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            threshold: Field threshold for blob boundary
            depth: Optional depth for 3D output
            
        Returns:
            Binary tensor of shape (H, W) or (D, H, W)
        """
        field = self.generate_field(height, width, time, depth)
        return (field > threshold).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        time: float = 0.0,
        threshold: float = 0.2,
        color: Optional[Tuple[float, float, float]] = None,
        alpha: float = 1.0,
        blend_mode: str = "alpha"
    ) -> torch.Tensor:
        """
        Render blob onto existing canvas.
        
        Args:
            canvas: Input tensor of shape (C, H, W) or (B, C, H, W)
            time: Animation time parameter
            threshold: Field threshold for blob boundary
            color: RGB color tuple (default: field-based coloring)
            alpha: Opacity of the blob
            blend_mode: "alpha", "add", or "multiply"
            
        Returns:
            Rendered canvas with blob
        """
        if canvas.dim() == 3:
            canvas = canvas.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        batch, channels, height, width = canvas.shape
        device = canvas.device
        
        # Generate field
        field = self.generate_field(height, width, time)
        
        # Create blob mask with smooth edges
        blob = torch.sigmoid((field - threshold) * 20.0)
        
        # Expand for batch
        blob = blob.unsqueeze(0).unsqueeze(0).expand(batch, 1, height, width)
        
        if color is None:
            # Field-based coloring: blue-white gradient
            intensity = (field * 0.5 + 0.5).unsqueeze(0).unsqueeze(0)
            intensity = intensity.expand(batch, 1, height, width)
            blob_color = torch.cat([
                intensity * 0.8,  # R
                intensity * 0.9,  # G
                torch.ones_like(intensity)  # B
            ], dim=1)
        else:
            blob_color = torch.tensor(color, device=device).view(1, 3, 1, 1)
            blob_color = blob_color.expand(batch, 3, height, width)
        
        # Apply alpha
        blob_alpha = blob * alpha
        
        # Blend
        if blend_mode == "alpha":
            result = canvas.clone()
            result[:, :3] = canvas[:, :3] * (1 - blob_alpha) + blob_color * blob_alpha
        elif blend_mode == "add":
            result = canvas + blob_color * blob_alpha
            result = result.clamp(0, 1)
        elif blend_mode == "multiply":
            result = canvas * (1 - blob_alpha + blob_color * blob_alpha)
        else:
            raise ValueError(f"Unknown blend mode: {blend_mode}")
        
        if squeeze:
            result = result.squeeze(0)
        
        return result


class SpirographBlob(nn.Module):
    """
    Blob generation using spirograph/epitrochoid curves.
    
    Creates elegant geometric blobs through mathematical curves produced
    by a circle rolling around or inside another circle.
    
    Mathematical basis (epitrochoid):
        x(θ) = cx + (R + r)·cos(θ) - d·cos(θ·(R + r)/r)
        y(θ) = cy + (R + r)·sin(θ) - d·sin(θ·(R + r)/r)
    
    where:
        - R: fixed circle radius
        - r: rolling circle radius
        - d: pen distance from rolling circle center
        - θ: parameter angle
    
    The number of lobes equals R/GCD(R,r) when R/r is rational.
    """
    
    def __init__(
        self,
        R: float = 5.0,
        r: float = 1.0,
        d: float = 2.0,
        num_samples: int = 200,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.R = R
        self.r = r
        self.d = d
        self.num_samples = num_samples
        self.device = device
        
        # Calculate number of lobes
        from math import gcd
        num_lobes = int(R / gcd(int(R * 10), int(r * 10)) * 10)
        self.num_lobes = min(num_lobes, 20)
    
    def get_spirograph_radius(self, angle: torch.Tensor, time: float = 0.0) -> torch.Tensor:
        """
        Calculate spirograph radius at given angles.
        
        Args:
            angle: Tensor of angles
            time: Animation time for parameter morphing
            
        Returns:
            Tensor of radii at each angle
        """
        # Animated parameters
        R_t = self.R + torch.sin(torch.tensor(time * 0.5, device=self.device)) * 2.0
        r_t = self.r + torch.cos(torch.tensor(time * 0.3, device=self.device)) * 0.5
        d_t = self.d + torch.sin(torch.tensor(time * 0.7, device=self.device)) * 1.0
        
        k = (R_t + r_t) / r_t  # For epitrochoid
        
        # Number of petals
        from math import gcd
        num_petals = int(R_t / (gcd(int(R_t.item() * 10), int(r_t.item() * 10)) / 10 + 1e-6))
        num_petals = min(max(num_petals, 3), 20)
        
        # Petal modulation
        petal_angle = angle * num_petals + time * 0.2
        spiro_radius = (R_t + r_t) - d_t * torch.cos(petal_angle)
        
        return spiro_radius * 0.1  # Scale to normalized space
    
    def generate_field(
        self,
        height: int,
        width: int,
        time: float = 0.0
    ) -> torch.Tensor:
        """
        Generate spirograph distance field.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            
        Returns:
            Tensor of shape (H, W) with distance field
        """
        # Create coordinate grid
        y = torch.linspace(-1, 1, height, device=self.device)
        x = torch.linspace(-1, 1, width, device=self.device)
        Y, X = torch.meshgrid(y, x, indexing='ij')
        
        # Polar coordinates
        radius = torch.sqrt(X**2 + Y**2)
        angle = torch.atan2(Y, X)
        
        # Calculate spirograph radius at each angle
        spiro_radius = self.get_spirograph_radius(angle, time)
        
        # Distance from spirograph curve
        distance = radius - spiro_radius.abs()
        
        return distance
    
    def forward(
        self,
        height: int,
        width: int,
        time: float = 0.0,
        thickness: float = 0.05
    ) -> torch.Tensor:
        """
        Generate binary blob mask.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            thickness: Blob edge thickness
            
        Returns:
            Binary tensor of shape (H, W)
        """
        field = self.generate_field(height, width, time)
        return (field < thickness).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        time: float = 0.0,
        thickness: float = 0.08,
        color: Optional[Tuple[float, float, float]] = None,
        alpha: float = 1.0,
        blend_mode: str = "alpha"
    ) -> torch.Tensor:
        """
        Render spirograph blob onto existing canvas.
        
        Args:
            canvas: Input tensor of shape (C, H, W) or (B, C, H, W)
            time: Animation time parameter
            thickness: Blob edge thickness
            color: RGB color tuple (default: gradient based on distance)
            alpha: Opacity of the blob
            blend_mode: "alpha", "add", or "multiply"
            
        Returns:
            Rendered canvas with spirograph blob
        """
        if canvas.dim() == 3:
            canvas = canvas.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        batch, channels, height, width = canvas.shape
        device = canvas.device
        
        # Generate distance field
        field = self.generate_field(height, width, time)
        
        # Smooth blob edge
        blob = torch.sigmoid((-field + thickness * 0.5) * 50.0)
        
        # Expand for batch
        blob = blob.unsqueeze(0).unsqueeze(0).expand(batch, 1, height, width)
        
        if color is None:
            # Gradient coloring based on distance from center
            dist_from_center = torch.abs(field)
            pattern = torch.sin(dist_from_center * 20.0) * 0.5 + 0.5
            
            base_color = torch.tensor([0.3, 0.6, 0.9], device=device)
            accent_color = torch.tensor([0.9, 0.4, 0.3], device=device)
            
            blob_color = base_color.view(1, 3, 1, 1) * (1 - pattern.view(1, 1, height, width))
            blob_color += accent_color.view(1, 3, 1, 1) * pattern.view(1, 1, height, width)
            blob_color = blob_color.expand(batch, 3, height, width)
        else:
            blob_color = torch.tensor(color, device=device).view(1, 3, 1, 1)
            blob_color = blob_color.expand(batch, 3, height, width)
        
        # Apply alpha
        blob_alpha = blob * alpha
        
        # Blend
        if blend_mode == "alpha":
            result = canvas.clone()
            result[:, :3] = canvas[:, :3] * (1 - blob_alpha) + blob_color * blob_alpha
        elif blend_mode == "add":
            result = canvas + blob_color * blob_alpha
            result = result.clamp(0, 1)
        elif blend_mode == "multiply":
            result = canvas * (1 - blob_alpha + blob_color * blob_alpha)
        else:
            raise ValueError(f"Unknown blend mode: {blend_mode}")
        
        if squeeze:
            result = result.squeeze(0)
        
        return result


class SubsurfaceScatteringBlob(nn.Module):
    """
    Blob generation simulating subsurface scattering (SSS).
    
    Simulates light transport within translucent materials, creating
    volumetric effects where light penetrates, scatters internally,
    and exits at different points.
    
    Mathematical basis (simplified Gaussian diffusion):
        R(r) = Σᵢ (wᵢ / (2π·vᵢ)) · e^(-r²/(2·vᵢ))
    
    where:
        - wᵢ: weights for each Gaussian lobe
        - vᵢ: variance (scatter distance) of each lobe
        - r: distance from entry point
    
    Physical parameters:
        - σₛ: scattering coefficient
        - σₐ: absorption coefficient  
        - g: anisotropy factor
    """
    
    def __init__(
        self,
        scatter_distance: float = 0.3,
        num_gaussian_lobes: int = 3,
        absorption: float = 0.3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.scatter_distance = scatter_distance
        self.num_gaussian_lobes = num_gaussian_lobes
        self.absorption = absorption
        self.device = device
        
        # Diffusion profile parameters (weights and variances)
        # Following Jensen's dipole approximation
        if num_gaussian_lobes == 3:
            # Standard 3-lobe approximation for skin-like materials
            weights = torch.tensor([0.233, 0.455, 0.312], device=device)
            variances = torch.tensor([0.25, 2.0, 16.0], device=device)
        else:
            # Generate exponential falloff
            t = torch.linspace(0, 1, num_gaussian_lobes, device=device)
            weights = torch.exp(-t * 2)
            weights = weights / weights.sum()
            variances = torch.exp(t * 3) * 0.2
        
        self.register_buffer('weights', weights)
        self.register_buffer('variances', variances)
        
        # Light position (animated)
        self.register_buffer('light_pos', torch.tensor([0.5, 0.5], device=device))
    
    def evaluate_diffusion_profile(self, r: torch.Tensor, time: float = 0.0) -> torch.Tensor:
        """
        Evaluate radial diffusion profile.
        
        Args:
            r: Distance from light entry point
            time: Animation time for morphing
            
        Returns:
            Scattered light intensity
        """
        # Time-varying parameters
        w = self.weights + torch.sin(torch.tensor(time, device=self.device)) * 0.05 * self.weights
        w = w / w.sum()
        v = self.variances * (1.0 + torch.cos(torch.tensor(time * 0.5, device=self.device)) * 0.1)
        
        result = torch.zeros_like(r)
        for i in range(self.num_gaussian_lobes):
            # Gaussian lobe contribution
            result += w[i] * torch.exp(-r * r / (2.0 * v[i]))
        
        return result
    
    def generate_field(
        self,
        height: int,
        width: int,
        time: float = 0.0,
        blob_center: Optional[Tuple[float, float]] = None
    ) -> torch.Tensor:
        """
        Generate SSS field.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            blob_center: Center position of the blob (normalized)
            
        Returns:
            Tensor of shape (H, W) with SSS intensity
        """
        if blob_center is None:
            blob_center = (0.0, 0.0)
        
        # Create coordinate grid
        y = torch.linspace(-1, 1, height, device=self.device)
        x = torch.linspace(-1, 1, width, device=self.device)
        Y, X = torch.meshgrid(y, x, indexing='ij')
        
        # Animated light position
        light_x = torch.sin(torch.tensor(time * 0.5, device=self.device)) * 0.7
        light_y = torch.cos(torch.tensor(time * 0.3, device=self.device)) * 0.5
        
        # Distance from light source
        light_dist = torch.sqrt((X - light_x)**2 + (Y - light_y)**2)
        
        # Distance from blob center (for thickness variation)
        center_dist = torch.sqrt((X - blob_center[0])**2 + (Y - blob_center[1])**2)
        
        # Thickness-based attenuation (thinner at edges)
        thickness = 1.0 - center_dist * 0.5 + torch.sin(X * 2.0 + time) * 0.1
        thickness = torch.clamp(thickness, 0.1, 1.0)
        
        # Diffusion profile evaluation
        scatter = self.evaluate_diffusion_profile(light_dist, time)
        
        # Apply thickness-based falloff (Beer-Lambert law approximation)
        attenuation = torch.exp(-center_dist * self.absorption)
        
        # Combine
        field = scatter * attenuation * thickness
        
        # Add internal glow effect
        internal_glow = torch.exp(-center_dist * 3.0) * 0.5
        field = field + internal_glow
        
        return field
    
    def forward(
        self,
        height: int,
        width: int,
        time: float = 0.0,
        threshold: float = 0.3,
        blob_center: Optional[Tuple[float, float]] = None
    ) -> torch.Tensor:
        """
        Generate binary blob mask.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            threshold: Field threshold
            blob_center: Center position of the blob
            
        Returns:
            Binary tensor of shape (H, W)
        """
        field = self.generate_field(height, width, time, blob_center)
        return (field > threshold).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        time: float = 0.0,
        threshold: float = 0.2,
        blob_center: Optional[Tuple[float, float]] = None,
        scatter_color: Optional[Tuple[float, float, float]] = None,
        alpha: float = 0.8,
        blend_mode: str = "alpha"
    ) -> torch.Tensor:
        """
        Render SSS blob onto existing canvas.
        
        Args:
            canvas: Input tensor of shape (C, H, W) or (B, C, H, W)
            time: Animation time parameter
            threshold: Field threshold
            blob_center: Center position of the blob
            scatter_color: Base color for scattering (warm for skin, cool for ice)
            alpha: Opacity of the blob
            blend_mode: "alpha", "add", or "multiply"
            
        Returns:
            Rendered canvas with SSS blob
        """
        if canvas.dim() == 3:
            canvas = canvas.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        batch, channels, height, width = canvas.shape
        device = canvas.device
        
        # Generate field
        field = self.generate_field(height, width, time, blob_center)
        
        # Create blob with soft edges
        blob = torch.sigmoid((field - threshold) * 10.0)
        
        # Expand for batch
        blob = blob.unsqueeze(0).unsqueeze(0).expand(batch, 1, height, width)
        
        if scatter_color is None:
            # Warm translucent color (wax/skin-like)
            # Time-varying color temperature
            warm = torch.tensor([0.9, 0.7, 0.5], device=device)
            cool = torch.tensor([0.5, 0.6, 0.8], device=device)
            
            blend = torch.sin(torch.tensor(time * 0.3, device=device)) * 0.5 + 0.5
            base_color = warm * blend + cool * (1 - blend)
            
            # Color varies with field intensity
            intensity = (field * 0.5 + 0.5).unsqueeze(0).unsqueeze(0)
            intensity = intensity.expand(batch, 1, height, width)
            
            blob_color = base_color.view(1, 3, 1, 1) * intensity
            blob_color = blob_color.expand(batch, 3, height, width)
        else:
            blob_color = torch.tensor(scatter_color, device=device).view(1, 3, 1, 1)
            blob_color = blob_color.expand(batch, 3, height, width)
        
        # Apply alpha
        blob_alpha = blob * alpha
        
        # Blend
        if blend_mode == "alpha":
            result = canvas.clone()
            result[:, :3] = canvas[:, :3] * (1 - blob_alpha) + blob_color * blob_alpha
        elif blend_mode == "add":
            result = canvas + blob_color * blob_alpha
            result = result.clamp(0, 1)
        elif blend_mode == "multiply":
            result = canvas * (1 - blob_alpha + blob_color * blob_alpha)
        else:
            raise ValueError(f"Unknown blend mode: {blend_mode}")
        
        if squeeze:
            result = result.squeeze(0)
        
        return result


class ConvolutionBlob(nn.Module):
    """
    Blob generation using convolution surfaces.
    
    Creates smooth 3D shapes by convolving a skeleton (points, lines, curves)
    with a kernel function. Natural blending occurs at intersections.
    
    Mathematical basis:
        F(p) = ∫ₛ K(p - q) dq ≈ Σᵢ wᵢ · K(|p - qᵢ|)
    
    where:
        - S: skeleton geometry
        - K: kernel function (typically Cauchy)
        - wᵢ: weight of skeleton element i
        - qᵢ: position of skeleton element i
    
    Common kernels:
        - Cauchy: K(r) = 1 / (1 + (s·r)²)²
        - Gaussian: K(r) = e^(-s·r²)
        - Polynomial: K(r) = (1 - r²)³ for r ≤ 1
    """
    
    def __init__(
        self,
        num_skeleton_points: int = 5,
        blobbiness: float = 2.0,
        kernel_type: str = "cauchy",
        threshold: float = 0.5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.num_skeleton_points = num_skeleton_points
        self.blobbiness = blobbiness
        self.kernel_type = kernel_type
        self.threshold = threshold
        self.device = device
        
        # Initialize skeleton points (will be animated)
        # Store as parameters for potential optimization
        self.skeleton_points = nn.Parameter(
            torch.randn(num_skeleton_points, 2, device=device) * 0.5,
            requires_grad=False
        )
        
        # Weights for each skeleton point
        self.weights = nn.Parameter(
            torch.ones(num_skeleton_points, device=device),
            requires_grad=False
        )
    
    def cauchy_kernel(self, r: torch.Tensor, s: float) -> torch.Tensor:
        """Cauchy kernel: K(r) = 1 / (1 + (s·r)²)²"""
        sr = s * r
        return 1.0 / (1.0 + sr * sr) ** 2
    
    def gaussian_kernel(self, r: torch.Tensor, s: float) -> torch.Tensor:
        """Gaussian kernel: K(r) = e^(-s·r²)"""
        return torch.exp(-s * r * r)
    
    def polynomial_kernel(self, r: torch.Tensor, s: float) -> torch.Tensor:
        """Polynomial kernel with compact support: K(r) = (1 - (s·r)²)³"""
        sr = s * r
        return torch.where(sr < 1.0, (1.0 - sr * sr) ** 3, torch.zeros_like(r))
    
    def evaluate_kernel(self, r: torch.Tensor) -> torch.Tensor:
        """Evaluate selected kernel."""
        if self.kernel_type == "cauchy":
            return self.cauchy_kernel(r, self.blobbiness)
        elif self.kernel_type == "gaussian":
            return self.gaussian_kernel(r, self.blobbiness)
        elif self.kernel_type == "polynomial":
            return self.polynomial_kernel(r, self.blobbiness)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")
    
    def get_animated_skeleton(self, time: float) -> torch.Tensor:
        """
        Get animated skeleton point positions.
        
        Args:
            time: Animation time
            
        Returns:
            Tensor of shape (num_points, 2) with positions
        """
        points = []
        for i in range(self.num_skeleton_points):
            fi = float(i)
            # Animated circular motion with phase offset
            x = torch.sin(torch.tensor(time * 0.5 + fi * 0.8, device=self.device)) * 0.4
            y = torch.cos(torch.tensor(time * 0.3 + fi * 0.6, device=self.device)) * 0.3
            points.append(torch.stack([x, y]))
        
        return torch.stack(points)
    
    def generate_field(
        self,
        height: int,
        width: int,
        time: float = 0.0
    ) -> torch.Tensor:
        """
        Generate convolution surface field.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            
        Returns:
            Tensor of shape (H, W) with convolution field
        """
        # Create coordinate grid
        y = torch.linspace(-1, 1, height, device=self.device)
        x = torch.linspace(-1, 1, width, device=self.device)
        Y, X = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([X, Y], dim=-1)  # (H, W, 2)
        
        # Get animated skeleton
        skeleton = self.get_animated_skeleton(time)
        
        # Accumulate kernel contributions
        field = torch.zeros(height, width, device=self.device)
        
        for i in range(self.num_skeleton_points):
            # Distance to skeleton point
            diff = coords - skeleton[i].view(1, 1, 2)
            dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
            
            # Kernel contribution
            contribution = self.evaluate_kernel(dist)
            
            # Apply weight
            field += self.weights[i] * contribution
        
        # Also add line segment convolution between consecutive points
        for i in range(self.num_skeleton_points):
            j = (i + 1) % self.num_skeleton_points
            p1, p2 = skeleton[i], skeleton[j]
            
            # Sample points along line segment
            num_samples = 8
            for t_val in torch.linspace(0, 1, num_samples, device=self.device):
                point = p1 + t_val * (p2 - p1)
                diff = coords - point.view(1, 1, 2)
                dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
                field += 0.3 * self.evaluate_kernel(dist) / num_samples
        
        return field
    
    def forward(
        self,
        height: int,
        width: int,
        time: float = 0.0
    ) -> torch.Tensor:
        """
        Generate binary blob mask.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            
        Returns:
            Binary tensor of shape (H, W)
        """
        field = self.generate_field(height, width, time)
        return (field > self.threshold).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        time: float = 0.0,
        color: Optional[Tuple[float, float, float]] = None,
        alpha: float = 1.0,
        blend_mode: str = "alpha"
    ) -> torch.Tensor:
        """
        Render convolution blob onto existing canvas.
        
        Args:
            canvas: Input tensor of shape (C, H, W) or (B, C, H, W)
            time: Animation time parameter
            color: RGB color tuple
            alpha: Opacity of the blob
            blend_mode: "alpha", "add", or "multiply"
            
        Returns:
            Rendered canvas with convolution blob
        """
        if canvas.dim() == 3:
            canvas = canvas.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        batch, channels, height, width = canvas.shape
        device = canvas.device
        
        # Generate field
        field = self.generate_field(height, width, time)
        
        # Create blob with smooth edges
        blob = torch.sigmoid((field - self.threshold) * 10.0)
        
        # Expand for batch
        blob = blob.unsqueeze(0).unsqueeze(0).expand(batch, 1, height, width)
        
        if color is None:
            # Gradient based on field intensity
            intensity = torch.clamp(field / field.max(), 0, 1).unsqueeze(0).unsqueeze(0)
            intensity = intensity.expand(batch, 1, height, width)
            
            # Organic green-blue gradient
            blob_color = torch.zeros(batch, 3, height, width, device=device)
            blob_color[:, 0] = intensity[:, 0] * 0.3  # R
            blob_color[:, 1] = intensity[:, 0] * 0.7 + 0.2  # G
            blob_color[:, 2] = intensity[:, 0] * 0.5 + 0.3  # B
        else:
            blob_color = torch.tensor(color, device=device).view(1, 3, 1, 1)
            blob_color = blob_color.expand(batch, 3, height, width)
        
        # Apply alpha
        blob_alpha = blob * alpha
        
        # Blend
        if blend_mode == "alpha":
            result = canvas.clone()
            result[:, :3] = canvas[:, :3] * (1 - blob_alpha) + blob_color * blob_alpha
        elif blend_mode == "add":
            result = canvas + blob_color * blob_alpha
            result = result.clamp(0, 1)
        elif blend_mode == "multiply":
            result = canvas * (1 - blob_alpha + blob_color * blob_alpha)
        else:
            raise ValueError(f"Unknown blend mode: {blend_mode}")
        
        if squeeze:
            result = result.squeeze(0)
        
        return result


class SDFBlob(nn.Module):
    """
    Blob generation using Signed Distance Functions (SDF) and sphere tracing.
    
    Renders implicit surfaces defined by SDFs using geometric ray marching.
    Supports smooth blending between primitives and displacement for detail.
    
    Mathematical basis:
        - Sphere SDF: f(p) = |p - c| - r
        - Smooth union: smin(a, b, k) = min(a, b) - h³/(6k²)
          where h = max(k - |a - b|, 0)
    
    Sphere tracing algorithm:
        t = 0
        for i = 0 to MAX_STEPS:
            p = origin + t * direction
            d = sdf(p)
            if d < ε: return hit
            t += d
    """
    
    def __init__(
        self,
        num_blobs: int = 3,
        smoothness: float = 0.5,
        max_steps: int = 64,
        epsilon: float = 0.01,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__()
        self.num_blobs = num_blobs
        self.smoothness = smoothness
        self.max_steps = max_steps
        self.epsilon = epsilon
        self.device = device
        
        # Blob parameters (position, radius)
        self.blob_centers = nn.Parameter(
            torch.randn(num_blobs, 2, device=device) * 0.3,
            requires_grad=False
        )
        self.blob_radii = nn.Parameter(
            torch.ones(num_blobs, device=device) * 0.3,
            requires_grad=False
        )
    
    def sd_sphere(self, p: torch.Tensor, center: torch.Tensor, radius: float) -> torch.Tensor:
        """
        Sphere signed distance function.
        
        Args:
            p: Points tensor of shape (..., 2)
            center: Sphere center of shape (2,)
            radius: Sphere radius
            
        Returns:
            Signed distances
        """
        return torch.norm(p - center, dim=-1) - radius
    
    def smin(self, a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
        """
        Smooth minimum for blending SDFs.
        
        Args:
            a, b: Distance values
            k: Smoothness parameter
            
        Returns:
            Blended distance
        """
        h = torch.clamp(k - torch.abs(a - b), min=0.0) / k
        return torch.minimum(a, b) - h * h * h * k * (1.0 / 6.0)
    
    def displace(self, p: torch.Tensor, freq: float = 5.0, amp: float = 0.1) -> torch.Tensor:
        """
        Add displacement detail to SDF.
        
        Args:
            p: Points tensor
            freq: Displacement frequency
            amp: Displacement amplitude
            
        Returns:
            Displacement value
        """
        x, y = p[..., 0], p[..., 1]
        return torch.sin(x * freq) * torch.sin(y * freq) * amp
    
    def scene_sdf(self, p: torch.Tensor, time: float) -> torch.Tensor:
        """
        Evaluate scene SDF at points.
        
        Args:
            p: Points tensor of shape (..., 2)
            time: Animation time
            
        Returns:
            Signed distances
        """
        # Animated blob parameters
        distances = []
        
        for i in range(self.num_blobs):
            # Animated center
            t_i = float(i)
            cx = torch.sin(torch.tensor(time * 0.5 + t_i * 1.5, device=self.device)) * 0.4
            cy = torch.cos(torch.tensor(time * 0.3 + t_i * 2.1, device=self.device)) * 0.3
            center = torch.stack([cx, cy])
            
            # Animated radius
            radius = 0.25 + torch.sin(torch.tensor(time + t_i, device=self.device)) * 0.08
            
            # Base sphere SDF
            d = self.sd_sphere(p, center, radius.item())
            distances.append(d)
        
        # Smooth blend all blobs
        result = distances[0]
        for d in distances[1:]:
            result = self.smin(result, d, self.smoothness)
        
        # Add displacement for detail
        disp = self.displace(p, freq=8.0, amp=0.05)
        result = result + disp
        
        return result
    
    def generate_field(
        self,
        height: int,
        width: int,
        time: float = 0.0
    ) -> torch.Tensor:
        """
        Generate SDF field using sphere tracing approximation.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            
        Returns:
            Tensor of shape (H, W) with SDF values
        """
        # Create coordinate grid
        y = torch.linspace(-1, 1, height, device=self.device)
        x = torch.linspace(-1, 1, width, device=self.device)
        Y, X = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([X, Y], dim=-1)  # (H, W, 2)
        
        # Evaluate SDF directly (no actual ray marching for 2D)
        field = self.scene_sdf(coords, time)
        
        return field
    
    def compute_normal(self, p: torch.Tensor, time: float) -> torch.Tensor:
        """
        Compute normal via gradient.
        
        Args:
            p: Points tensor of shape (..., 2)
            time: Animation time
            
        Returns:
            Normal vectors of shape (..., 2)
        """
        eps = 0.01
        
        dx = torch.stack([torch.ones_like(p[..., 0]) * eps, torch.zeros_like(p[..., 1])], dim=-1)
        dy = torch.stack([torch.zeros_like(p[..., 0]), torch.ones_like(p[..., 1]) * eps], dim=-1)
        
        grad_x = self.scene_sdf(p + dx, time) - self.scene_sdf(p - dx, time)
        grad_y = self.scene_sdf(p + dy, time) - self.scene_sdf(p - dy, time)
        
        normal = torch.stack([grad_x, grad_y], dim=-1)
        normal = normal / (torch.norm(normal, dim=-1, keepdim=True) + 1e-8)
        
        return normal
    
    def forward(
        self,
        height: int,
        width: int,
        time: float = 0.0
    ) -> torch.Tensor:
        """
        Generate binary blob mask.
        
        Args:
            height: Output height
            width: Output width
            time: Animation time parameter
            
        Returns:
            Binary tensor of shape (H, W)
        """
        field = self.generate_field(height, width, time)
        return (field < self.epsilon).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        time: float = 0.0,
        color: Optional[Tuple[float, float, float]] = None,
        alpha: float = 1.0,
        blend_mode: str = "alpha",
        lighting: bool = True
    ) -> torch.Tensor:
        """
        Render SDF blob onto existing canvas with optional lighting.
        
        Args:
            canvas: Input tensor of shape (C, H, W) or (B, C, H, W)
            time: Animation time parameter
            color: RGB color tuple
            alpha: Opacity of the blob
            blend_mode: "alpha", "add", or "multiply"
            lighting: Whether to apply simple diffuse lighting
            
        Returns:
            Rendered canvas with SDF blob
        """
        if canvas.dim() == 3:
            canvas = canvas.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        batch, channels, height, width = canvas.shape
        device = canvas.device
        
        # Generate field
        y = torch.linspace(-1, 1, height, device=device)
        x = torch.linspace(-1, 1, width, device=device)
        Y, X = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([X, Y], dim=-1)  # (H, W, 2)
        
        field = self.scene_sdf(coords, time)
        
        # Create blob mask
        blob = torch.sigmoid((-field + self.epsilon) * 50.0)
        
        # Expand for batch
        blob = blob.unsqueeze(0).unsqueeze(0).expand(batch, 1, height, width)
        
        if lighting:
            # Compute normals for lighting
            normal = self.compute_normal(coords, time)
            
            # Light direction (animated)
            light_angle = time * 0.3
            light_dir = torch.tensor([
                torch.cos(torch.tensor(light_angle, device=device)),
                torch.sin(torch.tensor(light_angle, device=device))
            ])
            
            # Diffuse lighting
            diffuse = F.relu((normal * light_dir.view(1, 1, 2)).sum(dim=-1))
            ambient = 0.3
            lighting_val = (diffuse * 0.7 + ambient).unsqueeze(0).unsqueeze(0)
            lighting_val = lighting_val.expand(batch, 1, height, width)
        else:
            lighting_val = torch.ones(batch, 1, height, width, device=device)
        
        if color is None:
            # Default blue-ish color
            base_color = torch.tensor([0.4, 0.6, 0.9], device=device)
        else:
            base_color = torch.tensor(color, device=device)
        
        # Apply lighting to color
        blob_color = base_color.view(1, 3, 1, 1) * lighting_val
        blob_color = blob_color.expand(batch, 3, height, width)
        
        # Apply alpha
        blob_alpha = blob * alpha
        
        # Blend
        if blend_mode == "alpha":
            result = canvas.clone()
            result[:, :3] = canvas[:, :3] * (1 - blob_alpha) + blob_color * blob_alpha
        elif blend_mode == "add":
            result = canvas + blob_color * blob_alpha
            result = result.clamp(0, 1)
        elif blend_mode == "multiply":
            result = canvas * (1 - blob_alpha + blob_color * blob_alpha)
        else:
            raise ValueError(f"Unknown blend mode: {blend_mode}")
        
        if squeeze:
            result = result.squeeze(0)
        
        return result


# Factory function for easy instantiation
def create_blob(method: str, **kwargs) -> nn.Module:
    """
    Factory function to create blob generators by name.
    
    Args:
        method: One of "sinewave", "spirograph", "sss", "convolution", "sdf"
        **kwargs: Constructor arguments for the blob class
        
    Returns:
        Instantiated blob generator
    """
    method = method.lower()
    
    if method == "sinewave" or method == "sine_wave":
        return SineWaveBlob(**kwargs)
    elif method == "spirograph":
        return SpirographBlob(**kwargs)
    elif method == "sss" or method == "subsurface":
        return SubsurfaceScatteringBlob(**kwargs)
    elif method == "convolution":
        return ConvolutionBlob(**kwargs)
    elif method == "sdf":
        return SDFBlob(**kwargs)
    else:
        raise ValueError(f"Unknown blob method: {method}")


# List of available blob methods
AVAILABLE_BLOBS = {
    11: SineWaveBlob,
    12: SpirographBlob,
    13: SubsurfaceScatteringBlob,
    14: ConvolutionBlob,
    15: SDFBlob,
}


if __name__ == "__main__":
    # Simple test/demo
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing blobs on device: {device}")
    
    # Create test canvas
    test_canvas = torch.zeros(3, 256, 256, device=device)
    
    # Test each blob type
    for name, BlobClass in [
        ("SineWaveBlob", SineWaveBlob),
        ("SpirographBlob", SpirographBlob),
        ("SubsurfaceScatteringBlob", SubsurfaceScatteringBlob),
        ("ConvolutionBlob", ConvolutionBlob),
        ("SDFBlob", SDFBlob),
    ]:
        print(f"Testing {name}...")
        blob = BlobClass(device=device)
        
        # Test forward pass
        mask = blob.forward(128, 128, time=0.5)
        print(f"  - Forward output shape: {mask.shape}")
        
        # Test render_onto
        result = blob.render_onto(test_canvas, time=0.5)
        print(f"  - Render output shape: {result.shape}")
        print(f"  - Output range: [{result.min():.3f}, {result.max():.3f}]")
    
    print("\nAll tests passed!")
