"""
Blob generation methods 6-10: Advanced organic shape generation

6. ParticleBlob - accumulative fields using particle systems
7. GaussianSplatBlob - oriented ellipses with anisotropic falloff
8. DLABlob - diffusion limited aggregation fractal structures
9. ReactionDiffusionBlob - Gray-Scott pattern formation
10. VoronoiBlob - cell-based morphing with distance fields
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Union, List


class ParticleBlob(nn.Module):
    """
    Particle system generating organic blobs through accumulative scalar fields.
    Particles emit falloff fields that sum to create smooth, metaball-like shapes.
    
    Args:
        num_particles: Number of particles in the system
        grid_size: Output resolution (H, W)
        falloff_type: 'gaussian', 'wyvill', or 'inverse'
        particle_size: Base influence radius of particles
    """
    
    def __init__(
        self,
        num_particles: int = 100,
        grid_size: Tuple[int, int] = (256, 256),
        falloff_type: str = 'gaussian',
        particle_size: float = 0.1
    ):
        super().__init__()
        self.num_particles = num_particles
        self.grid_size = grid_size
        self.falloff_type = falloff_type
        self.base_size = particle_size
        
        # Particle state: [x, y, vx, vy, life, max_life, phase]
        self.register_buffer('particles', torch.zeros(num_particles, 7))
        self.reset_particles()
        
    def reset_particles(self):
        """Initialize particle positions and velocities."""
        device = self.particles.device
        self.particles[:, 0] = torch.rand(self.num_particles, device=device)  # x
        self.particles[:, 1] = torch.rand(self.num_particles, device=device)  # y
        self.particles[:, 2] = (torch.rand(self.num_particles, device=device) - 0.5) * 0.02  # vx
        self.particles[:, 3] = (torch.rand(self.num_particles, device=device) - 0.5) * 0.02  # vy
        self.particles[:, 4] = torch.rand(self.num_particles, device=device)  # life [0-1]
        self.particles[:, 5] = 1.0  # max_life
        self.particles[:, 6] = torch.rand(self.num_particles, device=device) * 2 * math.pi  # phase
        
    def update_particles(self, t: float, noise_scale: float = 2.0):
        """
        Update particle positions with time-based animation.
        
        Args:
            t: Time parameter [0, 1]
            noise_scale: Strength of noise-based movement
        """
        p = self.particles
        device = p.device
        
        # Time-based flow field
        phase = p[:, 6]
        time_offset = t * 2 * math.pi
        
        # Curl-noise like movement using sine/cosine
        noise_x = torch.sin(p[:, 1] * noise_scale + phase + time_offset) * 0.005
        noise_y = torch.cos(p[:, 0] * noise_scale + phase + time_offset) * 0.005
        
        # Orbital motion around center
        center = torch.tensor([0.5, 0.5], device=device)
        to_center = center - p[:, :2]
        dist = torch.sqrt((to_center ** 2).sum(dim=1))
        angle = torch.atan2(to_center[:, 1], to_center[:, 0])
        
        # Perpendicular force for orbital motion
        orbit_x = -torch.sin(angle) * dist * 0.001
        orbit_y = torch.cos(angle) * dist * 0.001
        
        # Update velocities
        p[:, 2] = p[:, 2] * 0.95 + noise_x + orbit_x
        p[:, 3] = p[:, 3] * 0.95 + noise_y + orbit_y
        
        # Update positions
        p[:, 0] = (p[:, 0] + p[:, 2]) % 1.0
        p[:, 1] = (p[:, 1] + p[:, 3]) % 1.0
        
        # Animate life cycle
        p[:, 4] = (torch.sin(phase + t * 2 * math.pi * 2) * 0.5 + 0.5) * 0.8 + 0.2
        
    def render_field(self, t: float, batch_size: int = 50) -> torch.Tensor:
        """
        Render particle density field.
        
        Args:
            t: Time parameter [0, 1]
            batch_size: Number of particles to process at once
            
        Returns:
            Density field tensor of shape [1, H, W]
        """
        self.update_particles(t)
        
        H, W = self.grid_size
        device = self.particles.device
        
        # Create coordinate grid
        y_coords = torch.linspace(0, 1, H, device=device)
        x_coords = torch.linspace(0, 1, W, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        density = torch.zeros(H, W, device=device)
        
        # Process particles in batches
        for i in range(0, self.num_particles, batch_size):
            batch = self.particles[i:i+batch_size]
            
            for j in range(batch.shape[0]):
                px, py = batch[j, 0], batch[j, 1]
                life = batch[j, 4]
                
                dx = xx - px
                dy = yy - py
                r2 = dx**2 + dy**2
                
                # Size varies with life cycle
                size = self.base_size * (0.5 + life * 0.5)
                
                if self.falloff_type == 'gaussian':
                    contribution = torch.exp(-r2 / (2 * size**2))
                elif self.falloff_type == 'wyvill':
                    r_norm = r2 / (size**2)
                    contribution = ((1 - r_norm).clamp(min=0))**3
                elif self.falloff_type == 'inverse':
                    contribution = size**2 / (r2 + size**2 * 0.1)
                else:
                    contribution = torch.exp(-r2 / (2 * size**2))
                
                density += contribution * life
        
        return density.unsqueeze(0)
    
    def forward(
        self,
        t: float,
        threshold: float = 0.5,
        softness: float = 0.1
    ) -> torch.Tensor:
        """
        Generate blob mask at time t.
        
        Args:
            t: Time parameter [0, 1]
            threshold: Density threshold for blob extraction
            softness: Edge softness for anti-aliased threshold
            
        Returns:
            Blob mask tensor of shape [1, H, W]
        """
        density = self.render_field(t)
        
        # Soft threshold for smooth edges
        if softness > 0:
            blob = torch.sigmoid((density - threshold) / softness)
        else:
            blob = (density >= threshold).float()
            
        return blob
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        t: float,
        color: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        blend_mode: str = 'alpha'
    ) -> torch.Tensor:
        """
        Render blob onto existing canvas with compositing.
        
        Args:
            canvas: Background image [C, H, W] or [1, H, W]
            t: Time parameter [0, 1]
            color: RGB color [3], defaults to white
            alpha: Global opacity multiplier
            blend_mode: 'alpha', 'add', or 'multiply'
            
        Returns:
            Composited image
        """
        density = self.render_field(t)
        
        # Normalize density to use as alpha
        mask = torch.sigmoid((density - 0.3) / 0.1) * alpha
        
        if color is None:
            color = torch.ones(3, device=canvas.device)
        
        # Expand canvas if needed
        if canvas.dim() == 2:
            canvas = canvas.unsqueeze(0)
        if canvas.shape[0] == 1:
            canvas = canvas.expand(3, -1, -1)
        
        # Colorize mask
        colored_blob = mask * color.view(3, 1, 1)
        
        if blend_mode == 'alpha':
            return canvas * (1 - mask) + colored_blob
        elif blend_mode == 'add':
            return (canvas + colored_blob).clamp(0, 1)
        elif blend_mode == 'multiply':
            return canvas * (1 - mask + colored_blob)
        else:
            return canvas * (1 - mask) + colored_blob


class GaussianSplatBlob(nn.Module):
    """
    Anisotropic Gaussian splats creating blob shapes from oriented ellipses.
    Each splat has position, scale (sx, sy), rotation, and opacity.
    
    Args:
        num_splats: Number of Gaussian primitives
        grid_size: Output resolution (H, W)
        learnable: Whether parameters are learnable (for optimization)
    """
    
    def __init__(
        self,
        num_splats: int = 50,
        grid_size: Tuple[int, int] = (256, 256),
        learnable: bool = False
    ):
        super().__init__()
        self.num_splats = num_splats
        self.grid_size = grid_size
        self.learnable = learnable
        
        # Initialize parameters
        if learnable:
            self.positions = nn.Parameter(torch.rand(num_splats, 2) * 0.8 + 0.1)
            self.log_scales = nn.Parameter(torch.randn(num_splats, 2) * 0.5 - 2)
            self.rotations = nn.Parameter(torch.rand(num_splats) * 2 * math.pi)
            self.log_opacities = nn.Parameter(torch.randn(num_splats) - 1)
        else:
            self.register_buffer('positions', torch.rand(num_splats, 2) * 0.8 + 0.1)
            self.register_buffer('scales', torch.rand(num_splats, 2) * 0.08 + 0.02)
            self.register_buffer('rotations', torch.rand(num_splats) * 2 * math.pi)
            self.register_buffer('opacities', torch.rand(num_splats))
    
    def compute_covariance(
        self,
        scales: torch.Tensor,
        rotations: torch.Tensor
    ) -> torch.Tensor:
        """
        Build 2x2 covariance matrices from scale and rotation.
        
        Args:
            scales: [N, 2] scale parameters (sx, sy)
            rotations: [N] rotation angles
            
        Returns:
            Covariance matrices [N, 2, 2]
        """
        cos_r = torch.cos(rotations)
        sin_r = torch.sin(rotations)
        
        # Rotation matrices
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r, cos_r], dim=-1)
        ], dim=-2)  # [N, 2, 2]
        
        # Scale matrices
        S = torch.diag_embed(scales)  # [N, 2, 2]
        
        # Covariance: R @ S @ S^T @ R^T
        Sigma = R @ S @ S.transpose(-2, -1) @ R.transpose(-2, -1)
        return Sigma
    
    def animate_parameters(self, t: float, noise_strength: float = 0.1):
        """
        Animate splat parameters over time.
        
        Args:
            t: Time parameter [0, 1]
            noise_strength: Turbulence amount
        """
        device = self.positions.device
        
        # Orbital motion
        center = torch.tensor([0.5, 0.5], device=device)
        base_pos = self.positions - center
        
        angle = t * 2 * math.pi
        rotation_matrix = torch.tensor([
            [math.cos(angle), -math.sin(angle)],
            [math.sin(angle), math.cos(angle)]
        ], device=device)
        
        self.positions = center + base_pos @ rotation_matrix.T
        
        # Breathing scale animation
        if self.learnable:
            scales = torch.exp(self.log_scales)
        else:
            scales = self.scales.clone()
            
        breathe = 1 + 0.3 * torch.sin(
            t * 2 * math.pi + torch.arange(self.num_splats, device=device) * 0.5
        )
        
        if self.learnable:
            # Update scales indirectly through parameter adjustment
            self.log_scales.data = torch.log(scales * breathe.unsqueeze(-1) + 1e-6)
        else:
            self.scales = scales * breathe.unsqueeze(-1)
        
        # Rotating splats with wobble
        wobble = torch.sin(t * 4 * math.pi + 
                          torch.arange(self.num_splats, device=device)) * noise_strength
        self.rotations = self.rotations + 0.05 + wobble * 0.1
    
    def render_field(self, t: float) -> torch.Tensor:
        """
        Render Gaussian splat density field.
        
        Args:
            t: Time parameter [0, 1]
            
        Returns:
            Density field [1, H, W]
        """
        self.animate_parameters(t)
        
        H, W = self.grid_size
        device = self.positions.device
        
        # Get current parameters
        if self.learnable:
            scales = torch.exp(self.log_scales)
            opacities = torch.sigmoid(self.log_opacities)
        else:
            scales = self.scales
            opacities = self.opacities
        
        # Create pixel grid
        y_coords = torch.linspace(0, 1, H, device=device)
        x_coords = torch.linspace(0, 1, W, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
        
        # Compute covariances and inverses
        Sigma = self.compute_covariance(scales, self.rotations)
        Sigma_inv = torch.inverse(Sigma + torch.eye(2, device=device) * 1e-6)
        
        # Accumulate splats
        field = torch.zeros(H, W, device=device)
        
        for i in range(self.num_splats):
            offset = pixels - self.positions[i]  # [H, W, 2]
            
            # Mahalanobis distance: offset^T @ Sigma_inv @ offset
            sigma_inv = Sigma_inv[i]  # [2, 2]
            dist = torch.einsum('hwi,ij,hwj->hw', offset, sigma_inv, offset)
            
            # Gaussian contribution
            contribution = torch.exp(-0.5 * dist.clamp(max=20)) * opacities[i]
            field += contribution
        
        return field.unsqueeze(0)
    
    def forward(
        self,
        t: float,
        threshold: float = 0.3,
        softness: float = 0.1
    ) -> torch.Tensor:
        """
        Generate blob mask at time t.
        
        Args:
            t: Time parameter [0, 1]
            threshold: Density threshold
            softness: Edge softness
            
        Returns:
            Blob mask [1, H, W]
        """
        density = self.render_field(t)
        
        if softness > 0:
            return torch.sigmoid((density - threshold) / softness)
        else:
            return (density >= threshold).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        t: float,
        color: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        blend_mode: str = 'alpha'
    ) -> torch.Tensor:
        """
        Render blob onto canvas with compositing.
        
        Args:
            canvas: Background [C, H, W]
            t: Time parameter [0, 1]
            color: RGB color [3]
            alpha: Global opacity
            blend_mode: Compositing mode
            
        Returns:
            Composited image
        """
        density = self.render_field(t)
        mask = torch.sigmoid((density - 0.2) / 0.1) * alpha
        
        if color is None:
            color = torch.ones(3, device=canvas.device)
        
        if canvas.dim() == 2:
            canvas = canvas.unsqueeze(0)
        if canvas.shape[0] == 1:
            canvas = canvas.expand(3, -1, -1)
        
        colored_blob = mask * color.view(3, 1, 1)
        
        if blend_mode == 'alpha':
            return canvas * (1 - mask) + colored_blob
        elif blend_mode == 'add':
            return (canvas + colored_blob).clamp(0, 1)
        elif blend_mode == 'screen':
            return 1 - (1 - canvas) * (1 - colored_blob)
        else:
            return canvas * (1 - mask) + colored_blob


class DLABlob(nn.Module):
    """
    Diffusion Limited Aggregation blob generator.
    Simulates fractal growth patterns from Brownian motion particle aggregation.
    
    Args:
        grid_size: Simulation resolution (H, W)
        num_seeds: Number of initial aggregation centers
        stick_probability: Probability of particle sticking on contact
    """
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (256, 256),
        num_seeds: int = 1,
        stick_probability: float = 1.0
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_seeds = num_seeds
        self.stick_probability = stick_probability
        
        H, W = grid_size
        self.register_buffer('cluster', torch.zeros(H, W))
        self.register_buffer('growth_times', torch.zeros(H, W))
        
        self._initialize_seeds()
        
    def _initialize_seeds(self):
        """Initialize aggregation seeds at center or random positions."""
        H, W = self.grid_size
        device = self.cluster.device
        
        self.cluster.zero_()
        self.growth_times.zero_()
        
        if self.num_seeds == 1:
            # Single center seed
            self.cluster[H//2, W//2] = 1.0
            self.growth_times[H//2, W//2] = 0.0
        else:
            # Multiple seeds in circle
            angles = torch.linspace(0, 2 * math.pi, self.num_seeds + 1, device=device)[:-1]
            radius = min(H, W) * 0.2
            for i, angle in enumerate(angles):
                cx = int(W//2 + radius * torch.cos(angle))
                cy = int(H//2 + radius * torch.sin(angle))
                self.cluster[cy, cx] = 1.0
                self.growth_times[cy, cx] = 0.0
    
    def grow_step(
        self,
        num_walkers: int = 100,
        max_steps: int = 1000,
        current_time: float = 0.0
    ):
        """
        Perform one growth step with random walkers.
        
        Args:
            num_walkers: Number of particles to simulate
            max_steps: Maximum steps per walker
            current_time: Current growth time for timestamping
        """
        H, W = self.grid_size
        device = self.cluster.device
        
        # Spawn walkers at boundary circle
        angles = torch.rand(num_walkers, device=device) * 2 * math.pi
        radius = max(H, W) * 0.45
        
        walkers_x = (W//2 + radius * torch.cos(angles)).long().clamp(0, W-1)
        walkers_y = (H//2 + radius * torch.sin(angles)).long().clamp(0, H-1)
        
        active = torch.ones(num_walkers, dtype=torch.bool, device=device)
        
        for step in range(max_steps):
            if not active.any():
                break
            
            # Random walk for active walkers
            moves = torch.randint(-1, 2, (active.sum(), 2), device=device)
            walkers_x[active] = (walkers_x[active] + moves[:, 0]).clamp(0, W-1)
            walkers_y[active] = (walkers_y[active] + moves[:, 1]).clamp(0, H-1)
            
            # Check collisions with cluster
            for i in range(num_walkers):
                if not active[i]:
                    continue
                    
                x, y = walkers_x[i].item(), walkers_y[i].item()
                
                # Check 8-neighborhood
                neighborhood = self.cluster[
                    max(0, y-1):min(H, y+2),
                    max(0, x-1):min(W, x+2)
                ]
                
                if neighborhood.sum() > 0:
                    if torch.rand(1, device=device).item() < self.stick_probability:
                        self.cluster[y, x] = 1.0
                        self.growth_times[y, x] = current_time
                    active[i] = False
    
    def generate(
        self,
        target_particles: int = 5000,
        batch_size: int = 100
    ):
        """
        Grow DLA cluster to target size.
        
        Args:
            target_particles: Target number of aggregated particles
            batch_size: Walkers per growth iteration
        """
        self._initialize_seeds()
        
        current = self.cluster.sum().item()
        iteration = 0
        
        while current < target_particles and iteration < 1000:
            progress = current / target_particles
            self.grow_step(
                num_walkers=batch_size,
                current_time=progress
            )
            current = self.cluster.sum().item()
            iteration += 1
    
    def smooth_field(
        self,
        blur_sigma: float = 3.0
    ) -> torch.Tensor:
        """
        Apply Gaussian blur to cluster for blob field.
        
        Args:
            blur_sigma: Blur standard deviation
            
        Returns:
            Smoothed field [1, H, W]
        """
        cluster = self.cluster.unsqueeze(0).unsqueeze(0)
        
        # Create Gaussian kernel
        kernel_size = int(blur_sigma * 6) | 1
        x = torch.arange(kernel_size, device=cluster.device).float() - kernel_size // 2
        gauss = torch.exp(-x**2 / (2 * blur_sigma**2))
        gauss = gauss / gauss.sum()
        
        kernel_2d = gauss.unsqueeze(0) * gauss.unsqueeze(1)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        
        # Apply separable blur
        smoothed = F.conv2d(cluster, kernel_2d, padding='same')
        smoothed = F.conv2d(smoothed, kernel_2d.permute(0, 1, 3, 2), padding='same')
        
        return smoothed[0, 0].unsqueeze(0)
    
    def forward(
        self,
        t: float,
        threshold: float = 0.1,
        softness: float = 0.05,
        blur_sigma: float = 3.0
    ) -> torch.Tensor:
        """
        Generate blob mask at time t.
        
        The cluster grows based on t (0=start, 1=fully grown).
        
        Args:
            t: Time/growth progress [0, 1]
            threshold: Density threshold
            softness: Edge softness
            blur_sigma: Blur amount
            
        Returns:
            Blob mask [1, H, W]
        """
        field = self.smooth_field(blur_sigma)
        
        # Time-based reveal of growth
        time_mask = (self.growth_times.unsqueeze(0) <= t).float()
        field = field * time_mask
        
        if softness > 0:
            return torch.sigmoid((field - threshold) / softness)
        else:
            return (field > threshold).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        t: float,
        color: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        blur_sigma: float = 3.0
    ) -> torch.Tensor:
        """
        Render DLA blob onto canvas.
        
        Args:
            canvas: Background [C, H, W]
            t: Time parameter [0, 1]
            color: RGB color [3]
            alpha: Global opacity
            blur_sigma: Blur amount
            
        Returns:
            Composited image
        """
        field = self.smooth_field(blur_sigma)
        
        # Time-based reveal
        time_mask = (self.growth_times.unsqueeze(0) <= t).float()
        field = field * time_mask
        
        mask = torch.sigmoid((field - 0.05) / 0.05) * alpha
        
        if color is None:
            # Gradient based on growth time
            color = torch.tensor([0.8, 0.4, 0.2], device=canvas.device)
        
        if canvas.dim() == 2:
            canvas = canvas.unsqueeze(0)
        if canvas.shape[0] == 1:
            canvas = canvas.expand(3, -1, -1)
        
        colored_blob = mask * color.view(3, 1, 1)
        return canvas * (1 - mask) + colored_blob


class ReactionDiffusionBlob(nn.Module):
    """
    Gray-Scott reaction-diffusion system for organic pattern generation.
    Simulates chemical reaction creating Turing patterns.
    
    Args:
        grid_size: Simulation resolution (H, W)
        pattern_preset: 'coral', 'mitosis', 'fingerprint', 'chaos', 'worms'
        dt: Simulation timestep
    """
    
    PATTERNS = {
        'coral': {'f': 0.055, 'k': 0.062, 'name': 'Coral/Soliton'},
        'mitosis': {'f': 0.0367, 'k': 0.0649, 'name': 'Mitosis'},
        'fingerprint': {'f': 0.037, 'k': 0.06, 'name': 'Fingerprint'},
        'chaos': {'f': 0.026, 'k': 0.051, 'name': 'Chaos'},
        'worms': {'f': 0.078, 'k': 0.061, 'name': 'Worms'}
    }
    
    def __init__(
        self,
        grid_size: Tuple[int, int] = (256, 256),
        pattern_preset: str = 'coral',
        dt: float = 1.0
    ):
        super().__init__()
        self.grid_size = grid_size
        self.dt = dt
        
        # Get pattern parameters
        preset = self.PATTERNS.get(pattern_preset, self.PATTERNS['coral'])
        self.f_base = preset['f']
        self.k_base = preset['k']
        
        self.D_A = 1.0
        self.D_B = 0.5
        
        H, W = grid_size
        
        # Chemical concentrations
        self.register_buffer('A', torch.ones(H, W))
        self.register_buffer('B', torch.zeros(H, W))
        
        # Laplacian kernel (9-point stencil for better stability)
        laplace = torch.tensor([
            [0.05, 0.2, 0.05],
            [0.20, -1.0, 0.20],
            [0.05, 0.2, 0.05]
        ])
        self.register_buffer('laplace_kernel', laplace.unsqueeze(0).unsqueeze(0))
        
        self._seed_perturbations()
    
    def _seed_perturbations(self, num_seeds: int = 5, radius: float = 0.1):
        """Initialize with random B concentration spots."""
        H, W = self.grid_size
        device = self.A.device
        
        self.A.fill_(1.0)
        self.B.zero_()
        
        r_pixels = int(min(H, W) * radius)
        
        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        )
        
        for _ in range(num_seeds):
            cx = torch.randint(0, W, (1,), device=device).item()
            cy = torch.randint(0, H, (1,), device=device).item()
            
            mask = ((x_coords - cx)**2 + (y_coords - cy)**2) < r_pixels**2
            self.B[mask] = 1.0
    
    def laplacian(self, X: torch.Tensor) -> torch.Tensor:
        """Compute Laplacian using convolution."""
        X_padded = X.unsqueeze(0).unsqueeze(0)
        return F.conv2d(X_padded, self.laplace_kernel, padding='same')[0, 0]
    
    def step(self, num_substeps: int = 10):
        """
        Advance simulation by num_substeps.
        
        Args:
            num_substeps: Number of simulation steps per call
        """
        for _ in range(num_substeps):
            # Compute Laplacians
            laplace_A = self.laplacian(self.A)
            laplace_B = self.laplacian(self.B)
            
            # Reaction term
            reaction = self.A * self.B * self.B
            
            # Update equations (Gray-Scott)
            self.A += self.dt * (
                self.D_A * laplace_A - reaction + self.f_base * (1 - self.A)
            )
            self.B += self.dt * (
                self.D_B * laplace_B + reaction - (self.k_base + self.f_base) * self.B
            )
            
            # Clamp to valid range
            self.A = torch.clamp(self.A, 0, 1)
            self.B = torch.clamp(self.B, 0, 1)
    
    def morph_parameters(self, t: float):
        """
        Animate feed/kill rates over time to morph patterns.
        
        Args:
            t: Time [0, 1]
        """
        # Cycle through pattern parameter space
        self.f_base = 0.03 + 0.05 * (0.5 + 0.5 * torch.sin(
            torch.tensor(t * 2 * math.pi * 2)
        ).item())
        self.k_base = 0.05 + 0.03 * (0.5 + 0.5 * torch.cos(
            torch.tensor(t * 2 * math.pi * 1.5)
        ).item())
    
    def get_pattern(self, mode: str = 'B') -> torch.Tensor:
        """
        Extract pattern for visualization.
        
        Args:
            mode: 'A', 'B', 'ratio', or 'edge'
            
        Returns:
            Pattern tensor [H, W]
        """
        if mode == 'B':
            return self.B
        elif mode == 'A':
            return self.A
        elif mode == 'ratio':
            return self.A / (self.A + self.B + 1e-6)
        elif mode == 'edge':
            grad_x = torch.gradient(self.B, dim=1)[0]
            grad_y = torch.gradient(self.B, dim=0)[0]
            return torch.sqrt(grad_x**2 + grad_y**2)
        else:
            return self.B
    
    def forward(
        self,
        t: float,
        threshold: float = 0.5,
        softness: float = 0.05,
        mode: str = 'B'
    ) -> torch.Tensor:
        """
        Generate blob mask at time t.
        
        Args:
            t: Time parameter [0, 1]
            threshold: Pattern threshold
            softness: Edge softness
            mode: Pattern extraction mode
            
        Returns:
            Blob mask [1, H, W]
        """
        # Morph parameters and step simulation
        self.morph_parameters(t)
        self.step(num_substeps=5)
        
        pattern = self.get_pattern(mode)
        
        if softness > 0:
            return torch.sigmoid((pattern - threshold) / softness).unsqueeze(0)
        else:
            return (pattern > threshold).float().unsqueeze(0)
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        t: float,
        colormap: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        mode: str = 'B'
    ) -> torch.Tensor:
        """
        Render RD pattern onto canvas with color mapping.
        
        Args:
            canvas: Background [C, H, W]
            t: Time parameter [0, 1]
            colormap: Custom color gradient [N, 3]
            alpha: Global opacity
            mode: Pattern extraction mode
            
        Returns:
            Composited image
        """
        self.morph_parameters(t)
        self.step(num_substeps=5)
        
        pattern = self.get_pattern(mode)
        
        # Apply color mapping
        if colormap is None:
            # Default: blue to yellow gradient
            pattern_expanded = pattern.unsqueeze(0)
            colored = torch.zeros(3, *self.grid_size, device=canvas.device)
            colored[0] = pattern * 0.9  # R
            colored[1] = pattern * 0.6 + 0.2  # G
            colored[2] = (1 - pattern) * 0.8 + 0.1  # B
        else:
            # Sample from colormap
            indices = (pattern * (colormap.shape[0] - 1)).long().clamp(0, colormap.shape[0] - 1)
            colored = colormap[indices].permute(2, 0, 1)
        
        mask = pattern.unsqueeze(0) * alpha
        
        if canvas.dim() == 2:
            canvas = canvas.unsqueeze(0)
        if canvas.shape[0] == 1:
            canvas = canvas.expand(3, -1, -1)
        
        return canvas * (1 - mask) + colored * mask


class VoronoiBlob(nn.Module):
    """
    Voronoi cell-based blob generator with morphing capabilities.
    Creates organic shapes from animated cell structures.
    
    Args:
        num_seeds: Number of Voronoi cells
        grid_size: Output resolution (H, W)
        metric: Distance metric ('euclidean', 'manhattan', 'chebyshev')
    """
    
    def __init__(
        self,
        num_seeds: int = 30,
        grid_size: Tuple[int, int] = (256, 256),
        metric: str = 'euclidean'
    ):
        super().__init__()
        self.num_seeds = num_seeds
        self.grid_size = grid_size
        self.metric = metric
        
        # Seed positions, weights, and velocities
        self.register_buffer('seeds', torch.rand(num_seeds, 2))
        self.register_buffer('weights', torch.ones(num_seeds))
        self.register_buffer('velocities', torch.randn(num_seeds, 2) * 0.001)
        self.register_buffer('phases', torch.rand(num_seeds) * 2 * math.pi)
    
    def compute_distance_field(
        self,
        seeds: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute distance to nearest seed for each pixel.
        
        Args:
            seeds: Optional custom seed positions [N, 2]
            
        Returns:
            min_dist: Distance to nearest seed [H, W]
            edge_dist: Difference to second nearest [H, W]
            nearest: Index of nearest seed [H, W]
        """
        H, W = self.grid_size
        device = self.seeds.device
        
        if seeds is None:
            seeds = self.seeds
        
        # Create pixel grid
        y_coords = torch.linspace(0, 1, H, device=device)
        x_coords = torch.linspace(0, 1, W, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
        
        # Compute all distances efficiently using broadcasting
        # pixels: [H, W, 2], seeds: [N, 2]
        diff = pixels.unsqueeze(2) - seeds.unsqueeze(0).unsqueeze(0)  # [H, W, N, 2]
        
        if self.metric == 'euclidean':
            distances = torch.sqrt((diff ** 2).sum(dim=-1))  # [H, W, N]
        elif self.metric == 'manhattan':
            distances = torch.abs(diff).sum(dim=-1)
        elif self.metric == 'chebyshev':
            distances = torch.abs(diff).max(dim=-1)[0]
        else:
            distances = torch.sqrt((diff ** 2).sum(dim=-1))
        
        # Apply weights
        if self.weights is not None:
            distances = distances / self.weights.view(1, 1, -1)
        
        # Get nearest and second nearest
        sorted_dist, sorted_idx = torch.sort(distances, dim=-1)
        min_dist = sorted_dist[:, :, 0]
        second_min = sorted_dist[:, :, 1] if self.num_seeds > 1 else min_dist
        nearest = sorted_idx[:, :, 0]
        
        edge_dist = second_min - min_dist
        
        return min_dist, edge_dist, nearest
    
    def animate_seeds(self, t: float, orbit_speed: float = 0.2, noise_scale: float = 0.5):
        """
        Animate seed positions with orbital motion and noise.
        
        Args:
            t: Time parameter [0, 1]
            orbit_speed: Base rotation speed
            noise_scale: Turbulence amount
        """
        device = self.seeds.device
        
        # Base orbital motion
        center = torch.tensor([0.5, 0.5], device=device)
        offsets = self.seeds - center
        radii = torch.sqrt((offsets ** 2).sum(dim=-1))
        base_angles = torch.atan2(offsets[:, 1], offsets[:, 0])
        
        # Each seed orbits at different speed based on radius
        new_angles = base_angles + t * 2 * math.pi * orbit_speed * (1 + radii)
        
        orbital_x = center[0] + radii * torch.cos(new_angles)
        orbital_y = center[1] + radii * torch.sin(new_angles)
        
        # Add noise-based wobble
        wobble_x = torch.sin(self.phases + t * 2 * math.pi * 2) * noise_scale * 0.05
        wobble_y = torch.cos(self.phases + t * 2 * math.pi * 1.5) * noise_scale * 0.05
        
        self.seeds = torch.stack([
            (orbital_x + wobble_x) % 1.0,
            (orbital_y + wobble_y) % 1.0
        ], dim=-1)
        
        # Pulsate weights
        self.weights = 1.0 + 0.3 * torch.sin(self.phases * 2 + t * 2 * math.pi * 3)
    
    def metaball_field(
        self,
        seeds: Optional[torch.Tensor] = None,
        threshold: float = 1.0
    ) -> torch.Tensor:
        """
        Compute metaball-style field from seeds.
        
        Args:
            seeds: Optional custom seed positions
            threshold: Field threshold
            
        Returns:
            Field [1, H, W]
        """
        H, W = self.grid_size
        device = self.seeds.device
        
        if seeds is None:
            seeds = self.seeds
        
        y_coords = torch.linspace(0, 1, H, device=device)
        x_coords = torch.linspace(0, 1, W, device=device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        field = torch.zeros(H, W, device=device)
        
        for i, (seed, weight) in enumerate(zip(seeds, self.weights)):
            dx = xx - seed[0]
            dy = yy - seed[1]
            r2 = dx**2 + dy**2
            
            # Metaball falloff
            influence = (weight * 0.1) ** 2 / (r2 + 0.001)
            field += influence
        
        return field.unsqueeze(0)
    
    def forward(
        self,
        t: float,
        threshold: float = 0.5,
        softness: float = 0.05,
        mode: str = 'distance'
    ) -> torch.Tensor:
        """
        Generate blob mask at time t.
        
        Args:
            t: Time parameter [0, 1]
            threshold: Field threshold
            softness: Edge softness
            mode: 'distance', 'metaball', or 'edge'
            
        Returns:
            Blob mask [1, H, W]
        """
        self.animate_seeds(t)
        
        if mode == 'metaball':
            field = self.metaball_field()
        elif mode == 'edge':
            min_dist, edge_dist, _ = self.compute_distance_field()
            field = (edge_dist < threshold).float().unsqueeze(0)
            return field
        else:
            min_dist, _, _ = self.compute_distance_field()
            # Invert and normalize distance
            max_dist = 0.5 * self.weights.mean().item()
            field = 1.0 - (min_dist / max_dist).clamp(0, 1)
            field = field.unsqueeze(0)
        
        if softness > 0:
            return torch.sigmoid((field - threshold) / softness)
        else:
            return (field > threshold).float()
    
    def render_onto(
        self,
        canvas: torch.Tensor,
        t: float,
        color: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        mode: str = 'metaball'
    ) -> torch.Tensor:
        """
        Render Voronoi blob onto canvas.
        
        Args:
            canvas: Background [C, H, W]
            t: Time parameter [0, 1]
            color: RGB color [3]
            alpha: Global opacity
            mode: Rendering mode
            
        Returns:
            Composited image
        """
        self.animate_seeds(t)
        
        if mode == 'metaball':
            field = self.metaball_field()
            mask = torch.sigmoid((field - 0.8) / 0.1) * alpha
        elif mode == 'cells':
            min_dist, edge_dist, nearest = self.compute_distance_field()
            # Color by cell
            colors = torch.rand(self.num_seeds, 3, device=canvas.device)
            cell_colors = colors[nearest].permute(2, 0, 1)
            
            if canvas.dim() == 2:
                canvas = canvas.unsqueeze(0)
            if canvas.shape[0] == 1:
                canvas = canvas.expand(3, -1, -1)
            
            # Blend with cell colors
            mask = (min_dist < 0.2).float().unsqueeze(0) * alpha
            return canvas * (1 - mask) + cell_colors * mask
        else:
            min_dist, _, _ = self.compute_distance_field()
            max_dist = 0.5 * self.weights.mean().item()
            field = 1.0 - (min_dist / max_dist).clamp(0, 1)
            mask = torch.sigmoid((field - 0.5) / 0.1) * alpha
            mask = mask.unsqueeze(0)
        
        if color is None:
            color = torch.ones(3, device=canvas.device)
        
        if canvas.dim() == 2:
            canvas = canvas.unsqueeze(0)
        if canvas.shape[0] == 1:
            canvas = canvas.expand(3, -1, -1)
        
        colored_blob = mask * color.view(3, 1, 1)
        return canvas * (1 - mask) + colored_blob


# Factory function for easy instantiation
def create_blob_generator(
    method: str,
    **kwargs
) -> nn.Module:
    """
    Factory function to create blob generators by name.
    
    Args:
        method: One of 'particle', 'gaussian', 'dla', 'rd', 'voronoi'
        **kwargs: Constructor arguments
        
    Returns:
        Blob generator instance
    """
    generators = {
        'particle': ParticleBlob,
        'gaussian': GaussianSplatBlob,
        'dla': DLABlob,
        'rd': ReactionDiffusionBlob,
        'voronoi': VoronoiBlob
    }
    
    if method not in generators:
        raise ValueError(f"Unknown method: {method}. Choose from {list(generators.keys())}")
    
    return generators[method](**kwargs)
