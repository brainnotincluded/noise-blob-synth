"""
Blob generation methods 01-05 for noise-blob-synth.
Implemented in PyTorch CUDA.

1. Metaballs - scalar field blending with falloff functions
2. SuperformulaBlob - generalized superellipse morphing
3. FourierBlob - Fourier descriptor shapes
4. RadialBlob - distortion-based morphing
5. LevelSetBlob - implicit surface evolution
"""

import torch
import torch.nn as nn
import random
import math


class BaseBlob(nn.Module):
    """Base class for all blob generators."""
    
    def __init__(self, w, h, device='cuda'):
        super().__init__()
        self.device = device
        self.w = w
        self.h = h
        self.x = random.uniform(100, w - 100)
        self.y = random.uniform(100, h - 100)
        self.color = torch.rand(3, device=device)
        
    def update(self, dt=1.0):
        """Update animation state. Override in subclass."""
        pass
    
    def generate(self, time=0):
        """Generate blob mask and color. Returns (mask, color) tensors."""
        raise NotImplementedError
    
    def render_onto(self, frame):
        """Composite blob onto frame tensor."""
        mask, color = self.generate()
        # mask: (H, W), color: (3,)
        rgb_mask = mask.unsqueeze(0) * color.view(3, 1, 1)  # (3, H, W)
        alpha = mask.unsqueeze(0)  # (1, H, W)
        frame.mul_(1 - alpha).add_(rgb_mask)
        return frame


class Metaballs(BaseBlob):
    """
    Metaballs using scalar field blending with falloff functions.
    Creates organic blobby shapes by blending multiple distance fields.
    """
    
    def __init__(self, w, h, device='cuda', num_balls=3):
        super().__init__(w, h, device)
        self.num_balls = num_balls
        self.threshold = 1.0
        
        # Initialize ball positions, radii, and velocities
        self.ball_x = nn.Parameter(torch.rand(num_balls, device=device) * (w - 200) + 100, requires_grad=False)
        self.ball_y = nn.Parameter(torch.rand(num_balls, device=device) * (h - 200) + 100, requires_grad=False)
        self.ball_r = nn.Parameter(torch.rand(num_balls, device=device) * 80 + 40, requires_grad=False)
        
        # Animation velocities
        self.vx = torch.randn(num_balls, device=device) * 20
        self.vy = torch.randn(num_balls, device=device) * 20
        self.phase = torch.rand(num_balls, device=device) * 2 * math.pi
        
    def update(self, dt=1.0):
        """Update ball positions and radii for animation."""
        self.phase += dt * 0.5
        
        # Move balls with sine wave motion
        self.ball_x.data += self.vx * dt * 0.1 + torch.sin(self.phase) * 0.5
        self.ball_y.data += self.vy * dt * 0.1 + torch.cos(self.phase * 0.7) * 0.5
        
        # Bounce off boundaries
        mask_x_low = self.ball_x < 50
        mask_x_high = self.ball_x > self.w - 50
        mask_y_low = self.ball_y < 50
        mask_y_high = self.ball_y > self.h - 50
        
        self.vx = torch.where(mask_x_low | mask_x_high, -self.vx, self.vx)
        self.vy = torch.where(mask_y_low | mask_y_high, -self.vy, self.vy)
        
        self.ball_x.data = torch.clamp(self.ball_x.data, 50, self.w - 50)
        self.ball_y.data = torch.clamp(self.ball_y.data, 50, self.h - 50)
        
        # Update center for compatibility
        self.x = self.ball_x[0].item()
        self.y = self.ball_y[0].item()
        
    def generate(self, time=0):
        """Generate metaball scalar field."""
        # Create coordinate grids
        y_grid = torch.arange(self.h, device=self.device, dtype=torch.float32).view(-1, 1)
        x_grid = torch.arange(self.w, device=self.device, dtype=torch.float32).view(1, -1)
        
        # Initialize scalar field
        field = torch.zeros(self.h, self.w, device=self.device)
        
        # Accumulate contributions from each ball
        for i in range(self.num_balls):
            dx = x_grid - self.ball_x[i]
            dy = y_grid - self.ball_y[i]
            dist_sq = dx * dx + dy * dy
            
            # Falloff function: r^2 / d^2 (classic metaball)
            r_sq = self.ball_r[i] ** 2
            contribution = r_sq / (dist_sq + 1e-6)
            field += contribution
        
        # Create mask from threshold
        mask = torch.clamp((field - self.threshold) * 2, 0, 1)
        
        return mask, self.color


class SuperformulaBlob(BaseBlob):
    """
    Generalized superellipse morphing using the superformula.
    Creates complex shapes with morphing symmetry.
    """
    
    def __init__(self, w, h, device='cuda'):
        super().__init__(w, h, device)
        
        # Superformula parameters: r(φ) = (|cos(mφ/4)/a|^n2 + |sin(mφ/4)/b|^n3)^(-1/n1)
        self.m = 5.0  # number of symmetries
        self.n1 = 0.5
        self.n2 = 1.7
        self.n3 = 1.7
        self.a = 1.0
        self.b = 1.0
        
        # Animation parameters
        self.phase = 0.0
        self.m_base = random.uniform(3, 8)
        self.n1_base = random.uniform(0.3, 2.0)
        
        # Precompute angle grid
        self._setup_angle_grid()
        
    def _setup_angle_grid(self):
        """Setup polar coordinate grids."""
        y_grid = torch.arange(self.h, device=self.device, dtype=torch.float32).view(-1, 1) - self.y
        x_grid = torch.arange(self.w, device=self.device, dtype=torch.float32).view(1, -1) - self.x
        
        self.angle_grid = torch.atan2(y_grid, x_grid)  # (H, W)
        self.dist_grid = torch.sqrt(x_grid * x_grid + y_grid * y_grid)  # (H, W)
        
    def update(self, dt=1.0):
        """Animate superformula parameters."""
        self.phase += dt * 0.3
        
        # Morph parameters over time
        self.m = self.m_base + torch.sin(torch.tensor(self.phase, device=self.device)).item() * 2
        self.n1 = self.n1_base + torch.sin(torch.tensor(self.phase * 0.7, device=self.device)).item() * 0.5
        self.n2 = 1.0 + torch.sin(torch.tensor(self.phase * 0.5, device=self.device)).item() * 1.0
        self.n3 = self.n2
        
        # Move center slowly
        self.x += torch.sin(torch.tensor(self.phase * 0.3, device=self.device)).item() * 2
        self.y += torch.cos(torch.tensor(self.phase * 0.4, device=self.device)).item() * 2
        
        # Recompute grids if center moved significantly
        self._setup_angle_grid()
        
    def generate(self, time=0):
        """Generate superformula shape."""
        phi = self.angle_grid
        
        # Superformula computation
        m_phi = self.m * phi / 4
        
        cos_term = torch.abs(torch.cos(m_phi) / self.a)
        sin_term = torch.abs(torch.sin(m_phi) / self.b)
        
        # Avoid division by zero
        sum_term = torch.pow(cos_term, self.n2) + torch.pow(sin_term, self.n3)
        sum_term = torch.clamp(sum_term, min=1e-8)
        
        radius = torch.pow(sum_term, -1.0 / (self.n1 + 1e-8))
        
        # Scale radius to pixels
        scale = 100.0
        boundary_dist = radius * scale
        
        # Create smooth mask based on distance from boundary
        diff = boundary_dist - self.dist_grid
        mask = torch.clamp(diff / 20.0 + 0.5, 0, 1)
        
        return mask, self.color


class FourierBlob(BaseBlob):
    """
    Fourier descriptor shapes using harmonic decomposition.
    Creates organic shapes from Fourier coefficients.
    """
    
    def __init__(self, w, h, device='cuda', num_harmonics=5):
        super().__init__(w, h, device)
        self.num_harmonics = num_harmonics
        
        # Fourier coefficients (amplitude, phase) for each harmonic
        self.a_coeffs = nn.Parameter(torch.randn(num_harmonics, device=device) * 0.3, requires_grad=False)
        self.b_coeffs = nn.Parameter(torch.randn(num_harmonics, device=device) * 0.3, requires_grad=False)
        self.phase_offsets = nn.Parameter(torch.rand(num_harmonics, device=device) * 2 * math.pi, requires_grad=False)
        
        # Base radius
        self.base_radius = 80.0
        
        # Animation
        self.time = 0.0
        self.anim_speeds = torch.randn(num_harmonics, device=device) * 0.5
        
        # Precompute angle grid
        self._setup_angle_grid()
        
    def _setup_angle_grid(self):
        """Setup polar coordinate grids."""
        y_grid = torch.arange(self.h, device=self.device, dtype=torch.float32).view(-1, 1) - self.y
        x_grid = torch.arange(self.w, device=self.device, dtype=torch.float32).view(1, -1) - self.x
        
        self.angle_grid = torch.atan2(y_grid, x_grid)  # (H, W)
        self.dist_grid = torch.sqrt(x_grid * x_grid + y_grid * y_grid)  # (H, W)
        
    def update(self, dt=1.0):
        """Animate Fourier coefficients."""
        self.time += dt * 0.2
        
        # Move blob slowly
        self.x += torch.sin(torch.tensor(self.time * 0.5, device=self.device)).item() * 1.5
        self.y += torch.cos(torch.tensor(self.time * 0.3, device=self.device)).item() * 1.5
        
        self._setup_angle_grid()
        
    def generate(self, time=0):
        """Generate Fourier descriptor shape."""
        phi = self.angle_grid
        
        # Compute radius using Fourier series
        radius = torch.ones_like(phi) * self.base_radius
        
        t = self.time
        for n in range(1, self.num_harmonics + 1):
            idx = n - 1
            # Time-varying coefficients
            a_n = self.a_coeffs[idx] * (1 + 0.3 * torch.sin(torch.tensor(t + idx, device=self.device)))
            b_n = self.b_coeffs[idx] * (1 + 0.3 * torch.cos(torch.tensor(t * 0.8 + idx, device=self.device)))
            
            radius += a_n * torch.cos(n * phi + self.phase_offsets[idx] + t * self.anim_speeds[idx])
            radius += b_n * torch.sin(n * phi + self.phase_offsets[idx] + t * self.anim_speeds[idx] * 0.7)
        
        radius = torch.clamp(radius, min=20.0, max=200.0)
        
        # Create mask based on radial distance
        diff = radius - self.dist_grid
        mask = torch.clamp(diff / 15.0 + 0.5, 0, 1)
        
        return mask, self.color


class RadialBlob(BaseBlob):
    """
    Distortion-based morphing using radial displacement.
    Creates pulsating, wavy-edged blobs.
    """
    
    def __init__(self, w, h, device='cuda', num_waves=6):
        super().__init__(w, h, device)
        self.num_waves = num_waves
        
        # Wave parameters: amplitude, frequency, phase, speed
        self.wave_amp = torch.rand(num_waves, device=device) * 15 + 5
        self.wave_freq = torch.arange(1, num_waves + 1, device=device).float() * 0.5
        self.wave_phase = torch.rand(num_waves, device=device) * 2 * math.pi
        self.wave_speed = torch.randn(num_waves, device=device) * 0.5 + 1.0
        
        # Base shape parameters
        self.base_radius = 70.0
        self.pulse_speed = random.uniform(0.5, 1.5)
        self.pulse_phase = 0.0
        
        # Precompute angle grid
        self._setup_angle_grid()
        
    def _setup_angle_grid(self):
        """Setup polar coordinate grids."""
        y_grid = torch.arange(self.h, device=self.device, dtype=torch.float32).view(-1, 1) - self.y
        x_grid = torch.arange(self.w, device=self.device, dtype=torch.float32).view(1, -1) - self.x
        
        self.angle_grid = torch.atan2(y_grid, x_grid)  # (H, W)
        self.dist_grid = torch.sqrt(x_grid * x_grid + y_grid * y_grid)  # (H, W)
        
    def update(self, dt=1.0):
        """Animate wave parameters and position."""
        self.pulse_phase += dt * self.pulse_speed * 0.5
        
        # Update wave phases
        self.wave_phase += self.wave_speed * dt * 0.3
        
        # Move with orbital motion
        self.x += torch.sin(torch.tensor(self.pulse_phase * 0.5, device=self.device)).item() * 2
        self.y += torch.cos(torch.tensor(self.pulse_phase * 0.3, device=self.device)).item() * 2
        
        self._setup_angle_grid()
        
    def generate(self, time=0):
        """Generate radial distortion blob."""
        phi = self.angle_grid
        
        # Base radius with pulse
        pulse = 1.0 + 0.15 * torch.sin(torch.tensor(self.pulse_phase, device=self.device))
        radius = self.base_radius * pulse
        
        # Add wave distortions
        for i in range(self.num_waves):
            wave = self.wave_amp[i] * torch.sin(
                self.wave_freq[i] * phi + self.wave_phase[i]
            )
            radius = radius + wave
        
        # Ensure positive radius
        radius = torch.clamp(radius, min=30.0)
        
        # Create mask
        diff = radius - self.dist_grid
        mask = torch.clamp(diff / 20.0 + 0.5, 0, 1)
        
        return mask, self.color


class LevelSetBlob(BaseBlob):
    """
    Implicit surface evolution using level set methods.
    Creates evolving shapes through curvature-driven flow.
    """
    
    def __init__(self, w, h, device='cuda'):
        super().__init__(w, h, device)
        
        # Initialize signed distance field
        self.resolution = 200  # Grid resolution for level set
        self._init_sdf()
        
        # Evolution parameters
        self.curvature_weight = 0.5
        self.advection_weight = 1.0
        self.time = 0.0
        
        # Position drift
        self.vx = random.uniform(-1, 1) * 20
        self.vy = random.uniform(-1, 1) * 20
        
    def _init_sdf(self):
        """Initialize signed distance field."""
        # Create coarse grid
        y = torch.linspace(-1, 1, self.resolution, device=self.device)
        x = torch.linspace(-1, 1, self.resolution, device=self.device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Multiple overlapping circles for interesting topology
        self.sdf = torch.ones(self.resolution, self.resolution, device=self.device) * 2
        
        num_circles = random.randint(2, 4)
        for _ in range(num_circles):
            cx = random.uniform(-0.5, 0.5)
            cy = random.uniform(-0.5, 0.5)
            r = random.uniform(0.2, 0.4)
            
            dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) - r
            self.sdf = torch.minimum(self.sdf, dist)
        
        self.sdf = self.sdf.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W) for conv operations
        
    def update(self, dt=1.0):
        """Evolve level set using curvature flow."""
        self.time += dt * 0.1
        
        # Position update
        self.x += self.vx * dt * 0.1
        self.y += self.vy * dt * 0.1
        
        # Bounce
        if self.x < 100 or self.x > self.w - 100:
            self.vx *= -1
        if self.y < 100 or self.y > self.h - 100:
            self.vy *= -1
            
        # Level set evolution (simplified)
        self._evolve_sdf(dt)
        
    def _evolve_sdf(self, dt):
        """Apply curvature-driven evolution to SDF."""
        # Compute gradient using Sobel operators
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                                device=self.device, dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                                device=self.device, dtype=torch.float32).view(1, 1, 3, 3)
        
        # Pad for convolution
        sdf_padded = torch.nn.functional.pad(self.sdf, (1, 1, 1, 1), mode='replicate')
        
        # Compute gradients
        grad_x = torch.nn.functional.conv2d(sdf_padded, sobel_x) / 8
        grad_y = torch.nn.functional.conv2d(sdf_padded, sobel_y) / 8
        
        # Curvature approximation (divergence of normalized gradient)
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        nx = grad_x / grad_mag
        ny = grad_y / grad_mag
        
        # Simple curvature: Laplacian
        laplacian_kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], 
                                         device=self.device, dtype=torch.float32).view(1, 1, 3, 3)
        curvature = torch.nn.functional.conv2d(sdf_padded, laplacian_kernel)
        
        # Advection term (sinusoidal flow)
        advection = torch.sin(self.sdf * 3 + self.time) * 0.1
        
        # Update SDF
        delta = self.curvature_weight * curvature + self.advection_weight * advection
        self.sdf = self.sdf + delta * dt * 0.1
        
        # Re-initialization (approximate) - preserve as SDF
        # Just clamp to avoid drift
        self.sdf = torch.clamp(self.sdf, -2, 2)
        
    def generate(self, time=0):
        """Generate blob from level set SDF."""
        # Upsample SDF to full resolution
        full_sdf = torch.nn.functional.interpolate(
            self.sdf, size=(self.h, self.w), mode='bilinear', align_corners=False
        )
        full_sdf = full_sdf.squeeze()
        
        # Center the SDF on blob position
        y_grid = torch.arange(self.h, device=self.device, dtype=torch.float32).view(-1, 1)
        x_grid = torch.arange(self.w, device=self.device, dtype=torch.float32).view(1, -1)
        
        # Map position to normalized coordinates
        cx_norm = (self.x / self.w) * 2 - 1
        cy_norm = (self.y / self.h) * 2 - 1
        
        # Shift SDF (approximate by sampling offset - simplified)
        scale = min(self.w, self.h) / 2 * 0.6  # Scale factor
        
        # Create distance from center field for masking
        dx = x_grid - self.x
        dy = y_grid - self.y
        dist_from_center = torch.sqrt(dx * dx + dy * dy)
        
        # Combine: SDF values determine boundary
        # Positive inside, negative outside
        sdf_resampled = -full_sdf  # Invert so positive is inside
        
        # Smooth step to create mask
        mask = torch.clamp((sdf_resampled + 0.1) * 5, 0, 1)
        
        # Fade out far from center
        center_fade = torch.clamp(1 - dist_from_center / (scale * 2), 0, 1)
        mask = mask * center_fade
        
        return mask, self.color


# Factory function for convenience
def create_blob(blob_type, w, h, device='cuda', **kwargs):
    """Create a blob instance by type name."""
    blob_classes = {
        'metaballs': Metaballs,
        'superformula': SuperformulaBlob,
        'fourier': FourierBlob,
        'radial': RadialBlob,
        'levelset': LevelSetBlob,
    }
    
    if blob_type.lower() not in blob_classes:
        raise ValueError(f"Unknown blob type: {blob_type}. Available: {list(blob_classes.keys())}")
    
    return blob_classes[blob_type.lower()](w, h, device, **kwargs)


if __name__ == "__main__":
    # Simple test
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Testing blobs on device: {device}")
    
    w, h = 512, 512
    
    # Test each blob type
    blobs = [
        Metaballs(w, h, device, num_balls=3),
        SuperformulaBlob(w, h, device),
        FourierBlob(w, h, device, num_harmonics=5),
        RadialBlob(w, h, device, num_waves=6),
        LevelSetBlob(w, h, device),
    ]
    
    for blob in blobs:
        print(f"\nTesting {blob.__class__.__name__}...")
        blob.update(dt=1.0)
        mask, color = blob.generate(time=0)
        print(f"  Mask shape: {mask.shape}, Color: {color}")
        print(f"  Mask range: [{mask.min():.3f}, {mask.max():.3f}]")
        
        # Test render
        frame = torch.zeros(3, h, w, device=device)
        blob.render_onto(frame)
        print(f"  Frame rendered, mean value: {frame.mean():.3f}")
