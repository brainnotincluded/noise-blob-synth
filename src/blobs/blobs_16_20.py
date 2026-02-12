"""
Advanced Blob Generation Methods 16-20

16. ClothBlob - PBD soft body simulation
17. CellularAutomataBlob - neural CA patterns  
18. FractalBlob - fBm boundary displacement
19. BezierBlob - patch deformation
20. NeuralSDFBlob - MLP-based shapes

All implementations are GPU-accelerated PyTorch nn.Module classes
with time-based morphing and render_onto compositing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Union, Callable
from dataclasses import dataclass


# =============================================================================
# Base Classes and Utilities
# =============================================================================

@dataclass
class BlobConfig:
    """Configuration for blob generation"""
    width: int = 512
    height: int = 512
    device: Union[str, torch.device] = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype: torch.dtype = torch.float32


class BaseBlob(nn.Module):
    """Base class for all blob generators"""
    
    def __init__(self, config: Optional[BlobConfig] = None):
        super().__init__()
        self.config = config or BlobConfig()
        self.device = torch.device(self.config.device)
        self.register_buffer('grid_y', torch.linspace(-1, 1, self.config.height))
        self.register_buffer('grid_x', torch.linspace(-1, 1, self.config.width))
    
    def get_meshgrid(self, batch_size: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get coordinate meshgrid for current resolution"""
        y, x = torch.meshgrid(self.grid_y, self.grid_x, indexing='ij')
        y = y.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1)
        x = x.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1)
        return y.to(self.device), x.to(self.device)
    
    def forward(self, time: float = 0.0, center: Optional[Tuple[float, float]] = None,
                radius: float = 0.3, **kwargs) -> torch.Tensor:
        """Generate blob mask at given time
        
        Args:
            time: Animation time in seconds
            center: (x, y) normalized coordinates [-1, 1]
            radius: Base blob radius
            
        Returns:
            Blob mask tensor [1, 1, H, W]
        """
        raise NotImplementedError
    
    def render_onto(self, canvas: torch.Tensor, blob_mask: torch.Tensor,
                    color: Optional[torch.Tensor] = None,
                    blend_mode: str = 'alpha') -> torch.Tensor:
        """Composite blob onto existing canvas
        
        Args:
            canvas: [B, C, H, W] background image
            blob_mask: [B, 1, H, W] blob alpha mask
            color: [B, C, 1, 1] or [C] blob color
            blend_mode: 'alpha', 'add', 'multiply', 'screen'
            
        Returns:
            Composited image [B, C, H, W]
        """
        if color is None:
            color = torch.tensor([0.3, 0.6, 1.0], device=blob_mask.device).view(1, 3, 1, 1)
        elif color.dim() == 1:
            color = color.view(1, -1, 1, 1)
        
        # Expand color to match canvas
        color = color.expand(canvas.shape[0], -1, canvas.shape[2], canvas.shape[3])
        
        if blend_mode == 'alpha':
            # Standard alpha compositing
            return canvas * (1 - blob_mask) + color * blob_mask
        elif blend_mode == 'add':
            return torch.clamp(canvas + color * blob_mask, 0, 1)
        elif blend_mode == 'multiply':
            return canvas * (1 - blob_mask + color * blob_mask)
        elif blend_mode == 'screen':
            inv_blob = 1 - blob_mask
            inv_color = 1 - color
            return 1 - (inv_blob * inv_color)
        else:
            raise ValueError(f"Unknown blend_mode: {blend_mode}")


# =============================================================================
# 16. ClothBlob - PBD Soft Body Simulation
# =============================================================================

class ClothBlob(BaseBlob):
    """Position Based Dynamics soft body simulation blob
    
    Simulates a grid of particles connected by distance constraints,
    creating organic jiggly blob shapes with physically plausible motion.
    
    Args:
        config: BlobConfig instance
        grid_res: Particle grid resolution (default: 32)
        stiffness: Constraint stiffness 0-1 (default: 0.8)
        damping: Velocity damping 0-1 (default: 0.98)
        solver_iterations: PBD solver iterations (default: 8)
    """
    
    def __init__(self, config: Optional[BlobConfig] = None, 
                 grid_res: int = 32, stiffness: float = 0.8,
                 damping: float = 0.98, solver_iterations: int = 8):
        super().__init__(config)
        self.grid_res = grid_res
        self.stiffness = stiffness
        self.damping = damping
        self.solver_iterations = solver_iterations
        
        # Initialize particle grid
        self._init_particles()
        
    def _init_particles(self):
        """Initialize particle positions and constraints"""
        res = self.grid_res
        # Create spherical control points for blob shape
        theta = torch.linspace(0, math.pi, res)
        phi = torch.linspace(0, 2 * math.pi, res)
        theta, phi = torch.meshgrid(theta, phi, indexing='ij')
        
        # Spherical coordinates to cartesian
        x = torch.sin(theta) * torch.cos(phi)
        y = torch.sin(theta) * torch.sin(phi)
        z = torch.cos(theta)
        
        # Store as particle positions [res*res, 3]
        positions = torch.stack([x.flatten(), y.flatten(), z.flatten()], dim=-1)
        self.register_buffer('rest_positions', positions.to(self.device))
        
        # Current positions and velocities
        self.register_buffer('positions', positions.clone().to(self.device))
        self.register_buffer('prev_positions', positions.clone().to(self.device))
        
        # Build constraint indices (neighbors in grid)
        constraints = []
        for i in range(res):
            for j in range(res):
                idx = i * res + j
                # Connect to right neighbor
                if j < res - 1:
                    constraints.append([idx, idx + 1])
                # Connect to bottom neighbor
                if i < res - 1:
                    constraints.append([idx, idx + res])
                # Diagonal for structural stability
                if i < res - 1 and j < res - 1:
                    constraints.append([idx, idx + res + 1])
        
        if constraints:
            constraints = torch.tensor(constraints, dtype=torch.long)
            self.register_buffer('constraints', constraints.to(self.device))
            
            # Compute rest lengths
            c = constraints
            rest_lengths = torch.norm(
                self.rest_positions[c[:, 0]] - self.rest_positions[c[:, 1]], 
                dim=1
            )
            self.register_buffer('rest_lengths', rest_lengths.to(self.device))
        else:
            self.register_buffer('constraints', torch.zeros((0, 2), dtype=torch.long))
            self.register_buffer('rest_lengths', torch.zeros(0))
    
    def _solve_constraints(self):
        """PBD constraint solver iteration"""
        if self.constraints.numel() == 0:
            return
            
        c = self.constraints
        p0 = self.positions[c[:, 0]]
        p1 = self.positions[c[:, 1]]
        
        delta = p1 - p0
        dist = torch.norm(delta, dim=1, keepdim=True) + 1e-8
        
        # Distance constraint correction
        diff = (dist - self.rest_lengths.unsqueeze(1)) / dist
        correction = delta * diff * self.stiffness * 0.5
        
        # Apply corrections (Jacobi iteration)
        corr0 = torch.zeros_like(self.positions)
        corr1 = torch.zeros_like(self.positions)
        
        corr0.index_add_(0, c[:, 0], correction)
        corr1.index_add_(0, c[:, 1], -correction)
        
        self.positions += corr0 + corr1
    
    def _simulate_step(self, dt: float, forces: torch.Tensor):
        """Single PBD simulation step"""
        # Verlet integration / XPBD
        velocity = (self.positions - self.prev_positions) / dt
        velocity = velocity * self.damping + forces * dt
        
        self.prev_positions = self.positions.clone()
        self.positions = self.positions + velocity * dt
        
        # Constraint solving
        for _ in range(self.solver_iterations):
            self._solve_constraints()
    
    def forward(self, time: float = 0.0, center: Optional[Tuple[float, float]] = None,
                radius: float = 0.3, **kwargs) -> torch.Tensor:
        """Generate cloth blob at given time"""
        batch_size = kwargs.get('batch_size', 1)
        
        # Time-based forces (breathing, turbulence)
        t = time
        
        # External forces: gravity, breathing pressure, turbulence
        gravity = torch.tensor([0.0, -0.5, 0.0], device=self.device)
        
        # Breathing force - radial expansion/contraction
        breath_phase = math.sin(t * 2.0) * 0.3
        radial_dirs = F.normalize(self.rest_positions, dim=1)
        breathing_force = radial_dirs * breath_phase
        
        # Turbulence
        noise_scale = 0.5
        turbulence = torch.randn_like(self.positions) * noise_scale * 0.1
        turbulence[:, 0] *= torch.sin(t * 3.0 + self.positions[:, 1] * 5.0)
        turbulence[:, 1] *= torch.cos(t * 2.5 + self.positions[:, 0] * 5.0)
        turbulence[:, 2] *= torch.sin(torch.tensor(t * 4.0))
        
        # Combined forces
        forces = gravity.unsqueeze(0).expand(self.positions.shape[0], -1)
        forces = forces + breathing_force + turbulence
        
        # Simulate multiple substeps
        dt = 0.016  # 60fps
        for _ in range(3):
            self._simulate_step(dt, forces)
        
        # Project 3D positions to 2D blob mask
        return self._project_to_mask(center, radius)
    
    def _project_to_mask(self, center: Optional[Tuple[float, float]], 
                         radius: float) -> torch.Tensor:
        """Project 3D particle positions to 2D SDF blob mask"""
        y_grid, x_grid = self.get_meshgrid()
        
        if center is None:
            cx, cy = 0.0, 0.0
        else:
            cx, cy = center
        
        # Project 3D positions to 2D (simple perspective)
        pos_2d = self.positions[:, [0, 1]]  # Take XY
        pos_2d = pos_2d * radius + torch.tensor([cx, cy], device=self.device)
        
        # Compute SDF from points using smooth minimum
        xy = torch.cat([x_grid, y_grid], dim=1)  # [1, 2, H, W]
        xy = xy.permute(0, 2, 3, 1)  # [1, H, W, 2]
        
        # Vectorized distance computation
        pos_expanded = pos_2d.view(1, 1, -1, 2)  # [1, 1, N, 2]
        xy_expanded = xy.unsqueeze(3)  # [1, H, W, 1, 2]
        
        dists = torch.norm(xy_expanded - pos_expanded, dim=-1)  # [1, H, W, N]
        
        # Smooth minimum for metaball-like effect
        k = 0.1  # Smoothing factor
        smooth_min = -k * torch.logsumexp(-dists / k, dim=-1, keepdim=True)
        
        # Convert to blob mask
        mask = torch.sigmoid(-smooth_min * 10 + 3)
        
        return mask.permute(0, 3, 1, 2)  # [1, 1, H, W]


# =============================================================================
# 17. CellularAutomataBlob - Neural CA Patterns
# =============================================================================

class CellularAutomataBlob(BaseBlob):
    """Neural Cellular Automata blob generator
    
    Uses learned update rules to grow organic blob patterns from a seed.
    Inspired by "Growing Neural Cellular Automata" (Mordvintsev et al., 2020).
    
    Args:
        config: BlobConfig instance
        state_channels: Number of CA state channels (default: 16)
        hidden_channels: Hidden layer size (default: 128)
        fire_rate: Update probability per cell (default: 0.5)
        num_steps: CA steps per frame (default: 8)
    """
    
    def __init__(self, config: Optional[BlobConfig] = None,
                 state_channels: int = 16, hidden_channels: int = 128,
                 fire_rate: float = 0.5, num_steps: int = 8):
        super().__init__(config)
        self.state_channels = state_channels
        self.hidden_channels = hidden_channels
        self.fire_rate = fire_rate
        self.num_steps = num_steps
        
        # Perception filters (Sobel for gradients)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32).view(1, 1, 3, 3)
        
        self.register_buffer('sobel_x', sobel_x.to(self.device))
        self.register_buffer('sobel_y', sobel_y.to(self.device))
        
        # Update network (perception -> state update)
        # Input: state_channels * 3 (identity + sobel_x + sobel_y)
        in_channels = state_channels * 3
        
        self.update_net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, state_channels, 1, bias=False)
        ).to(self.device)
        
        # Initialize update net to small updates (stability)
        with torch.no_grad():
            self.update_net[-1].weight.fill_(0)
        
        # CA state buffer
        self._init_state()
    
    def _init_state(self):
        """Initialize CA state with seed"""
        H, W = self.config.height, self.config.width
        state = torch.zeros(1, self.state_channels, H, W, device=self.device)
        
        # Seed in center (alpha channel = 1)
        cy, cx = H // 2, W // 2
        state[0, 3, cy-2:cy+3, cx-2:cx+3] = 1.0
        
        # Initialize RGB channels with gradient
        y_coords = torch.linspace(-1, 1, 5, device=self.device)
        x_coords = torch.linspace(-1, 1, 5, device=self.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        state[0, 0, cy-2:cy+3, cx-2:cx+3] = (xx + 1) / 2  # R
        state[0, 1, cy-2:cy+3, cx-2:cx+3] = (yy + 1) / 2  # G
        state[0, 2, cy-2:cy+3, cx-2:cx+3] = 0.5  # B
        
        self.register_buffer('state', state)
    
    def _perceive(self, state: torch.Tensor) -> torch.Tensor:
        """Apply perception filters (identity + Sobel gradients)"""
        batch_size = state.shape[0]
        channels = state.shape[1]
        
        # Apply sobel filters to each channel
        grad_x = F.conv2d(state, self.sobel_x.expand(channels, 1, 3, 3), 
                         padding=1, groups=channels)
        grad_y = F.conv2d(state, self.sobel_y.expand(channels, 1, 3, 3),
                         padding=1, groups=channels)
        
        # Concatenate: state, grad_x, grad_y
        return torch.cat([state, grad_x, grad_y], dim=1)
    
    def _update_step(self, state: torch.Tensor) -> torch.Tensor:
        """Single CA update step"""
        # Perception
        perception = self._perceive(state)
        
        # Neural update
        dx = self.update_net(perception)
        
        # Stochastic update (fire_rate)
        if self.training:
            mask = (torch.rand_like(state[:, :1]) < self.fire_rate).float()
        else:
            # Deterministic for inference
            mask = torch.ones_like(state[:, :1]) * self.fire_rate
        
        # Alive mask: max pool alpha channel > 0.1
        alive_mask = (F.max_pool2d(state[:, 3:4], 3, stride=1, padding=1) > 0.1).float()
        
        # Update state
        new_state = state + dx * mask
        new_state = new_state * alive_mask
        
        return new_state
    
    def forward(self, time: float = 0.0, center: Optional[Tuple[float, float]] = None,
                radius: float = 0.3, **kwargs) -> torch.Tensor:
        """Generate CA blob at given time"""
        # Time influences initial seed and growth pattern
        t = time
        
        # Reset state with time-varying seed
        H, W = self.config.height, self.config.width
        cy, cx = H // 2, W // 2
        
        # Apply center offset
        if center is not None:
            cx = int((center[0] + 1) / 2 * W)
            cy = int((center[1] + 1) / 2 * H)
        
        # Time-varying seed pattern
        seed_size = max(3, int(5 + math.sin(t * 2) * 2))
        seed_radius = seed_size // 2
        
        self.state.fill_(0)
        
        # Ensure bounds
        y1, y2 = max(0, cy - seed_radius), min(H, cy + seed_radius + 1)
        x1, x2 = max(0, cx - seed_radius), min(W, cx + seed_radius + 1)
        
        if y2 > y1 and x2 > x1:
            self.state[0, 3, y1:y2, x1:x2] = 1.0
            
            # Time-varying colors
            phase_r = (math.sin(t) + 1) / 2
            phase_g = (math.cos(t * 0.7) + 1) / 2
            phase_b = (math.sin(t * 1.3) + 1) / 2
            
            self.state[0, 0, y1:y2, x1:x2] = phase_r
            self.state[0, 1, y1:y2, x1:x2] = phase_g
            self.state[0, 2, y1:y2, x1:x2] = phase_b
        
        # Time-modulated steps (grows over time then stabilizes)
        steps = min(self.num_steps, int(4 + abs(math.sin(t * 0.5)) * self.num_steps))
        
        # Run CA steps
        for _ in range(steps):
            self.state = self._update_step(self.state)
        
        # Extract alpha mask
        alpha = torch.clamp(self.state[:, 3:4], 0, 1)
        
        # Apply radius scaling via distance transform approximation
        if radius != 0.3:
            y_grid, x_grid = self.get_meshgrid()
            cx_norm = (cx / W) * 2 - 1
            cy_norm = (cy / H) * 2 - 1
            dist = torch.sqrt((x_grid - cx_norm) ** 2 + (y_grid - cy_norm) ** 2)
            scale_mask = (dist < radius * 3).float()
            alpha = alpha * scale_mask
        
        return alpha


# =============================================================================
# 18. FractalBlob - fBm Boundary Displacement
# =============================================================================

class FractalBlob(BaseBlob):
    """Fractal Brownian Motion blob with domain warping
    
    Uses multiple octaves of noise to create self-similar boundary detail,
    with domain warping for complex organic shapes.
    
    Args:
        config: BlobConfig instance
        octaves: Number of noise octaves (default: 5)
        lacunarity: Frequency multiplier per octave (default: 2.0)
        gain: Amplitude decay per octave (default: 0.5)
        warp_strength: Domain warping intensity (default: 0.3)
        noise_type: 'simplex' or 'value' (default: 'simplex')
    """
    
    def __init__(self, config: Optional[BlobConfig] = None,
                 octaves: int = 5, lacunarity: float = 2.0,
                 gain: float = 0.5, warp_strength: float = 0.3,
                 noise_type: str = 'simplex'):
        super().__init__(config)
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.gain = gain
        self.warp_strength = warp_strength
        self.noise_type = noise_type
        
        # Precompute permutation table for simplex noise
        self._init_noise()
    
    def _init_noise(self):
        """Initialize noise lookup tables"""
        # Permutation table for simplex-like noise
        perm = torch.arange(256, dtype=torch.int32)
        perm = torch.randperm(256)
        perm = torch.cat([perm, perm])  # 512 for safe indexing
        self.register_buffer('perm', perm.to(self.device))
        
        # Gradients
        grad = torch.randn(256, 2)
        grad = grad / (grad.norm(dim=1, keepdim=True) + 1e-8)
        self.register_buffer('grad', grad.to(self.device))
    
    def _hash(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Hash function for noise"""
        return self_perm[(x.int() & 255) + self_perm[y.int() & 255] & 255]
    
    def _value_noise(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """2D value noise"""
        x0, y0 = x.floor(), y.floor()
        xf, yf = x - x0, y - y0
        
        # Hash coordinates
        h00 = self.perm[(x0.int() & 255) + self.perm[y0.int() & 255]]
        h10 = self.perm[((x0 + 1).int() & 255) + self.perm[y0.int() & 255]]
        h01 = self.perm[(x0.int() & 255) + self.perm[(y0 + 1).int() & 255]]
        h11 = self.perm[((x0 + 1).int() & 255) + self.perm[(y0 + 1).int() & 255]]
        
        # Smooth interpolation
        u = xf * xf * (3 - 2 * xf)
        v = yf * yf * (3 - 2 * yf)
        
        # Convert hash to float [-1, 1]
        n00 = h00.float() / 127.5 - 1
        n10 = h10.float() / 127.5 - 1
        n01 = h01.float() / 127.5 - 1
        n11 = h11.float() / 127.5 - 1
        
        # Bilinear interpolation
        nx0 = n00 * (1 - u) + n10 * u
        nx1 = n01 * (1 - u) + n11 * u
        
        return nx0 * (1 - v) + nx1 * v
    
    def _simplex_noise(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Simplified simplex noise"""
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
        
        # Determine which simplex we're in
        i1 = (x0 > y0).float()
        j1 = 1 - i1
        
        # Offsets
        x1 = x0 - i1 + G2
        y1 = y0 - j1 + G2
        x2 = x0 - 1 + 2 * G2
        y2 = y0 - 1 + 2 * G2
        
        # Hash
        ii = i.int() & 255
        jj = j.int() & 255
        
        gi0 = self.perm[ii + self.perm[jj]] & 7
        gi1 = self.perm[ii + i1.int() + self.perm[jj + j1.int()]] & 7
        gi2 = self.perm[ii + 1 + self.perm[jj + 1]] & 7
        
        # Calculate gradients
        def grad_dot(gi, x, y):
            grads = torch.tensor([
                [1, 1], [-1, 1], [1, -1], [-1, -1],
                [1, 0], [-1, 0], [0, 1], [0, -1]
            ], device=x.device, dtype=x.dtype)
            g = grads[gi.long()]
            return g[..., 0] * x + g[..., 1] * y
        
        n0 = grad_dot(gi0, x0, y0)
        n1 = grad_dot(gi1, x1, y1)
        n2 = grad_dot(gi2, x2, y2)
        
        # Contribution factors
        t0 = 0.5 - x0 * x0 - y0 * y0
        t1 = 0.5 - x1 * x1 - y1 * y1
        t2 = 0.5 - x2 * x2 - y2 * y2
        
        t0 = torch.clamp(t0, min=0)
        t1 = torch.clamp(t1, min=0)
        t2 = torch.clamp(t2, min=0)
        
        t0 = t0 * t0 * t0 * t0
        t1 = t1 * t1 * t1 * t1
        t2 = t2 * t2 * t2 * t2
        
        return 70.0 * (t0 * n0 + t1 * n1 + t2 * n2)
    
    def _noise(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Select noise type"""
        if self.noise_type == 'simplex':
            return self._simplex_noise(x, y)
        else:
            return self._value_noise(x, y)
    
    def _fbm(self, x: torch.Tensor, y: torch.Tensor, z: float = 0.0) -> torch.Tensor:
        """Fractal Brownian Motion"""
        value = torch.zeros_like(x)
        amplitude = 1.0
        frequency = 1.0
        
        for i in range(self.octaves):
            if z != 0.0:
                # Use time-varying offset for 3rd dimension
                z_offset = z * frequency * 0.5
                value += amplitude * self._noise(x * frequency + z_offset, 
                                                  y * frequency + z_offset * 0.7)
            else:
                value += amplitude * self._noise(x * frequency, y * frequency)
            
            amplitude *= self.gain
            frequency *= self.lacunarity
        
        return value
    
    def _domain_warp(self, x: torch.Tensor, y: torch.Tensor, 
                     time: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply domain warping for complex shapes"""
        # First warp level
        qx = self._fbm(x + 0.0, y + 0.0, time * 0.1)
        qy = self._fbm(x + 5.2, y + 1.3, time * 0.1)
        
        # Second warp level
        rx = self._fbm(x + qx * self.warp_strength + 1.7, 
                       y + qy * self.warp_strength + 9.2, time * 0.15)
        ry = self._fbm(x + qx * self.warp_strength + 8.3,
                       y + qy * self.warp_strength + 2.8, time * 0.12)
        
        # Final displacement
        wx = x + rx * self.warp_strength
        wy = y + ry * self.warp_strength
        
        return wx, wy
    
    def forward(self, time: float = 0.0, center: Optional[Tuple[float, float]] = None,
                radius: float = 0.3, **kwargs) -> torch.Tensor:
        """Generate fractal blob at given time"""
        y_grid, x_grid = self.get_meshgrid()
        
        if center is None:
            cx, cy = 0.0, 0.0
        else:
            cx, cy = center
        
        # Normalize to center
        x = x_grid - cx
        y = y_grid - cy
        
        # Time-based rotation/flow
        t = time
        angle = t * 0.2
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        xr = x * cos_a - y * sin_a
        yr = x * sin_a + y * cos_a
        
        # Apply domain warping
        wx, wy = self._domain_warp(xr, yr, t)
        
        # Base blob distance
        base_dist = torch.sqrt(x ** 2 + y ** 2)
        
        # Fractal displacement
        displacement = self._fbm(wx, wy, t * 0.2) * 0.15
        
        # Final SDF with displacement
        sdf = base_dist - radius - displacement * radius
        
        # Convert to soft mask
        mask = torch.sigmoid(-sdf * 20)
        
        return mask


# =============================================================================
# 19. BezierBlob - Patch Deformation
# =============================================================================

class BezierBlob(BaseBlob):
    """Bicubic Bezier patch blob deformation
    
    Uses a 4x4 control point grid to define a deformable surface,
    with smooth C2 continuity guaranteed by Bezier mathematics.
    
    Args:
        config: BlobConfig instance
        control_grid_size: Control points per dimension (default: 4)
        tessellation: Surface subdivision level (default: 32)
        animation_freq: Control point oscillation frequency (default: 1.0)
    """
    
    def __init__(self, config: Optional[BlobConfig] = None,
                 control_grid_size: int = 4, tessellation: int = 32,
                 animation_freq: float = 1.0):
        super().__init__(config)
        self.control_grid_size = control_grid_size
        self.tessellation = tessellation
        self.animation_freq = animation_freq
        
        # Initialize control points in spherical arrangement
        self._init_control_points()
        
        # Precompute Bernstein basis samples
        self._precompute_basis()
    
    def _init_control_points(self):
        """Initialize control points on sphere"""
        n = self.control_grid_size
        
        # Create spherical control grid
        theta = torch.linspace(0, math.pi, n)
        phi = torch.linspace(0, 2 * math.pi, n)
        
        # Bicubic Bezier needs 4x4 grid, but we support larger
        points = torch.zeros(n, n, 3)
        
        for i in range(n):
            for j in range(n):
                u = i / (n - 1) if n > 1 else 0.5
                v = j / (n - 1) if n > 1 else 0.5
                
                # Spherical parameterization
                t = u * math.pi
                p = v * 2 * math.pi
                
                points[i, j, 0] = math.sin(t) * math.cos(p)  # x
                points[i, j, 1] = math.sin(t) * math.sin(p)  # y
                points[i, j, 2] = math.cos(t)                # z
        
        self.register_buffer('base_control_points', points.to(self.device))
        self.register_buffer('control_points', points.clone().to(self.device))
    
    def _precompute_basis(self):
        """Precompute Bernstein basis for tessellation samples"""
        n = self.control_grid_size - 1  # degree
        t = torch.linspace(0, 1, self.tessellation, device=self.device)
        
        # Bernstein polynomials B_i,n(t) for i=0..n
        basis = torch.zeros(self.control_grid_size, self.tessellation, device=self.device)
        
        for i in range(self.control_grid_size):
            basis[i] = self._bernstein(i, n, t)
        
        self.register_buffer('basis_u', basis)
        self.register_buffer('basis_v', basis.t())  # Transpose for V
    
    def _bernstein(self, i: int, n: int, t: torch.Tensor) -> torch.Tensor:
        """Bernstein polynomial B_i,n(t) = C(n,i) * t^i * (1-t)^(n-i)"""
        from math import comb
        c = comb(n, i)
        return c * (t ** i) * ((1 - t) ** (n - i))
    
    def _animate_control_points(self, time: float):
        """Animate control points based on time"""
        t = time * self.animation_freq
        n = self.control_grid_size
        
        animated = self.base_control_points.clone()
        
        for i in range(n):
            for j in range(n):
                # Per-control-point offset
                phase_x = t + i * 0.5
                phase_y = t + j * 0.5
                phase_z = t * 1.3 + i * j * 0.2
                
                # Different frequency components
                offset = torch.tensor([
                    math.sin(phase_x) * 0.15 + math.sin(phase_x * 2.3) * 0.05,
                    math.cos(phase_y) * 0.15 + math.cos(phase_y * 1.7) * 0.05,
                    math.sin(phase_z) * 0.1
                ], device=self.device)
                
                # Breathing component
                breath = 1.0 + math.sin(t * 2) * 0.1
                animated[i, j] = animated[i, j] * breath + offset
        
        self.control_points = animated
    
    def _evaluate_surface(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Evaluate Bezier surface at (u, v) parameters"""
        n = self.control_grid_size
        degree = n - 1
        
        # Compute Bernstein basis at u, v
        bu = torch.zeros(n, device=u.device)
        bv = torch.zeros(n, device=v.device)
        
        for i in range(n):
            bu[i] = self._bernstein(i, degree, torch.tensor([u], device=u.device))[0]
            bv[i] = self._bernstein(i, degree, torch.tensor([v], device=v.device))[0]
        
        # Evaluate surface point
        point = torch.zeros(3, device=u.device)
        for i in range(n):
            for j in range(n):
                point += bu[i] * bv[j] * self.control_points[i, j]
        
        return point
    
    def _compute_normal(self, u: float, v: float) -> torch.Tensor:
        """Compute surface normal via partial derivatives"""
        n = self.control_grid_size
        degree = n - 1
        
        eps = 0.001
        
        # Partial derivatives
        du = (self._evaluate_surface(torch.tensor(u + eps), torch.tensor(v)) - 
              self._evaluate_surface(torch.tensor(u - eps), torch.tensor(v))) / (2 * eps)
        dv = (self._evaluate_surface(torch.tensor(u), torch.tensor(v + eps)) - 
              self._evaluate_surface(torch.tensor(u), torch.tensor(v - eps))) / (2 * eps)
        
        normal = torch.cross(du, dv)
        return F.normalize(normal.unsqueeze(0), dim=0).squeeze()
    
    def forward(self, time: float = 0.0, center: Optional[Tuple[float, float]] = None,
                radius: float = 0.3, **kwargs) -> torch.Tensor:
        """Generate Bezier blob at given time"""
        y_grid, x_grid = self.get_meshgrid()
        
        if center is None:
            cx, cy = 0.0, 0.0
        else:
            cx, cy = center
        
        # Animate control points
        self._animate_control_points(time)
        
        # Sample surface points
        H, W = self.config.height, self.config.width
        mask = torch.zeros(1, 1, H, W, device=self.device)
        
        # Vectorized sampling at tessellation resolution
        t_res = self.tessellation
        u_samples = torch.linspace(0, 1, t_res, device=self.device)
        v_samples = torch.linspace(0, 1, t_res, device=self.device)
        
        # Evaluate all surface points
        points = []
        normals = []
        
        for u in u_samples:
            for v in v_samples:
                p = self._evaluate_surface(u, v)
                points.append(p)
        
        points = torch.stack(points)  # [t_res^2, 3]
        
        # Project to 2D (simple perspective)
        points_2d = points[:, :2] * radius + torch.tensor([cx, cy], device=self.device)
        
        # Create SDF from surface samples
        xy = torch.cat([x_grid, y_grid], dim=1).permute(0, 2, 3, 1)  # [1, H, W, 2]
        
        # Distance to nearest surface point
        points_expanded = points_2d.view(1, 1, -1, 2)
        xy_expanded = xy.unsqueeze(3)
        
        dists = torch.norm(xy_expanded - points_expanded, dim=-1)
        min_dist = dists.min(dim=-1, keepdim=True)[0]
        
        # Convert to blob mask
        mask = torch.sigmoid(-min_dist * 30 + 1)
        
        return mask.permute(0, 3, 1, 2)


# =============================================================================
# 20. NeuralSDFBlob - MLP-Based Shapes
# =============================================================================

class NeuralSDFBlob(BaseBlob):
    """Neural Signed Distance Function blob
    
    Uses a small MLP to represent shape as a continuous SDF.
    Allows smooth shape interpolation via latent code manipulation.
    
    Args:
        config: BlobConfig instance
        latent_dim: Latent code dimensionality (default: 64)
        hidden_dim: MLP hidden layer width (default: 128)
        num_layers: Number of MLP layers (default: 4)
        use_siren: Use SIREN activations (default: False)
    """
    
    def __init__(self, config: Optional[BlobConfig] = None,
                 latent_dim: int = 64, hidden_dim: int = 128,
                 num_layers: int = 4, use_siren: bool = False):
        super().__init__(config)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_siren = use_siren
        
        # Build MLP
        self._build_network()
        
        # Initialize latent codes for morphing
        self._init_latents()
    
    def _build_network(self):
        """Build the SDF MLP with explicit skip connection handling"""
        # Input: 2D coords + latent code
        in_dim = 2 + self.latent_dim
        
        # First layer
        self.fc0 = nn.Linear(in_dim, self.hidden_dim).to(self.device)
        
        # Hidden layers
        self.hidden_layers = nn.ModuleList()
        skip_at = self.num_layers // 2 - 1
        
        for i in range(self.num_layers - 2):
            if i == skip_at:
                # Skip connection layer: concat input
                self.hidden_layers.append(nn.Linear(self.hidden_dim + in_dim, self.hidden_dim).to(self.device))
            else:
                self.hidden_layers.append(nn.Linear(self.hidden_dim, self.hidden_dim).to(self.device))
        
        # Output layer
        self.fc_out = nn.Linear(self.hidden_dim, 1).to(self.device)
        
        # Activation
        if self.use_siren:
            self.activation = SineActivation()
        else:
            self.activation = nn.ReLU(inplace=True)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.use_siren:
                    # SIREN initialization
                    with torch.no_grad():
                        m.weight.uniform_(-1 / m.weight.size(1), 1 / m.weight.size(1))
                else:
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
    
    def _init_latents(self):
        """Initialize latent codes for interpolation"""
        # Multiple shape codes for morphing
        self.register_buffer('latent_a', torch.randn(self.latent_dim, device=self.device))
        self.register_buffer('latent_b', torch.randn(self.latent_dim, device=self.device))
        self.register_buffer('latent_c', torch.randn(self.latent_dim, device=self.device))
    
    def _get_latent(self, time: float, morph_mode: str = 'cycle') -> torch.Tensor:
        """Get time-varying latent code"""
        t_norm = (time % 3.0) / 3.0  # Normalize to [0, 1]
        
        if morph_mode == 'cycle':
            # Cycle through A -> B -> C -> A
            phase = t_norm * 3
            if phase < 1:
                # A to B
                alpha = phase
                return self._slerp(self.latent_a, self.latent_b, alpha)
            elif phase < 2:
                # B to C
                alpha = phase - 1
                return self._slerp(self.latent_b, self.latent_c, alpha)
            else:
                # C to A
                alpha = phase - 2
                return self._slerp(self.latent_c, self.latent_a, alpha)
        else:
            # Breathing perturbation
            base = self.latent_a
            perturbation = torch.sin(torch.arange(self.latent_dim, device=self.device) * 0.1 + time * 6.28) * 0.2
            return base + perturbation
    
    def _slerp(self, a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
        """Spherical linear interpolation"""
        a_norm = F.normalize(a, dim=0)
        b_norm = F.normalize(b, dim=0)
        
        dot = (a_norm * b_norm).sum()
        dot = torch.clamp(dot, -1, 1)
        
        theta = torch.acos(dot) * t
        
        if theta.abs() < 1e-6:
            return a
        
        c = b_norm - a_norm * dot
        c = F.normalize(c, dim=0)
        
        return a_norm * torch.cos(theta) + c * torch.sin(theta)
    
    def _forward_mlp(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through MLP with skip connection"""
        x_input = x
        
        # First layer
        x = self.activation(self.fc0(x))
        
        # Hidden layers with skip
        skip_at = self.num_layers // 2 - 1
        for i, layer in enumerate(self.hidden_layers):
            if i == skip_at:
                x = torch.cat([x, x_input], dim=-1)
            x = self.activation(layer(x))
        
        # Output
        return self.fc_out(x)
    
    def forward(self, time: float = 0.0, center: Optional[Tuple[float, float]] = None,
                radius: float = 0.3, **kwargs) -> torch.Tensor:
        """Generate Neural SDF blob at given time"""
        y_grid, x_grid = self.get_meshgrid()
        
        if center is None:
            cx, cy = 0.0, 0.0
        else:
            cx, cy = center
        
        # Normalize coordinates
        x = (x_grid - cx) / radius
        y = (y_grid - cy) / radius
        
        # Get time-varying latent code
        latent = self._get_latent(time)
        
        # Prepare input: [B, H*W, 2 + latent_dim]
        B, _, H, W = x.shape
        coords = torch.cat([x, y], dim=1)  # [B, 2, H, W]
        coords = coords.permute(0, 2, 3, 1).reshape(B, H * W, 2)
        
        # Broadcast latent
        latent_expanded = latent.unsqueeze(0).unsqueeze(0).expand(B, H * W, -1)
        
        # Concatenate
        x_input = torch.cat([coords, latent_expanded], dim=-1)
        
        # Evaluate MLP
        with torch.set_grad_enabled(self.training):
            sdf = self._forward_mlp(x_input)
        
        # Reshape to image
        sdf = sdf.reshape(B, 1, H, W)
        
        # Convert SDF to mask (negative inside, positive outside)
        mask = torch.sigmoid(-sdf * 10)
        
        return mask


class SineActivation(nn.Module):
    """SIREN sine activation: sin(30 * x)"""
    
    def __init__(self, omega: float = 30.0):
        super().__init__()
        self.omega = omega
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * x)


# =============================================================================
# Utility Functions
# =============================================================================

def create_blob(blob_type: str, **kwargs) -> BaseBlob:
    """Factory function to create blob instances
    
    Args:
        blob_type: 'cloth', 'cellular', 'fractal', 'bezier', 'neural_sdf'
        **kwargs: Configuration arguments passed to blob constructor
        
    Returns:
        Blob instance
    """
    config = kwargs.pop('config', None)
    
    blob_map = {
        'cloth': ClothBlob,
        'cellular': CellularAutomataBlob,
        'fractal': FractalBlob,
        'bezier': BezierBlob,
        'neural_sdf': NeuralSDFBlob,
    }
    
    if blob_type not in blob_map:
        raise ValueError(f"Unknown blob type: {blob_type}. Available: {list(blob_map.keys())}")
    
    return blob_map[blob_type](config=config, **kwargs)


def demo_all_blobs():
    """Demo all blob types with animation"""
    import time as tm
    
    config = BlobConfig(width=256, height=256)
    
    blobs = {
        'ClothBlob': ClothBlob(config, grid_res=16),
        'CellularAutomataBlob': CellularAutomataBlob(config),
        'FractalBlob': FractalBlob(config),
        'BezierBlob': BezierBlob(config),
        'NeuralSDFBlob': NeuralSDFBlob(config),
    }
    
    print("Demoing all blob types...")
    
    for name, blob in blobs.items():
        print(f"\n{name}:")
        blob = blob.to(config.device)
        blob.eval()
        
        # Generate at different times
        with torch.no_grad():
            for t in [0.0, 1.0, 2.0]:
                mask = blob(time=t, radius=0.3)
                coverage = mask.mean().item() * 100
                print(f"  t={t:.1f}: coverage={coverage:.1f}%")
    
    print("\nDemo complete!")


if __name__ == "__main__":
    demo_all_blobs()
