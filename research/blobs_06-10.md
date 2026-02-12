# Morphing Blob Generation Methods: Research Document 06-10

This document covers 5 advanced methods for generating morphing blobs and organic shapes, continuing the research series.

---

## 6. Particle Systems (Accumulative Blobs)

### Algorithm Description

Particle systems generate organic blob shapes through the accumulation of many simple particles that emit falloff fields. Each particle acts as a source of a scalar field that decreases with distance. When multiple particles overlap, their fields sum together, creating smooth, organic merging effects similar to metaballs.

**Core Principle:**
- Define a falloff function `g_i(x, y)` for each particle `i`
- Sum all falloff functions: `f(x, y) = Σ g_i(x, y)`
- Apply a threshold to extract the isosurface where `f(x, y) ≥ threshold`

**Common Falloff Functions:**
1. **Inverse Distance:** `g(r) = 1 / (r² + ε)`
2. **Gaussian:** `g(r) = exp(-r² / (2σ²))`
3. **Wyvill's Function:** `g(r) = (1 - r²/R²)³` for `r < R`, else 0
4. **Soft Exponential:** `g(r) = exp(-k·r)`

### Time-Based Animation Strategy

| Strategy | Description |
|----------|-------------|
| **Particle Movement** | Particles follow noise-based or physics-driven trajectories over time |
| **Lifecycle Animation** | Particles spawn, grow, move, and fade using color ramp alpha |
| **Flow Fields** | Particles follow curl noise or vector fields for organic flow |
| **Swarm Behaviors** | Flocking/boids algorithms create emergent blob shapes |
| **Texture-based** | Render particles to offscreen buffer with additive blending |

**Animation Workflow:**
1. Initialize particle system with spawn rate and lifetime
2. Update particle positions using velocity + noise
3. Render each particle as a soft radial gradient texture
4. Apply threshold shader to convert accumulated density to blob shape
5. Cycle spawn/despawn for continuous morphing

### GPU/PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class ParticleBlobSystem:
    def __init__(self, num_particles=1000, width=512, height=512):
        self.num_particles = num_particles
        self.width = width
        self.height = height
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Particle state: [x, y, vx, vy, life, max_life, size]
        self.particles = torch.zeros(num_particles, 7, device=self.device)
        self.reset_particles()
        
    def reset_particles(self):
        self.particles[:, 0] = torch.rand(self.num_particles) * self.width   # x
        self.particles[:, 1] = torch.rand(self.num_particles) * self.height  # y
        self.particles[:, 2] = (torch.rand(self.num_particles) - 0.5) * 2    # vx
        self.particles[:, 3] = (torch.rand(self.num_particles) - 0.5) * 2    # vy
        self.particles[:, 4] = torch.rand(self.num_particles)                # life
        self.particles[:, 5] = 1.0 + torch.rand(self.num_particles) * 2      # max_life
        self.particles[:, 6] = 20 + torch.rand(self.num_particles) * 30      # size
    
    def update(self, dt=0.016, noise_scale=0.01, noise_strength=0.5):
        """Update particle positions with noise-based movement"""
        p = self.particles
        
        # Simplex noise would go here; using sine approximation for demo
        time = torch.tensor([dt], device=self.device)
        noise_x = torch.sin(p[:, 1] * noise_scale + time) * noise_strength
        noise_y = torch.cos(p[:, 0] * noise_scale + time) * noise_strength
        
        p[:, 0] += p[:, 2] + noise_x  # x += vx + noise
        p[:, 1] += p[:, 3] + noise_y  # y += vy + noise
        p[:, 4] -= dt  # Decrease life
        
        # Respawn dead particles
        dead = p[:, 4] <= 0
        p[dead, 0] = torch.rand(dead.sum(), device=self.device) * self.width
        p[dead, 1] = torch.rand(dead.sum(), device=self.device) * self.height
        p[dead, 4] = p[dead, 5]  # Reset life
    
    def render(self, threshold=0.5, falloff_type='gaussian'):
        """Render particles to density field and threshold"""
        y_coords = torch.arange(self.height, device=self.device).float()
        x_coords = torch.arange(self.width, device=self.device).float()
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        density = torch.zeros(self.height, self.width, device=self.device)
        
        for i in range(0, self.num_particles, 100):  # Batch for memory
            batch = self.particles[i:i+100]
            life_ratio = (batch[:, 4] / batch[:, 5]).clamp(0, 1)
            
            for j, (px, py, _, _, life, max_life, size) in enumerate(batch):
                if life <= 0:
                    continue
                dx = xx - px
                dy = yy - py
                r2 = dx**2 + dy**2
                
                if falloff_type == 'gaussian':
                    contribution = torch.exp(-r2 / (2 * (size * life_ratio[j])**2))
                elif falloff_type == 'inverse':
                    contribution = 1.0 / (r2 + (size * 0.1)**2)
                elif falloff_type == 'wyvill':
                    r_norm = r2 / (size * life_ratio[j])**2
                    contribution = ((1 - r_norm).clamp(min=0))**3
                    
                density += contribution * (life_ratio[j] ** 2)
        
        # Apply threshold
        blob = (density >= threshold).float()
        return blob, density

# Alternative: Optimized GPU shader-style approach using convolutions
class FastParticleBlob(torch.nn.Module):
    def __init__(self, grid_size=(256, 256)):
        super().__init__()
        self.grid_size = grid_size
        # Precompute radial falloff kernel
        kernel_size = 31
        y, x = torch.meshgrid(torch.arange(kernel_size), torch.arange(kernel_size))
        center = kernel_size // 2
        r2 = (x - center)**2 + (y - center)**2
        kernel = torch.exp(-r2 / (2 * (kernel_size/4)**2))
        self.register_buffer('kernel', kernel.unsqueeze(0).unsqueeze(0))
        
    def forward(self, particle_positions, particle_strengths):
        """
        particle_positions: [B, N, 2] in normalized coordinates [0, 1]
        particle_strengths: [B, N] intensity values
        """
        B, N, _ = particle_positions.shape
        H, W = self.grid_size
        
        # Create impulse grid
        grid = torch.zeros(B, 1, H, W, device=particle_positions.device)
        
        # Scatter particles to grid
        for b in range(B):
            for i in range(N):
                px = int(particle_positions[b, i, 0].item() * (W - 1))
                py = int(particle_positions[b, i, 1].item() * (H - 1))
                if 0 <= px < W and 0 <= py < H:
                    grid[b, 0, py, px] += particle_strengths[b, i]
        
        # Convolve with falloff kernel (simulates field accumulation)
        density = F.conv2d(grid, self.kernel, padding='same')
        
        # Threshold for blob extraction
        threshold = density.mean(dim=(2, 3), keepdim=True)
        blob = (density > threshold * 0.5).float()
        
        return blob, density
```

### Parameters

| Parameter | Range | Effect |
|-----------|-------|--------|
| `num_particles` | 100-10000 | Density of field sources |
| `particle_size` | 10-100 | Influence radius of each particle |
| `threshold` | 0.1-0.9 | Blob extraction threshold (higher = tighter blobs) |
| `falloff_exponent` | 1.0-4.0 | Sharpness of particle edges |
| `spawn_rate` | 1-100 | Particles spawned per frame |
| `particle_lifetime` | 1-10 sec | Duration before respawn |
| `noise_frequency` | 0.001-0.1 | Movement turbulence scale |
| `blend_mode` | add/max/screen | How particles combine |

### Visual Style

- **Organic Fluidity:** Smooth, liquid-like transitions between shapes
- **Soft Edges:** Gaussian falloff creates natural, fuzzy boundaries  
- **Emergent Complexity:** Simple rules create complex global patterns
- **Particle Texture:** Fine-grained detail from individual particles
- **Dynamic Flow:** Constant motion and evolution of shapes
- **Applications:** Fire, smoke, water, magical effects, living organisms

---

## 7. Gaussian Splats (Elliptical Primitives)

### Algorithm Description

Gaussian splatting renders shapes by accumulating oriented 2D Gaussian primitives. Each primitive defines an elliptical region with anisotropic (direction-dependent) falloff. Unlike circular particles, splats can be stretched and rotated, allowing for more complex shape representation with fewer primitives.

**Mathematical Formulation:**

A 2D Gaussian primitive centered at `μ` with covariance matrix `Σ`:

```
f(x) = exp(-0.5 * (x - μ)ᵀ · Σ⁻¹ · (x - μ))
```

The covariance matrix `Σ` can be decomposed into:
- **Scale:** `[sx, sy]` - extents along major/minor axes
- **Rotation:** `θ` - orientation angle

```
Σ = R(θ) · S · Sᵀ · R(θ)ᵀ

where R(θ) = [[cos(θ), -sin(θ)],
              [sin(θ),  cos(θ)]]
      S = [[sx,  0],
           [ 0, sy]]
```

### Time-Based Animation Strategy

| Strategy | Description |
|----------|-------------|
| **Morphing Covariance** | Animate scale and rotation for shape shifting |
| **Position Flow** | Splats follow spline paths or flow fields |
| **Attribute Interpolation** | Blend between keyframe configurations |
| **Birth/Death Cycles** | Splats fade in/out with life-based opacity |
| **Neural Control** | Use latent codes from VAE/flow model to control splat params |

**Animation Workflow:**
1. Define splat parameters: position, scale (sx, sy), rotation, color, alpha
2. For each frame, interpolate parameters using easing functions
3. Apply turbulence to rotation for organic wobble
4. Render by accumulating Gaussian contributions
5. Composite with alpha blending

### GPU/PyTorch Implementation

```python
import torch
import torch.nn as nn
import math

class GaussianSplat2D:
    """2D Gaussian Splat for blob generation"""
    
    def __init__(self, num_splats=100, image_size=(512, 512)):
        self.num_splats = num_splats
        self.H, self.W = image_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize splat parameters
        self.positions = torch.rand(num_splats, 2, device=self.device)  # [0, 1]
        self.scales = torch.rand(num_splats, 2, device=self.device) * 0.1 + 0.02  # [0.02, 0.12]
        self.rotations = torch.rand(num_splats, device=self.device) * 2 * math.pi
        self.colors = torch.rand(num_splats, 3, device=self.device)
        self.opacities = torch.rand(num_splats, device=self.device)
        
    def compute_covariance(self, scales, rotations):
        """Build 2x2 covariance matrix from scale and rotation"""
        cos_r = torch.cos(rotations)
        sin_r = torch.sin(rotations)
        
        # Rotation matrix
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r,  cos_r], dim=-1)
        ], dim=-2)  # [N, 2, 2]
        
        # Scale matrix
        S = torch.diag_embed(scales)  # [N, 2, 2]
        
        # Covariance: R @ S @ S^T @ R^T
        Sigma = R @ S @ S.transpose(-2, -1) @ R.transpose(-2, -1)
        return Sigma
    
    def render(self, background=None):
        """Render all splats to image"""
        if background is None:
            image = torch.zeros(self.H, self.W, 3, device=self.device)
            alpha_acc = torch.zeros(self.H, self.W, device=self.device)
        else:
            image = background.clone()
            alpha_acc = torch.zeros(self.H, self.W, device=self.device)
        
        # Create pixel coordinate grid
        y_coords = torch.linspace(0, 1, self.H, device=self.device)
        x_coords = torch.linspace(0, 1, self.W, device=self.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
        
        # Render each splat
        Sigma = self.compute_covariance(self.scales, self.rotations)
        Sigma_inv = torch.inverse(Sigma + torch.eye(2, device=self.device) * 1e-6)
        
        for i in range(self.num_splats):
            # Compute offset from splat center
            offset = pixels - self.positions[i]  # [H, W, 2]
            
            # Mahalanobis distance: offset^T @ Sigma_inv @ offset
            sigma_inv = Sigma_inv[i]  # [2, 2]
            dist = torch.einsum('hwi,ij,hwj->hw', offset, sigma_inv, offset)
            
            # Gaussian weight
            weight = torch.exp(-0.5 * dist) * self.opacities[i]
            
            # Alpha blending
            image += weight.unsqueeze(-1) * self.colors[i].unsqueeze(0).unsqueeze(0)
            alpha_acc += weight
        
        # Normalize by accumulated alpha
        image = image / (alpha_acc.unsqueeze(-1) + 1e-6)
        
        return image.clamp(0, 1)
    
    def animate_splats(self, t, noise_strength=0.1):
        """Animate splats over time t [0, 1]"""
        # Orbital motion
        center = torch.tensor([0.5, 0.5], device=self.device)
        base_pos = self.positions - center
        
        angle = t * 2 * math.pi
        rotation_matrix = torch.tensor([
            [math.cos(angle), -math.sin(angle)],
            [math.sin(angle), math.cos(angle)]
        ], device=self.device)
        
        self.positions = center + base_pos @ rotation_matrix.T
        
        # Breathing scale animation
        breathe = 1 + 0.3 * torch.sin(t * 2 * math.pi + 
                                      torch.arange(self.num_splats, device=self.device))
        self.scales = self.scales * breathe.unsqueeze(-1)
        
        # Rotating splats
        self.rotations += 0.02
        
        return self.render()


# Differentiable version for optimization
class DifferentiableGaussianSplat(nn.Module):
    """Learnable Gaussian splat parameters"""
    
    def __init__(self, num_splats=50):
        super().__init__()
        self.num_splats = num_splats
        
        # Learnable parameters
        self.positions = nn.Parameter(torch.rand(num_splats, 2) * 0.8 + 0.1)
        self.log_scales = nn.Parameter(torch.randn(num_splats, 2) * 0.5 - 2)
        self.rotations = nn.Parameter(torch.rand(num_splats) * 2 * math.pi)
        self.colors = nn.Parameter(torch.rand(num_splats, 3))
        self.log_opacities = nn.Parameter(torch.randn(num_splats) - 1)
        
    def forward(self, image_size=(256, 256)):
        H, W = image_size
        
        scales = torch.exp(self.log_scales)
        opacities = torch.sigmoid(self.log_opacities)
        
        # Build covariance matrices
        cos_r = torch.cos(self.rotations)
        sin_r = torch.sin(self.rotations)
        
        R = torch.stack([
            torch.stack([cos_r, -sin_r], dim=-1),
            torch.stack([sin_r,  cos_r], dim=-1)
        ], dim=-2)
        
        S = torch.diag_embed(scales)
        Sigma = R @ S @ S.transpose(-2, -1) @ R.transpose(-2, -1)
        
        # Render loop (simplified)
        y_coords = torch.linspace(0, 1, H, device=Sigma.device)
        x_coords = torch.linspace(0, 1, W, device=Sigma.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([xx, yy], dim=-1)
        
        image = torch.zeros(H, W, 3, device=Sigma.device)
        
        for i in range(self.num_splats):
            offset = pixels - self.positions[i]
            Sigma_inv = torch.inverse(Sigma[i] + torch.eye(2, device=Sigma.device) * 1e-4)
            dist = torch.einsum('hwi,ij,hwj->hw', offset, Sigma_inv, offset)
            weight = torch.exp(-0.5 * dist.clamp(max=20)) * opacities[i]
            image += weight.unsqueeze(-1) * self.colors[i]
        
        return image.clamp(0, 1)
```

### Parameters

| Parameter | Range | Effect |
|-----------|-------|--------|
| `position` | [0, 1]² | Center of Gaussian primitive |
| `scale_x` | 0.01-0.2 | Extent along major axis |
| `scale_y` | 0.01-0.2 | Extent along minor axis |
| `rotation` | [0, 2π] | Orientation angle |
| `opacity` | 0-1 | Blending weight |
| `color` | RGB | Tint of the splat |

### Visual Style

- **Soft Elliptical Forms:** Natural, lens-like shapes
- **Anisotropic Blur:** Directional softness for motion aesthetics
- **Efficient Representation:** Complex shapes with few primitives
- ** Differentiable:** End-to-end learnable for optimization
- **Applications:** Radiance fields, soft body rendering, artistic effects, neural representations

---

## 8. Diffusion Limited Aggregation (DLA)

### Algorithm Description

Diffusion Limited Aggregation is a process where particles undergoing Brownian motion (random walks) stick together when they collide, forming fractal, branch-like structures. It models natural phenomena like crystal growth, lightning, and coral formation.

**Algorithm Steps:**
1. Place a seed particle at the center of the grid
2. Spawn a new "walker" particle at a random boundary position
3. Walker performs random walk (up/down/left/right or diagonal)
4. If walker touches an existing cluster particle, it sticks (aggregates)
5. Repeat from step 2

**Key Properties:**
- **Fractal Dimension:** DLA clusters have fractal dimension ≈ 1.71 (2D)
- **Branching:** Self-avoiding random walks create dendritic structures
- **Screening:** Tips grow faster than inner regions due to higher collision probability

### Time-Based Animation Strategy

| Strategy | Description |
|----------|-------------|
| **Growth Animation** | Show cluster forming particle by particle over time |
| **Parameter Morphing** | Animate spawn rate, stick probability, walker speed |
| **Multi-seed Competition** | Multiple growth centers competing for particles |
| **Guided Growth** | Biased random walk toward targets or along paths |
| **Thickness Animation** | Grow branches outward after initial skeleton forms |

**Animation Workflow:**
1. Initialize with seed points (single point, ring, or random)
2. For each frame, spawn and simulate multiple walkers
3. Record aggregation events with timestamps
4. Render cluster with time-based coloring (age gradient)
5. Post-process: blur and threshold for blob-like appearance

### GPU/PyTorch Implementation

```python
import torch
import torch.nn.functional as F
import random

class DLABlobGenerator:
    """Diffusion Limited Aggregation for organic blob generation"""
    
    def __init__(self, grid_size=(512, 512), max_particles=10000):
        self.W, self.H = grid_size
        self.max_particles = max_particles
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Cluster grid: 1 = aggregated, 0 = empty
        self.cluster = torch.zeros(self.H, self.W, device=self.device)
        
        # Initialize with single seed at center
        self.cluster[self.H//2, self.W//2] = 1.0
        self.cluster_positions = [(self.W//2, self.H//2)]
        
        # Walker parameters
        self.stick_probability = 1.0
        self.walker_speed = 1
        
    def spawn_walker(self, spawn_mode='circle'):
        """Spawn walker at boundary"""
        if spawn_mode == 'circle':
            angle = random.random() * 2 * 3.14159
            radius = max(self.W, self.H) * 0.45
            x = int(self.W//2 + radius * math.cos(angle))
            y = int(self.H//2 + radius * math.sin(angle))
        elif spawn_mode == 'edge':
            edge = random.choice(['top', 'bottom', 'left', 'right'])
            if edge == 'top':
                x, y = random.randint(0, self.W-1), 0
            elif edge == 'bottom':
                x, y = random.randint(0, self.W-1), self.H-1
            elif edge == 'left':
                x, y = 0, random.randint(0, self.H-1)
            else:
                x, y = self.W-1, random.randint(0, self.H-1)
        
        return max(0, min(self.W-1, x)), max(0, min(self.H-1, y))
    
    def random_step(self, x, y):
        """Random walk step (8-directional)"""
        dx = random.choice([-1, 0, 1])
        dy = random.choice([-1, 0, 1])
        return max(0, min(self.W-1, x + dx)), max(0, min(self.H-1, y + dy))
    
    def check_collision(self, x, y):
        """Check if position is adjacent to cluster"""
        # Check 8 neighbors
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.W and 0 <= ny < self.H:
                    if self.cluster[ny, nx] > 0:
                        return True
        return False
    
    def step(self, num_walkers=10):
        """Simulate multiple walkers for one frame"""
        new_aggregations = []
        
        for _ in range(num_walkers):
            x, y = self.spawn_walker()
            
            # Random walk until collision or escape
            max_steps = max(self.W, self.H) * 2
            for _ in range(max_steps):
                if self.check_collision(x, y):
                    if random.random() < self.stick_probability:
                        self.cluster[y, x] = 1.0
                        self.cluster_positions.append((x, y))
                        new_aggregations.append((x, y))
                    break
                
                x, y = self.random_step(x, y)
                
                # Check if escaped too far
                dist_from_center = math.sqrt((x - self.W//2)**2 + (y - self.H//2)**2)
                if dist_from_center > max(self.W, self.H) * 0.6:
                    break
        
        return new_aggregations
    
    def grow_blob(self, target_particles=5000, batch_size=100):
        """Grow DLA cluster to target size"""
        while len(self.cluster_positions) < target_particles:
            self.step(batch_size)
        
        return self.cluster
    
    def render_smooth(self, blur_sigma=3.0, threshold=0.1):
        """Convert DLA cluster to smooth blob"""
        # Add Gaussian blur
        cluster_expanded = self.cluster.unsqueeze(0).unsqueeze(0)
        
        # Create Gaussian kernel
        kernel_size = int(blur_sigma * 6) | 1
        x = torch.arange(kernel_size, device=self.device).float() - kernel_size // 2
        gauss = torch.exp(-x**2 / (2 * blur_sigma**2))
        gauss = gauss / gauss.sum()
        kernel_2d = gauss.unsqueeze(0) * gauss.unsqueeze(1)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)
        
        # Apply blur
        smoothed = F.conv2d(cluster_expanded, kernel_2d, padding='same')
        smoothed = F.conv2d(smoothed, kernel_2d.permute(0, 1, 3, 2), padding='same')
        
        # Threshold for blob shape
        blob = (smoothed[0, 0] > threshold).float()
        
        return blob, smoothed[0, 0]


# GPU-accelerated batch version
class GPUDLAGenerator:
    """Batch-processed DLA using GPU acceleration"""
    
    def __init__(self, grid_size=(256, 256), num_walkers=1000):
        self.W, self.H = grid_size
        self.num_walkers = num_walkers
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.cluster = torch.zeros(self.H, self.W, device=self.device)
        self.cluster[self.H//2, self.W//2] = 1.0
        
        # Walker positions
        self.walkers = torch.zeros(num_walkers, 2, device=self.device)
        self.active = torch.zeros(num_walkers, dtype=torch.bool, device=self.device)
        
    def spawn_walkers(self):
        """Respawn all walkers at boundary"""
        angles = torch.rand(self.num_walkers, device=self.device) * 2 * math.pi
        radius = max(self.W, self.H) * 0.45
        
        self.walkers[:, 0] = self.W//2 + radius * torch.cos(angles)
        self.walkers[:, 1] = self.H//2 + radius * torch.sin(angles)
        self.active[:] = True
    
    def batch_step(self):
        """Single step for all active walkers"""
        # Random moves for active walkers
        moves = torch.randint(-1, 2, (self.num_walkers, 2), device=self.device).float()
        self.walkers[self.active] += moves[self.active]
        
        # Clamp to grid
        self.walkers[:, 0] = torch.clamp(self.walkers[:, 0], 0, self.W - 1)
        self.walkers[:, 1] = torch.clamp(self.walkers[:, 1], 0, self.H - 1)
        
        # Check collisions using grid lookup
        positions = self.walkers[self.active].long()
        for i, (x, y) in enumerate(positions):
            if self.cluster[y, x] > 0 or self._check_neighbor_cluster(x, y):
                idx = torch.where(self.active)[0][i]
                self.cluster[y, x] = 1.0
                self.active[idx] = False
    
    def _check_neighbor_cluster(self, x, y):
        """Check if any neighbor is part of cluster"""
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.W and 0 <= ny < self.H:
                    if self.cluster[ny, nx] > 0:
                        return True
        return False
    
    def generate(self, iterations=1000):
        """Generate DLA cluster"""
        for _ in range(iterations):
            if not self.active.any():
                self.spawn_walkers()
            self.batch_step()
        
        return self.cluster
```

### Parameters

| Parameter | Range | Effect |
|-----------|-------|--------|
| `stick_probability` | 0.0-1.0 | Chance of particle sticking on contact |
| `spawn_radius` | 0.3-0.5 | Distance from center to spawn walkers |
| `walker_steps` | 10-1000 | Maximum steps before respawn |
| `num_seeds` | 1-10 | Number of initial aggregation centers |
| `bias_toward` | direction | Biased random walk direction |
| `blur_sigma` | 1.0-10.0 | Post-processing blur amount |
| `threshold` | 0.01-0.5 | Blob extraction threshold |

### Visual Style

- **Fractal Branching:** Self-similar dendritic structures
- **Organic Growth:** Natural-looking expansion patterns
- **Lace-like Detail:** Intricate internal structure
- **Tip-heavy:** Growth concentrated at branch tips
- **Applications:** Coral reefs, ice crystals, lightning, vascular networks, bacterial colonies

---

## 9. Reaction-Diffusion Patterns (Turing Patterns)

### Algorithm Description

Reaction-diffusion systems model how chemicals react and spread, creating stable patterns from homogeneous starting conditions. Alan Turing proposed this mechanism for biological pattern formation (morphogenesis). The Gray-Scott model is the most commonly used variant for pattern generation.

**Gray-Scott Model Equations:**

```
∂A/∂t = D_A · ∇²A - A·B² + f·(1 - A)
∂B/∂t = D_B · ∇²B + A·B² - (k + f)·B
```

Where:
- **A, B:** Concentrations of two chemicals (activator and inhibitor)
- **D_A, D_B:** Diffusion rates (typically D_A = 1.0, D_B = 0.5)
- **f:** Feed rate (rate of adding A)
- **k:** Kill rate (rate of removing B)
- **∇²:** Laplacian operator (spatial smoothing)

**Pattern Types by (f, k) Parameters:**
- **Coral/Soliton:** Low f, low k → stable spots and stripes
- **Mitosis:** Medium f, low k → dividing cells
- **Chaos:** Medium f, medium k → dynamic turbulence
- **Worms:** High f, low k → elongated structures

### Time-Based Animation Strategy

| Strategy | Description |
|----------|-------------|
| **Parameter Drift** | Slowly vary f and k over time to morph between patterns |
| **Seed Animation** | Move initial perturbation points through the grid |
| **Spatial Parameter Mapping** | Different (f, k) regions create pattern boundaries |
| **Flow Advection** | Add velocity field to transport chemicals |
| **Interactive Perturbation** | Mouse/touch injects B chemical |

**Animation Workflow:**
1. Initialize A=1 everywhere, B=0 with small random perturbations
2. For each timestep:
   - Compute Laplacian of A and B (convolution with kernel)
   - Apply reaction: A·B² (A gets consumed, B gets produced)
   - Apply feed/kill: Add f·(1-A), remove (k+f)·B
   - Update A and B concentrations
3. Visualize A/(A+B) or use B as mask for blob extraction
4. Animate parameters for morphing effects

### GPU/PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class ReactionDiffusionBlob:
    """Gray-Scott reaction-diffusion system for blob generation"""
    
    def __init__(self, grid_size=(256, 256)):
        self.W, self.H = grid_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Chemical concentrations
        self.A = torch.ones(self.H, self.W, device=self.device)
        self.B = torch.zeros(self.H, self.W, device=self.device)
        
        # Seed with random perturbations
        self._seed_perturbations()
        
        # Default parameters (coral pattern)
        self.D_A = 1.0
        self.D_B = 0.5
        self.f = 0.055  # feed rate
        self.k = 0.062  # kill rate
        self.dt = 1.0   # time step
        
        # Laplacian kernel (5-point stencil)
        self.laplace_kernel = torch.tensor([
            [0.05, 0.2, 0.05],
            [0.20, -1.0, 0.20],
            [0.05, 0.2, 0.05]
        ], device=self.device).unsqueeze(0).unsqueeze(0)
        
    def _seed_perturbations(self, num_seeds=10, radius=20):
        """Add initial B concentration spots"""
        for _ in range(num_seeds):
            cx = torch.randint(0, self.W, (1,)).item()
            cy = torch.randint(0, self.H, (1,)).item()
            
            y, x = torch.meshgrid(
                torch.arange(self.H, device=self.device),
                torch.arange(self.W, device=self.device),
                indexing='ij'
            )
            mask = ((x - cx)**2 + (y - cy)**2) < radius**2
            self.B[mask] = 1.0
    
    def laplacian(self, X):
        """Compute Laplacian using convolution"""
        X_padded = X.unsqueeze(0).unsqueeze(0)
        return F.conv2d(X_padded, self.laplace_kernel, padding='same')[0, 0]
    
    def step(self, num_substeps=10):
        """Advance simulation"""
        for _ in range(num_substeps):
            # Compute Laplacians
            laplace_A = self.laplacian(self.A)
            laplace_B = self.laplacian(self.B)
            
            # Reaction term
            reaction = self.A * self.B * self.B
            
            # Update equations
            self.A += self.dt * (self.D_A * laplace_A - reaction + self.f * (1 - self.A))
            self.B += self.dt * (self.D_B * laplace_B + reaction - (self.k + self.f) * self.B)
            
            # Clamp to valid range
            self.A = torch.clamp(self.A, 0, 1)
            self.B = torch.clamp(self.B, 0, 1)
    
    def get_pattern(self, mode='B'):
        """Extract pattern for visualization"""
        if mode == 'B':
            return self.B
        elif mode == 'A':
            return self.A
        elif mode == 'ratio':
            return self.A / (self.A + self.B + 1e-6)
        elif mode == 'edge':
            # Gradient magnitude for edges
            grad_x = torch.gradient(self.B, dim=1)[0]
            grad_y = torch.gradient(self.B, dim=0)[0]
            return torch.sqrt(grad_x**2 + grad_y**2)
    
    def to_blob(self, threshold=0.5, mode='B'):
        """Convert pattern to binary blob"""
        pattern = self.get_pattern(mode)
        return (pattern > threshold).float()
    
    def morph_parameters(self, t):
        """Animate parameters over time t in [0, 1]"""
        # Cycle through different pattern regions
        self.f = 0.03 + 0.04 * (0.5 + 0.5 * torch.sin(t * 2 * 3.14159 * 2))
        self.k = 0.055 + 0.02 * (0.5 + 0.5 * torch.cos(t * 2 * 3.14159 * 1.5))
    
    def add_perturbation(self, x, y, radius=10):
        """Inject B at location (interactive)"""
        y_coords, x_coords = torch.meshgrid(
            torch.arange(self.H, device=self.device),
            torch.arange(self.W, device=self.device),
            indexing='ij'
        )
        mask = ((x_coords - x)**2 + (y_coords - y)**2) < radius**2
        self.B[mask] = 1.0


# Batch/multi-parameter version
class BatchReactionDiffusion:
    """Run multiple RD simulations in parallel"""
    
    def __init__(self, grid_size=(128, 128), batch_size=4):
        self.W, self.H = grid_size
        self.batch_size = batch_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.A = torch.ones(batch_size, 1, self.H, self.W, device=self.device)
        self.B = torch.zeros(batch_size, 1, self.H, self.W, device=self.device)
        
        # Different parameters for each batch
        self.f = torch.linspace(0.03, 0.07, batch_size, device=self.device)
        self.k = torch.linspace(0.055, 0.075, batch_size, device=self.device)
        
        # Seed
        self._seed_all()
        
        self.laplace_kernel = torch.tensor([
            [0.05, 0.2, 0.05],
            [0.20, -1.0, 0.20],
            [0.05, 0.2, 0.05]
        ], device=self.device).unsqueeze(0).unsqueeze(0)
    
    def _seed_all(self):
        """Seed each batch with different patterns"""
        for b in range(self.batch_size):
            cx, cy = self.W // 2, self.H // 2
            y, x = torch.meshgrid(
                torch.arange(self.H, device=self.device),
                torch.arange(self.W, device=self.device),
                indexing='ij'
            )
            mask = ((x - cx)**2 + (y - cy)**2) < (min(self.W, self.H) // 4)**2
            self.B[b, 0][mask] = 1.0
    
    def step(self):
        """Advance all simulations"""
        laplace_A = F.conv2d(self.A, self.laplace_kernel, padding='same')
        laplace_B = F.conv2d(self.B, self.laplace_kernel, padding='same')
        
        reaction = self.A * self.B * self.B
        
        f = self.f.view(-1, 1, 1, 1)
        k = self.k.view(-1, 1, 1, 1)
        
        self.A += (1.0 * laplace_A - reaction + f * (1 - self.A))
        self.B += (0.5 * laplace_B + reaction - (k + f) * self.B)
        
        self.A = torch.clamp(self.A, 0, 1)
        self.B = torch.clamp(self.B, 0, 1)
```

### Parameters

| Parameter | Range | Effect |
|-----------|-------|--------|
| `D_A` | 0.5-2.0 | Diffusion rate of chemical A (activator) |
| `D_B` | 0.25-1.0 | Diffusion rate of chemical B (inhibitor) |
| `f` (feed) | 0.01-0.1 | Rate of feeding chemical A |
| `k` (kill) | 0.03-0.08 | Rate of removing chemical B |
| `dt` | 0.5-2.0 | Simulation timestep |
| `grid_size` | 64-1024 | Simulation resolution |

**Pattern Presets:**
| Pattern | f | k | Character |
|---------|---|---|-----------|
| Coral | 0.055 | 0.062 | Stable spots |
| Mitosis | 0.0367 | 0.0649 | Dividing cells |
| Fingerprint | 0.037 | 0.06 | Stripes |
| Chaos | 0.026 | 0.051 | Turbulence |
| Worms | 0.078 | 0.061 | Moving lines |

### Visual Style

- **Organic Patterns:** Mimics natural textures (animal coats, shells, corals)
- **Self-Organizing:** Emergent order from chaos
- **Dynamic Evolution:** Patterns continuously evolve and adapt
- **Scale-invariant:** Similar patterns at different scales
- **Applications:** Biological simulation, texture generation, artistic patterns, camouflage

---

## 10. Voronoi Cells (Cell-Based Morphing)

### Algorithm Description

Voronoi diagrams partition space into regions based on distance to a set of seed points. Each cell contains all points closer to its seed than any other. By animating the seeds and applying distance field modifications, organic blob shapes emerge.

**Mathematical Definition:**

For seed points `P = {p₁, p₂, ..., pₙ}`, the Voronoi cell for `pᵢ` is:

```
V(pᵢ) = {x : |x - pᵢ| ≤ |x - pⱼ| for all j ≠ i}
```

**Extensions for Blob Generation:**
1. **Distance Fields:** Use distance to nearest seed as scalar field
2. **Weighted Voronoi:** Seeds have different influence weights
3. **Anisotropic:** Direction-dependent distance metrics
4. **Smooth Union:** Blend cell boundaries with smooth minimum

### Time-Based Animation Strategy

| Strategy | Description |
|----------|-------------|
| **Seed Movement** | Seeds follow orbital paths, noise fields, or physics |
| **Weight Pulsing** | Cell influence weights oscillate over time |
| **Cell Division** | Seeds split when exceeding size threshold |
| **Metaball Blending** | Treat each cell as metaball with falloff |
| **Morphological Operations** | Erode/dilate distance field over time |

**Animation Workflow:**
1. Initialize seed points with positions and weights
2. Compute distance field or Voronoi diagram
3. Apply distance field modifications (power, threshold, smoothing)
4. Animate seed positions with flow fields or orbital motion
5. Optionally blend with neighbor cells for smooth transitions

### GPU/PyTorch Implementation

```python
import torch
import torch.nn.functional as F

class VoronoiBlobGenerator:
    """Voronoi cell-based blob generation"""
    
    def __init__(self, num_seeds=50, grid_size=(512, 512)):
        self.num_seeds = num_seeds
        self.W, self.H = grid_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Seed positions [0, 1]
        self.seeds = torch.rand(num_seeds, 2, device=self.device)
        self.weights = torch.ones(num_seeds, device=self.device)
        self.velocities = torch.randn(num_seeds, 2, device=self.device) * 0.001
        
    def compute_distance_field(self, metric='euclidean'):
        """Compute distance to nearest seed for each pixel"""
        y_coords = torch.linspace(0, 1, self.H, device=self.device)
        x_coords = torch.linspace(0, 1, self.W, device=self.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        pixels = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
        
        # Compute distances to all seeds
        distances = torch.zeros(self.H, self.W, self.num_seeds, device=self.device)
        
        for i, seed in enumerate(self.seeds):
            diff = pixels - seed  # [H, W, 2]
            
            if metric == 'euclidean':
                dist = torch.sqrt((diff**2).sum(dim=-1))
            elif metric == 'manhattan':
                dist = torch.abs(diff).sum(dim=-1)
            elif metric == 'chebyshev':
                dist = torch.abs(diff).max(dim=-1)[0]
            elif metric == 'weighted':
                dist = torch.sqrt((diff**2).sum(dim=-1)) / self.weights[i]
                
            distances[:, :, i] = dist
        
        # Distance to nearest seed
        min_dist, nearest = distances.min(dim=-1)
        
        # Second nearest for edge detection
        sorted_dist, _ = torch.sort(distances, dim=-1)
        second_min = sorted_dist[:, :, 1] if self.num_seeds > 1 else min_dist
        
        return min_dist, second_min - min_dist, nearest
    
    def render_cells(self, edge_width=0.01):
        """Render Voronoi cells with edges"""
        min_dist, edge_dist, nearest = self.compute_distance_field()
        
        # Color by cell
        colors = torch.rand(self.num_seeds, 3, device=self.device)
        cell_colors = colors[nearest]
        
        # Edge mask
        edges = (edge_dist < edge_width).float()
        
        return cell_colors, edges, min_dist
    
    def to_blob(self, falloff=0.3, threshold=0.5, metric='euclidean'):
        """Convert Voronoi to blob using distance falloff"""
        min_dist, _, _ = self.compute_distance_field(metric)
        
        # Invert and scale distance for blob shape
        max_influence = falloff * torch.max(self.weights)
        blob_field = 1.0 - (min_dist / max_influence).clamp(0, 1)
        
        # Apply threshold
        blob = (blob_field > threshold).float()
        
        return blob, blob_field
    
    def smooth_union_blob(self, blend_factor=0.3):
        """Create blob using smooth minimum of metaballs at seeds"""
        y_coords = torch.linspace(0, 1, self.H, device=self.device)
        x_coords = torch.linspace(0, 1, self.W, device=self.device)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Accumulate metaball fields
        field = torch.zeros(self.H, self.W, device=self.device)
        
        for seed, weight in zip(self.seeds, self.weights):
            dx = xx - seed[0]
            dy = yy - seed[1]
            r2 = dx**2 + dy**2
            
            # Metaball falloff
            influence = weight * weight / (r2 + 0.001)
            field += influence
        
        # Normalize and threshold
        blob = (field > 1.0).float()
        
        return blob, field
    
    def update_seeds(self, dt=0.016, noise_scale=1.0):
        """Animate seed positions"""
        # Add noise to velocities
        noise = torch.randn_like(self.velocities) * noise_scale * 0.0001
        self.velocities += noise
        
        # Update positions
        self.seeds += self.velocities * dt
        
        # Wrap around boundaries
        self.seeds = self.seeds % 1.0
        
        # Damping
        self.velocities *= 0.99
    
    def orbiting_animation(self, t, center_orbit=True):
        """Seeds orbit center with phase offsets"""
        base_angle = t * 2 * 3.14159 * 0.2
        
        # Orbital radii based on initial distance from center
        center = torch.tensor([0.5, 0.5], device=self.device)
        offsets = self.seeds - center
        radii = torch.sqrt((offsets**2).sum(dim=-1))
        phases = torch.atan2(offsets[:, 1], offsets[:, 0])
        
        # Update angles
        new_angles = phases + base_angle + radii * 2  # Different speeds by radius
        
        self.seeds[:, 0] = center[0] + radii * torch.cos(new_angles)
        self.seeds[:, 1] = center[1] + radii * torch.sin(new_angles)


# Jump Flooding Algorithm for exact Voronoi on GPU
class JumpFloodingVoronoi:
    """GPU-accelerated Voronoi using Jump Flooding Algorithm"""
    
    def __init__(self, grid_size=(512, 512)):
        self.W, self.H = grid_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def jump_flooding(self, seed_points):
        """
        Compute Voronoi diagram using JFA
        seed_points: [N, 2] tensor of seed positions in pixel coords
        """
        # Initialize texture with seed positions
        texture = torch.full((self.H, self.W, 2), -1, 
                            dtype=torch.float32, device=self.device)
        
        for (x, y) in seed_points:
            texture[int(y), int(x)] = torch.tensor([x, y], device=self.device)
        
        # Jump flooding steps
        step = max(self.W, self.H) // 2
        while step >= 1:
            texture = self._jfa_step(texture, step)
            step //= 2
        
        return texture
    
    def _jfa_step(self, texture, step):
        """Single JFA iteration"""
        new_texture = texture.clone()
        
        # For each pixel, check 8 neighbors at jump distance
        for dy in [-step, 0, step]:
            for dx in [-step, 0, step]:
                if dx == 0 and dy == 0:
                    continue
                
                # Shift texture
                shifted = torch.roll(texture, shifts=(dy, dx), dims=(0, 1))
                
                # Create coordinate grid
                y_coords = torch.arange(self.H, device=self.device).view(-1, 1)
                x_coords = torch.arange(self.W, device=self.device).view(1, -1)
                
                # Distance to current pixel
                current_dist = ((texture - torch.stack([x_coords, y_coords], dim=-1))**2).sum(dim=-1)
                shifted_dist = ((shifted - torch.stack([x_coords, y_coords], dim=-1))**2).sum(dim=-1)
                
                # Update if closer seed found
                closer = (shifted_dist < current_dist) & (shifted[:, :, 0] >= 0)
                new_texture[closer] = shifted[closer]
        
        return new_texture
    
    def distance_field_from_voronoi(self, voronoi_texture):
        """Convert Voronoi texture to distance field"""
        y_coords = torch.arange(self.H, device=self.device).view(-1, 1, 1)
        x_coords = torch.arange(self.W, device=self.device).view(1, -1, 1)
        coords = torch.cat([x_coords.expand(self.H, -1, 1), 
                           y_coords.expand(-1, self.W, 1)], dim=-1)
        
        dist = torch.sqrt(((voronoi_texture - coords)**2).sum(dim=-1))
        return dist
```

### Parameters

| Parameter | Range | Effect |
|-----------|-------|--------|
| `num_seeds` | 10-500 | Number of Voronoi cells |
| `seed_distribution` | random/grid/cluster | Initial seed arrangement |
| `distance_metric` | euclidean/manhattan/chebyshev | Cell shape |
| `weight_range` | 0.1-2.0 | Cell size variation |
| `falloff_power` | 0.5-4.0 | Distance field curve |
| `blend_mode` | hard/smooth/metaball | Cell boundary style |
| `orbit_speed` | 0.0-1.0 | Rotation speed for animation |

### Visual Style

- **Geometric Organic:** Balance of structure and randomness
- **Cellular Appearance:** Biological tissue-like aesthetics
- **Sharp/Soft Edges:** Controllable boundary crispness
- **Tessellated Patterns:** Tiling and mosaic effects
- **Applications:** Cell structures, foam, cracked earth, mosaics, biological simulations

---

## Summary Comparison

| Method | Complexity | GPU Friendly | Organic Feel | Real-time | Key Strength |
|--------|-----------|--------------|--------------|-----------|--------------|
| Particle Systems | Medium | Yes | High | Yes | Fluid dynamics |
| Gaussian Splats | Low | Yes | Medium | Yes | Anisotropic shapes |
| DLA | High | Medium | Very High | No | Fractal branching |
| Reaction-Diffusion | Medium | Yes | Very High | Yes | Pattern emergence |
| Voronoi Cells | Low | Yes | Medium | Yes | Geometric control |

---

## References

1. **Particle Metaballs:** John Wigg - "A simple Method for creating 2D Metaballs"
2. **Gaussian Splats:** Huang et al. - "2D Gaussian Splatting for Geometrically Accurate Radiance Fields"
3. **DLA:** Jason Webb - "2D Diffusion Limited Aggregation Experiments"
4. **Reaction-Diffusion:** Karl Sims - "Reaction-Diffusion Tutorial"
5. **Voronoi:** Rong & Tan - "Jump Flooding in GPU with Applications to Voronoi Diagram"
6. **Turing Patterns:** Red Blob Games - "Turing Patterns"
