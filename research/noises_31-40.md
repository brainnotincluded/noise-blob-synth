# Advanced/Exotic Noise Functions for GPU Synthesis (31-40)

## Overview

This document describes 10 advanced and exotic noise functions used in procedural generation, computer graphics, and GPU-based texture synthesis. These noise types represent the cutting edge of procedural generation techniques, incorporating concepts from fluid dynamics, spectral analysis, and advanced mathematical functions.

---

## 31. Flow Noise (Anisotropic Flow Field)

### Mathematical Foundation

Flow Noise, introduced by Ken Perlin and Fabrice Neyret (2001), extends Perlin noise to create time-varying flow textures with swirling and advection characteristics. The key innovation is the **rotation of gradient vectors** over time to simulate flowing motion.

The mathematical basis is:

```
n(x, t) = Σ w_i · (g_i(t) · (x - x_i))
```

Where:
- `g_i(t)` is a time-varying gradient vector: `g_i(t) = R(θ(t)) · g_i(0)`
- `R(θ)` is a 2D rotation matrix
- `θ(t) = ω · t + φ` (angular velocity × time + phase)
- `w_i` are the interpolation weights
- `x_i` are grid cell corners

The gradient rotation creates the illusion of flow while maintaining the smoothness properties of Perlin noise.

### GPU Implementation Strategy

1. **Precompute gradient orientations** in a texture or uniform buffer
2. **Rotate gradients** in the vertex/fragment shader using time uniform
3. **Use psrdnoise** (periodic simplex noise with rotating gradients) for optimal performance
4. **Tile seamlessly** for infinite scrolling textures

```glsl
// Simplified flow noise shader approach
vec3 flow_noise(vec2 p, float t) {
    float angle = t * rotation_speed;
    mat2 rot = mat2(cos(angle), -sin(angle), sin(angle), cos(angle));
    
    // Rotate gradient directions before dot product
    vec2 grad = rot * hash_grad(i);
    return vec3(dot(grad, f), grad); // value + gradient
}
```

### Visual Effects Achievable

- **Flowing water surfaces** with natural swirling patterns
- **Lava and magma** with directional flow
- **Cloud movement** with realistic atmospheric motion
- **Fire and smoke** with turbulent but directed flow
- **Abstract energy fields** for sci-fi effects

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import math

class FlowNoise(nn.Module):
    """
    Flow Noise with rotating gradients for GPU synthesis.
    """
    def __init__(self, dim=2, rotation_speed=1.0):
        super().__init__()
        self.dim = dim
        self.rotation_speed = rotation_speed
        
        # Precompute gradient directions
        if dim == 2:
            angles = torch.linspace(0, 2 * math.pi, 8)[:-1]
            self.register_buffer('base_gradients', torch.stack([
                torch.cos(angles), torch.sin(angles)
            ], dim=1))
        
    def rotate_gradients(self, gradients, time):
        """Rotate gradient vectors over time."""
        angle = time * self.rotation_speed
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        rot_matrix = torch.stack([
            torch.stack([cos_a, -sin_a]),
            torch.stack([sin_a, cos_a])
        ])
        return gradients @ rot_matrix
    
    def forward(self, coords, time=0.0):
        """
        coords: (B, H, W, 2) or (B, D, H, W, 3) - normalized coordinates
        time: scalar or (B,) - time parameter for animation
        """
        batch_size = coords.shape[0]
        
        # Grid cell coordinates
        i = torch.floor(coords).long()
        f = coords - torch.floor(coords)
        
        # Smoothstep interpolation
        u = f * f * (3.0 - 2.0 * f)
        
        # Get rotated gradients for this time
        gradients = self.rotate_gradients(self.base_gradients, time)
        
        # Compute noise value with rotated gradients
        # ... Perlin noise computation with time-varying gradients
        
        return noise_value, flow_direction
```

---

## 32. Derivative Noise (Analytical Derivatives)

### Mathematical Foundation

Derivative Noise computes both the noise value and its **analytical gradient** simultaneously. Unlike finite difference approximations, analytical derivatives are exact and computationally efficient.

For Perlin noise with quintic interpolation:
```
f(t) = 6t⁵ - 15t⁴ + 10t³
f'(t) = 30t⁴ - 60t³ + 30t² = 30t²(t-1)²
```

The gradient of noise `n(x)` is:
```
∇n(x) = Σ [∇w_i · (g_i · (x - x_i)) + w_i · g_i]
```

Where:
- First term: derivatives of interpolation weights
- Second term: weighted gradient contributions

### GPU Implementation Strategy

1. **Compute value and derivatives in single pass**
2. **Reuse intermediate calculations** between value and gradient
3. **Return vec4** (value in w, gradient in xyz)
4. **Use for normal mapping** without additional texture lookups

```glsl
vec4 noised(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    
    // Quintic interpolation with derivative
    vec3 u = f*f*f*(f*(f*6.0-15.0)+10.0);
    vec3 du = 30.0*f*f*(f*(f-2.0)+1.0); // analytical derivative
    
    // ... hash gradients ...
    
    // Combine for final value and gradient
    float v = ...; // interpolated value
    vec3 d = ...;  // analytical gradient
    
    return vec4(d, v);
}
```

### Visual Effects Achievable

- **Accurate normal mapping** from procedural height fields
- **Flow field generation** for particle systems
- **Anisotropic shading** based on noise slope
- **Terrain slope analysis** for erosion simulation
- **Particle advection** along noise gradients

### PyTorch Code Approach

```python
import torch
import torch.nn as nn

class DerivativeNoise(nn.Module):
    """
    Gradient noise with analytical derivatives.
    Returns both noise value and exact gradient.
    """
    def __init__(self, dim=3):
        super().__init__()
        self.dim = dim
        
    def quintic_hermite(self, t):
        """
        Quintic interpolation: 6t⁵ - 15t⁴ + 10t³
        Returns both value and derivative.
        """
        t2 = t * t
        t3 = t2 * t
        t4 = t3 * t
        t5 = t4 * t
        
        # Interpolation value
        value = 6*t5 - 15*t4 + 10*t3
        
        # Analytical derivative: 30t⁴ - 60t³ + 30t²
        derivative = 30*t4 - 60*t3 + 30*t2
        
        return value, derivative
    
    def forward(self, coords):
        """
        Returns tuple of (values, gradients)
        values: (B, H, W) or (B, D, H, W)
        gradients: (B, H, W, dim) or (B, D, H, W, dim)
        """
        i = torch.floor(coords)
        f = coords - i
        
        # Get interpolation weights and their derivatives
        u, du = self.quintic_hermite(f)
        
        # Hash gradients at cell corners
        gradients = self.hash_gradients(i.long())
        
        # Compute corner contributions
        # ... standard Perlin noise computation ...
        
        # Value computation
        value = self.interpolate_values(corner_values, u)
        
        # Gradient computation using chain rule
        # ∇n = Σ(∂w/∂x · v + w · ∂v/∂x)
        grad = self.compute_gradient(corner_values, corner_grads, u, du)
        
        return value, grad
    
    def compute_normal(self, coords, amplitude=1.0):
        """Compute normal vector from gradient."""
        value, grad = self.forward(coords)
        # Normal from gradient: (-∂z/∂x, -∂z/∂y, 1) normalized
        normal = torch.nn.functional.normalize(
            torch.cat([-grad * amplitude, 
                      torch.ones_like(value)[..., None]], dim=-1),
            dim=-1
        )
        return normal
```

---

## 33. Normal Map Noise

### Mathematical Foundation

Normal Map Noise generates surface normals directly from procedural height fields. Given a height function `h(x, y)`, the normal is:

```
n = (-∂h/∂x, -∂h/∂y, 1) / ||(-∂h/∂x, -∂h/∂y, 1)||
```

For noise-based normal maps:
- Compute noise value at multiple octaves
- Calculate partial derivatives via finite differences or analytical derivatives
- Pack normals into RGB: `n_packed = (n + 1) / 2`

The tangent-space normal mapping formula:
```
N_world = TBN · N_tangent
```

Where TBN is the tangent-bitangent-normal matrix constructed from surface derivatives.

### GPU Implementation Strategy

1. **Compute central differences** for height gradient
2. **Or use derivative noise** for exact gradients (faster)
3. **Construct orthonormal basis** at each point
4. **Pack to [0, 1] range** for texture storage

```glsl
vec3 compute_normal_from_noise(vec2 uv, float epsilon) {
    // Sample height at neighbors
    float hL = noise(uv - vec2(epsilon, 0));
    float hR = noise(uv + vec2(epsilon, 0));
    float hD = noise(uv - vec2(0, epsilon));
    float hU = noise(uv + vec2(0, epsilon));
    
    // Central differences
    vec3 normal = normalize(vec3(
        (hL - hR) / (2.0 * epsilon),
        (hD - hU) / (2.0 * epsilon),
        1.0
    ));
    
    return normal * 0.5 + 0.5; // Pack to [0,1]
}
```

### Visual Effects Achievable

- **Procedural surface detail** without high-poly geometry
- **Dynamic terrain normals** that update in real-time
- **Animated water surfaces** with realistic lighting
- **Wrinkle maps** for skin and fabric
- **Micro-detail normals** for PBR materials

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NormalMapNoise(nn.Module):
    """
    Generates tangent-space normal maps from procedural noise.
    """
    def __init__(self, noise_module, height_scale=1.0):
        super().__init__()
        self.noise = noise_module
        self.height_scale = height_scale
        
    def forward(self, coords, method='analytical'):
        """
        Generate normal map from noise.
        
        Args:
            coords: (B, H, W, 2) UV coordinates
            method: 'analytical' or 'finite_diff'
            
        Returns:
            normals: (B, 3, H, W) in [0, 1] range
        """
        if method == 'analytical':
            return self._analytical_normals(coords)
        else:
            return self._finite_difference_normals(coords)
    
    def _analytical_normals(self, coords):
        """Use analytical derivatives for exact normals."""
        # Get noise value and gradient
        if hasattr(self.noise, 'forward_with_gradient'):
            height, gradient = self.noise.forward_with_gradient(coords)
        else:
            height, gradient = self._compute_gradient_autograd(coords)
        
        # Unpack gradient
        dhdx = gradient[..., 0] * self.height_scale
        dhdy = gradient[..., 1] * self.height_scale
        
        # Compute normal: (-dhdx, -dhdy, 1) normalized
        B, H, W = dhdx.shape
        normal = torch.stack([
            -dhdx,
            -dhdy,
            torch.ones_like(dhdx)
        ], dim=1)  # (B, 3, H, W)
        
        # Normalize
        normal = F.normalize(normal, dim=1)
        
        # Pack to [0, 1] for texture storage
        return normal * 0.5 + 0.5
    
    def _finite_difference_normals(self, coords, epsilon=0.01):
        """Compute normals using finite differences."""
        B, H, W, C = coords.shape
        
        # Sample neighbors
        left = coords.clone()
        left[..., 0] -= epsilon
        right = coords.clone()
        right[..., 0] += epsilon
        down = coords.clone()
        down[..., 1] -= epsilon
        up = coords.clone()
        up[..., 1] += epsilon
        
        hL = self.noise(left)
        hR = self.noise(right)
        hD = self.noise(down)
        hU = self.noise(up)
        
        # Central differences
        dhdx = (hR - hL) / (2 * epsilon) * self.height_scale
        dhdy = (hU - hD) / (2 * epsilon) * self.height_scale
        
        # Build normal
        normal = torch.stack([
            -dhdx,
            -dhdy,
            torch.ones_like(dhdx)
        ], dim=1)
        
        return F.normalize(normal, dim=1) * 0.5 + 0.5
    
    def apply_to_mesh(self, normals, tangent, bitangent):
        """
        Transform tangent-space normals to world space.
        
        Args:
            normals: (B, 3, H, W) tangent-space normals
            tangent: (B, 3, H, W) mesh tangent
            bitangent: (B, 3, H, W) mesh bitangent
            
        Returns:
            world_normals: (B, 3, H, W)
        """
        # Unpack from [0,1] to [-1,1]
        normals = normals * 2.0 - 1.0
        
        # Normalize input basis
        tangent = F.normalize(tangent, dim=1)
        bitangent = F.normalize(bitangent, dim=1)
        
        # Compute normal from cross product
        mesh_normal = torch.cross(tangent, bitangent, dim=1)
        
        # Transform: N_world = TBN · N_tangent
        B, _, H, W = normals.shape
        tbn = torch.stack([tangent, bitangent, mesh_normal], dim=-1)
        
        normals_flat = normals.permute(0, 2, 3, 1).unsqueeze(-1)
        world_normals = (tbn @ normals_flat).squeeze(-1)
        
        return world_normals.permute(0, 3, 1, 2)
```

---

## 34. Displacement Noise

### Mathematical Foundation

Displacement Noise modifies geometry by offsetting vertices along their normals based on noise values. The displaced position is:

```
P_displaced = P_original + N · h(n(P))
```

Where:
- `P_original` is the base vertex position
- `N` is the vertex normal
- `h()` is a height function (often noise-based)
- `n(P)` is noise evaluated at the vertex position

For tessellation displacement:
```
P_final = P_base + Σ (w_i · N_i · d_i)
```

Where `d_i` are displacement values from different octaves.

### GPU Implementation Strategy

1. **Vertex shader displacement**: Fast but limited to base mesh resolution
2. **Tessellation shader**: Dynamic subdivision with displacement
3. **Compute shader**: Generate displacement maps for baking
4. **Ray marching**: Implicit surface displacement

```glsl
// Vertex shader displacement
uniform sampler2D displacement_map;
uniform float displacement_scale;

void main() {
    float displacement = texture(displacement_map, uv).r;
    vec3 displaced_pos = position + normal * displacement * displacement_scale;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced_pos, 1.0);
}
```

### Visual Effects Achievable

- **Procedural terrain** with infinite detail
- **Ocean waves** with realistic crests
- **Rock and cliff** surface detail
- **Wrinkles and pores** for character skin
- **Fabric weave** patterns with physical depth

### PyTorch Code Approach

```python
import torch
import torch.nn as nn

class DisplacementNoise(nn.Module):
    """
    Generates displacement maps and applies vertex displacement.
    """
    def __init__(self, noise_module=None, scale=1.0):
        super().__init__()
        self.noise = noise_module or self._default_noise()
        self.scale = scale
        
    def _default_noise(self):
        # Import from previous implementations
        from noise_impl import FBMNoise
        return FBMNoise(octaves=6, lacunarity=2.0, gain=0.5)
    
    def generate_displacement_map(self, resolution=(1024, 1024), 
                                   bounds=(-1, 1)):
        """
        Generate 2D displacement texture.
        
        Returns:
            displacement: (1, 1, H, W) height field
        """
        H, W = resolution
        x = torch.linspace(bounds[0], bounds[1], W)
        y = torch.linspace(bounds[0], bounds[1], H)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        coords = torch.stack([xx, yy], dim=-1).unsqueeze(0)
        
        # Generate multi-octave displacement
        displacement = self.noise(coords)
        
        # Normalize to [0, 1] for texture storage
        d_min = displacement.min()
        d_max = displacement.max()
        displacement = (displacement - d_min) / (d_max - d_min)
        
        return displacement.unsqueeze(1)  # Add channel dim
    
    def displace_vertices(self, vertices, normals, uv_coords=None):
        """
        Displace mesh vertices along normals.
        
        Args:
            vertices: (B, N, 3) vertex positions
            normals: (B, N, 3) vertex normals
            uv_coords: (B, N, 2) optional UVs for texture lookup
            
        Returns:
            displaced: (B, N, 3) new vertex positions
        """
        B, N, _ = vertices.shape
        
        if uv_coords is not None:
            # Sample displacement from texture
            displacement = self.sample_displacement(uv_coords)
        else:
            # Evaluate noise at vertex positions
            displacement = self.noise(vertices[..., :2])  # Use XY for 2D noise
        
        displacement = displacement.unsqueeze(-1) * self.scale
        
        return vertices + normals * displacement
    
    def generate_3d_displacement(self, resolution=(128, 128, 128)):
        """
        Generate 3D displacement/volume texture.
        
        Returns:
            volume: (1, D, H, W) 3D noise for volume displacement
        """
        D, H, W = resolution
        x = torch.linspace(-1, 1, W)
        y = torch.linspace(-1, 1, H)
        z = torch.linspace(-1, 1, D)
        zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')
        
        coords = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0)
        
        # 3D FBM
        volume = self.noise(coords)
        
        return volume


class TessellatedDisplacement(nn.Module):
    """
    Handles tessellation-based displacement for high-quality surfaces.
    """
    def __init__(self, base_subdivisions=4, displacement_scale=0.1):
        super().__init__()
        self.base_subdivisions = base_subdivisions
        self.displacement_scale = displacement_scale
        
    def create_base_grid(self, resolution):
        """Create base tessellated grid."""
        # Generate base mesh
        x = torch.linspace(-1, 1, resolution)
        y = torch.linspace(-1, 1, resolution)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        vertices = torch.stack([xx, yy, torch.zeros_like(xx)], dim=-1)
        
        # Create triangles
        faces = self._generate_faces(resolution)
        
        return vertices, faces
    
    def adaptive_tessellation(self, vertices, edges, displacement_fn):
        """
        Adaptive subdivision based on displacement variation.
        
        Subdivides more where displacement changes rapidly.
        """
        # Evaluate displacement at vertices
        disp = displacement_fn(vertices)
        
        # Compute edge variation
        edge_variation = torch.abs(disp[edges[:, 0]] - disp[edges[:, 1]])
        
        # Subdivide high-variation edges
        subdivide_mask = edge_variation > self.variation_threshold
        
        # Perform subdivision (simplified)
        new_vertices = self._subdivide_edges(vertices, edges, subdivide_mask)
        
        return new_vertices
```

---

## 35. Spectral Noise (Frequency Control)

### Mathematical Foundation

Spectral Noise provides explicit control over the frequency spectrum of the generated noise. Based on the Fourier synthesis approach where:

```
f(x) = Σ A(k) · e^(2πi·k·x + φ(k))
```

Where:
- `A(k)` is the amplitude at frequency `k`
- `φ(k)` is the phase at frequency `k`
- The power spectrum follows: `P(k) = |A(k)|² ∝ 1/k^β`

For different effects:
- **β = 0**: White noise (flat spectrum)
- **β = 1**: Pink noise (natural, 1/f)
- **β = 2**: Brown noise (1/f², smooth)
- **β = -1**: Blue noise (high frequency emphasis)

### GPU Implementation Strategy

1. **FFT-based synthesis**: Transform white noise, filter, inverse FFT
2. **Weighted octave summation**: Control gain per octave explicitly
3. **Spatial domain filtering**: Convolve with custom kernels
4. **Spectral warping**: Non-linear frequency remapping

```glsl
// Spectral control via weighted FBM
float spectral_noise(vec2 p, float[8] octave_weights) {
    float value = 0.0;
    float frequency = 1.0;
    
    for(int i = 0; i < NUM_OCTAVES; i++) {
        value += octave_weights[i] * noise(p * frequency);
        frequency *= 2.0;
    }
    
    return value;
}
```

### Visual Effects Achievable

- **Controlled terrain roughness** (rolling hills vs. rocky peaks)
- **Ocean spectrum** matching empirical wave models
- **Cloud density** with specific scale characteristics
- **Artistic filtering** for stylized textures
- **Band-limited noise** for specific frequency ranges

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.fft as fft

class SpectralNoise(nn.Module):
    """
    Noise with explicit spectral control via FFT or weighted octaves.
    """
    def __init__(self, resolution=(512, 512), spectrum_type='pink'):
        super().__init__()
        self.resolution = resolution
        self.spectrum_type = spectrum_type
        
        # Precompute frequency grid
        self.register_buffer('freq_grid', self._create_frequency_grid())
        
    def _create_frequency_grid(self):
        """Create frequency coordinate grid for FFT."""
        H, W = self.resolution
        
        # Frequency coordinates (centered)
        fx = torch.fft.fftfreq(W) * W
        fy = torch.fft.fftfreq(H) * H
        
        fy, fx = torch.meshgrid(fy, fx, indexing='ij')
        freq_magnitude = torch.sqrt(fx**2 + fy**2)
        
        # Avoid division by zero at DC
        freq_magnitude[0, 0] = 1.0
        
        return freq_magnitude
    
    def generate_spectrum_filter(self, beta=1.0, low_cutoff=0, high_cutoff=None):
        """
        Generate spectral filter: 1/f^beta
        
        Args:
            beta: spectral exponent (0=white, 1=pink, 2=brown)
            low_cutoff: minimum frequency to include
            high_cutoff: maximum frequency to include
        """
        filter_mask = 1.0 / (self.freq_grid ** beta)
        
        if low_cutoff > 0:
            filter_mask[self.freq_grid < low_cutoff] = 0
        
        if high_cutoff is not None:
            filter_mask[self.freq_grid > high_cutoff] = 0
        
        # Restore DC component
        filter_mask[0, 0] = 0
        
        return filter_mask
    
    def fft_synthesis(self, beta=1.0, seed=None):
        """
        Generate noise via FFT-based spectral synthesis.
        
        Returns:
            noise: (1, H, W) tensor
        """
        H, W = self.resolution
        
        # Generate white noise in frequency domain
        if seed is not None:
            torch.manual_seed(seed)
        
        # Random phases and amplitudes
        amplitude = torch.randn(1, H, W // 2 + 1)
        phase = torch.rand(1, H, W // 2 + 1) * 2 * torch.pi
        
        # Create complex spectrum
        spectrum_real = amplitude * torch.cos(phase)
        spectrum_imag = amplitude * torch.sin(phase)
        spectrum = torch.complex(spectrum_real, spectrum_imag)
        
        # Apply spectral filter
        filter_mask = self.generate_spectrum_filter(beta)
        # Handle RFFT format
        filter_rfft = filter_mask[:, :W // 2 + 1]
        spectrum = spectrum * filter_rfft.unsqueeze(0)
        
        # Inverse FFT
        noise = fft.irfft2(spectrum, s=(H, W))
        
        # Normalize
        noise = (noise - noise.mean()) / noise.std()
        
        return noise
    
    def octave_synthesis(self, octaves=8, beta=1.0):
        """
        Generate noise using weighted octave summation.
        More efficient than FFT for real-time generation.
        """
        x = torch.linspace(-1, 1, self.resolution[1])
        y = torch.linspace(-1, 1, self.resolution[0])
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        coords = torch.stack([xx, yy], dim=-1).unsqueeze(0)
        
        noise_result = torch.zeros(1, *self.resolution)
        frequency = 1.0
        
        for i in range(octaves):
            # Weight: 1/f^beta where f = 2^i
            weight = (2.0 ** (-beta * i))
            
            # Generate octave
            octave = self._noise_octave(coords * frequency)
            
            noise_result += weight * octave
            frequency *= 2.0
        
        return noise_result
    
    def _noise_octave(self, coords):
        """Generate single octave of noise."""
        # Simple value noise for demonstration
        # In practice, use Perlin or Simplex noise
        return torch.randn(*coords.shape[:2]) * 0.1
    
    def bandpass_noise(self, f_min, f_max):
        """
        Generate band-limited noise (only specific frequency range).
        """
        filter_mask = ((self.freq_grid >= f_min) & 
                       (self.freq_grid <= f_max)).float()
        
        # Generate and filter
        white_spectrum = torch.randn(1, *self.resolution, 2)
        white_complex = torch.view_as_complex(white_spectrum)
        
        filtered = white_complex * filter_mask.unsqueeze(0)
        
        return fft.ifft2(filtered).real


class SpectralWarping(nn.Module):
    """
    Non-linear spectral warping for creative effects.
    """
    def __init__(self):
        super().__init__()
        
    def warp_spectrum(self, noise_spectrum, warp_function):
        """
        Apply non-linear warping to frequency content.
        
        Args:
            noise_spectrum: FFT of input noise
            warp_function: lambda mapping frequencies to new frequencies
        """
        # This is a conceptual implementation
        # Actual warping requires resampling in frequency domain
        pass
    
    def anisotropic_spectrum(self, resolution, angle=0.0, 
                             aspect_ratio=2.0, beta=1.0):
        """
        Generate noise with directionally-dependent spectrum.
        Elongated features along specified angle.
        """
        H, W = resolution
        
        # Create oriented frequency grid
        fx = torch.fft.fftfreq(W) * W
        fy = torch.fft.fftfreq(H) * H
        fy, fx = torch.meshgrid(fy, fx, indexing='ij')
        
        # Rotate coordinates
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        fx_rot = fx * cos_a - fy * sin_a
        fy_rot = fx * sin_a + fy * cos_a
        
        # Anisotropic scaling
        freq_magnitude = torch.sqrt((fx_rot * aspect_ratio)**2 + fy_rot**2)
        freq_magnitude[0, 0] = 1.0
        
        # Apply spectrum
        filter_mask = 1.0 / (freq_magnitude ** beta)
        filter_mask[0, 0] = 0
        
        # Generate filtered noise
        white = torch.randn(1, H, W // 2 + 1, dtype=torch.complex64)
        filtered = white * filter_mask[:, :W // 2 + 1].unsqueeze(0)
        
        return fft.irfft2(filtered, s=(H, W))
```

---

## 36. Convolution Noise

### Mathematical Foundation

Convolution Noise generates procedural textures by convolving random impulses with a kernel function. The general form is:

```
n(x) = Σ w_i · k(x - x_i)
```

Where:
- `x_i` are random point positions (Poisson distribution)
- `w_i` are random weights
- `k()` is the convolution kernel

**Sparse Gabor Convolution** (Lagae et al.):
```
n(x) = Σ g(x - x_i; ω_i, σ_i)
```

Where `g` is a Gabor kernel:
```
g(x; ω, σ) = exp(-||x||²/(2σ²)) · cos(2π · ω · x)
```

This combines:
- Gaussian envelope (spatial localization)
- Cosine modulation (frequency content)

### GPU Implementation Strategy

1. **Sparse convolution**: Only evaluate kernels near sample points
2. **Tile-based evaluation**: Divide space into tiles with precomputed samples
3. **Approximate hash-based**: Use hashed offsets instead of stored positions
4. **Separable kernels**: Decompose 2D kernels for efficiency

```glsl
// Sparse convolution noise with Gabor kernels
float gabor_noise(vec2 p) {
    float value = 0.0;
    
    // Find nearby kernel centers (using grid hashing)
    vec2 cell = floor(p / cell_size);
    
    // Check neighboring cells for contributions
    for(int dy = -1; dy <= 1; dy++) {
        for(int dx = -1; dx <= 1; dx++) {
            vec2 neighbor_cell = cell + vec2(dx, dy);
            
            // Hash to get random kernel parameters
            vec3 hash_val = hash3(neighbor_cell);
            vec2 center = (neighbor_cell + hash_val.xy) * cell_size;
            
            // Evaluate Gabor kernel
            vec2 offset = p - center;
            float dist2 = dot(offset, offset);
            
            if(dist2 < kernel_radius2) {
                float envelope = exp(-dist2 / (2.0 * sigma2));
                float phase = 2.0 * PI * dot(frequency, offset);
                value += envelope * cos(phase) * (hash_val.z * 2.0 - 1.0);
            }
        }
    }
    
    return value;
}
```

### Visual Effects Achievable

- **Surface imperfections** (scratches, wear patterns)
- **Animal skin patterns** (zebra, giraffe via anisotropic Gabors)
- **Hair and fur** direction fields
- **Wood grain** with oriented kernels
- **Fabric weave** with periodic kernels

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvolutionNoise(nn.Module):
    """
    Sparse convolution noise with configurable kernels.
    """
    def __init__(self, kernel_type='gabor', num_kernels=100, 
                 kernel_radius=0.1, resolution=(512, 512)):
        super().__init__()
        self.kernel_type = kernel_type
        self.num_kernels = num_kernels
        self.kernel_radius = kernel_radius
        self.resolution = resolution
        
        # Initialize random kernel centers and parameters
        self.register_buffer('kernel_centers', torch.rand(num_kernels, 2))
        self.register_buffer('kernel_weights', torch.randn(num_kernels))
        
        if kernel_type == 'gabor':
            # Gabor-specific: frequency and orientation
            self.register_buffer('kernel_freqs', 
                                torch.randn(num_kernels, 2) * 10)
            self.register_buffer('kernel_sigma', 
                                torch.ones(num_kernels) * 0.05)
            self.register_buffer('kernel_orientations', 
                                torch.rand(num_kernels) * 2 * torch.pi)
    
    def gabor_kernel(self, x, center, freq, sigma, orientation):
        """
        Evaluate 2D Gabor kernel.
        
        g(x) = exp(-||x-c||²/(2σ²)) * cos(2π * f * R(θ)(x-c))
        """
        offset = x - center
        dist_sq = (offset ** 2).sum(dim=-1)
        
        # Gaussian envelope
        envelope = torch.exp(-dist_sq / (2 * sigma ** 2))
        
        # Rotate offset for orientation
        cos_o, sin_o = torch.cos(orientation), torch.sin(orientation)
        rot_x = cos_o * offset[..., 0] - sin_o * offset[..., 1]
        rot_y = sin_o * offset[..., 0] + cos_o * offset[..., 1]
        
        # Cosine modulation
        phase = 2 * torch.pi * (freq[..., 0] * rot_x + freq[..., 1] * rot_y)
        modulation = torch.cos(phase)
        
        return envelope * modulation
    
    def forward(self, coords):
        """
        Evaluate convolution noise at given coordinates.
        
        Args:
            coords: (B, H, W, 2) normalized coordinates [0, 1]
            
        Returns:
            noise: (B, H, W) convolution noise values
        """
        B, H, W, _ = coords.shape
        
        # Flatten coordinates
        coords_flat = coords.view(-1, 2)
        
        noise = torch.zeros(coords_flat.shape[0], device=coords.device)
        
        # For each kernel center, add contribution to nearby points
        for i in range(self.num_kernels):
            center = self.kernel_centers[i]
            weight = self.kernel_weights[i]
            
            # Find points within kernel radius
            dists = torch.norm(coords_flat - center, dim=1)
            mask = dists < self.kernel_radius
            
            if mask.any():
                if self.kernel_type == 'gabor':
                    contribution = self.gabor_kernel(
                        coords_flat[mask],
                        center,
                        self.kernel_freqs[i],
                        self.kernel_sigma[i],
                        self.kernel_orientations[i]
                    )
                else:
                    # Simple Gaussian kernel
                    contribution = torch.exp(-dists[mask]**2 / 
                                            (2 * self.kernel_radius**2))
                
                noise[mask] += weight * contribution
        
        return noise.view(B, H, W)


class SparseConvolutionNoise(nn.Module):
    """
    Efficient sparse convolution using spatial hashing.
    """
    def __init__(self, cell_size=0.1, impulses_per_cell=4):
        super().__init__()
        self.cell_size = cell_size
        self.impulses_per_cell = impulses_per_cell
        
    def hash_cell(self, cell_coords):
        """Deterministic hash for cell coordinates."""
        # Simple hash function for reproducibility
        hash_val = (cell_coords * torch.tensor([73856093, 19349663])).sum(dim=-1)
        return hash_val % 1000000
    
    def get_impulses_in_cell(self, cell):
        """Generate random impulses for a grid cell."""
        hash_seed = self.hash_cell(cell)
        torch.manual_seed(hash_seed.int())
        
        # Generate impulse positions within cell
        positions = torch.rand(self.impulses_per_cell, 2) * self.cell_size
        positions = positions + cell * self.cell_size
        
        weights = torch.randn(self.impulses_per_cell)
        
        return positions, weights
    
    def forward(self, coords):
        """Evaluate sparse convolution noise."""
        B, H, W, _ = coords.shape
        result = torch.zeros(B, H, W)
        
        # Determine which cells to check for each point
        cells = (coords / self.cell_size).long()
        
        # Check neighboring cells
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                neighbor_cells = cells + torch.tensor([dx, dy])
                
                # Get unique cells for batch processing
                unique_cells = torch.unique(neighbor_cells.view(-1, 2), dim=0)
                
                for cell in unique_cells:
                    # Get impulses in this cell
                    positions, weights = self.get_impulses_in_cell(cell)
                    
                    # Add contributions
                    for pos, weight in zip(positions, weights):
                        dists = torch.norm(coords - pos, dim=-1)
                        mask = dists < self.cell_size * 2
                        result[mask] += weight * torch.exp(-dists[mask]**2 / 
                                                          (2 * (self.cell_size/3)**2))
        
        return result


class AnisotropicConvolution(nn.Module):
    """
    Convolution noise with anisotropic (directional) kernels.
    """
    def __init__(self, kernel_size=32):
        super().__init__()
        self.kernel_size = kernel_size
        
    def create_anisotropic_kernel(self, length, width, angle):
        """Create elongated kernel."""
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, self.kernel_size),
            torch.linspace(-1, 1, self.kernel_size),
            indexing='ij'
        )
        
        # Rotate coordinates
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        x_rot = cos_a * x - sin_a * y
        y_rot = sin_a * x + cos_a * y
        
        # Anisotropic Gaussian
        kernel = torch.exp(-(x_rot**2 / (2 * length**2) + 
                            y_rot**2 / (2 * width**2)))
        
        return kernel / kernel.sum()
    
    def forward(self, base_noise, orientation_field):
        """
        Apply anisotropic filtering based on orientation field.
        
        Args:
            base_noise: (B, 1, H, W) input noise
            orientation_field: (B, 1, H, W) local orientations
        """
        # This is a simplified version
        # Full implementation would use steerable filters
        
        result = torch.zeros_like(base_noise)
        
        # Sample a few orientations and blend
        num_orientations = 8
        for i in range(num_orientations):
            angle = i * torch.pi / num_orientations
            kernel = self.create_anisotropic_kernel(0.3, 0.1, angle)
            kernel = kernel.unsqueeze(0).unsqueeze(0).to(base_noise.device)
            
            convolved = F.conv2d(base_noise, kernel, padding='same')
            
            # Weight by orientation alignment
            angle_diff = torch.abs(orientation_field - angle)
            weight = torch.cos(angle_diff * 2) ** 2
            
            result += weight * convolved
        
        return result
```

---

## 37. Reaction-Diffusion Noise

### Mathematical Foundation

Reaction-Diffusion systems, first described by Alan Turing (1952), model how chemicals react and diffuse to create emergent patterns. The Gray-Scott model is commonly used:

```
∂A/∂t = D_A · ∇²A - A·B² + f·(1 - A)
∂B/∂t = D_B · ∇²B + A·B² - (k + f)·B
```

Where:
- `A`, `B` are chemical concentrations
- `D_A`, `D_B` are diffusion rates
- `f` is the feed rate
- `k` is the kill rate
- `∇²` is the Laplacian operator

Different `(f, k)` parameter combinations produce:
- **Solitons**: Self-replicating spots
- **Stripes**: Zebra-like patterns
- **Chaos**: Irregular dynamic patterns
- **Worms**: Elongated moving structures

### GPU Implementation Strategy

1. **Ping-pong buffers**: Alternate between read/write textures
2. **Fragment shader simulation**: Each pixel represents a grid cell
3. **Compute shader**: For larger simulations with shared memory
4. **Multi-scale**: Combine multiple RD systems for complex patterns

```glsl
// Gray-Scott reaction-diffusion fragment shader
uniform sampler2D prevFrame; // Previous A,B concentrations
uniform float f;             // Feed rate
uniform float k;             // Kill rate
uniform float dA, dB;        // Diffusion rates
uniform float dt;            // Time step

// 3x3 Laplacian stencil
const float weights[9] = float[](
    0.05, 0.2, 0.05,
    0.2, -1.0, 0.2,
    0.05, 0.2, 0.05
);

vec4 gray_scott(vec2 uv) {
    vec2 texel = 1.0 / resolution;
    
    // Sample 3x3 neighborhood for Laplacian
    vec4 sum = vec4(0.0);
    for(int y = -1; y <= 1; y++) {
        for(int x = -1; x <= 1; x++) {
            vec2 offset = vec2(x, y) * texel;
            float w = weights[(y+1)*3 + (x+1)];
            sum += texture(prevFrame, uv + offset) * w;
        }
    }
    
    vec2 AB = texture(prevFrame, uv).rg;
    float A = AB.r;
    float B = AB.g;
    float reaction = A * B * B;
    
    // Update equations
    float newA = A + (dA * sum.r - reaction + f * (1.0 - A)) * dt;
    float newB = B + (dB * sum.g + reaction - (k + f) * B) * dt;
    
    return vec4(clamp(newA, 0.0, 1.0), clamp(newB, 0.0, 1.0), 0.0, 1.0);
}
```

### Visual Effects Achievable

- **Animal coat patterns** (leopard, zebra, giraffe)
- **Coral and organic growth** patterns
- **Cellular structures** and membranes
- **Erosion and weathering** textures
- **Abstract art** with emergent complexity

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReactionDiffusionNoise(nn.Module):
    """
    Gray-Scott reaction-diffusion system for pattern generation.
    """
    def __init__(self, resolution=(256, 256), dA=1.0, dB=0.5, 
                 f=0.055, k=0.062, dt=1.0):
        super().__init__()
        self.resolution = resolution
        self.dA = dA
        self.dB = dB
        self.f = f
        self.k = k
        self.dt = dt
        
        # Laplacian kernel for diffusion
        laplacian = torch.tensor([
            [0.05, 0.2, 0.05],
            [0.2, -1.0, 0.2],
            [0.05, 0.2, 0.05]
        ], dtype=torch.float32)
        
        self.register_buffer('laplacian', laplacian.unsqueeze(0).unsqueeze(0))
        
        # Initialize state
        self.reset_state()
    
    def reset_state(self, seed_pattern='circle'):
        """Initialize A and B concentrations."""
        H, W = self.resolution
        
        # A starts at 1.0 everywhere
        self.A = torch.ones(1, 1, H, W)
        
        # B starts at 0 with some seed regions
        self.B = torch.zeros(1, 1, H, W)
        
        if seed_pattern == 'circle':
            # Central circle of B
            y, x = torch.meshgrid(
                torch.linspace(-1, 1, H),
                torch.linspace(-1, 1, W),
                indexing='ij'
            )
            mask = (x**2 + y**2) < 0.1
            self.B[0, 0, mask] = 1.0
        elif seed_pattern == 'random':
            # Random spots
            self.B = (torch.rand(1, 1, H, W) > 0.99).float()
    
    def laplacian_filter(self, x):
        """Apply Laplacian using convolution."""
        return F.conv2d(x, self.laplacian, padding='same')
    
    def step(self, num_steps=1):
        """
        Advance simulation by num_steps iterations.
        """
        for _ in range(num_steps):
            # Compute Laplacians
            lapA = self.laplacian_filter(self.A)
            lapB = self.laplacian_filter(self.B)
            
            # Reaction term
            reaction = self.A * self.B ** 2
            
            # Update A: diffusion - reaction + feed
            dA = self.dA * lapA - reaction + self.f * (1.0 - self.A)
            self.A = self.A + dA * self.dt
            
            # Update B: diffusion + reaction - kill
            dB = self.dB * lapB + reaction - (self.k + self.f) * self.B
            self.B = self.B + dB * self.dt
            
            # Clamp to valid range
            self.A = torch.clamp(self.A, 0.0, 1.0)
            self.B = torch.clamp(self.B, 0.0, 1.0)
        
        return self.A, self.B
    
    def forward(self, iterations=1000):
        """
        Run simulation and return final pattern.
        """
        self.step(iterations)
        # Return B (the pattern-forming chemical)
        return self.B
    
    def get_pattern_parameters(self):
        """
        Return parameter regions for different pattern types.
        """
        return {
            'solitons': {'f': (0.02, 0.03), 'k': (0.055, 0.065)},
            'stripes': {'f': (0.022, 0.025), 'k': (0.05, 0.055)},
            'chaos': {'f': (0.026, 0.03), 'k': (0.055, 0.06)},
            'worms': {'f': (0.04, 0.05), 'k': (0.06, 0.065)},
        }


class MultiScaleReactionDiffusion(nn.Module):
    """
    Multi-scale reaction-diffusion for complex patterns.
    """
    def __init__(self, scales=3):
        super().__init__()
        self.scales = scales
        
        # Create RD systems at different scales
        self.rd_systems = nn.ModuleList([
            ReactionDiffusionNoise(
                resolution=(256 // (2**i), 256 // (2**i)),
                f=0.03 + i * 0.01,
                k=0.06 + i * 0.005
            ) for i in range(scales)
        ])
    
    def forward(self, iterations=500):
        """
        Combine multiple RD scales.
        """
        patterns = []
        
        for rd in self.rd_systems:
            pattern = rd(iterations // (len(self.rd_systems)))
            # Upsample to common resolution
            pattern = F.interpolate(pattern, size=(256, 256), 
                                   mode='bilinear', align_corners=False)
            patterns.append(pattern)
        
        # Combine patterns
        combined = sum(patterns) / len(patterns)
        
        return combined


class TuringPatternGenerator(nn.Module):
    """
    General Turing pattern generator with multiple reaction types.
    """
    def __init__(self, pattern_type='gray_scott'):
        super().__init__()
        self.pattern_type = pattern_type
        
    def forward(self, resolution=(512, 512), iterations=1000):
        """
        Generate Turing patterns.
        """
        if self.pattern_type == 'gray_scott':
            rd = ReactionDiffusionNoise(resolution)
            return rd(iterations)
        elif self.pattern_type == 'fitzhugh_nagumo':
            return self._fitzhugh_nagumo(resolution, iterations)
        elif self.pattern_type == 'gierer_meinhardt':
            return self._gierer_meinhardt(resolution, iterations)
        
    def _fitzhugh_nagumo(self, resolution, iterations):
        """Excitable media patterns."""
        # Implementation of FitzHugh-Nagumo model
        pass
    
    def _gierer_meinhardt(self, resolution, iterations):
        """Activator-inhibitor patterns."""
        # Implementation of Gierer-Meinhardt model
        pass
```

---

## 38. Navier-Stokes Flow Noise

### Mathematical Foundation

Navier-Stokes equations describe the motion of viscous fluid substances. For incompressible flow:

**Momentum equation**:
```
∂u/∂t + (u · ∇)u = -∇p/ρ + ν∇²u + F
```

**Continuity equation**:
```
∇ · u = 0
```

Where:
- `u` is the velocity field
- `p` is pressure
- `ρ` is density
- `ν` is kinematic viscosity
- `F` represents external forces

The **Stam's Stable Fluids** method solves this efficiently by:
1. **Advection**: Move velocities along the flow
2. **Diffusion**: Apply viscous diffusion
3. **Projection**: Make field divergence-free

### GPU Implementation Strategy

1. **Texture-based fields**: Store velocity and pressure in textures
2. **Fragment shader passes**: Each step as a render pass
3. **Ping-pong buffers**: For advection and diffusion
4. **Jacobi iteration**: For solving Poisson pressure equation

```glsl
// Navier-Stokes velocity advection
uniform sampler2D velocity;
uniform float dt;
uniform float dissipation;

vec2 advect(vec2 uv) {
    // Backtrace: find where the particle came from
    vec2 x = uv - dt * texelSize * texture(velocity, uv).xy;
    
    // Bilinear interpolation
    vec2 v = texture(velocity, x).xy;
    
    return v * dissipation;
}

// Pressure projection (divergence removal)
vec2 project(vec2 uv) {
    vec2 texel = 1.0 / resolution;
    
    // Sample pressure neighbors
    float pL = texture(pressure, uv - vec2(texel.x, 0)).x;
    float pR = texture(pressure, uv + vec2(texel.x, 0)).x;
    float pB = texture(pressure, uv - vec2(0, texel.y)).x;
    float pT = texture(pressure, uv + vec2(0, texel.y)).x;
    
    vec2 v = texture(velocity, uv).xy;
    
    // Subtract pressure gradient
    return v - 0.5 * vec2(pR - pL, pT - pB);
}
```

### Visual Effects Achievable

- **Realistic smoke and fire** simulations
- **Cloud formation and movement**
- **Ink dispersal in water**
- **Weather pattern generation**
- **Fluid-driven particle systems**

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NavierStokesFlowNoise(nn.Module):
    """
    Navier-Stokes fluid simulation for flow noise generation.
    Based on Jos Stam's "Stable Fluids" method.
    """
    def __init__(self, resolution=(128, 128), viscosity=0.001, dt=0.1):
        super().__init__()
        self.resolution = resolution
        self.viscosity = viscosity
        self.dt = dt
        
        # Initialize velocity field
        H, W = resolution
        self.velocity = torch.zeros(1, 2, H, W)
        self.pressure = torch.zeros(1, 1, H, W)
        self.divergence = torch.zeros(1, 1, H, W)
        
        # Create sampling grid
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H),
            torch.linspace(-1, 1, W),
            indexing='ij'
        )
        self.register_buffer('grid', 
                            torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0))
    
    def advect(self, field, velocity):
        """
        Advect field along velocity field using backtracing.
        """
        B, C, H, W = field.shape
        
        # Compute backtraced positions
        # velocity is in pixel units, convert to normalized
        vel_normalized = velocity.clone()
        vel_normalized[:, 0] *= 2.0 / W
        vel_normalized[:, 1] *= 2.0 / H
        
        backtraced = self.grid - vel_normalized.permute(0, 2, 3, 1) * self.dt
        
        # Sample field at backtraced positions
        advected = F.grid_sample(field, backtraced, 
                                 mode='bilinear', 
                                 padding_mode='border',
                                 align_corners=True)
        
        return advected
    
    def diffuse(self, field):
        """
        Apply viscous diffusion using implicit method.
        """
        # Laplacian kernel
        laplacian = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3).to(field.device)
        
        # Multiple Jacobi iterations
        alpha = self.dt * self.viscosity
        result = field
        
        for _ in range(20):
            lap = F.conv2d(result, laplacian, padding='same')
            result = (field + alpha * lap) / (1 + 4 * alpha)
        
        return result
    
    def compute_divergence(self, velocity):
        """Compute divergence of velocity field."""
        # Central differences
        u = velocity[:, 0:1]
        v = velocity[:, 1:2]
        
        du_dx = (u[:, :, :, 2:] - u[:, :, :, :-2]) / 2
        dv_dy = (v[:, :, 2:, :] - v[:, :, :-2, :]) / 2
        
        # Pad to match size
        du_dx = F.pad(du_dx, (1, 1, 0, 0))
        dv_dy = F.pad(dv_dy, (0, 0, 1, 1))
        
        return du_dx + dv_dy
    
    def solve_pressure(self, divergence, iterations=50):
        """
        Solve pressure Poisson equation: ∇²p = ∇·u
        """
        p = torch.zeros_like(self.pressure)
        
        # Laplacian for pressure solve
        laplacian = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3).to(divergence.device)
        
        alpha = -1.0
        
        for _ in range(iterations):
            lap = F.conv2d(p, laplacian, padding='same')
            p = (divergence - lap) / 4.0
        
        return p
    
    def subtract_pressure_gradient(self, velocity, pressure):
        """
        Project velocity field to be divergence-free.
        u = u - ∇p
        """
        # Compute pressure gradient
        dp_dx = (pressure[:, :, :, 2:] - pressure[:, :, :, :-2]) / 2
        dp_dy = (pressure[:, :, 2:, :] - pressure[:, :, :-2, :]) / 2
        
        dp_dx = F.pad(dp_dx, (1, 1, 0, 0))
        dp_dy = F.pad(dp_dy, (0, 0, 1, 1))
        
        # Subtract gradient
        u_new = velocity[:, 0:1] - dp_dx
        v_new = velocity[:, 1:2] - dp_dy
        
        return torch.cat([u_new, v_new], dim=1)
    
    def add_forces(self, velocity, force_field):
        """Add external forces to velocity field."""
        return velocity + force_field * self.dt
    
    def step(self, force_field=None):
        """
        Single timestep of Navier-Stokes simulation.
        """
        # 1. Advect velocity
        self.velocity = self.advect(self.velocity, self.velocity)
        
        # 2. Add forces
        if force_field is not None:
            self.velocity = self.add_forces(self.velocity, force_field)
        
        # 3. Diffuse
        self.velocity = self.diffuse(self.velocity)
        
        # 4. Project (make divergence-free)
        self.divergence = self.compute_divergence(self.velocity)
        self.pressure = self.solve_pressure(self.divergence)
        self.velocity = self.subtract_pressure_gradient(
            self.velocity, self.pressure)
        
        return self.velocity
    
    def forward(self, num_steps=100, force_field=None):
        """
        Run simulation for multiple steps.
        
        Returns:
            velocity: Final velocity field
            curl: Scalar curl field (useful for visualization)
        """
        for _ in range(num_steps):
            self.step(force_field)
        
        # Compute curl for visualization
        curl = self.compute_curl(self.velocity)
        
        return self.velocity, curl
    
    def compute_curl(self, velocity):
        """
        Compute scalar curl (2D) for visualization.
        curl = ∂v/∂x - ∂u/∂y
        """
        u = velocity[:, 0:1]
        v = velocity[:, 1:2]
        
        dv_dx = (v[:, :, :, 2:] - v[:, :, :, :-2]) / 2
        du_dy = (u[:, :, 2:, :] - u[:, :, :-2, :]) / 2
        
        dv_dx = F.pad(dv_dx, (1, 1, 0, 0))
        du_dy = F.pad(du_dy, (0, 0, 1, 1))
        
        return dv_dx - du_dy


class FluidDrivenNoise(nn.Module):
    """
    Use Navier-Stokes velocity field to drive noise advection.
    """
    def __init__(self, resolution=(256, 256)):
        super().__init__()
        self.fluid = NavierStokesFlowNoise(resolution)
        
    def forward(self, num_steps=100):
        """
        Generate noise advected by fluid flow.
        """
        # Run fluid simulation
        velocity, curl = self.fluid(num_steps)
        
        # Initialize density field with noise
        density = torch.randn(1, 1, *self.fluid.resolution)
        
        # Advect density through velocity field
        for _ in range(num_steps):
            density = self.fluid.advect(density, velocity)
            density = F.relu(density)  # Keep positive
        
        return density, velocity, curl
```

---

## 39. Vorticity Noise

### Mathematical Foundation

Vorticity Noise, introduced by Bridson et al. (2007), generates divergence-free velocity fields using the **curl of potential fields**:

```
v = ∇ × ψ
```

Where `ψ` is a vector potential (stream function in 2D). Since the curl of any field is divergence-free (∇ · (∇ × ψ) = 0), this guarantees incompressible flow.

For 2D (using scalar potential ψ):
```
v_x = ∂ψ/∂y
v_y = -∂ψ/∂x
```

For 3D (using vector potential ψ):
```
v = (∂ψ_z/∂y - ∂ψ_y/∂z, ∂ψ_x/∂z - ∂ψ_z/∂x, ∂ψ_y/∂x - ∂ψ_x/∂y)
```

The potential ψ is built from noise:
```
ψ = Σ w_i · n(2^i · x) / 2^i
```

### GPU Implementation Strategy

1. **Compute noise gradient**: Evaluate noise with derivatives
2. **Apply curl operator**: Swizzle components for 2D/3D curl
3. **Normalize**: Scale velocity magnitude
4. **Analytical gradients**: Use derivative noise for exact results

```glsl
// 2D Curl noise (vorticity confinement)
vec2 curl_noise(vec2 p) {
    // Get noise value and gradient
    vec3 n = noised(p); // returns (value, dx, dy)
    
    // Curl of scalar field: (dψ/dy, -dψ/dx)
    return vec2(n.z, -n.y);
}

// 3D Curl noise
vec3 curl_noise(vec3 p) {
    // Sample potential field at offsets
    float eps = 0.01;
    
    vec3 x0 = noise3(p + vec3(eps, 0, 0));
    vec3 x1 = noise3(p - vec3(eps, 0, 0));
    vec3 y0 = noise3(p + vec3(0, eps, 0));
    vec3 y1 = noise3(p - vec3(0, eps, 0));
    vec3 z0 = noise3(p + vec3(0, 0, eps));
    vec3 z1 = noise3(p - vec3(0, 0, eps));
    
    // Compute curl using central differences
    vec3 curl;
    curl.x = (y0.z - y1.z) - (z0.y - z1.y);
    curl.y = (z0.x - z1.x) - (x0.z - x1.z);
    curl.z = (x0.y - x1.y) - (y0.x - y1.x);
    
    return curl / (2.0 * eps);
}
```

### Visual Effects Achievable

- **Turbulent fluid flow** with guaranteed incompressibility
- **Particle advection** for flowing systems
- **Cloud dynamics** with realistic vortices
- **Smoke and dust** movement patterns
- **Abstract flow art** with organic swirls

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class VorticityNoise(nn.Module):
    """
    Curl/Vorticity noise for divergence-free flow fields.
    Based on Bridson et al. "Curl-Noise for Procedural Fluid Flow"
    """
    def __init__(self, dim=2, octaves=4):
        super().__init__()
        self.dim = dim
        self.octaves = octaves
        
        # Use derivative noise for potential field
        self.potential_noise = DerivativeNoise(dim=dim)
    
    def curl_2d(self, coords):
        """
        Compute 2D curl: v = (∂ψ/∂y, -∂ψ/∂x)
        
        Args:
            coords: (B, H, W, 2)
            
        Returns:
            velocity: (B, 2, H, W) divergence-free velocity field
        """
        # Get potential field and its gradient
        B, H, W, _ = coords.shape
        
        # Build multi-octave potential
        potential = torch.zeros(B, H, W, device=coords.device)
        
        for i in range(self.octaves):
            freq = 2.0 ** i
            amp = 1.0 / freq
            
            coords_scaled = coords * freq
            
            # Get noise with derivatives
            val, grad = self.potential_noise(coords_scaled)
            potential += val * amp
        
        # Compute curl via autograd for flexibility
        coords.requires_grad_(True)
        potential = self._compute_potential(coords)
        
        # Compute gradient
        grad_outputs = torch.ones_like(potential)
        grads = torch.autograd.grad(potential, coords, 
                                    grad_outputs=grad_outputs,
                                    create_graph=True)[0]
        
        # Curl in 2D: (dψ/dy, -dψ/dx)
        velocity = torch.stack([grads[..., 1], -grads[..., 0]], dim=1)
        
        return velocity
    
    def curl_3d(self, coords):
        """
        Compute 3D curl: v = ∇ × ψ
        
        Args:
            coords: (B, D, H, W, 3)
            
        Returns:
            velocity: (B, 3, D, H, W) divergence-free velocity field
        """
        B, D, H, W, _ = coords.shape
        
        # Create vector potential (3 components)
        coords.requires_grad_(True)
        
        psi = torch.zeros(B, 3, D, H, W, device=coords.device)
        for i in range(3):
            psi[:, i] = self._compute_potential_component(coords, i)
        
        # Compute curl: ∇ × ψ
        # curl_x = dψ_z/dy - dψ_y/dz
        # curl_y = dψ_x/dz - dψ_z/dx
        # curl_z = dψ_y/dx - dψ_x/dy
        
        velocity = torch.zeros_like(psi)
        
        # Compute using finite differences
        dx = 2.0 / W
        dy = 2.0 / H
        dz = 2.0 / D
        
        # dψ/dx
        dpsi_dx = (psi[:, :, :, :, 2:] - psi[:, :, :, :, :-2]) / (2 * dx)
        dpsi_dx = F.pad(dpsi_dx, (1, 1, 0, 0, 0, 0))
        
        # dψ/dy
        dpsi_dy = (psi[:, :, :, 2:, :] - psi[:, :, :, :-2, :]) / (2 * dy)
        dpsi_dy = F.pad(dpsi_dy, (0, 0, 1, 1, 0, 0))
        
        # dψ/dz
        dpsi_dz = (psi[:, :, 2:, :, :] - psi[:, :, :-2, :, :]) / (2 * dz)
        dpsi_dz = F.pad(dpsi_dz, (0, 0, 0, 0, 1, 1))
        
        # Assemble curl
        velocity[:, 0] = dpsi_dy[:, 2] - dpsi_dz[:, 1]  # x component
        velocity[:, 1] = dpsi_dz[:, 0] - dpsi_dx[:, 2]  # y component
        velocity[:, 2] = dpsi_dx[:, 1] - dpsi_dy[:, 0]  # z component
        
        return velocity
    
    def _compute_potential(self, coords):
        """Compute scalar potential field."""
        B = coords.shape[0]
        potential = torch.zeros(*coords.shape[:-1], device=coords.device)
        
        for i in range(self.octaves):
            freq = 2.0 ** i
            amp = 1.0 / freq
            
            coords_scaled = coords * freq
            val, _ = self.potential_noise(coords_scaled)
            potential += val * amp
        
        return potential
    
    def _compute_potential_component(self, coords, component):
        """Compute one component of vector potential."""
        # Offset each component with different phase
        offset = component * 100.0
        coords_offset = coords + offset
        return self._compute_potential(coords_offset)
    
    def forward(self, coords):
        """
        Generate divergence-free velocity field.
        """
        if self.dim == 2:
            return self.curl_2d(coords)
        else:
            return self.curl_3d(coords)
    
    def verify_divergence_free(self, velocity, epsilon=0.01):
        """
        Verify that velocity field is divergence-free.
        For debugging purposes.
        """
        if self.dim == 2:
            du_dx = (velocity[:, 0, :, 2:] - velocity[:, 0, :, :-2]) / (2 * epsilon)
            dv_dy = (velocity[:, 1, 2:, :] - velocity[:, 1, :-2, :]) / (2 * epsilon)
            
            du_dx = F.pad(du_dx, (1, 1, 0, 0))
            dv_dy = F.pad(dv_dy, (0, 0, 1, 1))
            
            divergence = du_dx + dv_dy
        
        return divergence.mean(), divergence.std()


class VorticityConfinement(nn.Module):
    """
    Add vorticity confinement to accentuate swirls.
    """
    def __init__(self, epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, velocity):
        """
        Apply vorticity confinement force.
        
        f_conf = ε · (N × ω)
        where N = ∇|ω| / |∇|ω||
        """
        # Compute curl (vorticity)
        curl = self.compute_curl(velocity)
        
        # Compute gradient of vorticity magnitude
        curl_mag = torch.abs(curl)
        grad_curl = self.compute_gradient(curl_mag)
        
        # Normalize
        N = F.normalize(grad_curl, dim=1)
        
        # Vorticity confinement force
        # Simplified: assume 2D, curl is scalar
        if curl.dim() == 4:  # (B, 1, H, W)
            # Extend curl for cross product
            curl_vec = torch.cat([
                torch.zeros_like(curl),
                torch.zeros_like(curl),
                curl
            ], dim=1)
        
        # f = ε · (N × ω)
        # In 2D, this reduces to perpendicular force
        force = self.epsilon * curl * torch.stack([-N[:, 1], N[:, 0]], dim=1)
        
        return velocity + force
    
    def compute_curl(self, velocity):
        """Compute scalar curl (2D)."""
        du_dy = (velocity[:, 0, 2:, :] - velocity[:, 0, :-2, :]) / 2
        dv_dx = (velocity[:, 1, :, 2:] - velocity[:, 1, :, :-2]) / 2
        
        du_dy = F.pad(du_dy, (0, 0, 1, 1))
        dv_dx = F.pad(dv_dx, (1, 1, 0, 0))
        
        return dv_dx - du_dy
    
    def compute_gradient(self, scalar):
        """Compute gradient of scalar field."""
        dx = (scalar[:, :, :, 2:] - scalar[:, :, :, :-2]) / 2
        dy = (scalar[:, :, 2:, :] - scalar[:, :, :-2, :]) / 2
        
        dx = F.pad(dx, (1, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 1, 1))
        
        return torch.cat([dx, dy], dim=1)
```

---

## 40. Fractal Brownian Warp (Domain Warping)

### Mathematical Foundation

Domain Warping, popularized by Inigo Quilez, distorts the domain of a noise function before evaluation. The recursive form creates complex, organic patterns:

**Single warp**:
```
f(p) = fbm(p + fbm(p))
```

**Double warp (recursive)**:
```
q = fbm(p + offset1)
r = fbm(p + scale * q + offset2)
f(p) = fbm(p + scale * r)
```

Where:
- `q`, `r` are intermediate warp vectors
- `offset1`, `offset2` break symmetry
- `scale` controls warp intensity

**Triple warp** (for maximum complexity):
```
f(p) = fbm(p + fbm(p + fbm(p)))
```

This creates self-similar warping at multiple scales, producing patterns resembling clouds, smoke, marble, or organic tissue.

### GPU Implementation Strategy

1. **Progressive evaluation**: Compute each warp level sequentially
2. **Expose intermediates**: Output `q` and `r` for coloring
3. **Animate offsets**: Add time to create flowing motion
4. **Control scales**: Balance between warp magnitude and detail

```glsl
// Domain warping pattern
vec4 warp_pattern(vec2 p, float time) {
    vec2 q = vec2(
        fbm(p + vec2(0.0, 0.0) + time * 0.1),
        fbm(p + vec2(5.2, 1.3) + time * 0.15)
    );
    
    vec2 r = vec2(
        fbm(p + 4.0 * q + vec2(1.7, 9.2) + time * 0.2),
        fbm(p + 4.0 * q + vec2(8.3, 2.8) - time * 0.1)
    );
    
    float f = fbm(p + 4.0 * r);
    
    return vec4(q, r); // Expose intermediates for coloring
}

// Coloring using warp information
vec3 color_warp(vec2 p, float time) {
    vec2 q, r;
    float f = warp_pattern(p, time, q, r);
    
    // Mix colors based on warp values
    vec3 col = mix(
        mix(color1, color2, clamp(f, 0.0, 1.0)),
        mix(color3, color4, clamp(length(q), 0.0, 1.0)),
        clamp(length(r) * 0.5, 0.0, 1.0)
    );
    
    return col;
}
```

### Visual Effects Achievable

- **Cloud formations** with realistic turbulence
- **Marble and stone** textures
- **Smoke and fire** with internal motion
- **Abstract art** with organic flow
- **Water caustics** and refraction patterns
- **Living tissue** and biological patterns

### PyTorch Code Approach

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FractalBrownianWarp(nn.Module):
    """
    Domain warping using recursive FBM evaluation.
    Based on Inigo Quilez's domain warping technique.
    """
    def __init__(self, octaves=4, warp_scale=4.0, num_warps=2):
        super().__init__()
        self.octaves = octaves
        self.warp_scale = warp_scale
        self.num_warps = num_warps
        
        # Initialize FBM noise
        self.fbm = FBMNoise(octaves=octaves)
        
        # Predefined offset values for symmetry breaking
        self.register_buffer('offset1', torch.tensor([0.0, 0.0]))
        self.register_buffer('offset2', torch.tensor([5.2, 1.3]))
        self.register_buffer('offset3', torch.tensor([1.7, 9.2]))
        self.register_buffer('offset4', torch.tensor([8.3, 2.8]))
    
    def fbm_2channel(self, coords, time=0.0):
        """
        Evaluate FBM to get 2D warp vector.
        Uses two offset evaluations to create 2D output.
        """
        # First channel
        coords1 = coords + self.offset1 + time * 0.1
        val1 = self.fbm(coords1)
        
        # Second channel (with different offset)
        coords2 = coords + self.offset2 + time * 0.15
        val2 = self.fbm(coords2)
        
        return torch.stack([val1, val2], dim=-1)
    
    def single_warp(self, coords, time=0.0):
        """
        Single domain warp: f(p) = fbm(p + fbm(p))
        """
        # First evaluate FBM for warp
        warp = self.fbm_2channel(coords, time) * self.warp_scale
        
        # Apply warp and evaluate again
        warped_coords = coords + warp
        result = self.fbm(warped_coords)
        
        return result, warp
    
    def double_warp(self, coords, time=0.0):
        """
        Double domain warp: f(p) = fbm(p + fbm(p + fbm(p)))
        
        Returns final value and intermediates for coloring.
        """
        # First warp level
        q = self.fbm_2channel(coords + self.offset1 * 0.1, time)
        
        # Second warp level
        r_input = coords + self.warp_scale * q
        r = self.fbm_2channel(r_input + self.offset3 * 0.1, time * 0.7)
        
        # Final evaluation
        final_input = coords + self.warp_scale * r
        f = self.fbm(final_input + time * 0.05)
        
        return f, q, r
    
    def triple_warp(self, coords, time=0.0):
        """
        Triple domain warp for maximum complexity.
        f(p) = fbm(p + fbm(p + fbm(p + fbm(p))))
        """
        # Level 1
        q = self.fbm_2channel(coords + self.offset1 * 0.05, time)
        
        # Level 2
        r = self.fbm_2channel(coords + self.warp_scale * q + self.offset3 * 0.05, 
                              time * 0.8)
        
        # Level 3
        s = self.fbm_2channel(coords + self.warp_scale * r + self.offset1 * 0.3, 
                              time * 0.6)
        
        # Final
        f = self.fbm(coords + self.warp_scale * s + time * 0.03)
        
        return f, q, r, s
    
    def forward(self, coords, time=0.0, return_intermediates=False):
        """
        Apply domain warping.
        
        Args:
            coords: (B, H, W, 2) normalized coordinates
            time: animation time
            return_intermediates: if True, return warp vectors for coloring
            
        Returns:
            result: (B, H, W) warped noise
            (optional) intermediates: dict with warp vectors
        """
        if self.num_warps == 1:
            f, q = self.single_warp(coords, time)
            intermediates = {'q': q}
        elif self.num_warps == 2:
            f, q, r = self.double_warp(coords, time)
            intermediates = {'q': q, 'r': r}
        else:
            f, q, r, s = self.triple_warp(coords, time)
            intermediates = {'q': q, 'r': r, 's': s}
        
        if return_intermediates:
            return f, intermediates
        return f
    
    def generate_colored(self, coords, time=0.0, color_palette=None):
        """
        Generate colored output using warp information.
        """
        f, intermediates = self.forward(coords, time, return_intermediates=True)
        
        B, H, W = f.shape
        
        # Default color palette
        if color_palette is None:
            color_palette = {
                'color1': torch.tensor([0.5, 0.3, 0.1]),  # Brown
                'color2': torch.tensor([0.9, 0.8, 0.6]),  # Beige
                'color3': torch.tensor([0.2, 0.4, 0.6]),  # Blue
                'color4': torch.tensor([0.9, 0.9, 0.95]), # White
            }
        
        # Base color from final value
        base_color = torch.lerp(
            color_palette['color1'].view(1, 3, 1, 1).expand(B, 3, H, W),
            color_palette['color2'].view(1, 3, 1, 1).expand(B, 3, H, W),
            f.unsqueeze(1).clamp(0, 1)
        )
        
        # Add color from q magnitude
        q_mag = intermediates['q'].norm(dim=-1).unsqueeze(1)
        q_color = torch.lerp(
            base_color,
            color_palette['color3'].view(1, 3, 1, 1).expand(B, 3, H, W),
            q_mag.clamp(0, 1) * 0.5
        )
        
        # Add color from r magnitude
        r_mag = intermediates['r'].norm(dim=-1).unsqueeze(1)
        final_color = torch.lerp(
            q_color,
            color_palette['color4'].view(1, 3, 1, 1).expand(B, 3, H, W),
            r_mag.clamp(0, 1) * 0.3
        )
        
        return final_color.clamp(0, 1)


class FBMNoise(nn.Module):
    """
    Fractal Brownian Motion noise (helper for domain warping).
    """
    def __init__(self, octaves=4, lacunarity=2.0, gain=0.5):
        super().__init__()
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.gain = gain
    
    def forward(self, coords):
        """
        Evaluate FBM at coordinates.
        
        Args:
            coords: (B, H, W, 2) or (B, D, H, W, 3)
            
        Returns:
            noise: (B, H, W) or (B, D, H, W)
        """
        value = torch.zeros(coords.shape[:-1], device=coords.device)
        amplitude = 1.0
        frequency = 1.0
        
        for _ in range(self.octaves):
            # Scale coordinates
            scaled = coords * frequency
            
            # Evaluate base noise (using simple value noise for demo)
            octave = self._value_noise(scaled)
            
            value += amplitude * octave
            
            amplitude *= self.gain
            frequency *= self.lacunarity
        
        return value
    
    def _value_noise(self, coords):
        """Simple value noise for demonstration."""
        # Hash-based noise
        floor_coords = torch.floor(coords)
        frac_coords = coords - floor_coords
        
        # Smooth interpolation
        u = frac_coords ** 2 * (3 - 2 * frac_coords)
        
        # Hash corners and interpolate
        # Simplified - in practice use proper hash
        c00 = self._hash22(floor_coords[..., 0], floor_coords[..., 1])
        c10 = self._hash22(floor_coords[..., 0] + 1, floor_coords[..., 1])
        c01 = self._hash22(floor_coords[..., 0], floor_coords[..., 1] + 1)
        c11 = self._hash22(floor_coords[..., 0] + 1, floor_coords[..., 1] + 1)
        
        # Bilinear interpolation
        x1 = torch.lerp(c00, c10, u[..., 0])
        x2 = torch.lerp(c01, c11, u[..., 0])
        
        return torch.lerp(x1, x2, u[..., 1])
    
    def _hash22(self, x, y):
        """Simple hash function."""
        return torch.sin(x * 12.9898 + y * 78.233) * 43758.5453 % 1


class AnimatedWarpTexture(nn.Module):
    """
    Generate animated textures using domain warping.
    """
    def __init__(self, resolution=(512, 512)):
        super().__init__()
        self.resolution = resolution
        self.warp = FractalBrownianWarp(num_warps=2)
        
    def forward(self, num_frames=60, fps=30):
        """
        Generate animated texture sequence.
        
        Returns:
            sequence: (num_frames, 3, H, W) tensor
        """
        H, W = self.resolution
        
        # Create coordinate grid
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, H),
            torch.linspace(-1, 1, W),
            indexing='ij'
        )
        coords = torch.stack([x, y], dim=-1).unsqueeze(0)
        
        frames = []
        for i in range(num_frames):
            time = i / fps
            frame = self.warp.generate_colored(coords, time)
            frames.append(frame[0])
        
        return torch.stack(frames)
```

---

## Summary Table

| # | Noise Type | Key Characteristic | Primary Use Case |
|---|------------|-------------------|------------------|
| 31 | Flow Noise | Rotating gradients | Animated flow textures |
| 32 | Derivative Noise | Analytical gradients | Accurate normal mapping |
| 33 | Normal Map Noise | Direct normal generation | Surface detail |
| 34 | Displacement Noise | Height-based vertex offset | Procedural geometry |
| 35 | Spectral Noise | Frequency control | Custom terrain/texture spectra |
| 36 | Convolution Noise | Sparse kernel summation | Surface imperfections |
| 37 | Reaction-Diffusion | Emergent patterns | Organic pattern generation |
| 38 | Navier-Stokes | Fluid dynamics simulation | Realistic smoke/fire |
| 39 | Vorticity Noise | Divergence-free flow | Turbulent particle advection |
| 40 | FBM Domain Warp | Recursive domain distortion | Clouds, marble, abstract art |

---

## References

1. Perlin, K., & Neyret, F. (2001). "Flow Noise". SIGGRAPH Sketches.
2. Quilez, I. "Domain Warping" and "Gradient Noise Derivatives". https://iquilezles.org/
3. Bridson, R., et al. (2007). "Curl-Noise for Procedural Fluid Flow". SIGGRAPH.
4. Stam, J. (1999). "Stable Fluids". SIGGRAPH.
5. Turing, A. (1952). "The Chemical Basis of Morphogenesis".
6. Lagae, A., et al. (2009). "Procedural Noise using Sparse Gabor Convolution".
7. Gustavson, S. (2011). "Simplex Noise Demystified".
8. McEwan, I., et al. (2012). "Tiling Simplex Noise and Flow Noise". JCGT.

---

*Document generated for GPU noise synthesis research and development.*
