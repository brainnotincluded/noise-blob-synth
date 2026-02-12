# Advanced Blob Generation Methods (11-15)

Research documentation for sophisticated blob generation techniques in computer graphics and procedural modeling.

---

## 11. Sine Wave Interference

### Overview
Sine wave interference creates organic blob shapes through the constructive and destructive interference of multiple sinusoidal waves. This wave-based approach naturally produces smooth, undulating surfaces that mimic organic forms found in nature.

### Mathematical Foundation

#### 2D Sine Wave Interference
The basic 2D interference pattern is defined by:

```
f(x, y) = Σᵢ Aᵢ · sin(kᵢ · (x · cos(θᵢ) + y · sin(θᵢ)) + φᵢ + t · ωᵢ)
```

Where:
- `Aᵢ` - Amplitude of wave i
- `kᵢ` - Wavenumber (spatial frequency) 
- `θᵢ` - Propagation angle
- `φᵢ` - Phase offset
- `t` - Time variable (for animation)
- `ωᵢ` - Angular frequency

#### 3D Extension
For volumetric blob generation:

```
f(x, y, z) = Σᵢ Aᵢ · sin(kᵢ · r⃗ · d̂ᵢ + φᵢ)
```

Where `r⃗ = (x, y, z)` and `d̂ᵢ` is the unit direction vector for wave i.

#### Radial Wave Blobs
For circularly symmetric blob bases:

```
f(r) = Σᵢ Aᵢ · sin(kᵢ · r + φᵢ) · e^(-αᵢ·r²)
```

The Gaussian envelope `e^(-αᵢ·r²)` localizes the wave effect, creating blob-like structures.

### Morphing Techniques

#### Frequency Modulation Morphing
```glsl
float morphBlob(vec3 p, float t) {
    float k_base = 2.0 + sin(t * 0.5) * 1.5;  // Varying frequency
    float result = 0.0;
    
    for(int i = 0; i < NUM_WAVES; i++) {
        float fi = float(i);
        float k = k_base * (1.0 + fi * 0.5);
        float phase = t * (1.0 + fi * 0.3) + fi * PI / 3.0;
        vec3 dir = normalize(vec3(
            sin(fi * 1.5), 
            cos(fi * 2.1), 
            sin(fi * 0.7)
        ));
        
        result += sin(k * dot(p, dir) + phase) / (1.0 + fi);
    }
    return result;
}
```

#### Phase Interference Morphing
Combine multiple wave sources with dynamic phase relationships:

```glsl
float interferenceBlob(vec3 p, float t) {
    float d1 = length(p - vec3(sin(t), cos(t * 0.7), 0.0) * 2.0);
    float d2 = length(p - vec3(cos(t * 0.8), sin(t * 1.2), 0.0) * 2.0);
    float d3 = length(p - vec3(sin(t * 0.5), sin(t * 0.9), cos(t)) * 1.5);
    
    float wave1 = sin(d1 * 3.0 - t * 2.0) / (1.0 + d1 * 0.5);
    float wave2 = sin(d2 * 2.5 + t * 1.5) / (1.0 + d2 * 0.5);
    float wave3 = sin(d3 * 4.0 - t) / (1.0 + d3 * 0.3);
    
    return wave1 + wave2 + wave3;
}
```

### GPU Implementation

#### Fragment Shader Implementation
```glsl
#version 330 core

uniform float u_time;
uniform vec2 u_resolution;
uniform int u_numWaves;

out vec4 fragColor;

const float PI = 3.14159265359;

// Wave parameters structure
struct WaveParams {
    float amplitude;
    float frequency;
    vec3 direction;
    float phase;
    float speed;
};

float sineInterferenceBlob(vec3 p, float t) {
    float field = 0.0;
    float normalization = 0.0;
    
    // Layer multiple waves with varying parameters
    for(int i = 0; i < u_numWaves; i++) {
        float fi = float(i);
        
        // Pseudo-random but deterministic wave parameters
        float seed = fi * 1.61803398875; // Golden ratio for distribution
        
        WaveParams wave;
        wave.amplitude = 1.0 / (1.0 + fi * 0.5);  // Decreasing amplitude
        wave.frequency = 2.0 + fi * 1.5;          // Increasing frequency
        wave.direction = normalize(vec3(
            sin(seed * 2.1),
            cos(seed * 1.7),
            sin(seed * 3.3)
        ));
        wave.phase = seed * PI * 2.0;
        wave.speed = 0.5 + fract(seed) * 1.5;
        
        // Calculate wave contribution
        float dist = dot(p, wave.direction);
        float waveValue = sin(dist * wave.frequency + wave.phase + t * wave.speed);
        
        // Apply envelope for localization
        float envelope = exp(-length(p) * 0.3 * (1.0 + fi * 0.2));
        
        field += wave.amplitude * waveValue * envelope;
        normalization += wave.amplitude;
    }
    
    return field / normalization;
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    vec3 p = vec3(uv * 4.0, 0.0);  // Scale to view space
    
    float field = sineInterferenceBlob(p, u_time);
    
    // Create blob threshold
    float blob = smoothstep(0.2, 0.25, field);
    
    // Color based on field value for visualization
    vec3 color = vec3(field * 0.5 + 0.5);
    color = mix(vec3(0.1, 0.2, 0.4), vec3(0.8, 0.9, 1.0), field * 0.5 + 0.5);
    
    fragColor = vec4(color * blob, blob);
}
```

#### Compute Shader (3D Volume Generation)
```glsl
#version 430 core

layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;

layout(rgba32f, binding = 0) uniform image3D volumeTexture;
uniform float u_time;
uniform vec3 u_resolution;

float waveBlob3D(vec3 p, float t) {
    float field = 0.0;
    
    // Primary wave
    float r = length(p);
    field += sin(r * 3.0 - t * 2.0) * exp(-r * 0.5);
    
    // Secondary directional waves
    field += sin(p.x * 2.0 + t) * sin(p.y * 2.5 - t * 0.5) * 0.5;
    field += sin(p.z * 3.0 + p.y * 1.5 + t * 0.7) * 0.3;
    
    // Tertiary detail waves
    field += sin(p.x * 5.0 + p.z * 3.0) * sin(p.y * 4.0) * 0.2 * exp(-r * 0.3);
    
    return field;
}

void main() {
    ivec3 idx = ivec3(gl_GlobalInvocationID);
    vec3 uvw = vec3(idx) / u_resolution;
    vec3 p = (uvw - 0.5) * 4.0;  // Scale to signed space
    
    float field = waveBlob3D(p, u_time);
    
    // Store signed distance-like field
    imageStore(volumeTexture, idx, vec4(field, 0.0, 0.0, 1.0));
}
```

### Parameter Ranges

| Parameter | Range | Effect |
|-----------|-------|--------|
| `Aᵢ` (amplitude) | 0.1 - 2.0 | Controls wave contribution strength |
| `kᵢ` (frequency) | 0.5 - 20.0 | Determines surface detail/complexity |
| `θᵢ` (angle) | 0 - 2π | Wave propagation direction |
| `φᵢ` (phase) | 0 - 2π | Initial wave offset |
| `ωᵢ` (speed) | 0.1 - 5.0 | Animation velocity |
| `αᵢ` (decay) | 0.1 - 2.0 | Spatial localization tightness |
| Number of waves | 3 - 20 | Overall complexity of interference pattern |

### Use Cases
- **Procedural Organic Forms**: Coral, sea anemones, neural structures
- **Fluid Surface Simulation**: Ripples, waves, liquid boundaries
- **Abstract Visualizations**: Audio-reactive graphics, data visualization
- **Biological Models**: Cell membranes, tissue structures
- **Special Effects**: Energy fields, force fields, magical effects

---

## 12. Spirograph/Epitrochoid

### Overview
Spirograph patterns generate elegant geometric blobs through the mathematical curves produced by a circle rolling around (epitrochoid) or inside (hypotrochoid) another circle. These parametric curves create symmetric, flower-like patterns with controllable complexity.

### Mathematical Foundation

#### Epitrochoid Parametric Equations
For a circle of radius `r` rolling around the outside of a fixed circle of radius `R`, with pen distance `d` from the moving circle's center:

```
x(θ) = cx + (R + r) · cos(θ) - d · cos(θ · (R + r) / r)
y(θ) = cy + (R + r) · sin(θ) - d · sin(θ · (R + r) / r)
```

#### Hypotrochoid Parametric Equations
For a circle rolling inside the fixed circle:

```
x(θ) = cx + (R - r) · cos(θ) + d · cos(θ · (R - r) / r)
y(θ) = cy + (R - r) · sin(θ) - d · sin(θ · (R - r) / r)
```

#### 3D Extension (Spherical/Epitrochoidal Surfaces)

```
x(θ, φ) = ((R ± r) · cos(θ) ∓ d · cos(θ · k)) · cos(φ)
y(θ, φ) = ((R ± r) · cos(θ) ∓ d · cos(θ · k)) · sin(φ)
z(θ, φ) = (R ± r) · sin(θ) - d · sin(θ · k)
```

Where `k = (R ± r) / r` is the frequency ratio.

#### Periodicity and Symmetry
The pattern completes when:
```
θ = 2π · LCM(R, r) / r
```

Where `LCM` is the least common multiple. The number of lobes/petals equals `R / GCD(R, r)` where `GCD` is the greatest common divisor.

### Morphing Techniques

#### Ratio Morphing
Animate between different R/r ratios:

```glsl
float morphSpiro(vec2 uv, float t) {
    // Smoothly interpolate R and r over time
    float R = 5.0 + sin(t * 0.3) * 2.0;
    float r = 1.0 + cos(t * 0.5) * 0.5;
    float d = 1.5 + sin(t * 0.7) * 0.8;
    
    float k = (R - r) / r;  // For hypotrochoid
    
    // Convert to polar coordinates
    float radius = length(uv);
    float angle = atan(uv.y, uv.x);
    
    // Calculate spirograph field
    float baseR = (R - r);
    float spiroR = baseR + d * cos(angle * k);
    
    return smoothstep(0.05, 0.0, abs(radius - spiroR * 0.1));
}
```

#### Multi-Layer Spirograph
Combine multiple spirographs with different parameters:

```glsl
float multiLayerSpiro(vec2 p, float t) {
    float field = 0.0;
    
    // Layer 1: Primary shape
    field += spirograph(p, 5.0, 1.0, 1.5, t);
    
    // Layer 2: Secondary detail
    field += spirograph(p * 1.5, 3.0, 1.0, 0.8, t * 1.3) * 0.5;
    
    // Layer 3: Fine detail
    field += spirograph(p * 2.0, 7.0, 2.0, 1.2, -t * 0.7) * 0.25;
    
    return field;
}
```

#### Epitrochoid-to-Hypotrochoid Transition
```glsl
float blendedTrochoid(vec2 p, float t) {
    float blend = sin(t) * 0.5 + 0.5;  // 0 to 1
    
    float R = 6.0;
    float r = 1.0;
    float d = 2.0;
    
    // Epitrochoid (positive blend)
    float epi = epitrochoid(p, R, r, d);
    
    // Hypotrochoid (negative blend)
    float hypo = hypotrochoid(p, R, r, d);
    
    return mix(hypo, epi, blend);
}
```

### GPU Implementation

#### 2D Spirograph SDF
```glsl
#version 330 core

uniform float u_time;
uniform vec2 u_resolution;

out vec4 fragColor;

const float PI = 3.14159265359;

// Epitrochoid distance approximation
float epitrochoidSDF(vec2 p, float R, float r, float d, float rotation) {
    // Convert to polar
    float pr = length(p);
    float pt = atan(p.y, p.x) - rotation;
    
    // Spirograph parameters
    float k = (R + r) / r;
    float baseR = (R + r);
    
    // Find closest point on curve (approximation)
    float minDist = 1e10;
    const int SAMPLES = 100;
    
    for(int i = 0; i < SAMPLES; i++) {
        float theta = float(i) / float(SAMPLES) * 2.0 * PI * r;
        
        float x = baseR * cos(theta) - d * cos(k * theta);
        float y = baseR * sin(theta) - d * sin(k * theta);
        
        vec2 spiroPoint = vec2(x, y) * 0.1;  // Scale factor
        float dist = length(p - spiroPoint);
        minDist = min(minDist, dist);
    }
    
    return minDist;
}

// Optimized analytical approximation
float spirographField(vec2 p, float R, float r, float d) {
    float angle = atan(p.y, p.x);
    float radius = length(p);
    
    float k = R / r;
    float g = gcd(int(R), int(r));
    float numPetals = R / g;
    
    // Approximate radius at current angle
    float petalAngle = angle * numPetals;
    float spiroRadius = (R - r) + d * cos(petalAngle);
    spiroRadius *= 0.15;  // Scale to normalized space
    
    return radius - spiroRadius;
}

// Helper function (approximation for GLSL)
float gcd_approx(float a, float b) {
    // Use continuous approximation for GPU
    return min(a, b) * (1.0 - abs(a - b) / max(a, b) * 0.5);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    
    // Animated parameters
    float R = 7.0 + sin(u_time * 0.5) * 2.0;
    float r = 2.0 + cos(u_time * 0.3) * 0.5;
    float d = 2.5 + sin(u_time * 0.7) * 1.0;
    
    float dist = epitrochoidSDF(uv * 3.0, R, r, d, u_time * 0.2);
    
    // Create blob with smooth falloff
    float blob = smoothstep(0.1, 0.0, dist);
    
    // Color based on distance from center
    vec3 color = vec3(0.3, 0.6, 0.9);
    color = mix(color, vec3(0.9, 0.4, 0.3), sin(dist * 20.0) * 0.5 + 0.5);
    
    fragColor = vec4(color * blob, blob);
}
```

#### 3D Rotational Spirograph
```glsl
// Create 3D blob by rotating spirograph around axis
float spirograph3D(vec3 p, float t) {
    // Radial symmetry: project to 2D plane
    float r_xy = length(p.xy);
    float z_factor = 1.0 - abs(p.z) * 0.5;  // Taper at poles
    
    vec2 spiro2D = vec2(r_xy, p.z);
    
    float R = 5.0;
    float r = 1.0 + sin(t) * 0.3;
    float d = 2.0;
    
    float k = (R - r) / r;
    float theta = atan(p.y, p.x) * 3.0;  // Multiple twists
    
    float spiroR = (R - r) - d * cos(theta * k + t);
    spiroR *= z_factor * 0.1;
    
    return r_xy - spiroR;
}
```

### Parameter Ranges

| Parameter | Range | Effect |
|-----------|-------|--------|
| `R` (fixed radius) | 3.0 - 20.0 | Overall size of pattern |
| `r` (rolling radius) | 0.5 - R-0.5 | Controls number of lobes |
| `d` (pen distance) | 0.0 - r×2 | Shape complexity (0=circle, >r=loops) |
| `θ` (parameter) | 0 - 2π×LCM | Curve sampling range |
| Rotation speed | -5.0 - 5.0 | Animation direction and speed |

**Key Ratios**:
- `R/r` = integer → closed curve with `R/r` lobes
- `R/r` = rational → closed curve, complexity depends on denominator
- `R/r` = irrational → space-filling pattern

### Use Cases
- **Decorative Graphics**: Mandala patterns, ornamental designs
- **Geometric Art**: Algorithmic artwork, procedural logos
- **Mechanical Visualizations**: Gear systems, orbital mechanics
- **Floral Patterns**: Flower petal arrangements, organic symmetry
- **Architectural Elements**: Domes, decorative tiling patterns

---

## 13. Subsurface Scattering

### Overview
Subsurface Scattering (SSS) simulates the transport of light within translucent materials, creating volumetric blob effects where light penetrates the surface, scatters internally, and exits at different points. This creates the characteristic "glow" and color bleeding seen in materials like wax, skin, marble, and liquids.

### Mathematical Foundation

#### Diffusion Theory
The light transport within a scattering medium follows the diffusion equation:

```
∂L/∂t = D · ∇²L - μₐ · L + Q
```

Where:
- `D` - Diffusion coefficient
- `μₐ` - Absorption coefficient
- `Q` - Source term
- `L` - Radiance

#### Dipole Approximation
Jensen et al.'s dipole model approximates the scattering using two virtual point sources:

```
R(d) = (zr / (4πD)) · (e^(-σₜᵣ·d₁)/d₁ - e^(-σₜᵣ·d₂)/d₂)
```

Where:
- `zr` - Effective transport length
- `σₜᵣ` - Effective transport extinction coefficient
- `d₁, d₂` - Distances to real and virtual light sources

#### Diffusion Profile
The radial scattering function (diffusion profile):

```
R(r) = Σᵢ wᵢ · (e^(-r/dᵢ) + e^(-r/(3·dᵢ))) / (8π·dᵢ·r)
```

Where `wᵢ` are weights and `dᵢ` are diffusion distances for each Gaussian lobe.

#### Simplified Gaussian Approximation
For real-time applications:

```
R(r) = Σᵢ (wᵢ / (2π·vᵢ)) · e^(-r²/(2·vᵢ))
```

Where `vᵢ` controls the variance (scatter distance) of each Gaussian.

### Morphing Techniques

#### Material Property Morphing
Transition between different scattering materials:

```glsl
vec4 morphSSS(vec3 p, float t) {
    // Material A: Wax (high scatter, warm)
    vec3 scatterA = vec3(0.8, 0.6, 0.4);
    float distA = 2.0;
    
    // Material B: Ice (low scatter, cool)
    vec3 scatterB = vec3(0.4, 0.7, 0.9);
    float distB = 0.5;
    
    float blend = sin(t) * 0.5 + 0.5;
    
    vec3 scatterColor = mix(scatterA, scatterB, blend);
    float scatterDist = mix(distA, distB, blend);
    
    return computeSSS(p, scatterColor, scatterDist);
}
```

#### Thickness-Based Morphing
```glsl
float thicknessMorphing(vec3 p, float baseThickness, float t) {
    // Vary thickness over time/space
    float thickness = baseThickness;
    thickness += sin(p.x * 2.0 + t) * 0.3;
    thickness += cos(p.y * 3.0 - t * 0.5) * 0.2;
    thickness *= 1.0 + sin(t * 0.3) * 0.2;
    
    // SSS strength inversely proportional to thickness
    return 1.0 / (1.0 + thickness * 0.5);
}
```

#### Gaussian Kernel Morphing
Animate between different diffusion profiles:

```glsl
vec3 evaluateDiffusionProfile(float r, float t) {
    // Time-varying kernel parameters
    float weights[3];
    float variances[3];
    
    weights[0] = 0.3 + sin(t) * 0.1;
    weights[1] = 0.5;
    weights[2] = 0.2 - sin(t) * 0.1;
    
    variances[0] = 0.5 + cos(t * 0.7) * 0.2;
    variances[1] = 2.0;
    variances[2] = 8.0 + sin(t * 0.5) * 2.0;
    
    vec3 result = vec3(0.0);
    for(int i = 0; i < 3; i++) {
        result += weights[i] * exp(-r * r / (2.0 * variances[i]));
    }
    
    return result;
}
```

### GPU Implementation

#### Texture-Space Diffusion
```glsl
#version 430 core

// First pass: Render irradiance to texture
layout(location = 0) out vec4 irradianceMap;

in vec2 v_texCoord;
in vec3 v_normal;
in vec3 v_worldPos;

uniform sampler2D albedoMap;
uniform sampler2D normalMap;
uniform vec3 lightPos;
uniform vec3 lightColor;

void main() {
    vec3 albedo = texture(albedoMap, v_texCoord).rgb;
    vec3 normal = normalize(v_normal);
    vec3 lightDir = normalize(lightPos - v_worldPos);
    
    // Compute irradiance
    float NdotL = max(dot(normal, lightDir), 0.0);
    vec3 irradiance = albedo * lightColor * NdotL;
    
    // Store depth for thickness estimation
    float depth = length(v_worldPos - cameraPos);
    
    irradianceMap = vec4(irradiance, depth);
}
```

#### Separable Gaussian Blur (for diffusion)
```glsl
// Horizontal blur pass
layout(rgba32f, binding = 0) uniform image2D irradianceTex;
uniform float u_scatterDistances[6];
uniform float u_scatterWeights[6];

vec3 separableDiffusion(vec2 uv, vec2 dir, float width) {
    vec3 result = vec3(0.0);
    float totalWeight = 0.0;
    
    // Sample along blur direction
    for(int i = -SAMPLES; i <= SAMPLES; i++) {
        float offset = float(i) / float(SAMPLES);
        vec2 sampleUV = uv + dir * offset * width;
        
        // Gaussian weight
        float w = exp(-offset * offset * 2.0);
        
        vec4 sampleVal = imageLoad(irradianceTex, ivec2(sampleUV * textureSize));
        result += sampleVal.rgb * w;
        totalWeight += w;
    }
    
    return result / totalWeight;
}
```

#### Screen-Space SSS
```glsl
#version 330 core

uniform sampler2D colorTexture;
uniform sampler2D depthTexture;
uniform sampler2D normalTexture;
uniform vec2 screenSize;
uniform vec3 kernel[KERNEL_SIZE];
uniform float sssWidth;

in vec2 v_texCoord;
out vec4 fragColor;

vec3 screenSpaceSSS(vec2 uv, vec3 worldPos, vec3 normal) {
    vec3 originalColor = texture(colorTexture, uv).rgb;
    vec3 blurredColor = vec3(0.0);
    
    float depth = texture(depthTexture, uv).r;
    vec2 pixelSize = 1.0 / screenSize;
    
    // Project SSS width to screen space
    float scale = sssWidth / depth;
    
    for(int i = 0; i < KERNEL_SIZE; i++) {
        vec2 offset = kernel[i].xy * scale * pixelSize;
        vec2 sampleUV = uv + offset;
        
        // Sample at offset position
        vec3 sampleColor = texture(colorTexture, sampleUV).rgb;
        float sampleDepth = texture(depthTexture, sampleUV).r;
        vec3 sampleNormal = texture(normalTexture, sampleUV).xyz * 2.0 - 1.0;
        
        // Geometry-aware weighting
        float depthDiff = abs(sampleDepth - depth);
        float normalDiff = max(dot(sampleNormal, normal), 0.0);
        
        float weight = kernel[i].z;
        weight *= exp(-depthDiff * 100.0);  // Depth falloff
        weight *= normalDiff;                // Normal consistency
        
        blurredColor += sampleColor * weight;
    }
    
    // Combine with original based on subsurface amount
    float subsurfaceMask = 0.5;  // From material
    return mix(originalColor, blurredColor, subsurfaceMask);
}

void main() {
    vec3 worldPos = ...;  // Reconstructed from depth
    vec3 normal = texture(normalTexture, v_texCoord).xyz * 2.0 - 1.0;
    
    vec3 sssColor = screenSpaceSSS(v_texCoord, worldPos, normal);
    
    fragColor = vec4(sssColor, 1.0);
}
```

#### Volumetric Blob SSS
```glsl
// For implicit volumetric blobs
float volumetricSSS(vec3 p, vec3 viewDir, vec3 lightDir) {
    float density = blobDensity(p);
    
    // March through volume
    float stepSize = 0.1;
    vec3 step = -lightDir * stepSize;  // Towards light
    
    vec3 currentP = p;
    float inScatter = 0.0;
    float transmittance = 1.0;
    
    for(int i = 0; i < 16; i++) {
        currentP += step;
        float d = blobDensity(currentP);
        
        // Beer-Lambert law
        transmittance *= exp(-d * stepSize);
        
        // Accumulate scattered light
        inScatter += d * transmittance * phaseFunction(viewDir, lightDir) * stepSize;
    }
    
    return inScatter;
}

float phaseFunction(vec3 viewDir, vec3 lightDir) {
    // Henyey-Greenstein phase function
    float g = 0.3;  // Anisotropy
    float cosTheta = dot(viewDir, lightDir);
    return (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cosTheta, 1.5);
}
```

### Parameter Ranges

| Parameter | Range | Physical Meaning |
|-----------|-------|------------------|
| `σₛ` (scattering) | 0.1 - 100.0 mm⁻¹ | Probability of scattering event |
| `σₐ` (absorption) | 0.001 - 10.0 mm⁻¹ | Probability of absorption |
| `g` (anisotropy) | -0.9 - 0.9 | Forward/backward scattering tendency |
| `η` (IOR) | 1.0 - 2.5 | Refractive index |
| `d` (diffusion distance) | 0.1 - 10.0 mm | Average scatter distance |
| Gaussian lobes | 1 - 6 | Approximation quality |

**Common Material Values**:
- Skin: `σₛ ≈ 10-30`, `σₐ ≈ 0.1-0.5`, `d ≈ 2-5mm`
- Wax: `σₛ ≈ 5-15`, `σₐ ≈ 0.01-0.1`, `d ≈ 5-10mm`
- Marble: `σₛ ≈ 2-8`, `σₐ ≈ 0.05-0.3`, `d ≈ 3-8mm`

### Use Cases
- **Character Rendering**: Human/animal skin, eyes
- **Material Simulation**: Wax, jade, marble, milk
- **Medical Visualization**: Tissue rendering, anatomical models
- **Product Design**: Candle visualization, cosmetic rendering
- **Artistic Effects**: Ethereal glows, translucency effects

---

## 14. Convolution Surfaces

### Overview
Convolution surfaces generate smooth 3D shapes by convolving a skeleton (geometric primitives like points, lines, or curves) with a kernel function. This creates implicit surfaces that naturally blend at intersections, making them ideal for modeling organic, blob-like forms with controllable smoothness.

### Mathematical Foundation

#### Basic Definition
A convolution surface is defined as an isosurface of a scalar field:

```
F(p) = (S ∗ K)(p) = ∫ₛ K(p - q) dq = T
```

Where:
- `S` - Skeleton (supporting geometry)
- `K` - Kernel function
- `T` - Isovalue threshold
- `p` - Point in space

#### Kernel Functions

**Cauchy Kernel** (most common):
```
K(r) = 1 / (1 + (s·r)²)²
```
Where `s` controls blobbiness (inverse of radius).

**Gaussian Kernel**:
```
K(r) = e^(-s·r²)
```

**Inverse Power Kernel**:
```
K(r) = 1 / rⁿ  for n ≥ 2
```

**Polynomial Kernel** (compact support):
```
K(r) = (1 - r²)³  for r ≤ 1
       0           for r > 1
```

#### Line Segment Convolution
For a line segment from `p₁` to `p₂`, the field at point `p`:

```
F(p) = ∫₀¹ K(|p - (p₁ + t·(p₂-p₁))|) · |p₂-p₁| dt
```

With the Cauchy kernel, this has a closed-form solution:

```
F(p) = (atan((t + b)/(a·√(a² + b² - c²))) / √(a² + b² - c²)) |₀¹
```

Where `a, b, c` are coefficients derived from the line segment geometry.

#### Polygonal Skeleton
For a triangle with vertices `v₁, v₂, v₃`:

```
F(p) = Σᵢ₌₁³ wᵢ · ∫∫ₜ K(|p - (vᵢ + u·eᵢⱼ + v·eᵢₖ)|) dA
```

Where `wᵢ` are weights and `eᵢⱼ` are edge vectors.

### Morphing Techniques

#### Skeleton Animation
```glsl
float animatedConvolution(vec3 p, float t) {
    float field = 0.0;
    
    // Animated line segments
    for(int i = 0; i < NUM_SEGMENTS; i++) {
        float fi = float(i);
        
        // Animated endpoints
        vec3 p1 = vec3(
            sin(t + fi * 0.5) * 2.0,
            cos(t * 0.7 + fi * 0.3) * 1.5,
            sin(t * 0.3 + fi) * 1.0
        );
        
        vec3 p2 = vec3(
            sin(t + fi * 0.5 + 1.0) * 2.5,
            cos(t * 0.7 + fi * 0.3 + 1.0) * 2.0,
            sin(t * 0.3 + fi + 1.0) * 1.5
        );
        
        field += lineSegmentConvolution(p, p1, p2);
    }
    
    return field;
}
```

#### Kernel Parameter Morphing
```glsl
float morphingKernel(vec3 p, vec3 p1, vec3 p2, float t) {
    // Morph between sharp and smooth
    float blobbiness = 1.0 + sin(t) * 0.5;  // 0.5 to 1.5
    
    vec3 closest = closestPointOnSegment(p, p1, p2);
    float r = length(p - closest);
    
    // Cauchy kernel with animated blobbiness
    return 1.0 / pow(1.0 + (blobbiness * r) * (blobbiness * r), 2.0);
}
```

#### Topology Change Morphing
```glsl
float topologyMorph(vec3 p, float t) {
    float blend = smoothstep(0.0, 1.0, sin(t) * 0.5 + 0.5);
    
    // Configuration A: Separate blobs
    float fieldA = 0.0;
    fieldA += pointConvolution(p, vec3(-1.5, 0.0, 0.0));
    fieldA += pointConvolution(p, vec3(1.5, 0.0, 0.0));
    
    // Configuration B: Connected (via line segment)
    float fieldB = lineSegmentConvolution(
        p, 
        vec3(-1.5, 0.0, 0.0),
        vec3(1.5, 0.0, 0.0)
    );
    
    return mix(fieldA, fieldB, blend);
}
```

### GPU Implementation

#### Point Skeleton Convolution
```glsl
#version 430 core

uniform vec3 u_skeletonPoints[MAX_POINTS];
uniform float u_weights[MAX_POINTS];
uniform float u_blobbiness;
uniform int u_numPoints;

// Cauchy kernel
float cauchyKernel(float r, float s) {
    float sr = s * r;
    return 1.0 / (1.0 + sr * sr);
}

// Gaussian kernel
float gaussianKernel(float r, float s) {
    return exp(-s * r * r);
}

// Point-based convolution surface
float pointConvolution(vec3 p, vec3 center, float weight, float s) {
    float r = length(p - center);
    return weight * cauchyKernel(r, s);
}

float evaluateConvolutionSurface(vec3 p) {
    float field = 0.0;
    
    for(int i = 0; i < u_numPoints; i++) {
        field += pointConvolution(p, u_skeletonPoints[i], u_weights[i], u_blobbiness);
    }
    
    return field;
}

// Ray marching for rendering
vec4 rayMarchConvolution(vec3 ro, vec3 rd) {
    float t = 0.0;
    const float T_THRESHOLD = 0.5;
    const float T_MIN = 0.5;
    const int MAX_STEPS = 100;
    
    for(int i = 0; i < MAX_STEPS; i++) {
        vec3 p = ro + rd * t;
        float field = evaluateConvolutionSurface(p);
        
        // Check if we've hit the isosurface
        if(field > T_THRESHOLD && t > T_MIN) {
            // Refine intersection
            float prevT = t - 0.1;
            vec3 prevP = ro + rd * prevT;
            float prevField = evaluateConvolutionSurface(prevP);
            
            float alpha = (T_THRESHOLD - prevField) / (field - prevField);
            t = prevT + alpha * 0.1;
            
            vec3 hitP = ro + rd * t;
            vec3 normal = computeGradient(hitP);
            
            return shadeSurface(hitP, normal);
        }
        
        // Adaptive step size based on field value
        float stepSize = max(0.01, abs(field - T_THRESHOLD) * 0.1);
        t += stepSize;
        
        if(t > 50.0) break;
    }
    
    return vec4(0.0);  // Miss
}

vec3 computeGradient(vec3 p) {
    float eps = 0.001;
    vec3 grad;
    grad.x = evaluateConvolutionSurface(p + vec3(eps, 0.0, 0.0)) - 
             evaluateConvolutionSurface(p - vec3(eps, 0.0, 0.0));
    grad.y = evaluateConvolutionSurface(p + vec3(0.0, eps, 0.0)) - 
             evaluateConvolutionSurface(p - vec3(0.0, eps, 0.0));
    grad.z = evaluateConvolutionSurface(p + vec3(0.0, 0.0, eps)) - 
             evaluateConvolutionSurface(p - vec3(0.0, 0.0, eps));
    return normalize(grad);
}
```

#### Line Segment Convolution
```glsl
// Analytical line segment convolution with Cauchy kernel
float lineSegmentConvolution(vec3 p, vec3 a, vec3 b, float weight, float s) {
    vec3 ab = b - a;
    vec3 ap = p - a;
    
    float abLen2 = dot(ab, ab);
    float t = clamp(dot(ap, ab) / abLen2, 0.0, 1.0);
    vec3 closest = a + ab * t;
    
    float r2 = dot(p - closest, p - closest);
    
    // For true line convolution (not just point sampling)
    // We use an approximation combining:
    // 1. Distance to line segment
    // 2. Segment length influence
    
    float lenFactor = sqrt(abLen2) * 0.1;  // Length contribution
    float adjustedR = sqrt(r2) + lenFactor * t * (1.0 - t);
    
    return weight * cauchyKernel(adjustedR, s);
}

// Alternative: Numerical integration for accuracy
float lineSegmentConvolutionNumeric(vec3 p, vec3 a, vec3 b, float weight, float s) {
    float field = 0.0;
    const int SAMPLES = 8;
    
    for(int i = 0; i < SAMPLES; i++) {
        float t = float(i) / float(SAMPLES - 1);
        vec3 samplePoint = mix(a, b, t);
        float r = length(p - samplePoint);
        field += cauchyKernel(r, s);
    }
    
    return weight * field / float(SAMPLES) * length(b - a);
}
```

#### Compute Shader Surface Extraction
```glsl
#version 430 core

layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;
layout(rgba32f, binding = 0) uniform image3D volumeField;

uniform vec3 u_skeletonPoints[MAX_POINTS];
uniform int u_numPoints;
uniform float u_blobbiness;
uniform vec3 u_gridMin;
uniform vec3 u_gridMax;
uniform ivec3 u_gridResolution;

void main() {
    ivec3 idx = ivec3(gl_GlobalInvocationID);
    
    if(any(greaterThanEqual(idx, u_gridResolution))) return;
    
    // Compute world position
    vec3 t = vec3(idx) / vec3(u_gridResolution - 1);
    vec3 p = mix(u_gridMin, u_gridMax, t);
    
    // Evaluate convolution field
    float field = 0.0;
    for(int i = 0; i < u_numPoints; i++) {
        float r = length(p - u_skeletonPoints[i]);
        field += 1.0 / (1.0 + (u_blobbiness * r) * (u_blobbiness * r));
    }
    
    imageStore(volumeField, idx, vec4(field, 0.0, 0.0, 1.0));
}
```

### Parameter Ranges

| Parameter | Range | Effect |
|-----------|-------|--------|
| `s` (blobbiness) | 0.1 - 10.0 | Inverse radius, higher = tighter blobs |
| `T` (threshold) | 0.1 - 2.0 | Surface isovalue |
| `w` (weight) | 0.1 - 5.0 | Skeleton point influence |
| Kernel type | - | Cauchy (smooth), Gaussian (fast falloff), Poly (compact) |
| Samples (numerical) | 4 - 32 | Integration quality |

**Skeleton Types**:
- Points: Spherical blobs, easiest to compute
- Line segments: Cylindrical/tubular shapes
- Curves: Organic branching structures
- Polygons: Filled surfaces with thickness

### Use Cases
- **Character Modeling**: Organic body parts, muscles
- **Botanical Simulation**: Trees, vines, branching structures
- **Molecular Visualization**: Atom bonds, molecular surfaces
- **Sketch-Based Modeling**: Converting 2D sketches to 3D
- **Fluid/Gas Simulation**: Smoke, clouds, nebulae

---

## 15. Implicit Sphere Tracing

### Overview
Sphere tracing is a geometric ray marching algorithm for rendering implicit surfaces, particularly those defined by Signed Distance Functions (SDFs). It provides guaranteed convergence and efficient rendering of complex blob shapes with precise control over surface properties.

### Mathematical Foundation

#### Sphere Tracing Algorithm
Given a ray `r(t) = o + t·d` and an SDF `f(p)`:

```
t = 0
for i = 0 to MAX_STEPS:
    p = o + t·d
    d = f(p)
    if d < ε: return hit(p)
    t += d
    if t > MAX_DIST: return miss
```

The key property: `|f(p)|` gives the minimum distance to the surface, so steps are guaranteed not to overshoot.

#### Signed Distance Functions
Basic primitive SDFs:

**Sphere**:
```
f(p) = |p - c| - r
```

**Box**:
```
q = |p - c| - b
f(p) = |max(q, 0)| + min(max(q.x, max(q.y, q.z)), 0)
```

**Torus**:
```
q = vec2(|p.xz| - R, p.y)
f(p) = |q| - r
```

#### Blobby SDF Operations

**Smooth Union** (blending):
```
smin(a, b, k) = -ln(e^(-k·a) + e^(-k·b)) / k
```

Or polynomial smooth min:
```
smin(a, b, k) = min(a, b) - h(a, b, k)³ / (6·k²)
where h = max(k - |a - b|, 0)
```

**Displacement** (for blob detail):
```
f_displaced(p) = f_base(p) + noise(p)·amplitude
```

**Domain Repetition**:
```
q = mod(p, c) - 0.5·c
f_repeated(p) = f_base(q)
```

### Morphing Techniques

#### SDF Morphing
```glsl
float morphSDF(vec3 p, float t) {
    float d1 = sdSphere(p - vec3(sin(t), 0.0, 0.0), 1.0);
    float d2 = sdBox(p - vec3(-sin(t), 0.0, 0.0), vec3(0.8));
    
    float blend = sin(t * 0.5) * 0.5 + 0.5;
    return mix(d1, d2, blend);
}
```

#### Animated Blob Field
```glsl
float animatedBlobField(vec3 p, float time) {
    float field = 1000.0;
    
    // Multiple moving blobs
    for(int i = 0; i < NUM_BLOBS; i++) {
        float fi = float(i);
        
        // Animated blob center
        vec3 center = vec3(
            sin(time * 0.5 + fi * 1.5) * 2.0,
            cos(time * 0.3 + fi * 2.1) * 1.5,
            sin(time * 0.4 + fi) * 1.8
        );
        
        // Animated radius
        float radius = 0.5 + sin(time + fi) * 0.2;
        
        float blob = length(p - center) - radius;
        
        // Smooth blend all blobs
        field = smin(field, blob, 0.5);
    }
    
    return field;
}
```

#### Noise-Displaced Blobs
```glsl
float displacedBlob(vec3 p, float t) {
    float base = sdSphere(p, 1.0);
    
    // Layered noise displacement
    float displacement = 0.0;
    float amp = 0.2;
    float freq = 2.0;
    
    for(int i = 0; i < 4; i++) {
        displacement += sin(p.x * freq + t) * 
                       cos(p.y * freq - t * 0.5) * 
                       sin(p.z * freq * 0.7) * amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    
    return base + displacement;
}
```

### GPU Implementation

#### Basic Sphere Tracer
```glsl
#version 330 core

uniform vec2 u_resolution;
uniform float u_time;
uniform vec3 u_camPos;
uniform mat3 u_camMatrix;

out vec4 fragColor;

const float MAX_DIST = 100.0;
const float EPSILON = 0.001;
const int MAX_STEPS = 100;

// SDF Primitives
float sdSphere(vec3 p, float r) {
    return length(p) - r;
}

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdTorus(vec3 p, vec2 t) {
    vec2 q = vec2(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

// Smooth operations
float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * h * k * (1.0 / 6.0);
}

float smax(float a, float b, float k) {
    return -smin(-a, -b, k);
}

// Scene SDF
float map(vec3 p) {
    float t = u_time;
    
    // Animated blob shape
    float d1 = sdSphere(p - vec3(sin(t), cos(t * 0.7), 0.0), 0.8);
    float d2 = sdSphere(p - vec3(cos(t * 0.8), sin(t), 0.0), 0.6);
    float d3 = sdSphere(p - vec3(0.0, sin(t * 0.5), cos(t * 0.6)), 0.7);
    
    // Smooth blend
    float blob = smin(smin(d1, d2, 0.5), d3, 0.4);
    
    // Add surface detail
    float detail = sin(p.x * 10.0) * sin(p.y * 10.0) * sin(p.z * 10.0) * 0.02;
    
    return blob + detail;
}

// Compute normal via gradient
vec3 calcNormal(vec3 p) {
    vec2 e = vec2(EPSILON, 0.0);
    return normalize(vec3(
        map(p + e.xyy) - map(p - e.xyy),
        map(p + e.yxy) - map(p - e.yxy),
        map(p + e.yyx) - map(p - e.yyx)
    ));
}

// Sphere tracing
float trace(vec3 ro, vec3 rd) {
    float t = 0.0;
    
    for(int i = 0; i < MAX_STEPS; i++) {
        vec3 p = ro + rd * t;
        float d = map(p);
        
        if(d < EPSILON) return t;
        if(t > MAX_DIST) break;
        
        t += d;
    }
    
    return -1.0;
}

// Soft shadows
float calcSoftShadow(vec3 ro, vec3 rd, float mint, float maxt, float k) {
    float res = 1.0;
    float ph = 1e20;
    float t = mint;
    
    for(int i = 0; i < 32; i++) {
        float h = map(ro + rd * t);
        
        if(h < EPSILON) return 0.0;
        
        float y = h * h / (2.0 * ph);
        float d = sqrt(h * h - y * y);
        res = min(res, k * d / max(0.0, t - y));
        ph = h;
        t += h;
        
        if(t > maxt) break;
    }
    
    return res;
}

// Ambient occlusion
float calcAO(vec3 p, vec3 n) {
    float occ = 0.0;
    float sca = 1.0;
    
    for(int i = 0; i < 5; i++) {
        float h = 0.01 + 0.12 * float(i) / 4.0;
        float d = map(p + h * n);
        occ += (h - d) * sca;
        sca *= 0.95;
        if(occ > 0.35) break;
    }
    
    return clamp(1.0 - 3.0 * occ, 0.0, 1.0);
}

void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_resolution) / u_resolution.y;
    
    // Camera setup
    vec3 ro = u_camPos;
    vec3 rd = u_camMatrix * normalize(vec3(uv, 1.0));
    
    // Trace
    float t = trace(ro, rd);
    
    vec3 color = vec3(0.0);
    
    if(t > 0.0) {
        vec3 p = ro + rd * t;
        vec3 n = calcNormal(p);
        
        // Lighting
        vec3 lightDir = normalize(vec3(1.0, 2.0, 1.0));
        vec3 lightColor = vec3(1.0, 0.95, 0.8);
        
        float diff = max(dot(n, lightDir), 0.0);
        vec3 halfVec = normalize(lightDir - rd);
        float spec = pow(max(dot(n, halfVec), 0.0), 32.0);
        
        // Shadow and AO
        float shadow = calcSoftShadow(p + n * 0.01, lightDir, 0.01, 10.0, 8.0);
        float ao = calcAO(p, n);
        
        // Material
        vec3 baseColor = vec3(0.4, 0.6, 0.9);
        
        color = baseColor * (diff * shadow * 0.8 + 0.2) * ao;
        color += vec3(1.0) * spec * shadow;
        
        // Fog
        float fog = exp(-t * 0.05);
        color = mix(vec3(0.1, 0.15, 0.2), color, fog);
    } else {
        // Background
        color = vec3(0.1, 0.15, 0.2) * (1.0 - length(uv) * 0.5);
    }
    
    fragColor = vec4(color, 1.0);
}
```

#### Advanced SDF Blob System
```glsl
// Modular SDF blob system with multiple primitives

struct BlobParams {
    vec3 position;
    float radius;
    vec3 color;
    float smoothness;
    float displacement;
};

uniform BlobParams u_blobs[MAX_BLOBS];
uniform int u_numBlobs;
uniform float u_time;

// Advanced smooth minimum with color blending support
vec4 sminColor(vec4 a, vec4 b, float k) {
    float h = max(k - abs(a.w - b.w), 0.0) / k;
    float m = h * h * 0.5;
    float s = m * h * k * (1.0 / 3.0);
    
    float da = a.w - m;
    float db = b.w - m;
    
    if(da < db) {
        return vec4(a.rgb, da);
    } else {
        return vec4(b.rgb, db);
    }
}

// Displacement functions
float sinDisplace(vec3 p, float freq, float amp) {
    return sin(p.x * freq) * sin(p.y * freq) * sin(p.z * freq) * amp;
}

float noiseDisplace(vec3 p, float amp) {
    // Simple value noise approximation
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    
    float n = mix(
        mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
            mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
            mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z
    );
    
    return n * amp;
}

// Scene evaluation with material data
vec4 mapWithMaterial(vec3 p) {
    vec4 result = vec4(vec3(0.0), 1000.0);
    
    for(int i = 0; i < u_numBlobs; i++) {
        // Animated position
        vec3 pos = u_blobs[i].position;
        pos.x += sin(u_time * 0.5 + float(i)) * 0.3;
        pos.y += cos(u_time * 0.3 + float(i) * 1.5) * 0.2;
        
        // Base SDF
        float d = length(p - pos) - u_blobs[i].radius;
        
        // Add displacement
        d += sinDisplace(p, 5.0, u_blobs[i].displacement);
        
        // Combine with smooth minimum
        vec4 blob = vec4(u_blobs[i].color, d);
        result = sminColor(result, blob, u_blobs[i].smoothness);
    }
    
    return result;
}

// Optimized sphere tracing for blobs
float traceBlobs(vec3 ro, vec3 rd, out vec3 hitColor) {
    float t = 0.0;
    vec4 result;
    
    for(int i = 0; i < 128; i++) {
        vec3 p = ro + rd * t;
        result = mapWithMaterial(p);
        
        if(result.w < 0.001) {
            hitColor = result.rgb;
            return t;
        }
        
        t += result.w;
        if(t > 50.0) break;
    }
    
    return -1.0;
}
```

### Parameter Ranges

| Parameter | Range | Effect |
|-----------|-------|--------|
| `ε` (epsilon) | 0.0001 - 0.01 | Surface hit precision |
| MAX_STEPS | 64 - 256 | Quality vs performance tradeoff |
| `k` (blend factor) | 0.1 - 2.0 | Smoothness of blob unions |
| MAX_DIST | 10.0 - 200.0 | Maximum render distance |
| Displacement amp | 0.0 - 0.5 | Surface detail amount |
| Noise frequency | 1.0 - 50.0 | Detail frequency |

**Optimization Tips**:
- Use bounding spheres for early-out
- Implement level-of-detail for distant objects
- Use analytical gradients when possible
- Consider temporal reprojection for noise

### Use Cases
- **Procedural Modeling**: Infinite detail without memory constraints
- **VFX**: Clouds, explosions, fluid simulations
- **Demoscene**: Compact, mathematically-defined 3D scenes
- **Real-time Rendering**: Games with dynamic blob environments
- **Scientific Visualization**: Implicit mathematical surfaces

---

## Summary Comparison

| Method | Complexity | Performance | Organic Quality | Control |
|--------|------------|-------------|-----------------|---------|
| Sine Wave Interference | Medium | Fast | Very High | Medium |
| Spirograph | Low | Very Fast | Medium | High |
| Subsurface Scattering | High | Slow | Very High | Medium |
| Convolution Surfaces | Medium | Medium | High | High |
| Implicit Sphere Tracing | High | Medium | High | Very High |

## References

1. Hart, J. C. (1996). Sphere tracing: A geometric method for the antialiased ray tracing of implicit surfaces. The Visual Computer, 12(10), 527-545.

2. Jensen, H. W., Marschner, S. R., Levoy, M., & Hanrahan, P. (2001). A practical model for subsurface light transport. SIGGRAPH 2001.

3. Bloomenthal, J., & Shoemake, K. (1991). Convolution surfaces. SIGGRAPH 1991.

4. Sherstyuk, A. (1999). Interactive shape design with convolution surfaces. Shape Modeling International.

5. Green, S. (2004). GPU Gems: Real-Time Approximations to Subsurface Scattering. NVIDIA.

6. Quilez, I. (2013). Modeling with Distance Functions. Inigo Quilez articles.

7. Cani, M. P., & Hornus, S. (2011). Convolution surfaces based on polygonal curve skeletons. Computers & Graphics.
