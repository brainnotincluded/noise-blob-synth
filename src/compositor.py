"""
Layer Compositor for noise-blob-synth.

Provides blend modes, vignette effects, and color grading.
"""

import torch
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class BlendMode:
    """Blend mode operations for layer compositing."""
    
    @staticmethod
    def add(base: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        """Additive blending: base + layer"""
        return base + layer
    
    @staticmethod
    def multiply(base: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        """Multiplicative blending: base * layer"""
        return base * layer
    
    @staticmethod
    def screen(base: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        """Screen blending: 1 - (1 - base) * (1 - layer)"""
        return 1.0 - (1.0 - base) * (1.0 - layer)
    
    @staticmethod
    def overlay(base: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        """Overlay blending: multiply for dark, screen for light"""
        mask = base < 0.5
        result = torch.zeros_like(base)
        result[mask] = 2.0 * base[mask] * layer[mask]
        result[~mask] = 1.0 - 2.0 * (1.0 - base[~mask]) * (1.0 - layer[~mask])
        return result
    
    @staticmethod
    def soft_light(base: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        """Soft light blending: gentler version of overlay"""
        mask = layer < 0.5
        result = torch.zeros_like(base)
        result[mask] = base[mask] - (1.0 - 2.0 * layer[mask]) * base[mask] * (1.0 - base[mask])
        result[~mask] = base[~mask] + (2.0 * layer[~mask] - 1.0) * (torch.sqrt(base[~mask]) - base[~mask])
        return result
    
    @staticmethod
    def alpha(base: torch.Tensor, layer: torch.Tensor, alpha_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Alpha blending: base * (1 - alpha) + layer * alpha"""
        if alpha_mask is None:
            # Assume layer has alpha in last channel or use layer as mask
            if layer.shape[-1] == 4:
                alpha_mask = layer[..., 3:4]
                layer_rgb = layer[..., :3]
            else:
                alpha_mask = layer.mean(dim=-1, keepdim=True)
                layer_rgb = layer
        else:
            layer_rgb = layer
        
        return base * (1.0 - alpha_mask) + layer_rgb * alpha_mask
    
    @classmethod
    def get_blend_fn(cls, mode: str):
        """Get blend function by name."""
        blend_fns = {
            'add': cls.add,
            'multiply': cls.multiply,
            'screen': cls.screen,
            'overlay': cls.overlay,
            'soft_light': cls.soft_light,
            'softlight': cls.soft_light,
            'alpha': cls.alpha,
        }
        mode = mode.lower().replace('_', '').replace('-', '')
        if mode not in blend_fns:
            raise ValueError(f"Unknown blend mode: {mode}. Available: {list(blend_fns.keys())}")
        return blend_fns[mode]


class VignetteEffect:
    """Vignette effect for darkening edges."""
    
    def __init__(self, intensity: float = 0.5, radius: float = 0.7, smoothness: float = 0.5):
        """
        Args:
            intensity: Vignette strength (0-1)
            radius: Radius of vignette-free area (0-1)
            smoothness: Edge softness (0-1)
        """
        self.intensity = intensity
        self.radius = radius
        self.smoothness = smoothness
        self._vignette_mask: Optional[torch.Tensor] = None
        self._cached_shape: Optional[Tuple[int, int]] = None
    
    def get_mask(self, height: int, width: int, device: str = 'cuda') -> torch.Tensor:
        """Generate or retrieve cached vignette mask."""
        if self._vignette_mask is not None and self._cached_shape == (height, width):
            return self._vignette_mask
        
        # Create normalized coordinate grid
        y = torch.linspace(-1, 1, height, device=device)
        x = torch.linspace(-1, 1, width, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Distance from center
        dist = torch.sqrt(xx**2 + yy**2)
        
        # Create vignette falloff
        inner = self.radius
        outer = self.radius + self.smoothness * (1 - self.radius)
        
        mask = torch.clamp((dist - inner) / (outer - inner + 1e-6), 0, 1)
        mask = 1.0 - mask * self.intensity
        
        self._vignette_mask = mask
        self._cached_shape = (height, width)
        
        return mask
    
    def apply(self, frame: torch.Tensor) -> torch.Tensor:
        """Apply vignette effect to frame."""
        h, w = frame.shape[-2], frame.shape[-1]
        mask = self.get_mask(h, w, frame.device)
        
        # Expand mask to match frame dimensions
        while mask.dim() < frame.dim():
            mask = mask.unsqueeze(0)
        
        return frame * mask


class ColorGrading:
    """Color grading operations."""
    
    @staticmethod
    def adjust_contrast(frame: torch.Tensor, contrast: float = 1.0) -> torch.Tensor:
        """
        Adjust contrast.
        
        Args:
            frame: Input frame tensor
            contrast: Contrast factor (1.0 = no change, <1 = reduce, >1 = increase)
        """
        if contrast == 1.0:
            return frame
        
        mean = frame.mean(dim=(-3, -2, -1), keepdim=True)
        return (frame - mean) * contrast + mean
    
    @staticmethod
    def adjust_saturation(frame: torch.Tensor, saturation: float = 1.0) -> torch.Tensor:
        """
        Adjust saturation.
        
        Args:
            frame: Input frame tensor
            saturation: Saturation factor (1.0 = no change, 0 = grayscale, >1 = boost)
        """
        if saturation == 1.0:
            return frame
        
        # Convert to grayscale using luminance weights
        gray = frame.mean(dim=-1, keepdim=True)
        return gray + (frame - gray) * saturation
    
    @staticmethod
    def adjust_brightness(frame: torch.Tensor, brightness: float = 0.0) -> torch.Tensor:
        """
        Adjust brightness.
        
        Args:
            frame: Input frame tensor
            brightness: Brightness offset (-1 to 1)
        """
        if brightness == 0.0:
            return frame
        
        return frame + brightness
    
    @staticmethod
    def apply_gamma(frame: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
        """
        Apply gamma correction.
        
        Args:
            frame: Input frame tensor
            gamma: Gamma value (1.0 = no change, <1 = brighten, >1 = darken)
        """
        if gamma == 1.0:
            return frame
        
        return torch.pow(torch.clamp(frame, 0, 1), 1.0 / gamma)
    
    @classmethod
    def apply_grading(
        cls,
        frame: torch.Tensor,
        contrast: float = 1.0,
        saturation: float = 1.0,
        brightness: float = 0.0,
        gamma: float = 1.0
    ) -> torch.Tensor:
        """Apply all color grading operations in sequence."""
        frame = cls.adjust_contrast(frame, contrast)
        frame = cls.adjust_saturation(frame, saturation)
        frame = cls.adjust_brightness(frame, brightness)
        frame = cls.apply_gamma(frame, gamma)
        return torch.clamp(frame, 0, 1)


class LayerCompositor:
    """Compositing engine for combining multiple layers."""
    
    def __init__(
        self,
        width: int,
        height: int,
        device: str = 'cuda',
        vignette_intensity: float = 0.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        brightness: float = 0.0,
        gamma: float = 1.0
    ):
        """
        Initialize compositor.
        
        Args:
            width: Output width
            height: Output height
            device: Device for computation
            vignette_intensity: Vignette strength (0-1)
            contrast: Contrast factor
            saturation: Saturation factor
            brightness: Brightness offset
            gamma: Gamma value
        """
        self.width = width
        self.height = height
        self.device = device
        
        self.vignette = VignetteEffect(intensity=vignette_intensity) if vignette_intensity > 0 else None
        self.contrast = contrast
        self.saturation = saturation
        self.brightness = brightness
        self.gamma = gamma
    
    def composite(
        self,
        base: torch.Tensor,
        layer: torch.Tensor,
        blend_mode: str = 'add',
        alpha_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Composite a layer onto base using specified blend mode.
        
        Args:
            base: Base frame (H, W, C) or (B, H, W, C)
            layer: Layer to composite (H, W, C) or (B, H, W, C)
            blend_mode: Blend mode name
            alpha_mask: Optional alpha mask for alpha blending
        """
        blend_fn = BlendMode.get_blend_fn(blend_mode)
        
        if blend_mode == 'alpha' and alpha_mask is not None:
            return blend_fn(base, layer, alpha_mask)
        
        return blend_fn(base, layer)
    
    def apply_post_effects(self, frame: torch.Tensor) -> torch.Tensor:
        """Apply post-processing effects (vignette, color grading)."""
        # Apply vignette
        if self.vignette is not None:
            frame = self.vignette.apply(frame)
        
        # Apply color grading
        frame = ColorGrading.apply_grading(
            frame,
            contrast=self.contrast,
            saturation=self.saturation,
            brightness=self.brightness,
            gamma=self.gamma
        )
        
        return frame
