"""
HFPM-CARM: High-Frequency Processing Module with Cross-Attention Refinement

This module provides two core components for frequency-based visual processing:

1. HFPM (High-Frequency Processing Module):
   - FFT-based frequency decomposition with learnable Gaussian filtering
   - Adaptively extracts high-frequency components from feature maps
   - Supports 2D, 3D, and 1D input formats

2. CARM (Cross-Attention Refinement Module):
   - Takes gated high-frequency features from HFPM
   - Refines features using channel reduction and spatial attention
   - Outputs enhanced features + spatial attention map
   
Architecture:
   Input → HFPM (FFT + Gaussian gating) → Fhf (gated high-freq) → CARM → Fenh (refined)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class HFPM2D(nn.Module):
    """
    High-Frequency Processing Module for 2D inputs [B, C, H, W].
    
    Uses FFT-based frequency decomposition with learnable Gaussian filtering
    to adaptively extract high-frequency components from feature maps.
    
    Args:
        num_channels: Number of input channels
        sigma: Gaussian kernel sigma for frequency masking
        residue: If True, adds residual connection (output = input + filtered)
    """
    def __init__(self, num_channels: int, sigma: float = 7.0, residue: bool = True):
        super().__init__()
        self.num_channels = num_channels
        self.sigma = sigma
        self.residue = residue

        self.conv1 = nn.Conv2d(2 * num_channels, 2 * num_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(2 * num_channels, 2 * num_channels, kernel_size=1, stride=1, padding=0)

        self.laplace = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=0)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_channels, num_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(num_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def _make_gaussian(self, y_idx: int, x_idx: int, height: int, width: int, device: str) -> torch.Tensor:
        yv, xv = torch.meshgrid([torch.arange(0, height), torch.arange(0, width)], indexing='ij')
        yv = yv.unsqueeze(0).float().to(device)
        xv = xv.unsqueeze(0).float().to(device)
        g = torch.exp(- ((yv - y_idx) ** 2 + (xv - x_idx) ** 2) / (2 * self.sigma ** 2))
        return g.unsqueeze(0)

    def forward(self, x: torch.Tensor, gauss_map: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [B, C, H, W]
            gauss_map: Optional pre-computed Gaussian filter map
            
        Returns:
            Tuple of (output tensor [B, C, H, W], gaussian_filter [1, H, W])
        """
        b, c, h, w = x.shape
        x = x.float()

        coef = self.laplace(x)
        coef = self.fc(self.pool(coef).view(b, c)).view(b, 1, 1, 1)

        y = torch.fft.fft2(x)

        h_idx, w_idx = h // 2, w // 2
        if gauss_map is None:
            high_filter = self._make_gaussian(h_idx, w_idx, h, w, x.device)
        else:
            high_filter = F.interpolate(gauss_map, size=(h, w), mode='bilinear', align_corners=False)

        y = y * (1 - coef * high_filter)

        y_imag = y.imag
        y_real = y.real
        y_f = torch.cat([y_real, y_imag], dim=1)
        y = F.relu(self.conv1(y_f))

        y = self.conv2(y).float()
        y_real, y_imag = torch.chunk(y, 2, dim=1)
        y = torch.complex(y_real, y_imag)

        y = torch.fft.ifft2(y, s=(h, w)).float()
        if self.residue:
            return x + y, high_filter
        else:
            return y, high_filter


class HFPM3D(nn.Module):
    """
    High-Frequency Processing Module for 3D inputs [B, C, T, H, W].
    
    Uses FFT-based frequency decomposition with learnable Gaussian filtering
    to adaptively extract high-frequency components from 3D feature maps (e.g., videos).
    
    Args:
        num_channels: Number of input channels
        sigma: Gaussian kernel sigma for frequency masking
    """
    def __init__(self, num_channels: int, sigma: float = 7.0):
        super().__init__()
        self.num_channels = num_channels
        self.sigma = sigma

        self.conv1 = nn.Conv3d(2 * num_channels, 2 * num_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv3d(2 * num_channels, 2 * num_channels, kernel_size=1, stride=1, padding=0)

        self.laplace = nn.Conv3d(num_channels, num_channels, kernel_size=3, padding=0)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_channels, num_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(num_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def _make_gaussian(self, z_idx: int, y_idx: int, x_idx: int, 
                       depth: int, height: int, width: int, device: str) -> torch.Tensor:
        zv, yv, xv = torch.meshgrid([
            torch.arange(0, depth), 
            torch.arange(0, height), 
            torch.arange(0, width)
        ], indexing='ij')
        zv = zv.unsqueeze(0).float().to(device)
        yv = yv.unsqueeze(0).float().to(device)
        xv = xv.unsqueeze(0).float().to(device)
        g = torch.exp(- ((zv - z_idx) ** 2 + (yv - y_idx) ** 2 + (xv - x_idx) ** 2) / (2 * self.sigma ** 2))
        return g.unsqueeze(0)

    def forward(self, x: torch.Tensor, gauss_map: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [B, C, T, H, W]
            gauss_map: Optional pre-computed Gaussian filter map
            
        Returns:
            Tuple of (output tensor [B, C, T, H, W], gaussian_filter [1, T, H, W])
        """
        b, c, d, h, w = x.shape
        x = x.float()

        coef = self.laplace(x)
        coef = self.fc(self.pool(coef).view(b, c)).view(b, 1, 1, 1, 1)

        y = torch.fft.fftn(x, dim=(2, 3, 4))

        d_idx, h_idx, w_idx = d // 2, h // 2, w // 2
        if gauss_map is None:
            high_filter = self._make_gaussian(d_idx, h_idx, w_idx, d, h, w, x.device)
        else:
            high_filter = F.interpolate(gauss_map, size=(d, h, w), mode='trilinear', align_corners=False)

        y = y * (1 - coef * high_filter)

        y_real = y.real
        y_imag = y.imag
        y_f = torch.cat([y_real, y_imag], dim=1)
        y = F.relu(self.conv1(y_f))

        y = self.conv2(y).float()
        y_real, y_imag = torch.chunk(y, 2, dim=1)
        y = torch.complex(y_real, y_imag)

        y = torch.fft.ifftn(y, s=(d, h, w)).float()
        return x + y, high_filter


class HFPM1D(nn.Module):
    """
    High-Frequency Processing Module for 1D inputs [B, C, L].
    
    Uses FFT-based frequency decomposition with learnable Gaussian filtering
    for 1D sequence data (e.g., audio, time series).
    
    Args:
        num_channels: Number of input channels
        sigma: Gaussian kernel sigma for frequency masking
    """
    def __init__(self, num_channels: int, sigma: float = 7.0):
        super().__init__()
        self.num_channels = num_channels
        self.sigma = sigma

        self.conv1 = nn.Conv1d(2 * num_channels, 2 * num_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv1d(2 * num_channels, 2 * num_channels, kernel_size=1, stride=1, padding=0)

        self.laplace = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=0)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(num_channels, num_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(num_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def _make_gaussian(self, idx: int, length: int, device: str) -> torch.Tensor:
        v = torch.arange(0, length).float().to(device)
        g = torch.exp(-((v - idx) ** 2) / (2 * self.sigma ** 2))
        return g.unsqueeze(0)

    def forward(self, x: torch.Tensor, gauss_map: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [B, C, L]
            gauss_map: Optional pre-computed Gaussian filter map
            
        Returns:
            Tuple of (output tensor [B, C, L], gaussian_filter [1, L])
        """
        b, c, l = x.shape
        x = x.float()

        coef = self.laplace(x)
        coef = self.fc(self.pool(coef).view(b, c)).view(b, 1, 1)

        y = torch.fft.fft(x)

        idx = l // 2
        if gauss_map is None:
            high_filter = self._make_gaussian(idx, l, x.device)
        else:
            high_filter = F.interpolate(gauss_map, size=(l,), mode='linear')

        y = y * (1 - coef * high_filter)

        y_imag = y.imag
        y_real = y.real
        y_f = torch.cat([y_real, y_imag], dim=1)
        y = F.relu(self.conv1(y_f))

        y = self.conv2(y).float()
        y_real, y_imag = torch.chunk(y, 2, dim=1)
        y = torch.complex(y_real, y_imag)

        y = torch.fft.ifft(y, n=l).float()
        return x + y, high_filter


class DCN3D(nn.Module):
    """
    Deformable Convolution 3D placeholder.
    
    If you have DCN3D available, replace this with the real implementation.
    This placeholder falls back to standard Conv3d when DCN is not available.
    """
    def __init__(self, in_c: int, out_c: int, kernel_size: tuple = (1, 3, 3), 
                 padding: tuple = (0, 1, 1), bias: bool = False):
        super().__init__()
        self.conv = nn.Conv3d(in_c, out_c, kernel_size=kernel_size, padding=padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CARM(nn.Module):
    """
    Cross-Attention Refinement Module.
    
    Takes gated high-frequency features from HFPM and refines them using:
    1. Value extraction via Conv3d (or DCN3D if available)
    2. Channel reduction + 3D conv to generate spatial attention
    3. Time-averaged sigmoid attention applied to value
    
    The output enhances high-frequency details while suppressing noise.
    
    Args:
        channels: Number of input/output channels
        use_dcn: If True, use DCN3D for value extraction; otherwise standard Conv3d
    """
    def __init__(self, channels: int, use_dcn: bool = False):
        super().__init__()
        ValueConv = DCN3D if use_dcn else nn.Conv3d
        
        self.value = nn.Sequential(
            ValueConv(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True)
        )
        
        self.reduce = nn.Sequential(
            nn.Conv3d(channels, channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels // 4, 1, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=True),
        )

    def forward(self, fhf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            fhf: Gated high-frequency features from HFPM [B, C, T, H, W]
            
        Returns:
            Tuple of:
                - Fenh: Enhanced features [B, C, T, H, W]
                - As: Time-averaged spatial attention [B, 1, 1, H, W]
        """
        V = self.value(fhf)
        att = self.reduce(fhf)
        As = torch.sigmoid(att.mean(dim=2, keepdim=True))
        Fenh = fhf + As * V
        return Fenh, As


class HFPMCARM(nn.Module):
    """
    Combined HFPM-CARM module for end-to-end high-frequency processing with refinement.
    
    This module combines:
    1. HFPM3D for high-frequency extraction from 3D features
    2. CARM for cross-attention based refinement
    
    Ideal for video understanding tasks where temporal high-frequency details matter.
    
    Args:
        num_channels: Number of input channels
        hfpm_sigma: Gaussian sigma for HFPM
        carm_use_dcn: Whether to use DCN3D in CARM
    """
    def __init__(self, num_channels: int, hfpm_sigma: float = 7.0, carm_use_dcn: bool = False):
        super().__init__()
        self.hfpm = HFPM3D(num_channels=num_channels, sigma=hfpm_sigma)
        self.carm = CARM(channels=num_channels, use_dcn=carm_use_dcn)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input features [B, C, T, H, W]
            
        Returns:
            Tuple of:
                - Fhf: High-frequency features from HFPM [B, C, T, H, W]
                - Fenh: Refined features from CARM [B, C, T, H, W]
                - As: Spatial attention from CARM [B, 1, 1, H, W]
        """
        Fhf, high_filter = self.hfpm(x)
        Fenh, As = self.carm(Fhf)
        return Fhf, Fenh, As


if __name__ == "__main__":
    torch.manual_seed(42)
    
    print("=" * 60)
    print("Testing HFPM-CARM Module")
    print("=" * 60)
    
    # Test HFPM2D
    print("\n[HFPM2D Test]")
    hfpm2d = HFPM2D(num_channels=64, sigma=7.0)
    x2d = torch.rand(2, 64, 32, 32)
    out2d, gauss2d = hfpm2d(x2d)
    print(f"  Input:  {x2d.shape}")
    print(f"  Output: {out2d.shape}")
    print(f"  Gauss:  {gauss2d.shape}")
    
    # Test HFPM3D
    print("\n[HFPM3D Test]")
    hfpm3d = HFPM3D(num_channels=64, sigma=7.0)
    x3d = torch.rand(2, 64, 16, 32, 32)
    out3d, gauss3d = hfpm3d(x3d)
    print(f"  Input:  {x3d.shape}")
    print(f"  Output: {out3d.shape}")
    print(f"  Gauss:  {gauss3d.shape}")
    
    # Test HFPM1D
    print("\n[HFPM1D Test]")
    hfpm1d = HFPM1D(num_channels=128, sigma=7.0)
    x1d = torch.rand(2, 128, 100)
    out1d, gauss1d = hfpm1d(x1d)
    print(f"  Input:  {x1d.shape}")
    print(f"  Output: {out1d.shape}")
    print(f"  Gauss:  {gauss1d.shape}")
    
    # Test CARM
    print("\n[CARM Test]")
    carm = CARM(channels=64, use_dcn=False)
    fhf = torch.rand(2, 64, 16, 32, 32)
    fenh, As = carm(fhf)
    print(f"  Input (Fhf):  {fhf.shape}")
    print(f"  Output (Fenh): {fenh.shape}")
    print(f"  Attention (As): {As.shape}")
    
    # Test HFPMCARM (combined)
    print("\n[HFPMCARM Combined Test]")
    hfpm_carm = HFPMCARM(num_channels=64, hfpm_sigma=7.0, carm_use_dcn=False)
    x = torch.rand(2, 64, 16, 32, 32)
    fhf, fenh, As = hfpm_carm(x)
    print(f"  Input:  {x.shape}")
    print(f"  Fhf:    {fhf.shape}")
    print(f"  Fenh:   {fenh.shape}")
    print(f"  As:     {As.shape}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
