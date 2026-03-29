"""
Image Processing Utilities
PSNR, SSIM, LPIPS computation and visualization
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Union, Optional
import warnings

try:
    from skimage.metrics import structural_similarity as ssim_skimage
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False


def mse2psnr(mse: Union[float, torch.Tensor]) -> float:
    """
    Convert MSE to PSNR (Peak Signal-to-Noise Ratio)
    PSNR = -10 * log10(MSE / MAX^2), assuming MAX=1.0 for normalized images
    """
    if isinstance(mse, torch.Tensor):
        mse = mse.item()
    
    if mse <= 0:
        return 100.0  # Cap at 100dB for perfect reconstruction
    
    return -10.0 * np.log10(mse)


def compute_psnr(img1: torch.Tensor, img2: torch.Tensor, 
                 mask: Optional[torch.Tensor] = None,
                 max_val: float = 1.0) -> float:
    """
    Compute PSNR between two images
    
    Args:
        img1, img2: [H, W, 3] or [H, W] tensors in range [0, max_val]
        mask: Optional [H, W] boolean mask for valid pixels
        max_val: Maximum pixel value (1.0 for normalized, 255 for uint8)
        
    Returns:
        psnr: Peak signal-to-noise ratio in dB
    """
    assert img1.shape == img2.shape, f"Shape mismatch: {img1.shape} vs {img2.shape}"
    
    if mask is not None:
        img1 = img1[mask]
        img2 = img2[mask]
    
    mse = F.mse_loss(img1.float(), img2.float()).item()
    
    if mse == 0:
        return float('inf')
    
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse)
    return psnr


def compute_ssim(img1: torch.Tensor, img2: torch.Tensor, 
                 window_size: int = 11, 
                 max_val: float = 1.0) -> float:
    """
    Compute Structural Similarity Index (SSIM)
    
    Args:
        img1, img2: [H, W, 3] or [H, W, C] tensors
        window_size: Size of Gaussian window (default 11)
        max_val: Dynamic range of pixel values
        
    Returns:
        ssim: Similarity index in [-1, 1], typically [0, 1]
    """
    if not HAS_SKIMAGE:
        warnings.warn("scikit-image not installed, returning approximate SSIM")
        return 1.0 - F.mse_loss(img1, img2).item()  # Fallback
    
    # Convert to numpy and ensure correct range
    if img1.dim() == 3 and img1.shape[-1] == 3:
        # RGB image
        img1_np = img1.cpu().numpy()
        img2_np = img2.cpu().numpy()
        
        # Compute SSIM for each channel
        ssim_val = ssim_skimage(
            img1_np, img2_np, 
            data_range=max_val,
            channel_axis=2,
            win_size=window_size
        )
    else:
        # Grayscale
        if img1.dim() == 3:
            img1 = img1.mean(dim=-1)
            img2 = img2.mean(dim=-1)
        
        img1_np = img1.cpu().numpy()
        img2_np = img2.cpu().numpy()
        
        ssim_val = ssim_skimage(
            img1_np, img2_np,
            data_range=max_val,
            win_size=window_size
        )
    
    return float(ssim_val)


class LPIPSMetric:
    """
    Learned Perceptual Image Patch Similarity (LPIPS)
    Uses AlexNet features by default (as in 3DGS paper)
    """
    def __init__(self, net='alex', device='cuda'):
        if not HAS_LPIPS:
            raise ImportError("lpips package not installed. Install with: pip install lpips")
        
        self.loss_fn = lpips.LPIPS(net=net).to(device)
        self.device = device
    
    def __call__(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        """
        Args:
            img1, img2: [H, W, 3] tensors in range [0, 1] or [-1, 1]
                       Will be automatically normalized to [-1, 1]
        """
        # Add batch dimension and permute to [B, C, H, W]
        if img1.dim() == 3:
            img1 = img1.unsqueeze(0).permute(0, 3, 1, 2)
            img2 = img2.unsqueeze(0).permute(0, 3, 1, 2)
        
        # Ensure correct range [-1, 1]
        if img1.max() <= 1.0 and img1.min() >= 0.0:
            img1 = img1 * 2.0 - 1.0
            img2 = img2 * 2.0 - 1.0
        
        with torch.no_grad():
            dist = self.loss_fn(img1.to(self.device), img2.to(self.device))
        
        return dist.item()


def normalize_image(img: torch.Tensor, 
                   input_range: Optional[tuple] = None,
                   output_range: tuple = (0, 1)) -> torch.Tensor:
    """
    Normalize image to target range
    
    Args:
        img: Input image tensor
        input_range: (min, max) of input, auto-detected if None
        output_range: (min, max) of output
    """
    if input_range is None:
        min_val = img.min()
        max_val = img.max()
    else:
        min_val, max_val = input_range
    
    # Normalize to [0, 1]
    img_norm = (img - min_val) / (max_val - min_val + 1e-8)
    
    # Scale to output range
    out_min, out_max = output_range
    img_norm = img_norm * (out_max - out_min) + out_min
    
    return img_norm


def create_comparison_figure(images: dict, titles: dict = None, 
                            figsize: tuple = (15, 5)):
    """
    Create side-by-side comparison figure for visualization
    
    Args:
        images: Dict of {name: image_tensor}
        titles: Dict of {name: title_string}
    """
    import matplotlib.pyplot as plt
    
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    
    if n == 1:
        axes = [axes]
    
    for idx, (name, img) in enumerate(images.items()):
        ax = axes[idx]
        
        # Convert tensor to numpy
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        
        # Ensure HWC format
        if img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        
        ax.imshow(np.clip(img, 0, 1))
        
        title = titles.get(name, name) if titles else name
        ax.set_title(title, fontsize=12)
        ax.axis('off')
    
    plt.tight_layout()
    return fig


def save_image(img: torch.Tensor, path: str, 
               normalize: bool = False,
               quality: int = 95):
    """
    Save image tensor to file
    
    Args:
        img: [H, W, 3] tensor in range [0, 1] or arbitrary range (if normalize=True)
        path: Output file path (.png or .jpg)
        normalize: If True, normalize to [0, 1] before saving
        quality: JPEG quality (if applicable)
    """
    from PIL import Image
    
    if normalize:
        img = normalize_image(img, output_range=(0, 1))
    
    # Convert to numpy and uint8
    img_np = (img.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    
    # Remove batch dimension if present
    if img_np.ndim == 4:
        img_np = img_np[0]
    
    # Ensure HWC
    if img_np.shape[0] == 3:
        img_np = np.transpose(img_np, (1, 2, 0))
    
    im = Image.fromarray(img_np)
    im.save(path, quality=quality)


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor, 
                   lpips_metric: Optional[LPIPSMetric] = None,
                   mask: Optional[torch.Tensor] = None) -> dict:
    """
    Compute all metrics (PSNR, SSIM, LPIPS) at once
    
    Args:
        pred, gt: [H, W, 3] prediction and ground truth
        lpips_metric: Initialized LPIPSMetric (optional)
        mask: Optional mask for valid regions
        
    Returns:
        dict with 'psnr', 'ssim', 'lpips' (if available)
    """
    metrics = {}
    
    # PSNR
    metrics['psnr'] = compute_psnr(pred, gt, mask=mask)
    
    # SSIM
    metrics['ssim'] = compute_ssim(pred, gt)
    
    # LPIPS
    if lpips_metric is not None:
        metrics['lpips'] = lpips_metric(pred, gt)
    
    return metrics


def visualize_error_map(pred: torch.Tensor, gt: torch.Tensor, 
                       cmap: str = 'hot') -> torch.Tensor:
    """
    Create error heatmap for visualization
    
    Returns:
        error_map: [H, W, 3] RGB heatmap
    """
    error = torch.abs(pred - gt).mean(dim=-1)  # [H, W]
    
    # Normalize to [0, 1]
    error = error / (error.max() + 1e-8)
    
    # Apply colormap (simplified jet)
    if cmap == 'hot':
        # Red = high error, Blue = low error
        r = error
        g = torch.zeros_like(error)
        b = 1.0 - error
        error_map = torch.stack([r, g, b], dim=-1)
    else:
        # Grayscale
        error_map = error.unsqueeze(-1).repeat(1, 1, 3)
    
    return error_map