"""
metrics.py是一个新增的py文件，里面的所有代码都是新增代码
"""
import torch
import torch.nn.functional as F


def downsample(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Downsample tensor using bilinear interpolation."""
    return F.interpolate(x, scale_factor=1.0 / factor, mode="bilinear", align_corners=False)


def spatial_l2_error(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Return mean squared error between prediction and ground truth."""
    return F.mse_loss(pred, gt).item()


def frequency_error(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Return MSE of the spectra of prediction and ground truth."""
    diff = torch.fft.rfft2(pred) - torch.fft.rfft2(gt)
    return torch.mean(torch.abs(diff) ** 2).item()


def boundary_error(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Return average MSE on domain boundaries."""
    top = F.mse_loss(pred[..., 0, :], gt[..., 0, :])
    bottom = F.mse_loss(pred[..., -1, :], gt[..., -1, :])
    left = F.mse_loss(pred[..., :, 0], gt[..., :, 0])
    right = F.mse_loss(pred[..., :, -1], gt[..., :, -1])
    return float((top + bottom + left + right) / 4.0)