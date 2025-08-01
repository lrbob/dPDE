# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Loss functions used in the paper
"Elucidating the Design Space of Diffusion-Based Generative Models"."""

import torch
from torch_utils import persistence

#----------------------------------------------------------------------------
# Loss function corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPLoss:
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma(1 + rnd_uniform * (self.epsilon_t - 1))
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

#----------------------------------------------------------------------------
# Loss function corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VELoss:
    def __init__(self, sigma_min=0.02, sigma_max=100):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, net, images, labels, augment_pipe=None):
        rnd_uniform = torch.rand([images.shape[0], 1, 1, 1], device=images.device)
        sigma = self.sigma_min * ((self.sigma_max / self.sigma_min) ** rnd_uniform)
        weight = 1 / sigma ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------
# Improved loss function proposed in the paper "Elucidating the Design Space
# of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        D_yn = net(y + n, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)
        return loss

#----------------------------------------------------------------------------

#----------------------------------------------------------------------------
################################新增代码################################
@persistence.persistent_class
class PhysicsGuidedEDMLoss:
    """在 EDM 损失的基础上增加多尺度监督和频域约束。"""

    def __init__(self,
                 lambda_ms=0.0,
                 lambda_freq=0.0,
                 multiscale_factors=[1, 2, 4],
                 ms_weights=[1.0, 0.5, 0.25],
                 high_freq_boost=False,
                 P_mean=-1.2,
                 P_std=1.2,
                 sigma_data=0.5):
        """
        lambda_ms: 多尺度损失的权重（0 表示不开启）。
        lambda_freq: 频域损失的权重（0 表示不开启）。
        multiscale_factors: 多尺度下采样因子列表。例如 [1,2,4] 表示原分辨率、1/2、1/4。
        ms_weights: 对应的各尺度损失权重。
        high_freq_boost: 是否对频域损失进行高频加权。
        P_mean, P_std, sigma_data: EDM 损失的三个超参数。
        """
        assert len(multiscale_factors) == len(ms_weights)
        self.lambda_ms = lambda_ms
        self.lambda_freq = lambda_freq
        self.multiscale_factors = multiscale_factors
        self.ms_weights = ms_weights
        self.high_freq_boost = high_freq_boost
        # 使用标准的 EDM 损失采样策略
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def _downsample(self, x, factor):
        """利用双线性插值下采样 x，factor=1 时直接返回 x。"""
        import torch.nn.functional as F
        if factor == 1:
            return x
        return F.interpolate(x, scale_factor=1.0/factor, mode='bilinear', align_corners=False)

    def _multiscale_loss(self, x_pred, x_true):
        """计算多尺度 MSE 损失。"""
        import torch.nn.functional as F
        loss = 0.0
        for f, w in zip(self.multiscale_factors, self.ms_weights):
            xp = self._downsample(x_pred, f)
            xt = self._downsample(x_true, f)
            loss = loss + w * F.mse_loss(xp, xt)
        return loss

    def _frequency_loss(self, x_pred, x_true):
        """计算频域 MSE 损失，可选高频加权。"""
        pred_fft = torch.fft.rfft2(x_pred)
        true_fft = torch.fft.rfft2(x_true)
        diff = pred_fft - true_fft
        # 高频加权示例：对行频率采用线性权重
        if self.high_freq_boost:
            # diff 形状为 (batch, C, H_freq, W_freq)，沿 H_freq 构造权重
            h = diff.shape[-2]
            weight_row = torch.linspace(0, 1, steps=h, device=diff.device).view(1, 1, h, 1)
            diff = diff * weight_row
        return torch.mean(torch.abs(diff)**2)

    def __call__(self, net, images, labels=None, augment_pipe=None):
        """
        net: 模型
        images: 原始样本 (batch, C, H, W)
        labels: 类别标签(本项目用不到)
        augment_pipe: 数据增强模块(若有)
        """
        # =============== 一、采样噪声级别并构造加噪输入 ===============
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma**2 + self.sigma_data**2) / (sigma * self.sigma_data)**2
        # 若有数据增强，保持一致
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        x_sigma = y + n  # 加噪后的输入

        # =============== 二、模型预测噪声残差 ===============
        D_yn = net(x_sigma, sigma, labels, augment_labels=augment_labels)

        # =============== 三、基础 EDM 损失 ===============
        loss = weight * ((D_yn - y) ** 2)
        loss = loss.mean()  # 按 batch 求均值

        # =============== 四、根据残差估计无噪声图像并计算物理约束损失 ===============
        # 估计去噪后的图像：x0_pred = x_sigma - sigma * D_yn
        x0_pred = x_sigma - sigma * D_yn

        # 多尺度监督损失
        if self.lambda_ms > 0:
            ms_loss = self._multiscale_loss(x0_pred, y)
            loss = loss + self.lambda_ms * ms_loss

        # 频域约束损失
        if self.lambda_freq > 0:
            freq_loss = self._frequency_loss(x0_pred, y)
            loss = loss + self.lambda_freq * freq_loss

        return loss

