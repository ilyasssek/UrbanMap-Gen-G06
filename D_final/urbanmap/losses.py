"""Loss functions.

L_G = l_gan * L_adv + l_l1 * L1 + l_edge * L_edge + l_cldice * L_clDice(p, m) + l_tversky * L_Tv(p, m) + l_focal * L_focal(p, m)
where p = road_prob_torch(G(x)) is the differentiable road probability read from the *generated map*
(soft HSV, see hsv.py) and m = hard HSV road mask of the *target map* (same extraction protocol).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss(nn.Module):
    """'vanilla' (BCE-with-logits, original Pix2Pix) or 'lsgan' (least squares, Mao et al. 2017)."""

    def __init__(self, mode: str = "vanilla"):
        super().__init__()
        self.mode = mode
        self.loss = nn.BCEWithLogitsLoss() if mode == "vanilla" else nn.MSELoss()

    def forward(self, pred, target_is_real: bool):
        target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
        return self.loss(pred.float(), target.float())


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0


def sobel_grad(x):
    """x: (B,C,H,W) in [-1,1] -> gradient magnitude of the luminance (B,1,H,W)."""
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).float()
    kx = _SOBEL_X.to(x.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), kx)
    gy = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), ky)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def edge_loss(fake, real):
    """L_edge = || |grad G(x)| - |grad y| ||_1 (variant B of the fiche)."""
    return F.l1_loss(sobel_grad(fake), sobel_grad(real))


# ---------------------------------------------------------------- soft skeleton / clDice
def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, 3, 1, 1)


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skeleton(img, iters: int = 10):
    """Differentiable morphological skeleton (Shit et al., CVPR 2021, clDice)."""
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(pred, target, iters: int = 10, smooth: float = 1.0):
    """1 - clDice. pred, target: (B,1,H,W) in [0,1]. Topology precision = skel(pred) inside target,
    topology sensitivity = skel(target) inside pred. Penalises broken roads (low Tsens) and invented
    roads (low Tprec)."""
    pred, target = pred.float(), target.float()
    sp, st = soft_skeleton(pred, iters), soft_skeleton(target, iters)
    tprec = ((sp * target).sum((1, 2, 3)) + smooth) / (sp.sum((1, 2, 3)) + smooth)
    tsens = ((st * pred).sum((1, 2, 3)) + smooth) / (st.sum((1, 2, 3)) + smooth)
    cl = 2.0 * tprec * tsens / (tprec + tsens)
    return (1.0 - cl).mean()


def soft_dice_loss(pred, target, smooth: float = 1.0):
    pred, target = pred.float(), target.float()
    inter = (pred * target).sum((1, 2, 3))
    return (1 - (2 * inter + smooth) / (pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) + smooth)).mean()


def tversky_loss(pred, target, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1.0):
    """alpha weights false positives, beta false negatives (Salehi et al. 2017)."""
    pred, target = pred.float(), target.float()
    tp = (pred * target).sum((1, 2, 3))
    fp = (pred * (1 - target)).sum((1, 2, 3))
    fn = ((1 - pred) * target).sum((1, 2, 3))
    return (1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).mean()


def focal_loss(pred, target, gamma: float = 2.0, alpha: float = 0.75):
    pred = pred.float().clamp(1e-5, 1 - 1e-5)
    target = target.float()
    pt = torch.where(target > 0.5, pred, 1 - pred)
    a = torch.where(target > 0.5, torch.full_like(pred, alpha), torch.full_like(pred, 1 - alpha))
    return (-a * (1 - pt) ** gamma * torch.log(pt)).mean()
