import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.svd.svd import singular_components


class LoRA(nn.Module):
    """Low-rank adapter for a convolution or a linear layer. init: random, pissa (top components), soma (bottom ones)."""

    def __init__(self, base, r, init="random"):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)

        w = base.weight.data
        m = w.reshape(w.shape[0], -1)
        if init == "random":
            a = torch.randn(r, m.shape[1]) / math.sqrt(m.shape[1])
            b = torch.zeros(m.shape[0], r)
        else:
            u, s, vh = singular_components(m.cpu(), r, "top" if init == "pissa" else "bottom")
            b = (u * s.sqrt()).float()
            a = (s.sqrt()[:, None] * vh).float()
            base.weight.data = (m.cpu() - b @ a).reshape(w.shape).to(w.device)
        self.A = nn.Parameter(a.to(w.device))
        self.B = nn.Parameter(b.to(w.device))

    def forward(self, x):
        # the adapter is added to the weight instead of being a second convolution, so the layer costs as much as the base one
        w = self.base.weight + (self.B @ self.A).view_as(self.base.weight)
        if isinstance(self.base, nn.Conv2d):
            return F.conv2d(x, w, self.base.bias, self.base.stride, self.base.padding)
        return F.linear(x, w, self.base.bias)


def add_lora(model, r, init, prefixes):
    # LoRA is put on 3x3 convolutions and linear layers whose names start with prefixes
    for p in model.parameters():
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            ok = isinstance(child, nn.Linear) or (isinstance(child, nn.Conv2d) and child.kernel_size == (3, 3))
            if ok and full.startswith(prefixes):
                setattr(module, child_name, LoRA(child, r, init))
    return [p for p in model.parameters() if p.requires_grad]


def merge_lora(model):
    # the trained adapter is added to the layer weight, the LoRA layer itself is removed
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRA):
                child.base.weight.data += (child.B @ child.A).view_as(child.base.weight)
                setattr(module, child_name, child.base)
    return model


_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])
_D = 6 / 29


def rgb2lab(x):
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,bjhw->bihw", _M.to(x), lin) / _WHITE.to(x)[None, :, None, None]
    f = torch.where(xyz > _D ** 3, xyz.clamp(min=1e-8) ** (1 / 3), xyz / (3 * _D ** 2) + 4 / 29)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def lab2rgb(lab):
    fy = (lab[:, 0] + 16) / 116
    f = torch.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    xyz = torch.where(f > _D, f ** 3, 3 * _D ** 2 * (f - 4 / 29)) * _WHITE.to(lab)[None, :, None, None]
    lin = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(_M).to(lab), xyz).clamp(0, 1)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-8) ** (1 / 2.4) - 0.055).clamp(0, 1)


def darken(x, dL):
    # skin darkening in Lab, same as in shift_experiment.py
    pad = x.amax(1, keepdim=True) == 0
    lab = rgb2lab(x)
    lab[:, 0] = (lab[:, 0] - dL[:, None, None]).clamp(0, 100)
    lab[:, 2] = lab[:, 2] - dL[:, None, None] / 5
    return lab2rgb(lab).masked_fill(pad, 0)
