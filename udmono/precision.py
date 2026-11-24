"""Mixed precision for training and inference, decided in one place.

bf16 autocast on GPUs with native bf16 (compute capability >= 8: A100, H100, GH200, RTX 30xx and newer); fp32
everywhere else. The release models were trained and evaluated in bf16 on GH200. Older GPUs, e.g. the T4 of free
Google Colab (capability 7.5), have no bf16 units: bf16 autocast there is either refused or slowly emulated, so they
run in fp32 instead. Outputs can then differ from the published ones in rare near-ties (fp32 is the more exact).
fp16 is not used: the models never saw fp16 and its range is too small for some activations.
"""
import torch


def bf16_ok(device):
    """True on a CUDA device with native bf16 (compute capability >= 8)."""
    dev = torch.device(device)
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8


def autocast(device):
    """Context manager: bf16 autocast where bf16_ok, else a disabled autocast (fp32)."""
    dev = torch.device(device)
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16_ok(dev))
