"""Select the best available compute device for PyTorch."""

import torch


def get_device() -> torch.device:
    """
    Order of preference:
        1. CUDA  - NVIDIA GPU (Windows/Linux, Colab)
        2. MPS   - Apple Silicon GPU (M1/M2/M3 Macs)
        3. CPU   - works everywhere, slowest

    Returns: device that model and tensors should be moved to
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
