"""Explicit interfaces for core modules omitted from this preliminary release.

These interfaces are not implementations and cannot be used for training.
"""
from torch import nn


class FCVC(nn.Module):
    """Encoder convolution interface. Internal computation is not released."""
    def __init__(self, conv_op, inplanes, planes, stride, padding, dilation,
                 pooling_r, groups=1):
        super().__init__()
        raise NotImplementedError('FCVC implementation is not included in this architecture preview.')


class V_CEG(nn.Module):
    """Skip-feature gating interface. Internal computation is not released."""
    def __init__(self, conv_op, in_channels, reduction=16):
        super().__init__()
        raise NotImplementedError('V-CEG implementation is not included in this architecture preview.')


class ASACModule(nn.Module):
    """Decoder refinement interface. Internal computation is not released."""
    def __init__(self, conv_op, dim):
        super().__init__()
        raise NotImplementedError('ASAC implementation is not included in this architecture preview.')
