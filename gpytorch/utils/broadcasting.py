#!/usr/bin/env python3

import torch


def _mul_broadcast_shape(shape_a, shape_b):
    """Compute dimension of mul operation on shapes (supports broadcasting)"""
    """TODO: Implement this function"""
    pass


def _matmul_broadcast_shape(shape_a, shape_b):
    """Compute dimension of matmul operation on shapes (supports broadcasting)"""
    m, n, p = shape_a[-2], shape_a[-1], shape_b[-1]

    if len(shape_b) == 1:
        if n != p:
            raise RuntimeError("Incompatible dimensions for matmul")
        return shape_a[:-1]

    if n != shape_b[-2]:
        raise RuntimeError("Incompatible dimensions for matmul")

    tail_shape = torch.Size([m, p])
    bc_shape = _mul_broadcast_shape(shape_a[:-2], shape_b[:-2])
    return bc_shape + tail_shape
