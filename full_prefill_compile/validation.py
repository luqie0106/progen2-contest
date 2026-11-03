"""Numerical diagnostics and KV layout checks for the prefill screen."""
import torch


def layout(tensor):
    return {'shape': list(tensor.shape), 'stride': list(tensor.stride()), 'dtype': str(tensor.dtype)}


def numerical_difference(actual, reference):
    """Record the earlier tolerance without treating it as an acceptance gate."""
    difference = (actual - reference).abs()
    return {'max_abs': float(difference.max().item()),
            'mismatched_at_previous_tolerance': int((~torch.isclose(
                actual, reference, rtol=1e-4, atol=1e-5)).sum().item()),
            'total': actual.numel(), 'rtol': 1e-4, 'atol': 1e-5}
