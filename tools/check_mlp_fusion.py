#!/usr/bin/env python3
"""CPU checks by default; --device cuda:0 also executes the custom Triton kernel."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from mlp_fusion.gelu import validate_activation


class NewGELU(torch.nn.Module):
    def forward(self, input):
        return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    validate_activation(NewGELU())
    try:
        validate_activation(torch.nn.ReLU())
    except ValueError:
        pass
    else:
        raise AssertionError('Different activation must be rejected')
    with torch.inference_mode():
        if torch.device(args.device).type == 'cuda':
            from transformers.activations import NewGELUActivation
            from mlp_fusion.gelu import FusedNewGELU
            original = NewGELUActivation().eval()
            candidate = FusedNewGELU(original).eval()
            for n in (1, 255, 256, 257, 6144, 24576, 49152, 196608, 786432, 1572864, 12582912):
                values = torch.linspace(-12, 12, n, device=args.device)
                expected, actual = original(values), candidate(values)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
                print(n, 'max_abs', (actual - expected).abs().max().item(),
                      'bitwise_equal', torch.equal(actual, expected))
    print('PASS: local tensor checks only; not generation or hardware performance acceptance')


if __name__ == '__main__':
    main()
