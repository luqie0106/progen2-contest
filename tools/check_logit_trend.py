#!/usr/bin/env python3
"""CPU check for capture order, forecast alignment, and causality."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tools.probe_logit_trend import CaptureGraph, analyze


def main():
    # Output coordinates 2, 0 are the allowed IDs, in their tie-break order.
    series = [[3, 0], [1, 2], [3, 2], [0, 4], [0, 4]]
    state = SimpleNamespace(_decode_logits=torch.zeros((1, 3)), allowed_ids=torch.tensor([2, 0]))

    class Graph:
        def __init__(self):
            self.i = 0

        def replay(self):
            a, b = series[self.i]
            state._decode_logits[:] = torch.tensor([[b, -100, a]])
            self.i += 1

    buffer = torch.empty((1, len(series), 2))
    capture = CaptureGraph(Graph(), state, buffer)
    for _ in series:
        capture.replay()
    assert capture.calls == len(series) and buffer[0].tolist() == series
    # The initial generated token is before all captured decode logits.
    tokens = [[2] + [2 if a >= b else 0 for a, b in series]]
    result = analyze(buffer.tolist(), tokens, [2, 0])
    assert result == [dict(row=0, positions=3, trend_hits=1, repeat_hits=1)]
    # Changing the final future logit cannot alter earlier forecasts.
    changed = buffer.clone()
    changed[0, -1] = torch.tensor([4.0, 0.0])
    altered_tokens = [tokens[0][:-1] + [2]]
    earlier = analyze(changed[:, :-1].tolist(), [altered_tokens[0][:-1]], [2, 0])
    original = analyze(buffer[:, :-1].tolist(), [tokens[0][:-1]], [2, 0])
    assert earlier == original
    print('PASS capture order, forecast alignment and causal dependence; CPU simulation only')


if __name__ == '__main__':
    main()
