"""CPU check for B2 padding selection and isolation of valid outputs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from multi_token_verification.fallback import fallback_predictions


class Graph:
    def __init__(self, state, width, output):
        self.state, self.width, self.output = state, width, output
        self.calls = 0

    def replay(self):
        self.calls += 1
        if self.width == 4:
            assert self.state._fallback_input[2:4].tolist() == [[0], [0]]
            assert self.state._fallback_positions[2:4].tolist() == [0, 0]
        self.output.copy_(self.state._fallback_input[:self.width] +
                          self.state._fallback_positions[:self.width, None])


class State:
    pass


def main():
    state = State()
    state._fallback_input = torch.full((4, 1), 99, dtype=torch.long)
    state._fallback_positions = torch.full((4,), 99, dtype=torch.long)
    two, four = torch.zeros((2, 1), dtype=torch.long), torch.zeros((4, 1), dtype=torch.long)
    g2, g4 = Graph(state, 2, two), Graph(state, 4, four)
    state._fallback_graphs = {2: (g2, two), 4: (g4, four)}
    inputs, positions = torch.tensor([[7], [8]]), torch.tensor([11, 13])
    for padded in (False, True):
        state.pad_two_fallback = padded
        output = fallback_predictions(state, inputs, positions)
        assert output.tolist() == [[18], [21]] and output.shape == (2, 1)
    assert g2.calls == g4.calls == 1
    print('PASS B2/B4 fallback routing and valid output isolation; CPU only')


if __name__ == '__main__':
    main()
