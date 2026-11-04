"""Graph replay for compacted rows, with optional B2-to-B4 padding."""


def fallback_predictions(self, inputs, positions):
    batch = inputs.shape[0]
    padded = batch == 2 and getattr(self, 'pad_two_fallback', False)
    self._fallback_input[:batch].copy_(inputs)
    self._fallback_positions[:batch].copy_(positions)
    if padded:
        # Compaction never reactivates slots 2/3 once it reaches B2.
        self._fallback_input[2:4].zero_()
        self._fallback_positions[2:4].zero_()
    graph, output = self._fallback_graphs[4 if padded else batch]
    graph.replay()
    return output[:batch]
