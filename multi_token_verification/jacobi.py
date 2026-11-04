"""Request-local candidates from a previous full-model verification pass."""


class JacobiDraft:
    def __init__(self):
        self.guesses = []

    def propose(self, history, limit):
        # Previously computed speculative logits are not confirmed tokens.
        # Fill the remaining window with the most recently confirmed token.
        return (self.guesses[:limit] + [history[-1]] * limit)[:limit]

    def observe(self, predictions, accepted):
        # predictions[accepted] was just committed as the new pending token.
        # Later predictions are guesses only and must be verified again.
        self.guesses = predictions[accepted + 1:]
