"""Shared fc_out callable, including when solution.py is loaded under an alias."""
from fc_out_splitk4.kernel import project


class FixedFCOut:
    def __init__(self,weight,bias):
        self.weight,self.bias=weight,bias
        self.compiled=None

    def __call__(self,x):
        y,self.compiled=project(x,self.weight,self.bias)
        return y
