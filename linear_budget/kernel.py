"""Read-only streaming reference: every input contributes to a checked output."""
import triton
import triton.language as tl


@triton.jit
def read_reduce(X,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<N,other=0.)
    tl.store(Y+tl.program_id(0),tl.sum(x,0))
