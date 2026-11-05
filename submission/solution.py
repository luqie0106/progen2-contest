"""Integration entry: tiled HIP W16 + fused GELU + split-KV attention, Load4 one-shot prefill+verify, Load2/3 merged out_proj+fc_out and one-launch Joined (+RoPE/KV), Load1 FP16 verifier Graph with fused RoPE + KV."""
from load1_rope.solution import Solution
