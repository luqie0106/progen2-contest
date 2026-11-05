"""Integration entry: tiled HIP W16 + fused GELU + B4 ksplit 8 + B8 fused Q/RoPE, Load1 FP16 verifier Graph, split-KV attention, Load4 one-shot prefill+verify, Load2/3 merged out_proj+fc_out and one-launch Joined."""
from joined_one.solution import Solution
