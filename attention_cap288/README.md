# Capacity-288 attention with current integration

Frozen control: `78e441e0f565ba8c14b23541dd839392f6623f0c`, entry `joined_inductor_dataflow_tail`. This branch retains that integration's step generator and adds only its SDPA substitution for capacity 288. Other capacities bind the current control step. Prefill is inherited. The original Attention kernel is unchanged.

Run `python3 -u attention_cap288/launch.py` only on an exclusive BW DCU. It creates a new result directory under `/public/home/xdzs2026_b0651/results/`, performs full control and candidate Token/lifecycle gates, then one A1/B1/B2/A2 screen (warmup 3, repeat 5), and packages success or failure evidence. The capture observer records actual Attention, joined projection, direct KV/RoPE and compiled-tail calls. Compiler entry observations cover the instrumented Inductor and Triton Python entry points; they are not a claim that all possible compiler activity is observable.

The screen uses pooled means from the two runs per side. Positive requires at least 2% reduction on load 1 or 2, every load regression strictly less than 1%, a lower sum of four means, and all gates passing. Otherwise performance is `NO_GAIN`; execution or gate failure stops the screen. A positive result requires a user decision before formal ABBA and does not authorize integration.
