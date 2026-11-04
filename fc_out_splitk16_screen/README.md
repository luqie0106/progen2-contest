# Fixed-order split-K16 versus split-K8 screen

Base integration: `48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01`. The accepted
`exp/fc-out-splitk8-token@7a71ee7a9601921a9d69f67cfa081d086c6637d9` feature
branch is actually merged to preserve the exact tested split-K8 source. The
separate positive-load catalog branch remains unchanged.

## One hypothesis

Eight partitions were positive for Load2 and slightly positive for Load3 in a
previous exploratory screen. This independent fixed candidate increases the
number of K partitions from eight to sixteen (384 K elements per partition,
six K64 blocks, 24×16 partial programs), and reduces sixteen FP32 partial sums
in a fixed balanced tree before adding the original bias. The weight layout,
FP32 types and target requests remain unchanged. Increased parallelism may be
counteracted by scheduling, extra scratch or reduction cost; there is no assumed
speedup. No model weights, extra layers or input-derived cross-request cache
are added. Only final generated Token equality is a correctness gate; floating
point intermediate equality is not required.

## Fixed-order A/B, no ABBA

The control A uses the previous split-K8 class on both Load2 and Load3. The
candidate B uses split-K16 on the same two loads. Both retain Load1/4 K16 and
all four load outputs are checked. The runner executes `tokens-A`, `tokens-B`,
`A`, then `B` in fresh processes. The two timed stages each use one warmup and
three complete-generation samples for each of the four loads. There is no
A/B/B/A, reverse-order run, automated retry or sample selection.

A positive per-load average for either changed load is merely
`SCREEN_CANDIDATE`; fixed A-then-B order does not control time drift or noise.
It does not establish speedup vs integration split-K4, or supersede the earlier
split-K8 result. If neither target improves, this fixed candidate is `NO_GAIN`.
Any integration path requires later user-authorized validation of the actual
selected load, lifecycle and same-capacity request switching, complete Tokens,
Graph/KV and per-load performance. No automatic merge or official-score claim.

The runner explicitly seeds both the accepted split-K4 cache and all four
split-K8 HSACOs from their exact evidence archives, verifies archive and binary
hashes, and checks the actually loaded split-K8 control HSACOs. This preserves
the earlier control binary where supported, rather than treating a rebuilt
binary hash as an algorithm change. New split-K16 binaries are saved and their
actual hashes verified independently. The accepted native extension and runtime
identity are checked. Graph capture and observed Inductor backend calls are
checked around timed generation; the backend observer does not measure all
possible compilers. All logs, raw output, exits, runtime identity, and binaries
are packaged with 777 permissions on success or failure.

Local `python fc_out_splitk16_screen/check_routes.py` verifies partition coverage
and request binding with CPU fakes; `python fc_out_splitk16_screen/check_review.py`
checks Token and independent per-load candidate decisions. A local extraction
of the actual earlier evidence successfully seeded and verified all four K8
binaries. No Triton kernel or GPU Graph was executed locally.
