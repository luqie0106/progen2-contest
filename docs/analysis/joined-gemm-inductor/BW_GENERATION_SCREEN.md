# Generation screen — user supplied BW result

Server session `/public/home/xdzs2026_b0651/results/jgi-generation-20261103T105013`, execution commit `d1d28f81d00c97280f5bf6ea4e3a730cac3c5e73`.

Reported status: POSITIVE_CANDIDATE, full_tokens=true, generation_screen_pass=true. Four official full-token cases completed before timing; two independent process pairs on Load3 both positive. Pooled median reduction 5.561962524577169%. These are full-generation wall times, not accumulated local estimates.

Raw seconds as pasted by user:

```json
{"A1":[4.406668905867264,4.379921700106934,4.333505056099966],"B1":[4.103076464030892,4.091674888972193,4.1007086869794875],"A2":[4.335644057951868,4.305090837879106,4.206696231849492],"B2":[4.085001457948238,4.072168044978753,4.095299400156364]}
```

Underlying tokens.json, diagnostics, environment/benchmark logs remain on server; only supplied summary/raw time samples reviewed locally. No formal ABBA result yet, no merge. Formal runner reuses passed gate only if runtime sources remain unchanged; runs existing unchanged benchmark four loads, A1/B1/B2/A2, 3 warmups + 5 measured requests each. Per-load acceptance frozen before execution: both paired medians lower, pooled median reduction >=1%, max(all B)<min(all A), every measured output exact, Graph/KV stable. No retries or auto merge. Diagnostics observation occurs outside measured intervals.
