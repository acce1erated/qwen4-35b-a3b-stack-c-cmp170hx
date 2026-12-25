# How Stack C was arrived at

Speeds are tokens per second at one stream and are only comparable within a round, because each
round used a different benchmark: "setup" used 512-token generations, "cmp" and "r2" short prompts,
and "r3" the frozen long-context benchmark (50K-430K context, 1,700 forced output tokens).

## Adopted changes

| # | Date | Round | Change | Measured effect |
|---|---|---|---|---|
| 1 | 12-03 | setup | W4A16 weights on vLLM, n-gram table in host RAM, 1M window | 127 with no drafting, 7.9 ms per step |
| 2 | 12-04 | setup | MTP drafting, depth 2 instead of the recipe's 3 | 180-244 depending on content |
| 3 | 12-04 | setup | Tuned MoE kernel for the draft layer (`config/moe`) | no throughput change; kept |
| 4 | 12-08 | cmp | n-gram table on the card, window cut to about 500K | 234.6-250 |
| 5 | 12-08 | - | Qwen's 2026-12-07 MTP head | no measurable speed change |
| 6 | 12-08 | r2 | SM80 kernel overlay; DFlash2 drafter at depth 7 | 339-352 against 257.8 |
| 7 | 12-10 | r3 | MTP depth 3 instead of DFlash 7, window 500,000 | 287-308 against about 246 |
| 8 | 12-10 | r3 | NVFP4 draft output head | step -1.0 ms; 311-326 |
| 9 | 12-10 | r3 | MTP depth 4 | +7% (348-350 against 318-332) |
| 10 | 12-10 | r3 | 5-row entries in the small-GEMM plan tables | step -0.19 ms |
| 11 | 12-10 | r3 | Linear-attention B/A projection on a second CUDA stream | step -0.11 ms |
| 12 | 12-10 | r3 | Sampled drafts | +5% at depth 4 (365-373) |
| 13 | 12-10 | r3 | MTP depth 7, memory share 0.975 | 425 and 430 |
| 14 | 12-10 | r3 | 128-program linear-attention state routine | step -0.19 ms |
| 15 | 12-10 | r3 | 64K draft-only vocabulary shortlist | step -1.03 ms (8.3%) |
| 16 | 12-10 | r3 | Stack C: rows 8 and 10-15 together | 458.1 and 471.2 |
| 17 | 12-23 | - | Optional: 16 concurrent requests, window 475,000 | 434 at one stream; 835-920 total at 16 |

No-draft reference on the r3 benchmark: 147 / 142 / 141 / 138, 6.65 ms per step.

## Tried and not adopted

| Item | Result |
|---|---|
| DFlash at depths 1 and 3; DFlash 7 with sampled drafts | slower than MTP: its first guess is accepted 60-70% of the time against about 90% |
| DFlash depths 2, 4, 5, 6 and MTP depth 5 | server does not start |
| MTP depth 6 and depth 8 | 390 and 411 against 425-430 at depth 7; depth 8 on Stack C 436 |
| Humming MoE backend | -0.08 ms, within noise |
| Rust front end | no demonstrated gain; loses the profile aliases |
| Block verification, index sharing off, fused grouping kernel, INT8 draft head | no gain or slower |
| Batch 16384, batch 4096, 2 sequences | does not fit, 7% slower prefill, no gain |
| Stable sort for repeatable answers | free when limited to passes over 16 tokens; optional |
| Shortlists of 42K, 32K, 16K | acceptance falls to 96%, 91%, 79% of the full vocabulary's |
| B/A fp32 kernel; 16-bit shared expert | -2.5% and -2.0% step time; research only |
| Adaptive depth by load | no gain in live runs |

## What mattered most

1. Drafting at all: about 142 to 246 before any tuning.
2. MTP instead of DFlash, then depth 3 to 4 to 7: most of the climb from 246 to about 430.
3. A cheap draft pass: the NVFP4 head and the 64K shortlist each cut about 1.0 ms from a step of
   10-12 ms, which is what makes depth 7 pay.
4. The SM80 kernel overlay: 0.9 ms per step.
5. The n-gram table on the card: host RAM is 26% slower at one stream, at the cost of a 500K
   window instead of 1M.
6. Sampled drafts: about 5% at no step-time cost.

Speed = (1 + drafted tokens accepted per step) / step time. Acceptance by draft position at depth 7:
0.81, 0.64, 0.50, 0.41, 0.34, 0.29, 0.25.
