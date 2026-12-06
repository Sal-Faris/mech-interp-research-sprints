# 02 — AlgZoo Decompilation (Application Sprint)

Applying our architecture-agnostic geometric & decompilation methods (built in `../01-geometric-neural-decompilation/`) to **ARC's AlgZoo** (`8`–`1,408` parameter uninterpreted RNNs and Transformers) as an exhaustive ground-truth testbed.

- **Private Exploratory Lab (gitignored here):** `_ai_lab/`

---

## Concrete Progress Tracker

- [x] **Step 1 (Exploratory in `_ai_lab/`):** Plug-and-play geometric, spectral (`W_hh`), readout (`W_out`), and new-max Garbage-Collection (`FREE`) scan across 6 AlgZoo models (`5` RNNs + `1` Attention-Only Transformer).
- [ ] **Step 2:** Decode the remaining `9/16` clock/carry neurons in ARC's 432-param `example_2nd_argmax` RNN (exact `old_max -> 2nd_max` handoff & 1st-max suppression mechanism).
- [ ] **Step 3:** Exact **Weight Accounting (`W = W_decompiled + W_res`)** + **Compiled-Only Replacement Test** on `16 x 16` `W_hh` and `10 x 16` `W_out` (measuring accuracy when `W_res = 0`).
- [ ] **Step 4:** Error forensics on the `4.9%` failure cases + developmental geometry across public AlgZoo training checkpoints (`n_seqs = 2^20 .. 2^30`).
- [ ] **Step 5:** Extend full weight-accounted decompilation to `Median (h=16, RMSE=0.000)`, `Argmedian`, and `Longest-Cycle Transformer (h=8)`.
- [ ] **Clean Rebuild & Write-Up**
