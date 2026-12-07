# 02 — AlgZoo Decompilation (Application Sprint)

Applying our architecture-agnostic geometric & decompilation methods (built in `../01-geometric-neural-decompilation/`) to **ARC's AlgZoo** (`8`–`1,408` parameter uninterpreted RNNs and Transformers) as an exhaustive ground-truth testbed.

- **Private Exploratory Lab (gitignored here):** `_ai_lab/`

---

## Concrete Progress Tracker

- [x] **Step 1 (Exploratory in `_ai_lab/`):** Plug-and-play geometric, spectral (`W_hh`), readout (`W_out`), and new-max Garbage-Collection (`FREE`) scan across 6 AlgZoo models (`5` RNNs + `1` Attention-Only Transformer).
- [x] **Step 2:** Complete 4-module decompilation & surgical double-dissociation proofs of ARC's 432-param `example_2nd_argmax` RNN (Max Ratchet, New-Max Trigger, Dual-Role `42.6°/step` GapBank Oscillator + Common-Mode Nullspace Wipe, Spinning Clock, and Two-Circuit Fourier Veto).
- [x] **Step 3:** Exact **Weight Accounting (`W = W_decompiled + W_res`)**, Signal-vs-Fake-Bias `W_hh` audit (`167/256` true signal wires), and **100% Handmade Zero-SGD Wave-Cancellation Twin** (`h = 32` 3-phase Mercedes-Benz / `h = 40` 4-phase, `97.9%` accuracy — beating ARC's `95.3%`!).
- [x] **Step 4:** Zero-fit mechanistic error predictor (`0.916` AUROC, `15.9×` top-5% risk lift), developmental birth (`2^20..2^30`), OOD & All-Negative `96.9%` 1st-Argmax Inversion, and cross-seed/width universality audit vs. human shift-register control.
- [x] **Step 5:** Extend full decompilation + zero-SGD handmade compilation to `Longest-Cycle Transformer (h=8, L=2)` (Hollow `S²` + 2D Horseshoe, `84.9%` zero-SGD twin), `Median (h=16, 288p)` (passes ARC's exact strict bar with `91` pure `{-1,0,+1}` weights, `RMSE = 0.000000`), and `Argmedian (h=16, 384p)` (Dual-Tail Mirror Pincer double dissociation + `76.5%` trimmed-mean pincer), unified under **GeneralDecompiler v0.2** (automated 6-pass scanner) and audited against ARC's strict Criterion #3 (shortness vs. exact-mistake match).
- [ ] **Clean Rebuild & Write-Up**
