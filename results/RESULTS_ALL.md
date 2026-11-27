# Random-level redo: collected results

Main GIRNet = pilot B (xcov edge features, trained with i.i.d. U(-40,0) dB per-edge levels redrawn each epoch).
`random` = i.i.d. test (primary); `grid` = Draft 3's nine-pattern test. `Draft 3` = old grid-trained models.

## Table I (SI-SDRi / SIRi / SAR, dB; ms per 5-s mixture)

| Method | random | grid | SDXDB23 | Draft 3 grid | Draft 3 SDXDB23 |
|---|---|---|---|---|---|
| girnet | 6.32 / 12.35 / 17.24 (51 ms) | 6.35 / 12.53 / 16.50 (53 ms) | 5.01 / 10.82 / 15.23 | 5.45 / 12.15 / 15.14 | 4.07 / 9.12 / 15.53 |
| kamir | -1.23 / 4.04 / 13.57 (175 ms) | -1.34 / 3.51 / 13.10 (176 ms) | 0.15 / 3.42 / 13.06 | -1.34 / 3.51 / 13.10 | 0.15 / 3.42 / 13.06 |
| htdemucs | 7.13 / 15.03 / 17.94 (120 ms) | 7.62 / 16.06 / 17.23 (120 ms) | 7.95 / 16.45 / 17.18 | 7.63 / 16.03 / 17.17 | 7.95 / 16.51 / 17.16 |
| attention | 6.38 / 12.65 / 17.00 (56 ms) | 6.51 / 13.04 / 16.22 (56 ms) | 4.84 / 10.08 / 15.40 | 5.97 / 11.95 / 15.86 | 4.03 / 8.35 / 15.03 |
| cganir | -2.43 / 2.68 / 12.14 (42 ms) | -2.67 / 2.06 / 11.96 (42 ms) | -5.67 / 0.29 / 4.88 | -2.23 / 2.19 / 12.72 | -4.09 / 1.26 / 6.66 |
| cae | -2.50 / 6.94 / 8.85 (4 ms) | -2.10 / 6.84 / 8.50 (4 ms) | -2.29 / 7.07 / 7.25 | -3.45 / 6.59 / 6.61 | -2.69 / 6.92 / 6.84 |

KAMIR SDXDB23 is reused from Draft 3 (no training). KAMIR `grid` must reproduce Draft 3 (-1.34 dB) to validate its settings.

## Paired differences vs GIRNet (candidate - GIRNet; 95% song CI)

| Model | Test | dSI-SDRi | dSIRi | dSAR |
|---|---|---|---|---|
| attention | random | 0.06 [-0.02, 0.14] | 0.30 [0.20, 0.40] | -0.25 [-0.38, -0.12] |
| attention | grid | 0.16 [0.08, 0.25] | 0.51 [0.39, 0.63] | -0.28 [-0.42, -0.14] |
| girnet_no_adj | random | -0.14 [-0.23, -0.07] | -0.19 [-0.26, -0.12] | -0.26 [-0.34, -0.17] |
| girnet_no_adj | grid | -0.11 [-0.20, -0.04] | -0.19 [-0.26, -0.11] | -0.31 [-0.40, -0.21] |
| girnet_no_hsic | random | -0.03 [-0.07, 0.00] | -0.18 [-0.23, -0.12] | 0.23 [0.16, 0.30] |
| girnet_no_hsic | grid | -0.06 [-0.11, -0.01] | -0.19 [-0.28, -0.11] | 0.23 [0.14, 0.34] |
| htdemucs | random | 0.81 [0.13, 1.43] | 2.68 [2.04, 3.27] | 0.69 [0.05, 1.28] |
| htdemucs | grid | 1.27 [0.56, 1.91] | 3.53 [2.84, 4.17] | 0.73 [0.08, 1.31] |
| cganir | random | -8.75 [-9.18, -8.31] | -9.67 [-10.15, -9.20] | -5.10 [-5.76, -4.43] |
| cganir | grid | -9.02 [-9.42, -8.62] | -10.47 [-10.92, -10.03] | -4.54 [-5.15, -3.92] |
| cae | random | -8.81 [-9.39, -8.26] | -5.41 [-5.93, -4.90] | -8.39 [-8.98, -7.80] |
| cae | grid | -8.45 [-9.03, -7.91] | -5.68 [-6.21, -5.19] | -7.99 [-8.54, -7.45] |
| kamir | random | -7.54 [-7.89, -7.21] | -8.31 [-8.84, -7.79] | -3.68 [-4.04, -3.31] |
| kamir | grid | -7.69 [-8.04, -7.34] | -9.02 [-9.51, -8.55] | -3.40 [-3.76, -3.04] |

## Graph recovery (within-mixture r, pair order, strongest edge, MAE dB, slope, intercept)

| Model | Test | r | Pair order | Strongest | MAE | Slope | Intercept |
|---|---|---|---|---|---|---|---|
| girnet | random | 0.78 [0.77, 0.80] | 0.80 [0.79, 0.81] | 0.51 [0.49, 0.53] | 5.45 [5.24, 5.67] | 0.64 | -6.81 |
| girnet | grid | 0.80 [0.78, 0.81] | 0.83 [0.82, 0.84] | 0.49 [0.46, 0.51] | 6.12 [5.92, 6.34] | 0.60 | -7.63 |
| girnet_no_adj | random | 0.67 [0.65, 0.70] | 0.75 [0.74, 0.76] | 0.43 [0.40, 0.45] | 7.30 [7.05, 7.59] | 0.60 | -9.71 |
| girnet_no_adj | grid | 0.70 [0.67, 0.72] | 0.78 [0.77, 0.79] | 0.42 [0.39, 0.44] | 8.02 [7.79, 8.30] | 0.57 | -10.40 |
| girnet_no_hsic | random | 0.78 [0.77, 0.80] | 0.80 [0.79, 0.81] | 0.51 [0.49, 0.53] | 5.44 [5.23, 5.66] | 0.65 | -6.76 |
| girnet_no_hsic | grid | 0.80 [0.78, 0.82] | 0.83 [0.82, 0.84] | 0.48 [0.46, 0.50] | 6.10 [5.90, 6.32] | 0.61 | -7.54 |

Draft 3 (grid-trained, grid test): r 0.81, pair 85.8%, strongest 44.5%, MAE 5.3 dB, slope 0.68, intercept -5.5.

## Graph interventions (paired change in SI-SDRi vs predicted graph; 95% CI)

| Test | Predicted SI-SDRi | Oracle | Shuffled | Uniform | Zero | Transposed |
|---|---|---|---|---|---|---|
| random | 6.32 [5.96, 6.68] | 0.11 [0.04, 0.17] | -2.89 [-3.08, -2.72] | -1.23 [-1.36, -1.11] | -5.71 [-6.09, -5.34] | -3.63 [-3.89, -3.39] |
| grid | 6.35 [6.01, 6.71] | 0.24 [0.17, 0.30] | -4.74 [-5.04, -4.47] | -1.50 [-1.63, -1.38] | -5.83 [-6.20, -5.47] | -5.83 [-6.20, -5.49] |

Draft 3: oracle +0.48, shuffled -6.37, uniform -2.42, zero -5.22, transposed -7.44.

## Homogeneous benchmark (SI-SDRi overall; per level; per T60)

- girnet_xcov (new): overall 3.84; level {'-10dB': 5.95, '-15dB': 5.3, '-20dB': 4.47, '-25dB': 3.66, '-30dB': 2.95, '-35dB': 2.25, '-40dB': 1.52, '-5dB': 5.5, '0dB': 2.9}; rt60 {'0.2s': 4.25, '0.4s': 3.82, '0.6s': 3.87, '0.8s': 3.37, '0s': 3.86}
- girnet_bf16 (Draft 3): overall 3.42; level {'-10dB': 5.54, '-15dB': 4.78, '-20dB': 3.95, '-25dB': 3.15, '-30dB': 2.59, '-35dB': 2.07, '-40dB': 1.57, '-5dB': 4.87, '0dB': 2.26}; rt60 {'0.2s': 3.81, '0.4s': 3.31, '0.6s': 3.49, '0.8s': 2.97, '0s': 3.52}
- attention_bf16 (Draft 3): overall 3.67; level {'-10dB': 5.79, '-15dB': 5.21, '-20dB': 4.43, '-25dB': 3.66, '-30dB': 2.98, '-35dB': 2.3, '-40dB': 1.62, '-5dB': 5.19, '0dB': 1.86}; rt60 {'0.2s': 4.12, '0.4s': 3.6, '0.6s': 3.61, '0.8s': 3.14, '0s': 3.9}
- tac_bf16 (Draft 3): overall 2.81; level {'-10dB': 4.94, '-15dB': 4.38, '-20dB': 3.63, '-25dB': 2.85, '-30dB': 2.12, '-35dB': 1.21, '-40dB': -0.2, '-5dB': 4.52, '0dB': 1.87}; rt60 {'0.2s': 3.14, '0.4s': 2.74, '0.6s': 2.83, '0.8s': 2.39, '0s': 2.96}
- local_bf16 (Draft 3): overall 1.15; level {'-10dB': 1.89, '-15dB': 2.31, '-20dB': 2.25, '-25dB': 1.79, '-30dB': 1.28, '-35dB': 0.57, '-40dB': -0.33, '-5dB': 0.82, '0dB': -0.28}; rt60 {'0.2s': 1.09, '0.4s': 1.13, '0.6s': 1.34, '0.8s': 1.18, '0s': 0.99}

## Sanidha (6 leave-one-performance-out folds)

- frozen (random test): delta_sisdr 2.27 [1.30, 3.30], delta_sir 8.64 [8.32, 8.90], sar_out 13.41 [12.13, 14.60]
- fine-tuned (random test): delta_sisdr 9.95 [9.50, 10.41], delta_sir 17.74 [17.37, 18.23], sar_out 15.34 [14.12, 16.44]
- graph raw: r 0.71 [0.65, 0.76], order 0.77 [0.74, 0.79], strongest 0.44 [0.41, 0.47], MAE 6.08 [5.57, 6.58]
- graph calibrated: r 0.71 [0.65, 0.76], order 0.77 [0.74, 0.79], strongest 0.44 [0.41, 0.47], MAE 6.09 [5.67, 6.54]
- frozen_test_grid: mean SI-SDRi over 6 folds = 1.73
- finetuned_test_grid: mean SI-SDRi over 6 folds = 9.18
- finetuned grid graph (mean over folds): r_within 0.712, r_pooled 0.702, pair_order 0.795, strongest 0.472, mae_db 7.035, slope 0.463, intercept_db -10.035

Draft 3: frozen 0.30, fine-tuned 8.42 dB; r 0.77, order 83.6%, strongest 44.6%, MAE 5.9 (calibrated 6.0).

## Saraga (real concerts, reference-free)

```json
{
 "protocol": "reference-free real-recording directed bleed demonstration",
 "claim_boundary": "relative model-derived bleed burden and within-microphone attribution; not physical SIR or contamination percentage",
 "source_order": [
  "vocals",
  "violin",
  "mridangam",
  "ghatam"
 ],
 "recordings": 46,
 "concerts": 5,
 "segments": 900,
 "activity_threshold_dbfs": -50.0,
 "manifest": {
  "path": "paper_spl/external_carnatic/saraga/real_recordings.jsonl",
  "sha256": "0f607f1e2522cbdd8a152b3ed293ca4ac32fa5325267ac78fe5bfc0e7fa6c464"
 },
 "calibration": {
  "path": "full/sanidha/calibration_by_fold.csv",
  "sha256": "ae3ff98e035f19af138d638bdd1513ffd15c4f19dced8eccb7e2eb2850f6a03e",
  "method": "fold-specific global affine dB calibration fit on held-out Sanidha validation performances"
 },
 "bleed_burden_definition": "B_i=sum_{j!=i}(Ahat_ij^2)",
 "relative_attribution_definition": "P_i<-j=Ahat_ij^2/sum_{k!=i}(Ahat_ik^2)",
 "global_burden": {
  "median": 0.037637777626514435,
  "interquartile_range": [
   0.026779859326779842,
   0.0515459468588233
  ]
 },
 "representative": {
  "recording_id": "c9093a163392419e",
  "segment_index": 396,
  "recording": "Rama Rama Guna Seema"
 }
}
```

## Runs

| Run | Params | Epochs | Best epoch |
|---|---|---|---|
| girnet (B) | 15725218 | 144 | 123 |
| attention | 15916641 | 141 | 120 |
| girnet_homogeneous | 15725218 | 87 | 66 |
| girnet_no_adj | 15725218 | 157 | 136 |
| girnet_no_hsic | 15725218 | 144 | 123 |
| sanidha/fold_00 | 15725218 | 79 | 66 |
| sanidha/fold_01 | 15725218 | 76 | 63 |
| sanidha/fold_02 | 15725218 | 80 | 78 |
| sanidha/fold_03 | 15725218 | 80 | 77 |
| sanidha/fold_04 | 15725218 | 80 | 77 |
| sanidha/fold_05 | 15725218 | 80 | 75 |
| baseline/cae | 1081028 | 47 | 26 |
| baseline/cganir | 7701825 | 29 | 8 |
| baseline/htdemucs | 41984456 | 38 | 17 |

Pipeline jobs failed/blocked: none

