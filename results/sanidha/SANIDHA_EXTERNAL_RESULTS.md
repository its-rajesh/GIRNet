# Sanidha controlled cross-domain validation

Six performance-level folds; every performance is test data exactly once. Calibration is fit only on the fold's separate validation performance. Intervals use 20,000 complete-performance bootstrap replicates.

| Quantity | Fine-tuned GIRNet | Paired change from frozen GIRNet |
|---|---:|---:|
| SI-SDRi (dB) | 9.946 [9.496, 10.414] | 7.673 [6.311, 8.960] |
| SIRi (dB) | 17.745 [17.371, 18.227] | 9.101 [8.580, 9.703] |
| SAR (dB) | 15.339 [14.125, 16.444] | 1.930 [1.105, 2.715] |

| Graph metric | Raw | Validation-calibrated |
|---|---:|---:|
| Within-mixture Pearson | 0.708 [0.652, 0.764] | 0.708 [0.652, 0.764] |
| Pair-order accuracy | 0.766 [0.741, 0.793] | 0.766 [0.741, 0.793] |
| Strongest-edge accuracy | 0.441 [0.407, 0.472] | 0.441 [0.407, 0.472] |
| Edge MAE (dB) | 6.085 [5.567, 6.577] | 6.094 [5.668, 6.544] |

Absolute physical interpretation is permitted only if held-out calibrated MAE/correlation are adequate. Otherwise, use ordering and relative-attribution language.
