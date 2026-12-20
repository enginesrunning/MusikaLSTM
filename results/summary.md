| run | epochs_run | best_epoch | best_val_loss | val_accuracy_at_best | train_loss_at_best | train_accuracy_at_best |
|---|---|---|---|---|---|---|
| baseline | 74 | 54 | 3.9936 | 0.1503 | 3.8149 | 0.1574 |
| embedding | 38 | 18 | 3.2701 | 0.2555 | 3.2059 | 0.2655 |
| emb-dropout50 | 48 | 28 | 3.3144 | 0.2552 | 3.303 | 0.2651 |
| emb-small | 42 | 22 | 3.1978 | 0.274 | 3.0197 | 0.2967 |
| emb-batchnorm | 21 | 1 | 8.018 | 0.0164 | 4.6351 | 0.1305 |
| emb-layernorm | 37 | 17 | 4.5479 | 0.0696 | 4.564 | 0.0622 |
| emb-small-layernorm | 37 | 17 | 3.2419 | 0.2768 | 3.0234 | 0.3048 |
| emb-small-seq32 | 42 | 22 | 3.2094 | 0.2762 | 3.0225 | 0.2964 |
| emb-small-transpose | 33 | 13 | 3.0957 | 0.2988 | 3.1247 | 0.316 |
| emb-small-transpose-seq32 | 32 | 12 | 3.0919 | 0.3008 | 3.165 | 0.3081 |
| emb-small-transpose-seq32-e128 | 32 | 12 | 3.0472 | 0.3107 | 3.1208 | 0.3149 |
| emb-small-transpose-seq32-e32 | 36 | 16 | 3.078 | 0.3001 | 3.1105 | 0.3168 |
| emb-transpose-seq32 | 32 | 12 | 3.1351 | 0.2953 | 3.2061 | 0.3035 |
