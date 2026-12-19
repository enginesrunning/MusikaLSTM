| run | test_examples | test_loss | top1_% | top3_% | top5_% |
|---|---|---|---|---|---|
| baseline | 3273 | 4.1960 | 13.3 | 27.3 | 36.5 |
| embedding | 3273 | 3.5501 | 22.9 | 39.8 | 48.7 |
| emb-dropout50 | 3273 | 3.5993 | 22.4 | 38.8 | 47.8 |
| emb-small | 3273 | 3.4680 | 24.7 | 41.9 | 50.7 |
| emb-batchnorm | 3273 | 8.0165 | 1.9 | 4.7 | 7.9 |
| emb-layernorm | 3273 | 4.6937 | 7.2 | 18.5 | 25.2 |
| emb-small-layernorm | 3273 | 3.5247 | 25.1 | 41.4 | 50.8 |
| always most common chord | 3273 | – | 7.2 | 17.4 | 25.2 |
