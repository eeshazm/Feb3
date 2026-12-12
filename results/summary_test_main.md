Results on 96 test queries

| Method | Top-1 | Recall@5 | Recall@10 | Recall@20 | MRR |
| --- | --- | --- | --- | --- | --- |
| TF-IDF | 0.240 | 0.458 | 0.510 | 0.531 | 0.331 |
| CE pretrained | 0.188 | 0.333 | 0.417 | 0.531 | 0.255 |
| CE fine-tuned (random negs, 3 ep) | 0.292 | 0.427 | 0.458 | 0.531 | 0.349 |

McNemar's test on top-1 (b = only first right, c = only second right)

| Comparison | b | c | p-value | Significant (p < 0.05) |
| --- | --- | --- | --- | --- |
| TF-IDF vs CE pretrained | 13 | 8 | 0.3833 | no |
| TF-IDF vs CE fine-tuned (random negs, 3 ep) | 7 | 12 | 0.3593 | no |
| CE pretrained vs CE fine-tuned (random negs, 3 ep) | 2 | 12 | 0.0129 | yes |
