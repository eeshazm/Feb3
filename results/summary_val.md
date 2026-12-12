Results on 48 val queries

| Method | Top-1 | Recall@5 | Recall@10 | Recall@20 | MRR |
| --- | --- | --- | --- | --- | --- |
| TF-IDF | 0.292 | 0.458 | 0.562 | 0.625 | 0.365 |
| CE pretrained | 0.250 | 0.458 | 0.562 | 0.625 | 0.352 |
| CE fine-tuned (hard negs, 1 ep) | 0.125 | 0.458 | 0.521 | 0.625 | 0.254 |
| CE fine-tuned (hard negs, 2 ep) | 0.208 | 0.479 | 0.583 | 0.625 | 0.311 |
| CE fine-tuned (hard negs, 3 ep) | 0.125 | 0.500 | 0.583 | 0.625 | 0.273 |
| CE fine-tuned (random negs, 1 ep) | 0.229 | 0.500 | 0.542 | 0.625 | 0.330 |
| CE fine-tuned (random negs, 2 ep) | 0.250 | 0.500 | 0.542 | 0.625 | 0.349 |
| CE fine-tuned (random negs, 3 ep) | 0.312 | 0.521 | 0.521 | 0.625 | 0.385 |

Best fine-tuned setting on val (by MRR): CE fine-tuned (random negs, 3 ep)  (MRR 0.385)
Use these settings for the final test run.
