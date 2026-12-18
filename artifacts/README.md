# `artifacts/`: trained models

Loaded by `dq/dl_checks.py` on CPU. Trained in the project notebook (export in `docs/notebook/`) on the AG News training split.

| File | Size | Contents |
|---|---|---|
| `classifier.pt` | 25 MB | BiGRU news classifier weights |
| `autoencoder.pt` | 17 MB | Character n-gram denoising autoencoder weights |
| `vocab.json` | 0.3 MB | 30,000-token vocabulary for the classifier |
| `config.json` | 25 KB | Architecture, best hyperparameters, test metrics, autoencoder calibration |

## Model card

**BiGRU label auditor** (`NewsClassifier`)
- Embedding 200, bidirectional GRU hidden 128, dropout 0.3, 4 classes (World, Sports, Business, Sci/Tech), sequences up to 71 tokens.
- Training: label smoothing 0.1, learning rate 0.002 (best hyperparameters from the search).
- AG News test set: **accuracy 91.97%, macro F1 0.920**.
- Use: confident learning. A row is flagged when the model confidently predicts a class other than its label.

**Character autoencoder** (`CharAutoencoder`)
- Input: 4,096 hashed character 2 to 4-grams; hidden 512; bottleneck 64; dropout 0.2; input noise 0.1.
- Reconstruction error is calibrated per text-length bucket (median and MAD across 20 buckets); a robust z-score above 2.16 flags the row as garbled or off-domain.

**Not stored here:** Sentence-BERT `all-MiniLM-L6-v2` is downloaded from Hugging Face on first use (and baked into the Docker image); the duplicate Logistic Regression is trained at run time from the user's reviewed pairs.
