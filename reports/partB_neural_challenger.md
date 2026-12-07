# Part B - Neural-network challenger

## Task 17: PyTorch cancellation challenger architecture

The train and test splits were loaded from data/train.csv and data/test.csv. The saved Stage 2 cancellation pipeline (models/cancel_pipeline.joblib) supplied its already-fitted feature builder and preprocessing steps; these steps were not refitted. Both transformed splits were converted to dense float32 arrays.

| Dense split | Rows | Preprocessed features |
|---|---:|---:|
| Training | 9568 | 29 |
| Test | 2392 | 29 |

CancelRiskMLP subclasses torch.nn.Module. Its architecture is input (29) -> Linear(64) -> BatchNorm1d(64) -> ReLU -> Linear(32) -> BatchNorm1d(32) -> ReLU -> Linear(1). The output is one logit. Every linear layer uses He/Kaiming initialization; linear biases are initialized to zero.

Parameter count by formula: linear weights and biases = (29 x 64 + 64) + (64 x 32 + 32) + (32 x 1 + 1) = 4033; BatchNorm scale and shift = 2 x 64 + 2 x 32 = 192; total = 4225.

Parameter count by PyTorch: sum(p.numel() for p in model.parameters()) = 4225. The required equality assertion passed: 4225 = 4225.

## Task 18: Class-weighted binary loss and Adam training

The Stage 2 train/test splits and the already-fitted feature builder and preprocessor from models/cancel_pipeline.joblib were reused; preprocessing was not refitted. Dense float32 feature shapes were training (9568, 29) and test (2392, 29). Test features were transformed for split parity and were not used in training.

The training labels contain 8,942 non-cancelled orders and 626 cancelled orders. The positive-class weight was derived from training labels only: negatives / positives = 8942 / 626 = 14.284345.

The network returns a single logit. Training used torch.nn.BCEWithLogitsLoss(pos_weight=14.284345), which applies sigmoid internally, and torch.optim.Adam with learning rate 0.001. Reproducible training settings were seed 42, 20 epochs, and batch size 128. The optimizer performed 1,500 parameter updates. Final-epoch weighted training loss was 0.831816. No test labels or test metrics were used for fitting.

