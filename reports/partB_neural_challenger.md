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

## Task 19: Mini-batch training and validation

Step 17's dense Stage 2 features were regenerated with the already-fitted Stage 2 preprocessing. Their shapes are training (9568, 29) and held-out test (2392, 29); preprocessing was not refitted. Step 18's loss and Adam settings were reused. Its trained weights were not reused because that run saw the full training set, including rows assigned to this validation holdout; a fresh Step 17 model was initialized for this leakage-safe validation run.

A stratified split of the Stage 2 training rows used test_size=0.20 and random_state=42: model-fit rows=7,654 (class 0=7,153, class 1=501); validation rows=1,914 (class 0=1,789, class 1=125). The positive-class weight was computed from the model-fit partition only: 7153 / 501 = 14.277445.

The training DataLoader used batch_size=256 and shuffle=True. Each batch followed the required order: optimizer.zero_grad(), forward pass, loss calculation, backward pass, optimizer.step(). Step 18's 20-epoch schedule, Adam learning rate 0.001, and weighted BCEWithLogitsLoss were reused. Total optimizer updates: 600; final epoch weighted training loss: 0.861390.

Validation used a DataLoader with shuffle=False. The model was set to evaluation mode and validation ran inside torch.no_grad(), with no optimizer updates. Weighted validation BCE loss: 1.204783. The Stage 2 test split was not used for fitting or validation.

The trained model state, optimizer state, split indices, weighting value, and configuration were saved to models/cancel_risk_neural_challenger_step19.pt for the next stage.

## Task 20: Scheduler and early stopping

Task 20 reused the Stage 2 fitted preprocessing and Step 19 split indices. Only data/train.csv was read; test data was not accessed. The same Step 17 feature order was verified (29 features). A fresh model was initialized so monitoring starts at epoch 1.

ReduceLROnPlateau settings: mode=max, factor=0.5, patience=3. Early stopping monitors validation PR-AUC with patience=8; maximum epochs=60. Learning rates below are those used during each epoch. LR changes: after epoch 12: 0.001 -> 0.0005; after epoch 16: 0.0005 -> 0.00025

Best epoch: 8; best validation PR-AUC: 0.183069; epochs completed: 16. Stopping reason: Early stopping: validation PR-AUC did not improve for 8 consecutive epochs.

| Epoch | Training loss | Validation PR-AUC | Learning rate used |
|---:|---:|---:|---:|
| 1 | 1.335024 | 0.138887 | 0.001 |
| 2 | 1.171610 | 0.148551 | 0.001 |
| 3 | 1.115099 | 0.161310 | 0.001 |
| 4 | 1.086175 | 0.166729 | 0.001 |
| 5 | 1.056453 | 0.171088 | 0.001 |
| 6 | 1.039501 | 0.176605 | 0.001 |
| 7 | 1.016161 | 0.175389 | 0.001 |
| 8 | 1.005612 | 0.183069 | 0.001 |
| 9 | 0.992155 | 0.180219 | 0.001 |
| 10 | 0.978421 | 0.177733 | 0.001 |
| 11 | 0.967573 | 0.178707 | 0.001 |
| 12 | 0.953743 | 0.182294 | 0.001 |
| 13 | 0.941429 | 0.179728 | 0.0005 |
| 14 | 0.933157 | 0.182082 | 0.0005 |
| 15 | 0.926300 | 0.178989 | 0.0005 |
| 16 | 0.920772 | 0.182371 | 0.0005 |

Best weights were restored before capturing validation logits in eval mode with gradients disabled. The state_dict was saved to models/cancel_mlp.pt, reloaded into a fresh identical model, and parity was asserted with atol=1e-6, rtol=0. Maximum absolute logit difference: 0; assertion passed: True.

The fitted preprocessing and Step 19 split checkpoint remain unchanged for Step 21. Ordered feature-name SHA-256: f4b10174d09a797abe0c93b689d7e34d8e518cefd3acd6aad38de42792478351.

## Task 21: Validation threshold and held-out comparison

The neural threshold was selected only from Step 19 validation predictions using the existing cost rule: FN=INR 120, FP=INR 15, thresholds 0.05–0.95 in 0.01 increments. The validation-selected neural threshold was 0.68 (validation FN=73, FP=210). The saved Stage 2 threshold remained 0.12; its file was read only.

Both models were evaluated on the same 2,392 held-out test orders. The Stage 2 model used its saved classifier and fitted preprocessing; the neural model used the verified Step 20 checkpoint and the same preprocessing/feature order. Test data was accessed only after the neural threshold was fixed. Cost per 1,000 orders = 1000 × (120 × FN + 15 × FP) / N.

| Model | Threshold | PR-AUC | Recall | Precision | Accuracy | FN | FP | Cost INR/1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 classifier | 0.12 | 0.195787 | 0.350318 | 0.177994 | 0.851171 | 102 | 254 | 6709.866221 |
| Neural challenger | 0.68 | 0.154462 | 0.318471 | 0.172414 | 0.854933 | 107 | 240 | 6872.909699 |

Recommendation: Stage 2 classifier is the operating choice under the stated FN/FP cost rule. On the same 2,392 test orders, Stage 2 accuracy/PR-AUC were 0.8512/0.1958, while neural accuracy/PR-AUC were 0.8549/0.1545. At thresholds 0.12 and 0.68, costs were INR 6709.87 and INR 6872.91 per 1,000 orders. The Stage 2 classifier is more interpretable through its fitted coefficients; the MLP's nonlinear layers are less transparent. Accuracy is secondary because cancellations are the minority class.

