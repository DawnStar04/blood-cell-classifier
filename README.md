# Blood Cell Classifier

Classifies microscope images into 8 blood cell types. Compares a CNN trained from scratch with a fine-tuned ResNet-18, then exports the ResNet-18 to ONNX, quantizes it to INT8 and serves it with FastAPI.

**Data:** [BloodMNIST](https://medmnist.com/), about 17,000 images, using the official train/validation/test split. Downloaded automatically on first run.

## Results

Trained on Google Colab for 15 epochs at 64x64, seed 42.

| Model | Val macro-F1 | Test macro-F1 | Test accuracy | Checkpoint |
|---|---|---|---|---|
| Small CNN, from scratch | 0.987 | 0.985 | 98.4% | 1.6 MB |
| ResNet-18, fine-tuned | 0.987 | 0.984 | 98.4% | 44.8 MB |

The small CNN matched the fine-tuned ResNet-18 while being about 28x smaller. These are single runs, so the 0.001 gap is too small to call a winner. The hardest pair for ResNet-18 was neutrophils and immature granulocytes: 25 of its 55 test errors.

| Runtime (CPU, 1 thread, batch 1) | Size (MB) | Median latency (ms) | Test macro-F1 |
|---|---|---|---|
| PyTorch FP32 | 44.8 | 22.56 | 0.9845 |
| ONNX FP32 | 44.8 | 5.28 | 0.9845 |
| ONNX INT8 | 11.3 | 2.32 | 0.9825 |

This table is for ResNet-18.

## Run it

On Colab, open `notebooks/train_colab.ipynb` and choose a GPU runtime. Locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                                    # quick check on synthetic data

python -m bloodcells.train --model small_cnn
python -m bloodcells.train --model resnet18
mlflow ui --backend-store-uri sqlite:///mlflow.db   # needs: pip install mlflow

python -m bloodcells.evaluate --checkpoint artifacts/resnet18.pt
python -m bloodcells.export_onnx --checkpoint artifacts/resnet18.pt
uvicorn api.main:app                                # then open http://localhost:8000/docs
```

With Docker, after the export step:

```bash
docker build -t blood-cells . && docker run -p 8000:8000 blood-cells
```

## Experiments

Change one thing at a time. Choose the winner on **validation** macro-F1 and use the test set only at the end.

| Question | Command | Val macro-F1 | What I learned |
|---|---|---|---|
| Does pretraining help? | `--model resnet18 --no-pretrained` | Not run yet | |
| Does augmentation help? | `--model resnet18 --no-augment` | 0.977, against 0.987 with it | Yes. Without it, training F1 reached 0.999 while validation stalled, a sign of overfitting. |
| Smaller learning rate? | `--model resnet18 --lr 3e-4` | Not run yet | |
| Same rate for all layers? | `--model resnet18 --backbone-lr-factor 1` | Not run yet | |
| More dropout? | `--model resnet18 --dropout 0.5` | Not run yet | |

Add `--out artifacts/<name>.pt` to each run, or it overwrites the last checkpoint.

## Design choices

- **Macro-F1, not only accuracy:** classes are uneven, and macro-F1 counts each one equally.
- **Smaller learning rate for pretrained layers:** they already hold useful features, while the new head starts from random weights.
- **Static quantization, calibrated on training images:** suits CNNs, and avoids leaking test data.
- **One preprocessing function** for training, evaluation and the API, so they can't drift apart.

## Limitations

A learning project, not a medical device. All images come from one source, so scores may not carry over to other microscopes, stains or hospitals.

Grad-CAM heatmaps for ResNet-18 are very coarse at the default 64px, because its last feature map is only 2x2. Train with `--image-size 224` (7x7) before drawing conclusions from them.
