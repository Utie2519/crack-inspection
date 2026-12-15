# Crack Detection and Measurement for Road Inspection

Segment cracks in pavement photos, then **measure** each crack (length and width,
in pixels or millimetres) and grade its severity. The project also tests how well
the models **generalize to a dataset they were not trained on**, finds why they
fail, and fixes most of the gap.

![Example result](assets/example_overlay.jpg)

```
photo ──► U-Net++ ──► crack mask ──► join fragments ──► skeleton + distance transform ──► length, width (px)
                                                                                    │
                                                  pinhole camera model / ruler ─────┴──► mm ──► severity
```

## Key results

| | DeepCrack test IoU | CRACK500 test IoU | CRACK500 recall |
|---|---|---|---|
| Trained on DeepCrack only | 0.720 | 0.360 | 0.40 |
| **Trained on DeepCrack + CRACK500** | **0.716** | **0.594** | **0.77** |

- On its own dataset, the model reaches **0.72 IoU / 0.84 F1**.
- On an unseen dataset, performance **dropped by half**. Error analysis traced this to
  coarse asphalt textures that never appeared in training.
- Mixed-domain training raised unseen-dataset IoU **from 0.36 to 0.59** and **doubled
  recall**, with **no loss** on the original dataset.
- Crack length is measured to within **±4%** on shapes of known size.

## 1. Model comparison (trained and tested on DeepCrack)

| Model | Encoder | Val IoU | Test IoU | Test F1 | Precision | Recall | Speed (T4 GPU) |
|---|---|---|---|---|---|---|---|
| U-Net | ResNet34 | 0.742 | 0.708 | 0.829 | 0.900 | 0.768 | **67 FPS** |
| U-Net++ | EfficientNet-B3 | 0.747 | **0.720** | **0.837** | **0.925** | 0.765 | 38 FPS |
| DeepLabV3+ | ResNet50 | 0.705 | 0.682 | 0.811 | 0.877 | 0.754 | 46 FPS |

*Input 448×448, threshold 0.5, 40 epochs, Dice + BCE loss, AdamW, cosine learning-rate schedule.*

**Observations**
- U-Net and U-Net++ are **within run-to-run variation** on this dataset. Retraining
  U-Net changed its test IoU by about 1.5 points, which is larger than the gap between them.
- U-Net is almost **twice as fast**, so it is the practical choice for on-device use.
- DeepLabV3+ is weakest. A likely reason is that its decoder upsamples from a
  coarse (1/4) resolution, which hurts very thin structures like cracks.
- All models have **high precision but lower recall (≈0.77)**: they mostly *miss*
  thin, faint cracks rather than raising false alarms.

### Threshold check
The decision threshold was chosen on the **validation** set, not the test set.
Validation F1 was highest at 0.5, so 0.5 was kept. Interestingly, on the test split
a lower threshold (0.3) would have scored slightly higher. Validation and test
behave differently (validation leans towards over-prediction, test towards
under-prediction), a first sign of distribution shift even inside one dataset.

## 2. Cross-dataset generalization

All three models, trained on DeepCrack, were tested on the **CRACK500** test set
(1,124 images) without retraining:

| Model | DeepCrack test IoU | CRACK500 IoU | Precision | Recall |
|---|---|---|---|---|
| U-Net | 0.708 | 0.193 | 0.254 | 0.448 |
| U-Net++ | 0.720 | **0.360** | 0.766 | 0.404 |
| DeepLabV3+ | 0.682 | 0.221 | 0.270 | 0.549 |

- Every model loses at least half its accuracy on the new dataset.
- **U-Net++ generalizes almost 2× better than U-Net**, even though they were tied on
  DeepCrack. Testing on a single dataset hides this difference.

### Error analysis
Per-image analysis on 113 CRACK500 test images (every 10th image):
- **Median predicted area / true area = 0.51.** On a typical image the model finds
  only half of the crack, so the main failure is **missed cracks**.
- The worst images all have **coarse, stony asphalt textures** with faint cracks, a
  surface type absent from DeepCrack. On these the model predicted nothing at all.
- About **11% of images** had predictions more than 3× the true crack area. These few
  images produce most of the false-positive pixels behind the low overall precision.

![Missed cracks on coarse texture](assets/error_analysis.jpg)
*Photo | ground truth | prediction (DeepCrack-only model).*

### Fix: mixed-domain training
U-Net++ was retrained on DeepCrack + CRACK500 training images together
(2,151 training, 393 validation images, 30 epochs):

| | DeepCrack test | | CRACK500 test | | |
|---|---|---|---|---|---|
| **Training data** | **IoU** | **F1** | **IoU** | **F1** | **Recall** |
| DeepCrack only | 0.720 | 0.837 | 0.360 | 0.529 | 0.40 |
| DeepCrack + CRACK500 | 0.716 | 0.834 | **0.594** | **0.745** | **0.77** |

The gap came from **limited training diversity, not model capacity**: the same
architecture handles both surface types once it has seen both.

![Before and after mixed training](assets/before_after_mix.jpg)

## 3. Crack measurement

`measure.py` turns a predicted mask into per-crack measurements:

1. **Join fragments.** Predicted masks often break one real crack into pieces. Pieces
   closer than 12 px are grouped as one crack. Gaps are not counted in the length.
2. **Length.** The crack is thinned to a 1-pixel centreline (skeleton). Short side
   branches (spurs) are pruned. Length uses the **Vossepoel–Smeulders estimator**,
   which corrects the ~8% overestimate of naive pixel counting on slanted cracks.
3. **Width.** A distance transform gives each crack pixel's distance to the nearest
   background pixel. On the centreline, width ≈ 2 × distance − 1. The 95th
   percentile is reported as max width.
4. **Pixels → millimetres.** Either from a reference object (a ruler in the photo),
   or from the **pinhole camera model**:
   `GSD = distance / focal_px`, with `focal_px = focal_mm × image_width_px / sensor_width_mm`.
5. **Severity.** Graded from max width (thresholds in `SEVERITY_MM`).

### Accuracy on shapes of known size

| Crack width | Length error across angles 0°–70° |
|---|---|
| 3 px | −2.0% to +1.6% |
| 7 px | −1.8% to +3.0% |
| 15 px | −1.7% to +3.7% |

Before spur pruning and the length estimator were added, the error on wide, slanted
cracks was up to +9%. A 90° arc of known length measured 472.3 px vs. 471.2 px true.
Run the check yourself with `python tests/test_measure.py`.

### Effect of fragment joining

| Setting | Cracks reported on a network-cracking image |
|---|---|
| Raw connected components | 18 |
| + remove pieces < 150 px | 11 |
| + join pieces within 12 px | **4** (matches visual inspection) |

![Fragment joining](assets/fragment_joining.jpg)

## Limitations
- **Millimetre accuracy has not yet been checked on real photos.** It has only been
  validated on synthetic shapes; a real-photo comparison against ruler readings is planned.
- Widths below about 2 px cannot be measured reliably, so the camera must be close enough.
- The pinhole conversion assumes the camera faces the surface straight on. An angled
  camera needs perspective correction (homography), which is not implemented yet.
- Severity thresholds are placeholders and should be set from an inspection standard.
- Thin, faint hairline cracks are still the most common miss (recall ≈ 0.77–0.80).
- Results are from single training runs; run-to-run variation is about ±1.5 IoU points.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | Arranges a dataset into `data/{train,val,test}/{images,masks}` |
| `dataset.py` | Data loading and augmentation (lighting, shadows, motion blur) |
| `train.py` | Trains a segmentation model, logs IoU/F1, saves `best.pt` |
| `evaluate.py` | Tests a checkpoint on any test split |
| `measure.py` | Mask → per-crack length, width, severity |
| `predict.py` | Full-resolution tiled prediction + measurement report (CSV + overlays) |
| `app.py` | Gradio demo |
| `make_assets.py` | Generates the images used in this README |
| `tests/test_measure.py` | Measurement accuracy check |

## How to reproduce

Tested on Google Colab with a T4 GPU.

```bash
pip install -r requirements.txt

# DeepCrack
git clone https://github.com/yhlleo/DeepCrack
unzip DeepCrack/dataset/DeepCrack.zip -d deepcrack_raw
python prepare_data.py --images deepcrack_raw/train_img --masks deepcrack_raw/train_lab --out data --split 0.85 0.15 0
python prepare_data.py --images deepcrack_raw/test_img  --masks deepcrack_raw/test_lab  --out data --split 0 0 1

# Train and evaluate
python train.py --data data --arch unetplusplus --encoder efficientnet-b3 --epochs 40
python evaluate.py --ckpt runs/<run>/best.pt --data data/test

# Measure cracks in your own photos (mm scale from a ruler in the shot)
python predict.py --ckpt runs/<run>/best.pt --input photos/ --out report --mm-per-px 0.25
```

CRACK500 comes in the dataset bundle linked from
[fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection).
Its photos (`.jpg`) and masks (`.png`) share one folder, so separate them into
`images/` and `masks/` before running `prepare_data.py`.

## Datasets and credits
- **DeepCrack**: Liu et al., *DeepCrack: A deep hierarchical feature learning
  architecture for crack segmentation*, Neurocomputing, 2019. [GitHub](https://github.com/yhlleo/DeepCrack)
- **CRACK500**: Zhang et al., *Road crack detection using deep convolutional neural
  network*, ICIP 2016; Yang et al., *Feature Pyramid and Hierarchical Boosting Network
  for Pavement Crack Detection*, IEEE T-ITS, 2019.
- Models built with [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch).
- Length estimator: Vossepoel & Smeulders, *Vector code probability and metrication
  error in the representation of straight lines of finite length*, Computer Graphics
  and Image Processing, 1982.
