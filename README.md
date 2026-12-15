# Crack detection and measurement for road and bridge inspection

Segment cracks in photos of concrete and asphalt, then **measure** each crack
(length and width in millimetres) and grade its severity. Most crack-detection
projects stop at a mask. Inspectors need numbers, and getting from pixels to
millimetres uses the pinhole camera model.

```
photo ──► U-Net / SegFormer ──► crack mask ──► skeleton + distance transform ──► length, width (px)
                                                                     │
                                       pinhole model / reference ────┘──► mm  ──► severity
```

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Arranges a downloaded dataset into `data/{train,val,test}/{images,masks}` |
| `dataset.py` | Data loading and augmentation (lighting, shadows, motion blur) |
| `train.py` | Trains a segmentation model, logs IoU/F1, saves `best.pt` |
| `evaluate.py` | Tests a checkpoint on any test split, including a *different* dataset |
| `measure.py` | Mask → per-crack length, width, severity (no deep learning) |
| `predict.py` | Full-resolution tiled prediction + measurement report (CSV + overlays) |
| `app.py` | Gradio demo for Hugging Face Spaces |
| `tests/test_measure.py` | Measurement accuracy check on shapes of known size |

## Step-by-step plan

### Week 1: data and baseline
1. Open a **Kaggle notebook** with a free GPU (Settings → Accelerator → GPU T4/P100).
   Upload this folder, then run `pip install -r requirements.txt`.
2. Get the datasets:
   - **CRACK500**: pavement photos with pixel masks (github.com/fyangneil/pavement-crack-detection, or search "CRACK500" on Kaggle Datasets and add it to the notebook).
   - **DeepCrack**: github.com/yhlleo/DeepCrack. Keep this one for testing only.
3. Arrange them:
   ```bash
   python prepare_data.py --images <crack500 images> --masks <crack500 masks> --out data
   python prepare_data.py --images <deepcrack images> --masks <deepcrack masks> --out data_deepcrack --split 0 0 1
   ```
4. Baseline:
   ```bash
   python train.py --data data --arch unet --encoder resnet34 --epochs 40
   ```

### Week 2: model comparison and measurement
5. Train 2–3 more models and fill in the table below:
   ```bash
   python train.py --data data --arch unetplusplus --encoder efficientnet-b3
   python train.py --data data --arch deeplabv3plus --encoder resnet50
   python train.py --data data --arch segformer --encoder mit_b2   # if your smp version has it
   ```
6. Check the measurement code: `python tests/test_measure.py`. Put the error
   table in your write-up (currently within ±4% for length at all angles).

### Week 3: generalization and real photos
7. **Cross-dataset test**, the most interesting result:
   ```bash
   python evaluate.py --ckpt runs/<best>/best.pt --data data/test
   python evaluate.py --ckpt runs/<best>/best.pt --data data_deepcrack/test
   ```
   Expect a big drop on DeepCrack. Explain why (different surfaces, lighting,
   crack widths), then try to narrow the gap: stronger augmentation, or train
   on both datasets.
8. **Real validation:** photograph 10–15 real cracks with a ruler in the frame.
   Measure the widest point with the ruler or a crack-width card, run
   `predict.py --mm-per-px <from ruler>`, and compare. This table of measured vs.
   predicted widths is your strongest evidence.

### Week 4: demo and write-up
9. `python app.py --ckpt runs/<best>/best.pt` → deploy to a Hugging Face Space.
10. Write the README results section and a 3–4 page report. Record a 1-minute demo video.

## Results (fill in)

| Model | Encoder | Val IoU | Val F1 | Test IoU (CRACK500) | Test IoU (DeepCrack, unseen) | FPS |
|---|---|---|---|---|---|---|
| U-Net | ResNet34 | | | | | |
| U-Net++ | EfficientNet-B3 | | | | | |
| DeepLabV3+ | ResNet50 | | | | | |

Measurement on real photos:

| Photo | Ruler width (mm) | Predicted width (mm) | Error |
|---|---|---|---|

## How the measurement works

- **Length:** the crack is thinned to a 1-pixel centreline (skeleton). Short side
  branches at thick corners are pruned. Length uses the Vossepoel–Smeulders
  estimator, which corrects the ~8% overestimate of naive pixel-step counting
  on slanted cracks.
- **Width:** a distance transform gives each crack pixel's distance to the
  nearest background pixel. On the centreline, width ≈ 2 × distance − 1. The
  95th percentile is reported as max width (robust to blobs at junctions).
- **Pixels → mm:** either from a reference object (`--mm-per-px`), or from the
  pinhole model: `GSD = distance / focal_px`, with
  `focal_px = focal_mm × image_width_px / sensor_width_mm`. This assumes the
  camera faces the surface straight on.
- **Severity:** thresholds on max width in `measure.py` (`SEVERITY_MM`) are
  placeholders. Replace them with values from a real inspection standard and cite it.

## Limitations to state honestly
- Width below ~2 px can't be measured reliably, so the camera must be close enough.
- An angled camera breaks the single-scale assumption. Fixing this with a homography is a good extension.
- Shadows, joints, stains and tyre marks can look like cracks. Show failure cases.

## Possible extensions
- Correct perspective with a homography from four known points.
- Stitch drone frames into a mosaic and map cracks onto it (links back to the BEV stitching work).
- Export to ONNX and report speed on CPU or a Jetson.
