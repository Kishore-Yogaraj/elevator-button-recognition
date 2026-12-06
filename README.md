# Vision-Based Elevator Button Recognition

ME 597 course project. A perception system for indoor delivery robots that need to use ordinary elevators without an elevator API. Given one RGB image, it:

1. **finds the elevator panels** and labels each one as a **car (interior) panel** or a **hallway panel**,
2. **finds every button** on those panels,
3. **reads the floor number** on interior buttons with an OCR stage, and gives hallway buttons **Up/Down** from their vertical position (upper = Up, lower = Down, no arrow reading),
4. **selects the button for a requested floor**, or **rejects** the request when it isn't confident, since pressing the wrong button is worse than not pressing one.

The whole thing runs offline on a laptop against an existing dataset. No camera is needed.

> This repo implements **configuration 1** of the proposal (single-stage YOLO detector + OCR). It ships two interchangeable OCR stages:
> * **`crnn` (default):** a small CRNN text recognizer (CNN + BiLSTM + CTC, the standard OCR architecture) fine-tuned on this dataset's button crops. It reads whole numbers like "12" or "-1" with no class per floor and no digit segmentation.
> * **`easyocr`:** off-the-shelf [EasyOCR](https://github.com/JaidedAI/EasyOCR) with no training, kept as a baseline.
>
> Configurations 2 (Faster R-CNN + OCR) and 3 (YOLO + segmented-digit CNN) have stub classes with the same interfaces; see [Extending](#extending-the-other-two-configurations).

<!-- RESULTS_START -->
## Results (test split, 202 images, RTX 3050 Ti laptop)

![Example predictions](results/demo_grid.jpg)
*Blue = interior (car) panel, purple = hallway panel, green = floor button with the number read and its combined score, orange = Up/Down, grey = button found but not read (non-floor or unreadable).*

**Detection** (YOLO11s, fine-tuned from COCO, 1.25 h of training):

| class | precision | recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|
| button | 0.923 | 0.943 | **0.967** | 0.713 |
| car_panel | 0.836 | 0.905 | 0.908 | 0.663 |
| hall_panel | 0.677 | 0.600 | 0.593 | 0.406 |

**Recognition and selection**, CRNN (default) vs off-the-shelf EasyOCR (same detector, same test set):

| | CRNN (fine-tuned) | EasyOCR (baseline) |
|---|---|---|
| Full-number accuracy on ground-truth crops (1,194 floor buttons) | **71.7 %** | 31.8 % |
| Floor buttons: correct label, end-to-end (detection + OCR) | **69.0 %** | 32.0 % |
| Floor-request threshold (picked on val for ≤1 % wrong presses) | 0.71 | 0.85 |
| Floor requests answered correctly (coverage) | **53.4 %** (612) | 13.9 % (159) |
| Floor requests: wrong selections (of 1,349) | 20 (1.5 %) | 10 (0.7 %) |
| Up/Down requests: correct / wrong (of 236; threshold 0.60) | 28 / 1 | 27 / 1 |
| Inference time per image (detect + recognize) | **21 ms** | 245 ms |

**What this shows**
* Finding buttons is largely solved (97.8 % of floor buttons are detected at IoU ≥ 0.5). **Reading them is the bottleneck.** The dataset images are 416×416, so many labels are only a few pixels tall, and many of the CRNN's misses are crops a human can't read either. In those cases the CRNN outputs nothing, which leads to a safe reject rather than a wrong press.
* Fine-tuning the OCR on in-domain crops more than doubles accuracy over a general-purpose OCR and is about 13× faster.
* The selection threshold trades coverage for safety. See `results/test/selection_tradeoff.png`, and use `sweep_threshold.py --max-wrong` to move along that curve. Floor and Up/Down requests get **separate thresholds**, because their scores are built differently (detector × OCR confidence vs detector × hallway-panel confidence).
* **Hallway Up/Down** is conservative: only 1 wrong selection in 236 Up/Down requests, but only about 36 % coverage. Hallway panels are rare in the data (319 of 2,371 panels), so `hall_panel` is the weakest detector class and its confidence is often below the threshold. Single-button panels can't be resolved by position and are always rejected.
* **Known failure modes:** camera date stamps can be read as a "panel" of digits. Arrow-only hallway plates are occasionally missed. Up/Down buttons *inside* car panels are not handled, which is outside the proposal's assumption.
* **Caveat:** the split is random, not grouped by elevator, so these numbers are likely optimistic for unseen buildings. See [unseen-panel testing](#using-your-own-photos--an-unseen-panel-test-set).

Full metrics: [`results/test/summary.md`](results/test/summary.md) (CRNN) and [`results/test_easyocr/summary.md`](results/test_easyocr/summary.md) (baseline).
<!-- RESULTS_END -->

---

## Contents
1. [How it works](#how-it-works)
2. [Dataset](#dataset)
3. [Setup (step by step)](#setup-step-by-step)
4. [Running everything](#running-everything)
5. [What the outputs mean](#what-the-outputs-mean)
6. [Repository layout](#repository-layout)
7. [Using your own photos / an unseen-panel test set](#using-your-own-photos--an-unseen-panel-test-set)
8. [Extending: the other two configurations](#extending-the-other-two-configurations)
9. [Troubleshooting](#troubleshooting)
10. [Working together on GitHub](#working-together-on-github)
11. [Credits and licenses](#credits-and-licenses)

---

## How it works

```
RGB image
   │
   ▼
┌───────────────────────────────┐   classes: button, car_panel, hall_panel
│ Stage 1  YOLO11 detector      │   (fine-tuned from COCO weights)
└───────────────────────────────┘
   │ boxes + confidences
   ▼
group buttons into panels (button center inside panel box)
   │
   ├── hall_panel ─────► sort buttons top→bottom: top = UP, bottom = DOWN
   │
   └── car_panel ──────► crop each button ─► Stage 2 OCR (CRNN, or EasyOCR baseline)
                                             │
                                             ▼
                                   floor number + OCR confidence
   │
   ▼
score = detector conf × recognition conf
   │
   ▼
request "5"  ─►  best button labelled 5 with score ≥ threshold  ─►  SELECT  (else REJECT)
```

Why two stages: the detector learns *where* buttons are, and OCR reads *what* they say. We don't train a separate class for every floor number, which wouldn't scale as buildings get taller (see the proposal). The OCR reads character by character, so a floor number never seen in training (e.g. "73") can still be read.

**Why a fine-tuned OCR model:** the dataset images are 416×416, so a button is only about 25×35 pixels. Off-the-shelf EasyOCR mistakes the round bezel around the digit for a "0" and gets only ~30 % of floor numbers right, even after tuning the crop (see `results/test_easyocr/`). The CRNN is trained on the train split's button crops: numeric buttons with their number, and all other buttons (open, B1, arrows, blurred) with an *empty* label, so it learns to say nothing rather than guess. Boxes are randomly jittered during training to mimic imperfect detector boxes.

There is also a fallback from the proposal: a panel the detector calls "car" that holds exactly **two vertically stacked buttons with no readable number** is treated as a hallway panel.

## Dataset

**Elevator Button Recognition** by Sun Moon University, published on [Roboflow Universe](https://universe.roboflow.com/sun-moon-university/elevator-button-recognition) under **CC BY 4.0**. We download the YOLO export that is mirrored in [this GitHub repo](https://github.com/isharadilshanra/YOLOv10-Elevator-Button-Detection), so no Roboflow account is needed.

| | train | val | test |
|---|---|---|---|
| images | 1,412 | 405 | 202 |

All images are 416×416. There are about 22,800 boxes in total, and every box is labelled with the **text on the button** ("12", "B1", "open", "up", …, 368 distinct labels). About 12,000 are numeric floor buttons. 266 images show hallway Up/Down panels.

How we convert it (`scripts/prepare_data.py`):

* **Detector classes:** every pressable button becomes `button`. Non-buttons such as LEDs, displays, keyholes, speakers and printed text are dropped.
* **Panel boxes** aren't in the source data, so we derive them. Buttons closer than about 2 button-widths are grouped into one panel (connected components), and the panel box is the union of its buttons plus half a button of margin. A panel is a `hall_panel` if its buttons are Up/Down buttons (with at most one other button), otherwise a `car_panel`.
* **Recognition ground truth:** the original text of each button is kept in `data/processed/annotations.json`. In scope (per the proposal) are **numeric floor labels** (including negative ones like "-1") and **Up/Down**. Letter floors (B1, G, L), door, alarm and similar buttons are still detected as buttons but are not scored for recognition.
* **Split:** the dataset's own random train/val/test split. Because it's random, test panels aren't guaranteed to come from unseen elevators. See [unseen-panel testing](#using-your-own-photos--an-unseen-panel-test-set).

> The original plan was the Liu et al. 2021 dataset (3,718 images), but its download link (CUHK SharePoint) now returns 404. Many of the images in this dataset appear to come from that same collection.

## Setup (step by step)

Tested on Windows 11 with an NVIDIA RTX 3050 Ti Laptop GPU (4 GB). It also works on macOS and Linux, and on CPU only (training is much slower there).

### 0. Prerequisites
* **Python 3.10 – 3.13** ([python.org](https://www.python.org/downloads/)). On Windows, tick "Add python.exe to PATH" during install. Python 3.14 also worked for us if PyTorch has wheels for it.
* **Git** ([git-scm.com](https://git-scm.com/downloads))
* NVIDIA GPU (optional but recommended): an up-to-date NVIDIA driver. You do **not** need to install the CUDA toolkit separately; PyTorch bundles it.
* About 6 GB of free disk space (PyTorch is about 3 GB; the dataset and runs about 1 GB).

### 1. Get the code
```powershell
git clone https://github.com/Kishore-Yogaraj/elevator-button-recognition.git
cd elevator-button-recognition
```

### 2. Create a virtual environment and install PyTorch
Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or just call `.\.venv\Scripts\python.exe` directly instead of `python`.

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install **PyTorch**. Pick the line for your machine (or use the selector at [pytorch.org](https://pytorch.org/get-started/locally/)):
```powershell
# NVIDIA GPU (Windows / Linux)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# CPU only, or macOS
pip install torch torchvision
```
Check it:
```powershell
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```
`CUDA: True` means training will use your GPU.

### 3. Install the rest
```powershell
pip install -r requirements.txt
```

### 4. Check the install
```powershell
pytest -q
```
All tests should pass. They test the box, hallway and selection logic and need neither data nor a GPU.

## Running everything

Run all commands from the repo root with the venv active. The full sequence:

```powershell
python scripts/download_data.py        # ~110 MB -> data/raw/elevator_buttons
python scripts/prepare_data.py         # -> data/processed + configs/data.yaml
python scripts/train_detector.py --time 1.25   # 1.25 h on an RTX 3050 Ti -> weights/detector_best.pt
python scripts/train_recognizer.py     # ~15-40 min -> weights/recognizer_crnn.pt
python scripts/sweep_threshold.py      # pick selection threshold on VAL -> configs/selection_threshold.yaml
python scripts/evaluate.py             # all metrics on TEST -> results/test/
python scripts/run_pipeline.py data/processed/test/images --limit 20   # annotated pictures -> results/demo/
python scripts/select_button.py data/processed/test/images/<some image>.jpg --floor 5
```

Off-the-shelf OCR baseline (no recognizer training needed):
```powershell
python scripts/sweep_threshold.py --recognizer easyocr
python scripts/evaluate.py --recognizer easyocr          # -> results/test_easyocr/
```

### Skip training: use the released weights
Download `detector_best.pt` and `recognizer_crnn.pt` from the repo's **Releases** page into `weights/`. With the GitHub CLI:
```powershell
gh release download v1.0 --dir weights
```
Then run `download_data.py`, `prepare_data.py`, and from `sweep_threshold.py` onward.

### Useful options
| command | option | what it does |
|---|---|---|
| `train_detector.py` | `--model yolo11n.pt --epochs 5 --name smoke` | 5-minute smoke test |
| | `--batch 4` | if you get *CUDA out of memory* |
| | `--device cpu` | train without a GPU (slow) |
| `evaluate.py` | `--split val` | evaluate on validation instead |
| | `--device cpu` | measure CPU inference time |
| | `--limit 50` | quick partial run |
| `sweep_threshold.py` | `--max-wrong 0.005` | stricter safety target (fewer wrong presses, more rejects) |
| all inference scripts | `--recognizer easyocr` | use the off-the-shelf OCR instead of the CRNN |
| `train_recognizer.py` | `--epochs 20` | shorter recognizer training |
| `run_pipeline.py` | any image or folder | works on your own photos too |
| `select_button.py` | `--floor up` / `--floor -1` | hallway direction / basement |

Training settings (epochs, image size, augmentation) live in `configs/train.yaml`. Inference settings (confidence floor, OCR crop padding) live in `configs/pipeline.yaml`.

## What the outputs mean

`results/test/summary.md` has the headline numbers. Every file in `results/<split>/`:

| file | contents |
|---|---|
| `detection_metrics.csv` | precision, recall, **mAP@0.50** and **mAP@0.50:0.95** per class (button, car_panel, hall_panel) |
| `ultralytics_val/` | PR curves, confusion matrix, example predictions from Ultralytics |
| `recognition_gt_crops.csv` | OCR on **ground-truth** button boxes, so recognition errors are measured without detection errors |
| `recognition_detected.csv` | the **full pipeline** per GT button: was it detected (IoU ≥ 0.5), and was its label right? |
| `digit_confusion.png/.csv` | which digits get confused (single-digit buttons, GT crops) |
| `selection_requests.csv` | every simulated request, with the best candidate's score and whether it's correct |
| `selection_sweep.csv`, `selection_tradeoff.png` | **wrong-selection rate vs coverage** for every threshold |
| `summary.json` / `summary.md` | headline numbers, including **inference time** per image |

**How selection is scored (matches the proposal):** for every test image we request each in-scope label present in it (each floor number, Up, Down), plus one floor number that is **not** in the image, where the only right answer is to reject. A selection is **correct** only if the label matches **and** the box overlaps the true button at **IoU ≥ 0.5**.
* *coverage* = correct selections / answerable requests
* *wrong-selection rate* = wrong selections / all requests
* thresholds are picked on **val** (for floor and Up/Down requests separately: the lowest threshold with wrong rate ≤ 1 %) and then **frozen** for test. Images without hallway buttons also get an "up" or "down" request, where the right answer is to reject.

## Repository layout
```
configs/
  train.yaml               detector training + augmentation settings
  pipeline.yaml            inference settings
  data.yaml                (generated) YOLO dataset file
  selection_threshold.yaml (generated on val) fixed floor + Up/Down thresholds per recognizer
scripts/
  download_data.py  prepare_data.py  train_detector.py  train_recognizer.py
  sweep_threshold.py  evaluate.py  run_pipeline.py  select_button.py
src/elevator_vision/
  labels.py      class taxonomy, which source labels are buttons / numeric / up / down
  boxes.py       box math, panel clustering
  detect.py      Detector interface, YoloDetector, FasterRCNNDetector (stub)
  recognize.py   Recognizer interface, EasyOCRRecognizer (baseline), DigitCNNRecognizer (stub)
  crnn.py        CRNN OCR model + CRNNRecognizer (default)
  hallway.py     Up/Down from vertical position
  pipeline.py    detect -> panels -> recognize -> labelled buttons
  select.py      requested-button selection with reject
  metrics.py     evaluation logic
  viz.py         drawing
  config.py      builds the pipeline from configs/pipeline.yaml
tests/           unit tests (pytest)
results/         metrics and plots (committed for reference)
data/ runs/ weights/   created locally, git-ignored
```

## Using your own photos / an unseen-panel test set

The proposal asks for a test set of **elevators never seen in training**. The public split is random, so add your own:

1. Take photos of real panels (interior and hallway). Vary distance, angle and lighting, and **keep a list of which photos came from which elevator**.
2. Annotate them in [Roboflow](https://roboflow.com) (free) or [CVAT](https://www.cvat.ai). Label each button with **its text** ("5", "-1", "up", "down", "open", …), the same convention as the public dataset. Export as **YOLOv8** format.
3. Put the export in, e.g., `data/raw/my_panels/` (it must contain `data.yaml` and `train|valid|test/images|labels`). To use it **only** as a test set, put all images under `test/`.
4. Prepare and evaluate:
   ```powershell
   python scripts/prepare_data.py --raw data/raw/my_panels --out data/processed_unseen
   ```
   then point `ANN_FILE` in `src/elevator_vision/metrics.py` and `path:` in `configs/data.yaml` at `data/processed_unseen`, or (simpler) merge your images into the public `test/` folders before running `prepare_data.py`. Keep all photos from one physical elevator in the **same** split.

To just *look* at predictions on any photo, no labels needed:
```powershell
python scripts/run_pipeline.py path\to\my_photos
```

## Extending: the other two configurations

Both plug into the same `Pipeline`, so `evaluate.py` measures them without other changes.

**Config 2: Faster R-CNN + OCR** (`detect.py → FasterRCNNDetector`)
* Use `torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")` and replace the box predictor with 4 classes (3 + background).
* Training data: `data/processed/<split>/labels/*.txt` (YOLO format; `boxes.yolo_to_xyxy` converts).
* Implement `predict_batch` to return `Detection(box, cls_name, score)`, then build the pipeline with `Pipeline(FasterRCNNDetector(...), EasyOCRRecognizer())`.

**Config 3: YOLO + CNN digit recognizer** (`recognize.py → DigitCNNRecognizer`)
* Training crops: numeric GT boxes from `annotations.json`. Single-digit buttons give clean per-digit samples.
* At inference: threshold (Otsu) → connected components → keep digit-sized blobs → sort left to right → classify each → join into the floor number. Confidence = product of digit probabilities.
* Implement `read(crops) -> [(text, conf)]`.

## Troubleshooting

| problem | fix |
|---|---|
| `CUDA: False` | Install the CUDA build of torch (step 2) and update the NVIDIA driver. Check with `nvidia-smi`. |
| `CUDA out of memory` while training | `python scripts/train_detector.py --batch 4` (or `--model yolo11n.pt`) |
| Training is very slow | You're probably on CPU. Check `CUDA: True`. Try `--model yolo11n.pt --imgsz 416`. |
| First run with `--recognizer easyocr` pauses | EasyOCR downloads its models (~100 MB) once, into `~/.EasyOCR`. |
| `Recognizer weights not found` | Run `python scripts/train_recognizer.py`, download the release weights, or add `--recognizer easyocr`. |
| `configs/data.yaml missing` or wrong path | Re-run `python scripts/prepare_data.py` (it writes an absolute path, so re-run it after moving the folder). |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `.\.venv\Scripts\python.exe`. |
| Ultralytics downloads `yolo11s.pt` / fonts | Normal on first run. |
| `download_data.py` fails | Download the ZIP from the GitHub link in [Dataset](#dataset) by hand and run `python scripts/download_data.py --zip path\to\file.zip` |

## Working together on GitHub

* **Add teammates:** on the repo page go to **Settings → Collaborators → Add people**, or run `gh api repos/Kishore-Yogaraj/elevator-button-recognition/collaborators/<their-username> -X PUT`.
* **Typical workflow:**
  ```powershell
  git pull                                 # get latest
  git checkout -b my-change                # work on a branch
  # ... edit ...
  git add -A; git commit -m "Describe the change"
  git push -u origin my-change             # then open a Pull Request on GitHub
  ```
* Data, runs and weights are **not** in git (too big). Everyone runs `download_data.py` and `prepare_data.py`, and shares trained weights through **Releases**:
  ```powershell
  gh release create v1.1 weights/detector_best.pt --title "Detector v1.1" --notes "what changed"
  ```

## Credits and licenses

* Dataset: *Elevator Button Recognition*, Sun Moon University, Roboflow Universe, **CC BY 4.0**. The YOLO export is mirrored by [isharadilshanra/YOLOv10-Elevator-Button-Detection](https://github.com/isharadilshanra/YOLOv10-Elevator-Button-Detection).
* Related work: D. Zhu et al., *A Novel OCR-RCNN for Elevator Button Recognition*, IROS 2018; J. Liu et al., *A Large-Scale Dataset for Benchmarking Elevator Button Segmentation and Character Recognition*, ICRA 2021.
* Detector: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0). OCR baseline: [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0). CRNN: B. Shi et al., *An End-to-End Trainable Neural Network for Image-based Sequence Recognition*, TPAMI 2017.
