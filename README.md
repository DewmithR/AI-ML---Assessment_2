# PUSL3123 AI & ML — Assessment 2, Group 57

Facial Expression Recognition (FER2013) using a PyTorch CNN, with a real-time webcam demonstration using OpenCV Haar face detection.

**Members:** Dewmith · Dulan · Udara · Sandeka

> Predictions are classifications of **visible facial expressions**, not assessments of a person's emotional state.

## 1. Setup

Tested with Python 3.13.14.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies are listed in `requirements.txt` (PyTorch, torchvision, NumPy, pandas, matplotlib, seaborn, scikit-learn, Pillow, OpenCV, tqdm). OpenCV is pinned to opencv-python==4.10.0.84 because OpenCV 5.x moved cv2.CascadeClassifier to the contrib modules, and app/face_detector.py depends on it.

## 2. Dataset (not included in the repo / ZIP)

Download FER2013 from the DLE (Assessment section) and extract it into a `data/` folder at the repo root:

```
data/
├── train/   (angry, disgust, fear, happy, sad, surprise, neutral)
└── test/    (same seven class sub-folders)
```

Expected image counts: **28,709 train**, **7,178 test** (48×48 grayscale). Do not modify or reorganise the images. The `test` folder is used only for baseline and final-model reporting, never for training, tuning, or model selection.

Verify your local copy:

```powershell
foreach ($s in "train","test") { foreach ($d in Get-ChildItem data\$s -Directory) { "$s/$($d.Name): " + (Get-ChildItem $d.FullName -File).Count } }
```

## 3. Project layout

- `src/config.py` — shared settings (seed, batch size, epochs, learning rate, paths, class names)
- `src/data.py` — FER2013 loaders, stratified train/validation split, transforms, class counts
- `src/models.py` — configurable `FERCNN` baseline CNN
- `src/train.py` — training/validation loop; saves `_last.pth` and best-validation `_best.pth` in `checkpoints/`
- `src/evaluate.py` — accuracy/precision/recall, curves, confusion matrices, `save_results`, `compare_results`
- `experiments/` — data exploration, baseline run, S1–S4 ablations, and final test evaluation
- `app/` — webcam capture, face detection, preprocessing/inference, real-time loop
- `results/` — saved metrics, predictions, curves and confusion matrices per experiment

`data/`, `checkpoints/`, and `*.pth` are ignored by Git. The **final checkpoint `checkpoints/final_model.pth`** is included in the final submission ZIP so the webcam app runs out of the box; for local use, place the shared final checkpoint in `checkpoints/final_model.pth`.

## 4. Running the code (from the repo root)

Data exploration and baseline:

```powershell
python experiments/00_data_exploration.py
python experiments/01_baseline.py
```

Ablation experiments (each changes one factor against the frozen baseline):

```powershell
python experiments/02a_augmentation.py          # S1: data augmentation (final model)
python experiments/02b_architecture_bn.py       # S2: architecture + batch norm
python experiments/02c_dropout_wd.py            # S3: dropout + weight decay
python experiments/02d_class_imbalance.py       # S4: weighted sampler
```

Comparison table (validation results, saved to `results/comparison.csv`):

```powershell
python -c "from src.evaluate import compare_results; print(compare_results())"
```

### Final model and test evaluation

S1 augmentation was selected on validation results, and its best-validation checkpoint (`checkpoints/s1_augmentation_best.pth`, produced by `02a_augmentation.py`) was copied to `checkpoints/final_model.pth`. The final test-set evaluation (run once, for reporting only) loads that checkpoint and saves results to `results/final_model/`:

```powershell
python experiments/03_final_evaluation.py
```

Real-time webcam app:

```powershell
python -m app.main --checkpoint checkpoints/final_model.pth
```

- Press **`q`** or **`Esc`** to quit; press **`f`** to toggle fullscreen (the window starts resizable and fitted to the screen).
- Use `--camera 1` if the wrong camera opens, e.g. `python -m app.main --checkpoint checkpoints/final_model.pth --camera 1`.
- The app loads `checkpoints/final_model.pth` by default, detects faces with OpenCV, preprocesses each face with `src.data.get_eval_transform()` (identical to validation/test), and draws the predicted expression and confidence on the feed.
