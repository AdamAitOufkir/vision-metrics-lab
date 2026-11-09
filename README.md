# Computer Vision Evaluation: What, Where, and Which Object?

**Adam Ait Oufkir** · A small classroom demonstration of three tasks and their evaluation metrics.

![Reference and predicted results](outputs/demo.gif)

## What this project does

A circle and a square move across a five-second synthetic scene. The program:

1. **Classifies:** is this crop a circle or a square?
2. **Detects:** where are the target shapes?
3. **Tracks:** is this the same object as in the previous frames?

They overlap, which makes the simple methods fail in visible ways. A white background marker also causes false detections. Everything is generated locally. No webcam, model weights, video, account or external data download is required. Internet is needed only for the initial Python package installation.

## Run it on Windows

Use **64-bit Python 3.11, 3.12 or 3.13**. Open PowerShell **in this folder** (the one containing `demo.py`). You do not need to activate an environment or install this project as a package.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

The last command computes everything and opens the browser report. Once installed, this is the only command you need:

```powershell
.\.venv\Scripts\python.exe demo.py
```

If `python` is not recognised, try `py -3.11` in the first command. If the browser does not open, double-click **`outputs/report.html`**. Run `demo.py --no-browser` to save outputs without opening a browser.

On macOS/Linux use `python3 -m venv .venv`, then `.venv/bin/python` instead of `.\.venv\Scripts\python.exe` in the remaining commands.

## Open the notebook

```powershell
.\.venv\Scripts\python.exe -m notebook demo.ipynb
```

Choose **Run → Run All Cells**. The notebook walks through the same demo, definitions, examples and results used in the presentation. It already includes saved outputs for reading on GitHub. If Jupyter asks for a kernel, select the project Python environment.

## Understand it in 20 minutes

| Time | What to do |
|---|---|
| 0–3 min | Run `demo.py`; watch the browser animation. |
| 3–7 min | Read notebook classification section: labels, confusion matrix, precision and recall. |
| 7–12 min | Read detection section: boxes, IoU, matching and AP. |
| 12–16 min | Read tracking section: persistent IDs, switches and IDF1. |
| 16–20 min | Run the easy version; read the recording script once. |

The three questions to remember are **what?**, **where?**, and **same object?**

## One simple experiment

```powershell
.\.venv\Scripts\python.exe demo.py --easy
```

This separates the shapes vertically and removes the background marker. It uses the same algorithms and thresholds, saving its report under `outputs/easy/`. All three tasks score 100% on this easy synthetic scene; it is useful for seeing how overlap causes errors. Those scores do not describe real images.

## How the code works

All implementation code is in **one file: `demo.py`**. The notebook imports it.

| Function | Purpose |
|---|---|
| `make_scene()` | Draw 40 images and record the known answers. |
| `classify_crop()` | Measure bright-pixel coverage; above 88% means square. |
| `detect()` | Find connected bright regions and put a box around each one. |
| `track_sequence()` | Match boxes to recent centres and keep their IDs. |
| `iou()` | Compute box overlap. |
| `evaluate()` | Compare results with the known answers using metric libraries. |
| `save_outputs()` | Save the animation, report, example images and JSON data. |
| `run_demo()` | Run those steps in order. |

The image-processing methods are deliberately simple rules, not trained neural networks. Colour is only for visibility: the classifier uses shape coverage, and the tracker uses position. A circle fills about 79% of its tight bounding box; a square nearly 100%. The fixed 88% threshold is chosen from this geometry, not tuned on evaluation labels.

The detector uses a brightness threshold of 100 and discards components smaller than 80 pixels. Its score is component area divided by 2,401, capped at 0.99. This is a size heuristic, not a calibrated probability. The tracker uses one-to-one nearest-centre assignment, a 70-pixel distance gate and a three-frame retention limit. Tracking uses detections scoring at least 0.25.

## Data and reference answers

- **40 frames at 8 fps = 5 seconds.**
- Two target objects in every frame: **80 object observations**, with 40 crops per class.
- Reference ID 1 is the circle; reference ID 2 is the square.
- Boxes use `[x, y, width, height]` in pixels, with half-open bounds.
- The reference box is the full object's known bounding box even while partially hidden.
- The stationary white marker is background, not a target. The naive detector cannot distinguish it.

The scene generator records shape labels, box coordinates and identities **before any prediction**. These exact synthetic references do not need manual image annotation and are not copied from model outputs. `outputs/reference.json` is a list of frames, each containing `object_id`, `shape` and `bbox` records.

This is a fixed educational demonstration. There is no training set, learned model or tuning split. The separate `--easy` scene is an illustration of difficulty, not an independent real-world test.

## Metrics and actual results

Every result below is computed by running the code. No desired scores are hard-coded.

### 1. Classification — what is it?

Classification is evaluated on **all 80 reference crops**, independently of detector success. The confusion matrix uses true rows and predicted columns:

| True / predicted | Circle | Square |
|---|---:|---:|
| Circle | 36 | 4 |
| Square | 0 | 40 |

- **Accuracy = correct / total = 76/80 = 95.0%.**
- For circle, **precision = 36/36 = 100%**, and **recall = 36/40 = 90%**.
- **F1 = 2PR/(P+R)**; circle F1 is 94.74%, square F1 is 95.24%.
- **Macro F1 = mean of the two class F1 scores = 94.99%.** It weights classes equally; accuracy can hide a weak minority class in an unbalanced dataset.

scikit-learn computes these values. Overlap contaminates four circle crops with the square and makes the coverage rule predict square.

### 2. Detection — where is it?

**IoU = intersection area / union area.** A correct detection needs the correct category, enough overlap and a one-to-one reference match. Duplicate predictions cannot both receive credit for one reference.

Detection uses **one category, `target shape`**. AP evaluates shape localisation; it does not evaluate circle/square classification. Therefore **mAP equals AP in this example**.

At score ≥ 0.25 and IoU ≥ 0.50:

| Correct boxes (TP) | False alarms (FP) | Missed shapes (FN) | Precision | Recall |
|---:|---:|---:|---:|---:|
| 76 | 5 | 4 | 93.83% | 95.00% |

**Precision = TP/(TP+FP)**. **Recall = TP/(TP+FN)**.

**AP** summarises precision–recall behaviour over confidence-ranked predictions. **mAP** averages AP across categories. The official COCO evaluator uses 101 recall positions, up to 100 detections per image, no crowd/ignore objects here, and all object sizes.

| Metric | Result | Meaning |
|---|---:|---|
| AP@0.50 (= one-category mAP@0.50) | **94.06%** | Match boxes at IoU ≥ 0.50. |
| AP@0.50:0.95 | **89.91%** | Average ten IoU thresholds, 0.50 to 0.95; stricter box quality. |

AP differs from precision at a single threshold. Overlapping shapes merge into a single box; the white marker creates five false alarms at the operating point.

### 3. Tracking — is it the same object over time?

An **ID switch** occurs when a reference object's matched predicted identity changes. Arbitrary numeric ID values are allowed: a consistent predicted ID 7 can correctly represent reference ID 1.

**IDF1 = 2×IDTP / (2×IDTP + IDFP + IDFN)**. It uses a global one-to-one assignment between reference and predicted trajectories. `motmetrics` computes it with an IoU ≥ 0.50 matching gate and the SciPy assignment solver.

| Metric | Result |
|---|---:|
| ID switches | **2** |
| IDF1 | **49.69%** |
| IDTP / IDFP / IDFN | **40 / 41 / 40** |

Both switches occur at zero-based frame 22 (the 23rd displayed frame), after overlap. The circle changes predicted ID 1 → 3; the square changes 2 → 1. Many boxes are still accurate, but their identities are inconsistent. Five background-marker predictions also reduce IDF1.

## Limitations

This demonstrates **how to evaluate**, not general computer vision performance. It uses a tiny, synthetic sequence, fixed shapes, a clean background and related frames. Real cameras introduce lighting changes, varied appearances, blur and harder occlusion. Good results on the easy scene are expected and do not establish real-world accuracy. No face recognition or personal data is involved.

## Files to push to GitHub

Push this folder's contents. `.gitignore` excludes the local environment and caches.

```text
demo.py                 The entire implementation
demo.ipynb              Progressive explanation with saved outputs
requirements.txt        Python dependencies
README.md               This documentation
outputs/                Computed results, exact references and demo animation
presentation.pptx       Editable presentation with speaker notes
recording_script.md     Conversational script, approximately 6:20
submission_checklist.md Three links required by the professor
```

The presentation uses this exact example and these computed scores. Do not push `.venv/`. A narrated presentation video must be recorded separately; the five-second GIF is only the demo.

## References and credits

- [scikit-learn: classification metrics](https://scikit-learn.org/1.7/modules/model_evaluation.html#classification-metrics)
- [COCO API: official detection evaluator and matching](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- [motmetrics: official implementation](https://github.com/cheind/py-motmetrics)
- [Ristani et al. (2016): identity-based tracking evaluation](https://arxiv.org/abs/1609.01775)
- [SciPy: connected-component labelling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)

All scene imagery and animations are generated by the included code. No external footage or image assets are used. The code and documentation were prepared with Codex assistance for Adam Ait Oufkir.
