"""Three CV tasks, one tiny synthetic scene. Run: python demo.py"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import webbrowser

import motmetrics as mm
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
N_FRAMES, FPS, SIZE = 40, 8, (640, 360)
LABELS = ["circle", "square"]


# 1. MAKE DATA. The generator knows the answers before any predictions exist.
def make_scene(easy=False):
    """Return images and exact reference boxes, shape labels and object IDs."""
    frames, reference = [], []
    for t in range(N_FRAMES):
        image = Image.new("RGB", SIZE, (23, 30, 42))
        draw = ImageDraw.Draw(image)
        objects = []
        for object_id, shape, x, y, color in [
            (1, "circle", 80 + round(480 * t / 39), 130 if easy else 180, "#F37760"),
            (2, "square", 560 - round(480 * t / 39), 230 if easy else 180, "#66B6F2"),
        ]:
            box = [x - 24, y - 24, 49, 49]
            corners = (x - 24, y - 24, x + 24, y + 24)
            if shape == "circle":
                draw.ellipse(corners, fill=color)
            else:
                draw.rectangle(corners, fill=color)
            objects.append(dict(object_id=object_id, shape=shape, bbox=box))
        if not easy and 28 <= t <= 32:
            # A background marker is NOT a target shape; the naive detector sees it.
            draw.rectangle((310, 60, 338, 88), fill="white")
        frames.append(image)
        reference.append(objects)
    return frames, reference


# 2. CLASSIFY. A square fills its crop; a circle leaves empty corners.
def foreground(image):
    return np.asarray(image).max(axis=2) > 100


def classify_crop(crop):
    """Fixed geometry rule, not trained or selected using evaluation labels."""
    return "square" if foreground(crop).mean() > 0.88 else "circle"


# 3. DETECT. Each connected bright region becomes one bounding box.
def detect(image):
    labels, _ = ndimage.label(foreground(image))
    detections = []
    for region_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        ys, xs = slices
        area = int((labels[slices] == region_id).sum())
        if area < 80:
            continue
        box = [xs.start, ys.start, xs.stop - xs.start, ys.stop - ys.start]
        crop = image.crop((xs.start, ys.start, xs.stop, ys.stop))
        detections.append(dict(
            bbox=box, shape=classify_crop(crop),
            score=min(0.99, area / 2401),  # size heuristic, NOT a calibrated probability
        ))
    return detections


# 4. TRACK. Match each box to the nearest recent centre, then keep its ID.
def track_sequence(predictions):
    active, next_id, tracked = {}, 1, []
    for t, detections in enumerate(predictions):
        active = {k: v for k, v in active.items() if t - v["last_seen"] <= 3}
        current = [dict(p) for p in detections if p["score"] >= 0.25]
        centres = np.array([[p["bbox"][0] + p["bbox"][2] / 2,
                             p["bbox"][1] + p["bbox"][3] / 2] for p in current])
        ids, assigned = list(active), {}
        if ids and current:
            old = np.array([active[k]["centre"] for k in ids])
            distances = np.linalg.norm(old[:, None, :] - centres[None, :, :], axis=2)
            # A large penalty ensures valid gated matches take priority.
            rows, cols = linear_sum_assignment(np.where(distances <= 70, distances, 1e6))
            assigned = {int(c): ids[r] for r, c in zip(rows, cols) if distances[r, c] <= 70}
        for j, p in enumerate(current):
            if j not in assigned:
                assigned[j], next_id = next_id, next_id + 1
            p["track_id"] = assigned[j]
            active[p["track_id"]] = dict(centre=centres[j], last_seen=t)
        tracked.append(current)
    return tracked


def iou(a, b):
    """Intersection area / union area for [x, y, width, height] boxes."""
    intersection = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(
        0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return intersection / (a[2] * a[3] + b[2] * b[3] - intersection)


# 5. EVALUATE. Reference information is used here, never by the tracker/detector.
def evaluate(frames, reference, predictions, tracks):
    truth, guessed = [], []
    for image, objects in zip(frames, reference):
        for obj in objects:
            x, y, w, h = obj["bbox"]
            truth.append(obj["shape"])
            guessed.append(classify_crop(image.crop((x, y, x + w, y + h))))
    report = classification_report(truth, guessed, labels=LABELS, output_dict=True, zero_division=0)
    classification = dict(
        accuracy=accuracy_score(truth, guessed), macro_f1=report["macro avg"]["f1-score"],
        confusion_matrix=confusion_matrix(truth, guessed, labels=LABELS).tolist(),
        per_class={label: report[label] for label in LABELS}, count=len(truth),
    )

    # Detection has ONE category: target shape. Shape classification is scored above.
    coco = COCO()
    annotations = [dict(id=t * 2 + j + 1, image_id=t + 1, category_id=1,
                        bbox=obj["bbox"], area=obj["bbox"][2] * obj["bbox"][3], iscrowd=0)
                   for t, objects in enumerate(reference) for j, obj in enumerate(objects)]
    coco.dataset = dict(info={}, images=[dict(id=t + 1, width=640, height=360) for t in range(N_FRAMES)],
                        categories=[dict(id=1, name="target shape")], annotations=annotations)
    records = [dict(image_id=t + 1, category_id=1, bbox=p["bbox"], score=p["score"])
               for t, objects in enumerate(predictions) for p in objects]
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        evaluator = COCOeval(coco, coco.loadRes(records), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    # At one operating point, match each reference at most once per frame.
    tp, fp = 0, 0
    for objects, guesses in zip(reference, predictions):
        used = set()
        for p in sorted(guesses, key=lambda p: -p["score"]):
            if p["score"] < 0.25:
                continue
            candidates = [(iou(p["bbox"], obj["bbox"]), j) for j, obj in enumerate(objects) if j not in used]
            overlap, j = max(candidates, default=(0, -1))
            if overlap >= 0.50:
                tp += 1
                used.add(j)
            else:
                fp += 1
    fn = len(annotations) - tp
    detection = dict(ap50=float(evaluator.stats[1]), ap50_95=float(evaluator.stats[0]),
                     precision=tp / (tp + fp), recall=tp / (tp + fn), tp=tp, fp=fp, fn=fn,
                     recall_curve=evaluator.params.recThrs.tolist(),
                     precision_curve=evaluator.eval["precision"][0, :, 0, 0, 2].tolist())

    # motmetrics performs temporal matching and global identity assignment.
    mm.lap.default_solver = "scipy"
    accumulator = mm.MOTAccumulator(auto_id=True)
    for objects, guesses in zip(reference, tracks):
        overlaps = np.array([[iou(g["bbox"], p["bbox"]) for p in guesses] for g in objects])
        overlaps = overlaps.reshape(len(objects), len(guesses))
        distances = np.where(overlaps >= 0.50, 1 - overlaps, np.nan)
        accumulator.update([g["object_id"] for g in objects], [p["track_id"] for p in guesses], distances)
    names = ["idf1", "num_switches", "idtp", "idfp", "idfn", "num_misses", "num_false_positives"]
    row = mm.metrics.create().compute(accumulator, metrics=names).iloc[0]
    tracking = {k: float(row[k]) if k == "idf1" else int(row[k]) for k in names}
    events = [dict(frame=int(index[0]), reference_id=int(row.OId), predicted_id=int(row.HId))
              for index, row in accumulator.mot_events.iterrows() if row.Type == "SWITCH"]
    return dict(classification=classification, detection=detection, tracking=tracking,
                switches=events, scene=dict(frames=N_FRAMES, fps=FPS, seconds=N_FRAMES / FPS,
                                          reference_objects=len(annotations), synthetic=True))


def font(size):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def overlay(image, objects, reference=False):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for obj in objects:
        x, y, w, h = obj["bbox"]
        color = "#85E0AC" if reference else "#FFD36E"
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline=color, width=2)
        label = f"{obj['shape']}  ID {obj['object_id'] if reference else obj['track_id']}"
        draw.text((x, y - 24), label, font=font(16), fill=color)
    return canvas


def save_outputs(frames, reference, predictions, tracks, metrics, out):
    out.mkdir(parents=True, exist_ok=True)
    animation = []
    for t, image in enumerate(frames):
        panel = Image.new("RGB", (1280, 400), "#171E2A")
        panel.paste(overlay(image, reference[t], True), (0, 40))
        panel.paste(overlay(image, tracks[t]), (640, 40))
        draw = ImageDraw.Draw(panel)
        draw.text((16, 10), f"REFERENCE  |  frame {t + 1:02d}/40", fill="#85E0AC", font=font(18))
        draw.text((656, 10), "PREDICTION  |  labels + boxes + IDs", fill="#FFD36E", font=font(18))
        animation.append(panel)
        if t in [0, 10, 16, 18, 20, 24, 28, 32, 39]:
            image.save(out / f"frame_{t:02d}.png")
            overlay(image, tracks[t]).save(out / f"prediction_{t:02d}.png")
            panel.save(out / f"comparison_{t:02d}.png")
    animation[0].save(out / "demo.gif", save_all=True, append_images=animation[1:],
                      # GIF stores 10-ms units: alternate 120/130 to total 5 s.
                      duration=[120 if t % 2 == 0 else 130 for t in range(N_FRAMES)],
                      loop=0, disposal=2)
    for obj in reference[0]:
        x, y, w, h = obj["bbox"]
        frames[0].crop((x, y, x + w, y + h)).resize((196, 196)).save(out / f"crop_{obj['shape']}.png")
    # Enlarged evidence crops for the presentation, from the same predictions.
    frames[18].crop((240, 115, 400, 245)).save(out / "overlap_detail.png")
    overlay(frames[16], reference[16], True).crop((210, 100, 430, 250)).save(out / "reference_detail.png")
    overlay(frames[16], tracks[16]).crop((210, 100, 430, 250)).save(out / "prediction_detail.png")
    for t in [10, 20, 24]:
        centre_x = reference[t][0]["bbox"][0] + 24
        visible_tracks = [p for p in tracks[t] if abs(p["bbox"][0] + p["bbox"][2] / 2 - centre_x) < 80]
        overlay(frames[t], visible_tracks).crop((centre_x - 85, 100, centre_x + 85, 250)).save(
            out / f"tracking_detail_{t:02d}.png")
    for t, objects in enumerate(reference):
        for obj in objects:
            x, y, w, h = obj["bbox"]
            crop = frames[t].crop((x, y, x + w, y + h))
            if classify_crop(crop) != obj["shape"]:
                crop.resize((196, 196)).save(out / "crop_error.png")
                break
        else:
            continue
        break
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(dict(detections=predictions, tracks=tracks), indent=2))
    c, d, t = (metrics[k] for k in ["classification", "detection", "tracking"])
    matrix = c["confusion_matrix"]
    lesson = (
        "The paths are separated and the marker is absent. All three tasks succeed on this easy scene."
        if metrics["scene"]["mode"] == "easy" else
        "The shapes merge during overlap. A bright background marker causes a false alarm. "
        "The classifier sees contaminated crops, and a tracker using only the last position can lose identity."
    )
    html = f"""<!doctype html><html><meta charset="utf-8"><title>Computer vision: three tasks</title>
<style>body{{font:18px/1.6 system-ui;max-width:1060px;margin:35px auto;padding:0 20px;color:#202b3b;background:#f7f6f2}}
img{{width:100%;height:auto}}table{{border-collapse:collapse}}td,th{{padding:10px 24px;border:1px solid #ccc;text-align:left}}
code{{background:#e8e6df;padding:3px 8px}}small{{color:#536171}}</style>
<h1>What? Where? Same object?</h1><p>One synthetic scene, three computer vision tasks.</p>
<img src="demo.gif" alt="Reference and predicted boxes, shape labels and IDs">
<p>Green: exact reference. Yellow: computed predictions. 40 frames at 8 fps = 5 seconds.</p>
<h2>1. Classification: what shape is this crop?</h2>
<p>Accuracy: <b>{c['accuracy']:.1%}</b>. Macro F1: <b>{c['macro_f1']:.1%}</b>, using all 80 reference crops.</p>
<table><tr><th>True / predicted</th><th>Circle</th><th>Square</th></tr>
<tr><th>Circle</th><td>{matrix[0][0]}</td><td>{matrix[0][1]}</td></tr>
<tr><th>Square</th><td>{matrix[1][0]}</td><td>{matrix[1][1]}</td></tr></table>
<p>Precision asks: how many predicted circles are circles? Recall asks: how many true circles did we label correctly?
F1 balances precision and recall. Macro F1 averages the two class F1 scores equally.</p>
<h2>2. Detection: where are the shapes?</h2><p>At score ≥ 0.25 and IoU ≥ 0.50:
<b>{d['tp']} correct boxes, {d['fp']} false alarms, {d['fn']} missed shapes.</b><br>
Precision: {d['precision']:.1%}; recall: {d['recall']:.1%}.<br>
AP@0.50: <b>{d['ap50']:.1%}</b>; AP@0.50:0.95: <b>{d['ap50_95']:.1%}</b>.</p>
<p>IoU measures box overlap. AP summarises precision and recall as the confidence threshold changes.
There is one detection category, “target shape”, so mAP equals AP here. Circle/square labels are evaluated separately.</p>
<h2>3. Tracking: is it the same shape over time?</h2><p>ID switches: <b>{t['num_switches']}</b>.
IDF1: <b>{t['idf1']:.1%}</b>.<br>IDTP = {t['idtp']}, IDFP = {t['idfp']}, IDFN = {t['idfn']}.</p>
<p>Watch the IDs before and after the overlap. Good boxes can still carry the wrong IDs.</p>
<h2>What explains these scores?</h2><p>{lesson}</p>
<p><b>Scope:</b> this is an educational synthetic demonstration with fixed rules, not a trained model or a real-world benchmark.
References come from the scene generator before prediction. Every score is recomputed.</p>
<p>Try <code>python demo.py --easy</code> to separate the paths and remove the marker.</p></html>"""
    (out / "report.html").write_text(html, encoding="utf-8")


def run_demo(easy=False, output_dir=None, open_browser=False):
    out = Path(output_dir) if output_dir else ROOT / "outputs" / ("easy" if easy else "")
    print("1/5  Create circle and square images with known answers")
    frames, reference = make_scene(easy)
    print("2/5  Detect bright regions and classify their shapes")
    predictions = [detect(image) for image in frames]
    print("3/5  Link boxes using their nearest recent centres")
    tracks = track_sequence(predictions)
    print("4/5  Compare predictions with references")
    metrics = evaluate(frames, reference, predictions, tracks)
    metrics["scene"]["mode"] = "easy" if easy else "crossing"
    print("5/5  Save animation, reference data and computed scores")
    save_outputs(frames, reference, predictions, tracks, metrics, out)
    c, d, t = (metrics[k] for k in ["classification", "detection", "tracking"])
    print(f"\nClassification: accuracy {c['accuracy']:.1%}, macro F1 {c['macro_f1']:.1%}")
    print(f"Detection: AP50 {d['ap50']:.1%}, AP50:95 {d['ap50_95']:.1%}")
    print(f"Tracking: IDF1 {t['idf1']:.1%}, ID switches {t['num_switches']}")
    print(f"\nOpen this report: {out.resolve() / 'report.html'}")
    if open_browser:
        webbrowser.open((out.resolve() / "report.html").as_uri())
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--easy", action="store_true", help="Separate shapes; remove background marker")
    parser.add_argument("--no-browser", action="store_true", help="Save report without opening a browser")
    args = parser.parse_args()
    run_demo(easy=args.easy, open_browser=not args.no_browser)
