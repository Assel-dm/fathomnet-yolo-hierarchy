"""FGVC 2025 validation identity checks and common-object exports for YOLO11s."""

import csv
import json
from pathlib import Path

import numpy as np

from fathomnet_yolo.metrics import classification_metrics
from fathomnet_yolo.taxonomy import Taxonomy

REFERENCE = Path(__file__).resolve().parents[1] / "baseline_configs/fgvc25"


def load_trees(original, adapted, names):
    """Validate class order and biological lineage before comparing the two trees."""
    old = Taxonomy.from_json(original, names, "edge_count")
    new = Taxonomy.from_json(adapted, names, "edge_count")
    if len(old.class_names) != 79 or (old.distance_matrix.max(), new.distance_matrix.max()) != (14, 18):
        raise ValueError("Expected the FGVC 79-class trees with maximum distances 14 and 18.")
    for i, leaf in enumerate(new.class_node_ids):
        lineage = new.paths[leaf]
        biological = tuple(k for k in lineage if new.nodes[k]["kind"] == "taxon")
        if len(lineage) != 11 or biological != old.paths[old.class_node_ids[i]]:
            raise ValueError(f"Incompatible trees for class {i}: {old.class_names[i]}")
    if new.compatible_class_mask.sum() != 79 or (old.compatible_class_mask.sum(1) > 1).sum() != 16:
        raise ValueError("Expected 16 internal targets in the original tree and none in the adapted tree.")
    return old, new


def val_index(folder):
    """Check all YOLO validation labels against the frozen SAM3 manifest. No training targets are changed."""
    with (REFERENCE / "val_ids.csv").open(newline="", encoding="utf-8") as f:
        reference = {int(r["annotation_id"]): (int(r["image_id"]), int(r["class_id"])) for r in csv.DictReader(f)}
    manifest = json.loads((folder / "split_manifest.json").read_bytes())
    images, used = {}, set()
    for item in manifest:
        if item["split"] != "val":
            continue
        image_id = int(item["image_id"])
        # data_prepare writes labels sorted by COCO annotation ID. Manifest order may be different.
        ids = sorted(map(int, item["annotation_ids"]))
        label = folder / "labels" / f"{image_id}.txt"
        data = np.loadtxt(label, ndmin=2, dtype=np.float64)
        if data.shape != (len(ids), 5) or not np.isfinite(data).all() or image_id in images:
            raise ValueError(f"Invalid FGVC labels or duplicate image: {label}")
        for aid, c in zip(ids, data[:, 0]):
            if aid in used or reference.get(aid) != (image_id, c):
                raise ValueError(f"YOLO/SAM3 mismatch: image {image_id}, annotation {aid}, class {c}")
            used.add(aid)
        images[image_id] = (ids, data)
    if len(images) != 1350 or len(used) != 3241 or set(reference) != used:
        raise ValueError(f"Expected 1350 images / 3241 matching annotations, found {len(images)} / {len(used)}.")
    return images


def original_boxes(truth, predicted, index, targets):
    """Recover original pixel coordinates and verify loader order, including repeated classes within an image."""
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    image_id = int(Path(truth["im_file"]).stem)
    ids, labels = index.pop(image_id)
    h, w = truth["ori_shape"]
    gt = truth["bboxes"].detach().float().cpu().numpy().copy()
    boxes = predicted.copy()
    for b in (gt, boxes):
        scale_boxes(truth["imgsz"], b, (h, w), truth["ratio_pad"])
    expected = xywh2xyxy(labels[:, 1:]) * [w, h, w, h]
    if not np.array_equal(targets, labels[:, 0]) or not np.allclose(gt, expected, atol=1, rtol=0):
        raise ValueError(f"Image {image_id}: transformed boxes differ from YOLO labels. Check cache and label order.")
    return image_id, ids, gt, boxes


def table(path, rows):
    """Write a summary with stable column names."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def indicators(y, scores, old, new):
    """Compute conditional metrics over the 79 fixed classes, including classes with zero support."""
    m = classification_metrics(y, scores, old)
    m2 = classification_metrics(y, scores, new)
    for k in (
        "mistake_severity",
        "avg_hierarchical_distance@1",
        "avg_hierarchical_distance@5",
        "avg_hierarchical_distance@20",
    ):
        m[k + "_adapted"] = m2[k]
    pred = scores.argmax(1)
    cm = np.zeros((79, 79), dtype=int)
    np.add.at(cm, (y, pred), 1)
    den = cm.sum(0) + cm.sum(1)
    m["macro_f1"] = float((2 * cm.diagonal() / np.maximum(den, 1)).mean()) if len(y) else None
    internal = old.compatible_class_mask.sum(1) > 1
    ancestor = old.compatible_class_mask[pred, y] & (pred != y)
    descendant = old.compatible_class_mask[y, pred] & (pred != y)
    m.update(
        exact=int((pred == y).sum()),
        ancestor=int(ancestor.sum()),
        descendant=int(descendant.sum()),
        incompatible=int(((pred != y) & ~ancestor & ~descendant).sum()),
        predicted_internal=int(internal[pred].sum()),
        true_internal=int(internal[y].sum()),
    )
    for name, mask in (("internal", internal[y]), ("terminal", ~internal[y])):
        m[name + "_accuracy"] = float((y[mask] == pred[mask]).mean()) if mask.any() else None
    return m


def export_matches(folder, rows, scores, old, new, n_gt):
    """Export matched raw sigmoid scores and per-object metadata, keeping unmatched cases in coverage denominators."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1, 79)
    ids = np.asarray([r["annotation_id"] for r in rows], dtype=np.int64)
    y = np.asarray([r["target_class"] for r in rows], dtype=np.int64)
    if len(set(ids)) != len(y) or len(scores) != len(y) or n_gt != 3241:
        raise ValueError("FGVC match count, unique IDs or denominator inconsistent.")
    pred = scores.argmax(1)
    for i, row in enumerate(rows):
        if pred[i] != row["predicted_class"]:
            raise ValueError("Mismatch between exported scores and class")
        row["distance_original"] = int(old.distance_matrix[y[i], pred[i]])
        row["distance_adapted"] = int(new.distance_matrix[y[i], pred[i]])
    np.savez_compressed(
        folder / "scores_val.npz",
        scores=scores,
        annotation_ids=ids,
        targets=y,
        image_ids=np.array([r["image_id"] for r in rows], dtype=np.int64),
        class_names=np.array(old.class_names),
    )
    result = indicators(y, scores, old, new)
    result["exact_label_coverage"] = result["exact"] / n_gt
    result["box_coordinates"] = "xyxy, original pixels, clipped; IoU for matching computed before undoing letterbox"
    return result


def compare(folder, available, trees):
    """Recompute all metrics on exactly the same annotation IDs for each prespecified YOLO cohort."""
    lookup = {}
    detection = []
    for name in available:
        root = folder / name
        report = json.loads((root / "evaluation_summary.json").read_bytes())
        m = report["hierarchy"]["metrics"]
        with np.load(root / "scores_val.npz", allow_pickle=False) as data:
            lookup[name] = {
                int(i): (int(j), int(y), x)
                for i, j, y, x in zip(data["annotation_ids"], data["image_ids"], data["targets"], data["scores"])
            }
        if len(lookup[name]) != m["num_matched"]:
            raise ValueError(f"Missing or duplicate objects in {root}")
        detection.append(
            {
                "run": name,
                **report["native_detection_metrics"],
                **{k: m[k] for k in ("num_gt", "num_matched", "num_missed", "num_predictions", "matched_rate")},
                **report["hierarchy"]["fgvc"],
            }
        )
    if detection:
        table(folder / "detection.csv", detection)
    for tag, members in (
        ("common_50", ["native", "O50", "A50"]),
        ("common_7", ["native", "O50", "A50", "O70", "A70", "O20", "A20"]),
    ):
        if not set(members).issubset(lookup):
            continue
        ids = sorted(set.intersection(*(set(lookup[n]) for n in members)))
        ref = lookup["native"]
        summary = []
        for n in members:
            if any(lookup[n][i][:2] != ref[i][:2] for i in ids):
                raise ValueError(f"Misaligned annotation IDs in {n}")
            y = np.array([ref[i][1] for i in ids], dtype=int)
            scores = np.array([lookup[n][i][2] for i in ids]).reshape(-1, 79)
            summary.append({"run": n, "fraction_of_val": len(ids) / 3241, **indicators(y, scores, *trees)})
        table(folder / f"{tag}.csv", summary)
        with (folder / f"{tag}_ids.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["annotation_id", "image_id", "true_id"])
            writer.writerows((i, *ref[i][:2]) for i in ids)
        print(f"{tag}: {len(ids)}/3241 matched objects")
