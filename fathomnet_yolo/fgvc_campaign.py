"""Run, resume and compare the seven single-GPU FathomNet FGVC 2025 experiments."""

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import shutil
import tarfile
import tempfile
from pathlib import Path

from fathomnet_yolo.fgvc_report import REFERENCE, compare, load_trees, table, val_index

ROOT = REFERENCE.parents[1]
BASE = ROOT / "baseline_configs/yolo11s_native.yaml"
ADAPTED = REFERENCE / "adapted.json"
BETAS = {"O50": 8.257, "A50": 4.849, "O70": 11.200, "A70": 5.957, "O20": 4.982, "A20": 3.213}
DEFAULT = ("native", *BETAS)
ALL = (*DEFAULT, "hard")
PILOT = "pilot_O50"


def digest(path):
    """Fingerprint a local file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def space(path):
    """Preserve room for checkpoints. Filesystem capacity does not account for a user quota."""
    free = shutil.disk_usage(path).free / 2**30
    if free < 2:
        raise OSError(f"{free:.2f} GiB free on {path}. Need at least 2 GiB free. Check quota too.")
    return round(free, 2)


def options(a, name):
    """Derive every run from the checked-in native recipe."""
    import yaml

    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    cfg.pop("model")
    kind = "O50" if name == PILOT else name
    cfg.update(
        data=str(a.data),
        project=str(a.out / "train"),
        name=name,
        device=a.device,
        batch=a.batch,
        workers=a.workers,
        plots=False,
        cache=False,
        save_period=-1,
        exist_ok=True,
        hxe_weight=0.0,
        soft_weight=float(kind != "native"),
        soft_mode="hard" if kind == "hard" else "soft",
        soft_beta=BETAS.get(kind, 10.0),
        soft_distance_mode="edge_count",
        soft_taxonomy=None if kind == "native" else str(ADAPTED if kind.startswith("A") else a.original),
    )
    if name == PILOT:
        cfg.update(epochs=1, fraction=0.05, close_mosaic=0)
    return cfg


def verify_data(path, data):
    """Check that the YOLO file lists and manifest refer to the same split and existing images."""
    folder = path.parent
    if Path(data["path"]).resolve() != folder:
        raise ValueError(f"{path}: expected path={folder}. Check the prepared dataset's absolute paths.")
    manifest = json.loads((folder / "split_manifest.json").read_bytes())
    if len({r["image_id"] for r in manifest}) != len(manifest):
        raise ValueError("An image ID appears twice in split_manifest.json")
    val_index(folder)
    seen, seen_ids = set(), set()
    hashes = {}
    for split in ("train", "val"):
        rows = [r for r in manifest if r["split"] == split]
        listing = folder / data[split]
        files = listing.read_text(encoding="utf-8").splitlines()
        if not rows or sorted(r["image"] for r in rows) != sorted(files):
            raise ValueError(f"Inconsistent {listing} and split_manifest.json")
        hashes[split] = digest(listing)
        label_hash = hashlib.sha256()
        for row in rows:
            image = Path(row["image"])
            label = folder / "labels" / f"{row['image_id']}.txt"
            if (
                not image.is_file()
                or image.parent != folder / "images"
                or image.stem != str(row["image_id"])
                or not label.is_file()
            ):
                raise ValueError(f"Check image and label paths: {image} / {label}")
            label_hash.update(f"{label.name}:{digest(label)}\n".encode())
            if image.resolve() in seen or seen_ids.intersection(row["annotation_ids"]):
                raise ValueError(f"Repeated image or annotation: {image}")
            seen.add(image.resolve())
            seen_ids.update(row["annotation_ids"])
        hashes[split + "_labels"] = label_hash.hexdigest()
        print(f"{split}: {len(rows)} images / {sum(len(r['annotation_ids']) for r in rows)} annotations")
    return hashes


def check(a):
    """Verify local dependencies, labels and all six distributions before training."""
    import torch
    import yaml

    import ultralytics
    from fathomnet_yolo.soft_labels import HierarchicalSoftLabelLoss

    if Path(ultralytics.__file__).resolve().parent != ROOT / "ultralytics":
        raise RuntimeError(f"Expected local Ultralytics, found {ultralytics.__file__}")
    if a.device != "cpu" and (not torch.cuda.is_available() or int(a.device) >= torch.cuda.device_count()):
        raise RuntimeError(f"CUDA device {a.device} unavailable. Check the activated environment and nvidia-smi.")
    gpu = torch.cuda.get_device_name(int(a.device)) if a.device != "cpu" else "cpu"
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, device {gpu}, free {space(a.out)} GiB")
    files = [
        a.weights,
        a.data,
        a.original,
        ADAPTED,
        REFERENCE / "val_ids.csv",
        BASE,
        a.data.parent / "split_manifest.json",
        ROOT / "ultralytics/utils/loss.py",
        ROOT / "ultralytics/cfg/default.yaml",
        *(
            ROOT / "fathomnet_yolo" / f"{n}.py"
            for n in ("fgvc_campaign", "fgvc_report", "evaluate_hierarchy", "metrics", "soft_labels", "taxonomy")
        ),
    ]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing FGVC input: {path}")
    data = yaml.safe_load(a.data.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
    trees = load_trees(a.original, ADAPTED, names)
    hashes = verify_data(a.data, data)
    stats, masses = [], []
    for name, beta in BETAS.items():
        loss = HierarchicalSoftLabelLoss(a.original if name[0] == "O" else ADAPTED, names, beta, "edge_count")
        matrix = loss.soft_label_matrix
        torch.testing.assert_close(matrix.sum(1), torch.ones(79))
        p = matrix.diag()
        if abs(p.mean().item() - int(name[1:]) / 100) > 0.0002:
            raise ValueError(f"Wrong true-class mass for {name}. Check taxonomy.")
        print(f"{name}: beta={beta:.3f}, mean={p.mean():.3%}, range={p.min():.2%}..{p.max():.2%}")
        stats.append({"run": name, **loss.target_statistics})
        masses.extend(
            {"run": name, "class_id": i, "class_name": trees[0].class_names[i], "p_true": float(x)}
            for i, x in enumerate(p)
        )
    spec = {
        "recipe": {n: options(a, n) for n in (*ALL, PILOT)},
        "weights": str(a.weights),
        "hashes": {str(p): digest(p) for p in files},
        "splits": hashes,
        "gpu": gpu,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
    }
    lock = a.out / "protocol.json"
    if lock.exists():
        if json.loads(lock.read_bytes()) != spec:
            raise ValueError(f"Protocol changed. Restore the original inputs/options or choose a new --out. See {lock}")
    else:
        if any((a.out / n).exists() for n in ("train", "eval")):
            raise ValueError("Existing unmanaged outputs. Choose a new --out.")
        with lock.open("x", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
    table(a.out / "targets.csv", stats)
    table(a.out / "per_class.csv", masses)
    print(f"FGVC validation checks passed. Output: {a.out}", flush=True)
    return trees


def epochs_done(folder):
    """Count only consecutively recorded epochs."""
    path = folder / "results.csv"
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as f:
        epochs = [int(row[0]) for row in list(csv.reader(f))[1:] if row]
    if epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"Non-consecutive epochs in {path}")
    return len(epochs)


def complete(folder, cfg):
    """Require the full epoch budget and both checkpoints."""
    return (
        epochs_done(folder) == cfg["epochs"]
        and all((folder / "weights" / f"{s}.pt").is_file() for s in ("last", "best"))
        and (folder / "completed.json").is_file()
    )


def train(a, name, cfg):
    """Use a fresh pretrained model or resume only the intended interrupted run."""
    from ultralytics import YOLO

    folder = a.out / "train" / name
    last = folder / "weights/last.pt"
    best = folder / "weights/best.pt"
    if complete(folder, cfg):
        if json.loads((folder / "completed.json").read_bytes())["best"] != digest(best):
            raise ValueError(f"Changed checkpoint: {best}")
        print(f"{name} already trained.")
        return
    if a.action == "evaluate":
        raise RuntimeError(f"Training not complete: {folder}")
    space(a.out)
    if folder.exists():
        if not last.is_file():
            raise RuntimeError(
                f"No last.pt in {folder}. Inspect and move this incomplete directory aside before retrying."
            )
        model = YOLO(str(last))
        ckpt = model.ckpt
        finished = ckpt.get("epoch", -1) + 1
        args = ckpt["train_args"]
        for key in (
            "project",
            "name",
            "batch",
            "epochs",
            "seed",
            "data",
            "soft_weight",
            "soft_beta",
            "soft_mode",
            "soft_taxonomy",
            "hxe_weight",
        ):
            if args.get(key) != cfg[key]:
                raise ValueError(f"{last}: inconsistent {key}")
        if not (0 < finished < cfg["epochs"] and finished == epochs_done(folder) and ckpt.get("optimizer") is not None):
            raise RuntimeError(f"Cannot safely resume {last}. Inspect checkpoint and results.csv.")
        kwargs = {"resume": str(last), "data": str(a.data), "device": a.device, "save_dir": str(folder)}
        print(f"Resuming {name} after epoch {finished}")
    else:
        model = YOLO(str(a.weights))
        kwargs = cfg
        print(f"Starting {name} from {a.weights}")

    def guard(trainer):
        if trainer.save_dir.resolve() != folder or trainer.batch_size != cfg["batch"]:
            raise RuntimeError("Unexpected output directory or automatic batch reduction. Check VRAM.")
        space(a.out)

    model.add_callback("on_train_epoch_start", guard)
    model.add_callback("on_model_save", guard)
    model.train(**kwargs)
    if epochs_done(folder) != cfg["epochs"] or not last.is_file() or not best.is_file():
        raise RuntimeError(f"Incomplete training: {folder}")
    (folder / "completed.json").write_text(json.dumps({"best": digest(best)}), encoding="utf-8")


def evaluated(folder):
    """Only reuse an evaluation with its companion files."""
    return all(
        (folder / n).is_file()
        for n in ("evaluation_summary.json", "scores_val.npz", "hierarchy_matches.json", "hierarchy_metrics.json")
    )


def evaluate(a, name, cfg):
    """Publish a complete validation directory in one rename."""
    from fathomnet_yolo.evaluate_hierarchy import main as validate

    best = a.out / "train" / name / "weights/best.pt"
    root = a.out / "eval"
    dest = root / name
    if evaluated(dest):
        if json.loads((dest / "evaluation_summary.json").read_bytes())["checkpoint"]["sha256"] != digest(best):
            raise ValueError(f"{dest}: different checkpoint")
        return
    if dest.exists():
        raise ValueError(f"Incomplete evaluation. Inspect and move {dest} aside.")
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        validate(
            [
                "--model",
                str(best),
                "--data",
                str(a.data),
                "--taxonomy",
                str(a.original),
                "--fgvc-adapted",
                str(ADAPTED),
                "--device",
                a.device,
                "--workers",
                str(a.workers),
                "--batch",
                str(a.batch),
                "--imgsz",
                str(cfg["imgsz"]),
                "--project",
                tmp,
                "--name",
                name,
            ]
        )
        if not evaluated(Path(tmp) / name):
            raise RuntimeError(f"Incomplete evaluation of {name}")
        summary = Path(tmp) / name / "evaluation_summary.json"
        info = json.loads(summary.read_bytes())
        info["validation_args"]["project"] = str(root)
        summary.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
        (Path(tmp) / name).rename(dest)
    print(f"Validation saved: {dest}")


def pack(out):
    """Collect just the configuration, logs and evaluation data, excluding images and model weights."""
    files = [out / n for n in ("protocol.json", "targets.csv", "per_class.csv")]
    files.extend((out / "eval").glob("*.csv"))
    for name in ALL:
        if evaluated(out / "eval" / name):
            files.extend(out / "train" / name / p for p in ("results.csv", "args.yaml", "completed.json"))
            for glob in ("*.json", "*.npz"):
                files.extend((out / "eval" / name).glob(glob))
    if not any(p.suffix == ".npz" for p in files):
        raise ValueError("No complete campaign evaluation to pack.")
    path = out / "fgvc25_results.tar.gz"
    with tarfile.open(path.with_suffix(".partial"), "w:gz") as archive:
        for p in files:
            archive.add(p, arcname=p.relative_to(out).as_posix(), recursive=False)
        archive.add(REFERENCE / "val_ids.csv", arcname="val_ids.csv")
    path.with_suffix(".partial").replace(path)
    print(path)


def main(argv=None):
    """Launch one campaign with a single writer and read-only status monitoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "pilot", "run", "evaluate", "status", "pack"))
    parser.add_argument("--out", type=Path, default=os.getenv("FGVC_OUT", str(ROOT / "runs/fgvc25_soft_seed42")))
    parser.add_argument("--data", type=Path, default=ROOT / "prepared/fathomnet/data.yaml")
    parser.add_argument("--original", type=Path, default=ROOT / "metadata/taxonomy_fathomnet2025.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolo11s.pt")
    parser.add_argument("--runs", nargs="+", choices=ALL, default=DEFAULT)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    a = parser.parse_args(argv)
    if a.batch < 1 or a.workers < 0 or (a.device != "cpu" and not a.device.isdecimal()):
        parser.error("Use a positive batch, nonnegative workers and a single GPU index or cpu")
    for key in ("out", "data", "original", "weights"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    if a.action == "status":
        print(a.out)
        for name in (PILOT, *ALL):
            folder = a.out / "train" / name
            if name == "hard" and not folder.exists():
                continue
            print(
                f"{name:12} epochs {epochs_done(folder):3}/{options(a, name)['epochs']}  last.pt={(folder / 'weights/last.pt').is_file()}  evaluated={evaluated(a.out / 'eval' / name)}"
            )
        return
    from filelock import FileLock

    a.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(a.out / ".campaign.lock"), timeout=0):
        if a.action == "pack":
            return pack(a.out)
        trees = check(a)
        if a.action == "check":
            return
        if a.action == "smoke":
            from fathomnet_yolo.smoke_soft_labels import main as smoke

            for taxonomy, beta in ((a.original, BETAS["O50"]), (ADAPTED, BETAS["A50"])):
                smoke(["--data", str(a.data), "--device", a.device, "--taxonomy", str(taxonomy), "--beta", str(beta)])
            return
        import torch

        for name in [PILOT] if a.action == "pilot" else a.runs:
            cfg = options(a, name)
            train(a, name, cfg)
            gc.collect()
            torch.cuda.empty_cache()
            evaluate(a, name, cfg)
            gc.collect()
            torch.cuda.empty_cache()
            if name != PILOT:
                compare(a.out / "eval", [n for n in ALL if evaluated(a.out / "eval" / n)], trees)
        if a.action != "pilot":
            pack(a.out)


if __name__ == "__main__":
    main()
