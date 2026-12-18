"""Check native, hard-CE and taxonomic losses through a YOLO11 forward/backward pass."""

import argparse
import json
from pathlib import Path

import torch

from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import YAML
from ultralytics.utils.loss import v8DetectionLoss


def make_criterion(model, taxonomy, weight, beta, mode, distance_mode):
    model.args = get_cfg(
        overrides={
            "task": "detect",
            "hxe_weight": 0.0,
            "soft_weight": weight,
            "soft_beta": beta,
            "soft_mode": mode,
            "soft_distance_mode": distance_mode,
            "soft_taxonomy": str(taxonomy),
        }
    )
    return v8DetectionLoss(model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Dataset YAML supplying the exact detector class order"
    )
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu or CUDA device index, e.g. 0")
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--distance-mode", choices=("edge_count", "lca_height"), default="edge_count")
    args = parser.parse_args(argv)
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    names = YAML.load(args.data)["names"]
    torch.manual_seed(42)
    model = DetectionModel("yolo11s.yaml", nc=len(names), verbose=False).to(device).train()
    model.names = (
        dict(enumerate(names)) if isinstance(names, list) else {int(key): value for key, value in names.items()}
    )
    if set(model.names) != set(range(len(model.names))):
        raise ValueError("Dataset names must use contiguous class IDs starting at zero")
    taxonomy = args.taxonomy.expanduser().resolve()
    native = make_criterion(model, taxonomy, 0.0, args.beta, "soft", args.distance_mode)
    soft = make_criterion(model, taxonomy, 1.0, args.beta, "soft", args.distance_mode)
    hard = make_criterion(model, taxonomy, 1.0, args.beta, "hard", args.distance_mode)
    images = torch.rand(2, 3, 128, 128, device=device)
    batch = {
        "img": images,
        "batch_idx": torch.tensor([0, 1], device=device),
        "cls": torch.tensor([[0], [len(names) - 1]], dtype=torch.float32, device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.6, 0.6, 0.3, 0.3]], device=device),
    }
    predictions = model(images)
    with torch.no_grad():
        native_loss, native_items = native(predictions, batch)
        hard_loss, hard_items = hard(predictions, batch)
    soft_loss, soft_items = soft(predictions, batch)
    torch.testing.assert_close(native_loss[[0, 2]], soft_loss[[0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(native_loss[[0, 2]], hard_loss[[0, 2]], rtol=0, atol=0)
    if len(names) > 1:
        assert soft_items["soft_ce"].item() > 0, "No foreground contribution in the synthetic batch"
    torch.testing.assert_close(soft_items["cls_loss"], native_items["cls_loss"] + soft_items["soft_weighted"])
    torch.testing.assert_close(hard_items["soft_entropy"], hard_items["soft_entropy"].new_zeros(()))
    soft_loss.sum().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    model.zero_grad(set_to_none=True)

    empty = dict(batch, batch_idx=batch["batch_idx"][:0], cls=batch["cls"][:0], bboxes=batch["bboxes"][:0])
    empty_loss, empty_items = soft(model(images), empty)
    assert set(empty_items) == set(soft_items)
    assert empty_items["soft_ce"].item() == 0
    empty_loss.sum().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    print(json.dumps(soft.soft_labels.target_statistics, ensure_ascii=False, indent=2))
    print("Soft labels smoke test passed: native, hard CE, foreground, empty batch and backward.")


if __name__ == "__main__":
    main()
