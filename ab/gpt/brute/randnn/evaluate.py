"""Train generated networks on a routing dataset and report classification accuracy.

The networks are evaluated as standalone classifiers, following the loader
conventions of the nn-dataset repository: token ids in, one score per routee
out. Nothing here assumes the network will later be used as a gate.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from .validate import _load_module

DEFAULT_NN_DATASET_ROOT = pathlib.Path(__file__).resolve().parents[5] / "nn-dataset"

DATASETS = {"routerbench": "ab.nn.loader.routerbench", "mix-instruct": "ab.nn.loader.mix-instruct"}


def _import_from_root(module_name: str, root: pathlib.Path) -> Any:
    """Import a module from the nn-dataset checkout.

    Both repositories expose a top-level ``ab`` package, and whichever one is
    imported first wins. The nn-dataset modules are therefore imported with
    ``ab`` temporarily rebound, and this package's modules are restored
    afterwards.
    """
    root_str = str(root)
    saved = {name: module for name, module in sys.modules.items() if name == "ab" or name.startswith("ab.")}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, root_str)
    try:
        return importlib.import_module(module_name)
    finally:
        for name in [name for name in sys.modules if name == "ab" or name.startswith("ab.")]:
            del sys.modules[name]
        sys.modules.update(saved)
        if root_str in sys.path:
            sys.path.remove(root_str)


def _load_dataset(
    name: str,
    nn_dataset_root: pathlib.Path,
    transform_fn: Any = None,
) -> tuple[tuple[int, ...], float, Any, Any]:
    module = _import_from_root(DATASETS[name], nn_dataset_root)
    out_shape, minimum_accuracy, train_set, test_set = module.loader(transform_fn, "classification")
    return out_shape, minimum_accuracy, train_set, test_set


def _transform_for(input_spec: dict[str, Any], nn_dataset_root: pathlib.Path) -> Any:
    """Feature contracts need the dataset to encode prompts; token-id contracts do not."""
    if input_spec.get("kind") != "features":
        return None
    module = _import_from_root("ab.nn.transform.bag_of_bytes", nn_dataset_root)
    return module.BagOfBytes(vocab=int(input_spec.get("shape", [257])[0]))


def _subset(dataset: Any, limit: int | None) -> Any:
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, list(range(limit)))


def _accuracy(net: Any, loader: DataLoader, device: str) -> float:
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            inputs = batch[0].to(device)
            labels = batch[1].to(device)
            predictions = net(inputs).argmax(dim=-1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.numel())
    return correct / max(total, 1)


def evaluate_net(
    net_path: pathlib.Path,
    dataset: str = "routerbench",
    epochs: int = 1,
    batch: int = 32,
    train_limit: int | None = None,
    test_limit: int | None = None,
    device: str = "cpu",
    lr: float = 0.01,
    momentum: float = 0.9,
    seed: int = 0,
    nn_dataset_root: pathlib.Path = DEFAULT_NN_DATASET_ROOT,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    module = _load_module(pathlib.Path(net_path), f"randnn_eval_{pathlib.Path(net_path).parent.name}")
    input_spec = json.loads(module.GRAPH_JSON)["input"]
    transform_fn = _transform_for(input_spec, nn_dataset_root)
    out_shape, chance, train_set, test_set = _load_dataset(dataset, nn_dataset_root, transform_fn)

    train_loader = DataLoader(
        _subset(train_set, train_limit),
        batch_size=batch,
        shuffle=True,
        collate_fn=getattr(train_set, "collate_fn", None),
    )
    test_loader = DataLoader(
        _subset(test_set, test_limit),
        batch_size=batch,
        shuffle=False,
        collate_fn=getattr(test_set, "collate_fn", None),
    )

    net = module.Net((out_shape[0],), out_shape, {"lr": lr, "momentum": momentum}, device)
    net.to(device)
    net.train_setup({"lr": lr, "momentum": momentum})

    started = time.time()
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        _, loss = net.learn(train_loader)
        accuracy = _accuracy(net, test_loader, device)
        history.append({"epoch": epoch, "train_loss": float(loss), "test_accuracy": accuracy})

    return {
        "net": str(net_path),
        "dataset": dataset,
        "classes": int(out_shape[0]),
        "chance_accuracy": float(chance),
        "epochs": epochs,
        "batch": batch,
        "train_size": len(train_loader.dataset),
        "test_size": len(test_loader.dataset),
        "parameters": sum(param.numel() for param in net.parameters()),
        "trainable_parameters": sum(param.numel() for param in net.parameters() if param.requires_grad),
        "history": history,
        "final_accuracy": history[-1]["test_accuracy"] if history else None,
        "seconds": round(time.time() - started, 2),
        "device": device,
    }


def _candidate_nets(path: pathlib.Path) -> list[pathlib.Path]:
    """Nets to evaluate: a single file, or every candidate that passed validation."""
    if path.is_file():
        return [path]
    nets: list[pathlib.Path] = []
    for candidate in sorted(path.iterdir()):
        net_path = candidate / "net.py"
        if not net_path.exists():
            continue
        result_path = candidate / "result.json"
        if result_path.exists():
            try:
                record = json.loads(result_path.read_text())
            except json.JSONDecodeError:
                continue
            validation = record.get("validation")
            if validation is not None and not validation.get("ok"):
                continue
            if record.get("status") != "ok":
                continue
        nets.append(net_path)
    return nets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated networks as standalone classifiers.")
    parser.add_argument("--net", type=pathlib.Path, required=True, help="net.py or a directory of candidates")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="routerbench")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nn-dataset-root", type=pathlib.Path, default=DEFAULT_NN_DATASET_ROOT)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    results: list[dict[str, Any]] = []
    for net_path in _candidate_nets(args.net):
        try:
            results.append(
                evaluate_net(
                    net_path,
                    dataset=args.dataset,
                    epochs=args.epochs,
                    batch=args.batch,
                    train_limit=args.train_limit,
                    test_limit=args.test_limit,
                    device=args.device,
                    lr=args.lr,
                    momentum=args.momentum,
                    seed=args.seed,
                    nn_dataset_root=args.nn_dataset_root,
                )
            )
        except Exception as exc:  # noqa: BLE001 - a failed candidate is a recorded result
            results.append({"net": str(net_path), "error": f"{type(exc).__name__}: {exc}"[:300]})

    payload = {"results": results}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
