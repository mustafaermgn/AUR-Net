"""Train the configured ablations with epoch-boundary restart and validation-only selection."""

from itertools import islice
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from scipy.special import expit

from aur_net.data.augmented_dataloader import (
    close_augmented_training_loaders, create_augmented_training_loaders, set_loader_epoch,
)
from aur_net.losses.amp_window_step import execute_amp_window
from aur_net.losses.factory import create_loss
from aur_net.metrics.prediction_provenance import canonical_sha256, file_sha256
from aur_net.metrics.ranking import compute_ranking_metrics
from aur_net.models.densenet import AURNet, INITIAL_WEIGHTS_SHA256
from aur_net.utils.reproducibility import (
    capture_loader_state, capture_rng_state, restore_loader_state, restore_rng_state, seed_everything,
)


def atomic_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def dataset_specs(config):
    path = Path(config["paths"]["dataset_root"]) / "environment_reports/dataset_contract_v1.json"
    contract = json.loads(path.read_text("utf-8"))
    if not contract["passed"]:
        raise ValueError("Dataset contract failed")
    return {a["name"]: {"shape": a["shape"], "dtype": a["dtype"]} for a in contract["arrays"]}


@torch.inference_mode()
def predict(model, loader, device, *, samples, seed):
    """Collect uncalibrated logits without advancing the training RNG stream."""
    model.eval()
    outputs = {k: [] for k in ("indices", "logits", "targets", "mask")}
    with torch.random.fork_rng(devices=[device]):
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
        for batch in loader:
            logits = model.predictive_logits(batch["image"].to(device), samples)
            outputs["logits"].append(logits.float().cpu().numpy())
            outputs["indices"].append(batch["array_index"].numpy())
            outputs["targets"].append(batch["evaluation_targets"].numpy())
            outputs["mask"].append(batch["evaluation_mask"].numpy())
    return {key: np.concatenate(values) for key, values in outputs.items()}


def training_window(model, batches, loss, optimizer, scaler, config, device):
    use_anatomy = config["model"]["anatomy_enabled"]
    use_robustness = config["model"]["robustness_enabled"]
    weights = [b["weights"].to(device) for b in batches]

    def contribution(i):
        b = batches[i]
        logits, organs, other = model(
            b["image"].to(device), b["perturbed_image"].to(device) if use_robustness else None
        )
        return loss(
            logits, b["targets"].to(device), weights[i], anatomy_logits=organs,
            anatomy_masks=b["anatomy_masks"].to(device) if use_anatomy else None, perturbed_logits=other,
        )

    return execute_amp_window(optimizer, scaler, weights, contribution,
                              anatomy_enabled=use_anatomy, robustness_enabled=use_robustness)


def run_experiment(config):
    name = config["experiment"]["name"]
    output = Path(config["paths"]["outputs_root"]) / "experiments" / name
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        return _train(config, output)


def _train(config, output):
    checkpoint = output / "state.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint.exists() else None
    if state is not None and state["complete"]:
        recorded = json.loads((output / "protocol.json").read_text("utf-8"))
        if recorded["configuration"] != config or state["run_hash"] != canonical_sha256(recorded):
            raise ValueError(f"Completed checkpoint does not match its recorded protocol: {output}")
        history_path = output / "history.json"
        if not history_path.exists() or json.loads(history_path.read_text("utf-8")) != state["history"]:
            atomic_json(history_path, state["history"])
        return state["history"]

    settings = config["training"]
    seed = settings["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(seed, include_cuda=True)
    torch.set_num_threads(1)
    device = torch.device(settings["device"])
    root = Path(config["paths"]["project_root"])
    modules = root / "src/aur_net"
    hashes = {p.relative_to(modules).as_posix(): file_sha256(p)
              for group in ("data", "losses", "models", "utils") for p in sorted((modules / group).glob("*.py"))}
    hashes["engine/experiment.py"] = file_sha256(Path(__file__))
    hashes["metrics/ranking.py"] = file_sha256(modules / "metrics/ranking.py")
    identity = {"configuration": config, "implementation_sha256": hashes,
                "initial_weights_sha256": INITIAL_WEIGHTS_SHA256, "torch": str(torch.__version__)}
    run_hash = canonical_sha256(identity)
    if state is not None and state["run_hash"] != run_hash:
        raise ValueError(f"Checkpoint belongs to a different protocol: {output}")
    atomic_json(output / "protocol.json", identity)
    model = AURNet(config).to(device)
    loss = create_loss(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=settings["grad_scaler_init_scale"])
    loaders = create_augmented_training_loaders(config, dataset_specs(config))
    try:
        history, best_epoch, best_score, best_model = [], 0, -math.inf, None
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            restore_rng_state(state["rng"])
            restore_loader_state(loaders["train"], state["loader"])
            history, best_epoch = state["history"], state["best_epoch"]
            best_score, best_model = state["best_score"], state["best_model"]
            del state
        for epoch in range(len(history) + 1, settings["max_epochs"] + 1):
            set_loader_epoch(loaders["train"], epoch - 1)
            model.train()
            iterator = iter(loaders["train"])
            updated = overflow = inactive = 0
            while batches := list(islice(iterator, settings["gradient_accumulation_steps"])):
                result = training_window(model, batches, loss, optimizer, scaler, config, device)
                updated += int(result.optimizer_updated)
                overflow += int(result.overflow_detected)
                inactive += int(result.reason == "no_active_objective")
                if (updated + overflow + inactive) % 100 == 0:
                    print(f"{output.name} epoch {epoch} windows {updated+overflow+inactive}", flush=True)
            if not updated:
                raise RuntimeError("No optimizer updates in this epoch")
            validation = predict(model, loaders["validate"], device,
                                 samples=config["uncertainty"]["mc_samples"] or 1, seed=seed)
            probabilities = expit(validation["logits"].astype(np.float64)).mean(axis=1)
            ranking = compute_ranking_metrics(probabilities, validation["targets"], validation["mask"])
            score = float(np.mean([row.average_precision for row in ranking]))
            if not math.isfinite(score):
                raise ValueError("Primary validation endpoint undefined")
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({"epoch": epoch, "validation_macro_ap": score, "optimizer_updates": updated,
                            "overflow_windows": overflow, "inactive_windows": inactive})
            complete = epoch - best_epoch >= settings["early_stopping_patience"] or epoch == settings["max_epochs"]
            tmp = checkpoint.with_suffix(".pt.tmp")
            torch.save({"run_hash": run_hash, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "rng": capture_rng_state(include_cuda=True),
                        "loader": capture_loader_state(loaders["train"]), "best_model": best_model,
                        "best_score": best_score, "best_epoch": best_epoch, "history": history,
                        "complete": complete}, tmp)
            os.replace(tmp, checkpoint)
            atomic_json(output / "history.json", history)
            print(f"{output.name} epoch {epoch} validation macro AP {score:.6f}", flush=True)
            if complete:
                break
        return history
    finally:
        close_augmented_training_loaders(loaders)
