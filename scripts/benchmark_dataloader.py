import json
import time
import hashlib
import gc

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import psutil
import torch

from torch.utils.data import DataLoader, Subset

from aur_net.utils.config import (
    load_config,
    read_json,
    config_hash
)

from aur_net.data.dataset import AURDataset

from aur_net.utils.reproducibility import (
    seed_everything
)

ROOT = Path(r"D:\Datasets\AUR-Net")
PROJECT = ROOT / "project"
REPORTS = ROOT / "environment_reports"

SAMPLE_COUNT = 1024
BATCH_SIZE = 8
SEED = 42


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def process_tree_rss():

    process = psutil.Process()

    total = process.memory_info().rss

    for child in process.children(recursive=True):

        try:

            total += child.memory_info().rss

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            continue

    return total / (1024 ** 2)


def benchmark_epoch(loader, expected_order):

    start = time.perf_counter()

    count = 0
    batches = 0
    order = []

    peak_rss = process_tree_rss()

    first_batch_seconds = None

    for batch in loader:

        if first_batch_seconds is None:

            first_batch_seconds = (
                time.perf_counter() - start
            )

        indices = batch["array_index"].tolist()

        count += len(indices)
        batches += 1

        order.extend(indices)

        if batches % 8 == 0:

            peak_rss = max(
                peak_rss,
                process_tree_rss()
            )

    peak_rss = max(
        peak_rss,
        process_tree_rss()
    )

    elapsed = time.perf_counter() - start

    assert count == SAMPLE_COUNT

    assert batches == (
        SAMPLE_COUNT // BATCH_SIZE
    )

    assert order == expected_order

    return {
        "images": count,
        "batches": batches,
        "seconds": round(elapsed, 4),
        "samples_per_second": round(
            count / elapsed, 2
        ),
        "first_batch_seconds": round(
            first_batch_seconds, 4
        ),
        "observed_peak_tree_rss_mib": round(
            peak_rss, 2
        ),
        "order_sha256": hashlib.sha256(
            np.asarray(
                order,
                dtype="<i8"
            ).tobytes()
        ).hexdigest()
    }


def run_benchmark(
    cfg,
    specifications,
    positions,
    workers
):

    dataset = AURDataset(
        cfg,
        specifications,
        split="train"
    )

    subset = Subset(
        dataset,
        positions
    )

    expected_order = (
        dataset.indices[positions].tolist()
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    options = {
        "dataset": subset,
        "batch_size": BATCH_SIZE,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": False,
        "drop_last": False,
        "generator": generator
    }

    if workers > 0:

        options.update({
            "persistent_workers": True,
            "prefetch_factor": 2
        })

    loader = DataLoader(**options)

    try:

        cold = benchmark_epoch(
            loader,
            expected_order
        )

        warm = benchmark_epoch(
            loader,
            expected_order
        )

        return {
            "workers": workers,
            "persistent_workers": workers > 0,
            "prefetch_factor": (
                2 if workers > 0 else None
            ),
            "pin_memory": False,
            "cold": cold,
            "warm": warm,
            "passed": True
        }

    finally:

        del loader
        del subset

        gc.collect()

        dataset.close()


def main():

    start = time.perf_counter()

    torch.set_num_threads(1)

    seed_everything(SEED)

    config = load_config()

    contract = read_json(
        REPORTS / "dataset_contract_v1.json"
    )

    integrity_path = (
        REPORTS / "batch_integrity_v1.json"
    )

    integrity = read_json(integrity_path)

    assert contract["passed"]
    assert integrity["passed"]

    assert (
        config_hash(config)
        == contract["config_hash"]
        == integrity["config_hash"]
    )

    specifications = {
        item["name"]: {
            "shape": item["shape"],
            "dtype": item["dtype"]
        }
        for item in contract["arrays"]
    }

    rng = np.random.default_rng(SEED)

    positions = rng.choice(
        config["data"]["train_images"],
        size=SAMPLE_COUNT,
        replace=False
    ).tolist()

    experiments = [
        "e00_baseline.json",
        "e07_aur_net.json"
    ]

    results = []

    initial_memory = psutil.virtual_memory()

    print("=" * 75)
    print("AUR-NET DATALOADER PERFORMANCE")
    print("=" * 75)

    print(
        "Total RAM GiB:",
        round(
            initial_memory.total / 1024 ** 3,
            2
        )
    )

    print(
        "Available RAM GiB:",
        round(
            initial_memory.available / 1024 ** 3,
            2
        )
    )

    print("Samples per pass:", SAMPLE_COUNT)
    print("Batch size:", BATCH_SIZE)

    for filename in experiments:

        cfg = load_config(
            experiment_path=(
                PROJECT
                / "configs/experiments"
                / filename
            )
        )

        name = Path(filename).stem

        for workers in (0, 1, 2):

            print()
            print("-" * 75)
            print(
                f"EXPERIMENT: {name}"
                f" | Workers: {workers}"
            )

            available_gib = (
                psutil.virtual_memory().available
                / 1024 ** 3
            )

            if workers > 0 and available_gib < 2.5:

                print(
                    "SKIPPED: Insufficient available RAM"
                )

                results.append({
                    "experiment": name,
                    "workers": workers,
                    "status": "skipped",
                    "reason": "low_available_ram"
                })

                continue

            try:

                result = run_benchmark(
                    cfg,
                    specifications,
                    positions,
                    workers
                )

                result["experiment"] = name
                result["status"] = "completed"

                results.append(result)

                print(
                    "Cold speed:",
                    result["cold"]["samples_per_second"]
                )

                print(
                    "Warm speed:",
                    result["warm"]["samples_per_second"]
                )

                print(
                    "First batch seconds:",
                    result["cold"]["first_batch_seconds"]
                )

                print(
                    "Warm peak tree RSS MiB:",
                    result["warm"][
                        "observed_peak_tree_rss_mib"
                    ]
                )

                print("Order validation: OK")

            except Exception as exc:

                results.append({
                    "experiment": name,
                    "workers": workers,
                    "status": "failed",
                    "error": repr(exc)
                })

                print("FAILED:", repr(exc))

            finally:

                gc.collect()

    completed = [
        item for item in results
        if item["status"] == "completed"
    ]

    skipped = [
        item for item in results
        if item["status"] == "skipped"
    ]

    failed = [
        item for item in results
        if item["status"] == "failed"
    ]

    checks = {
        "six_configurations_recorded": (
            len(results) == 6
        ),
        "baseline_zero_worker_completed": any(
            item["experiment"] == "e00_baseline"
            and item["workers"] == 0
            for item in completed
        ),
        "aur_net_zero_worker_completed": any(
            item["experiment"] == "e07_aur_net"
            and item["workers"] == 0
            for item in completed
        ),
        "no_failed_configurations": (
            len(failed) == 0
        ),
        "all_completed_orders_identical": (
            len({
                item[phase]["order_sha256"]
                for item in completed
                for phase in ("cold", "warm")
            }) == 1
        )
    }

    report = {
        "stage": "2.8.5",
        "version": "dataloader_performance_v1",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "config_hash": config_hash(config),
        "batch_integrity_report_sha256": (
            sha256_file(integrity_path)
        ),
        "sample_count": SAMPLE_COUNT,
        "sample_split": "train",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "worker_candidates": [0, 1, 2],
        "results": results,
        "completed": len(completed),
        "skipped": len(skipped),
        "failed": len(failed),
        "checks": checks,
        "passed": all(checks.values()),
        "all_configurations_completed": (
            len(completed) == 6
        ),
        "gpu_used": False,
        "test_images_read": False,
        "training_started": False,
        "elapsed_seconds": round(
            time.perf_counter() - start,
            2
        )
    }

    output = (
        REPORTS
        / "dataloader_performance_v1.json"
    )

    output.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print()
    print("=" * 75)
    print("PERFORMANCE COMPARISON")
    print("=" * 75)

    for item in completed:

        print(
            f"{item['experiment']:<20}"
            f" Workers={item['workers']}"
            f" | Cold={item['cold']['samples_per_second']}"
            f" | Warm={item['warm']['samples_per_second']}"
            f" | RAM={item['warm']['observed_peak_tree_rss_mib']} MiB"
        )

    print()
    print("Completed:", len(completed), "/ 6")
    print("Skipped:", len(skipped))
    print("Failed:", len(failed))

    print(
        "Successful checks:",
        sum(checks.values()),
        "/",
        len(checks)
    )

    print("Report:", output)
    print("Elapsed:", report["elapsed_seconds"], "seconds")

    if not report["passed"]:

        raise RuntimeError(
            "Performance validation failed"
        )

    if skipped:

        print("PERFORMANCE BENCHMARK PARTIALLY COMPLETED")

    else:

        print("AUR-NET DATALOADER PERFORMANCE VALIDATED")

    print("=" * 75)


if __name__ == "__main__":

    main()
