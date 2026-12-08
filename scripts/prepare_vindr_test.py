"""Incrementally prepare official VinDr test images and seal a complete inference cache."""

import argparse
import csv
import hashlib
import json
import os
import warnings
from collections import Counter
from pathlib import Path

from filelock import FileLock
import numpy as np
from pydicom.errors import InvalidDicomError

from aur_net.engine.evaluation_data import read_rows, vindr_image
from aur_net.engine.experiment import atomic_json
from aur_net.metrics.prediction_provenance import file_sha256


def prepare(project, source):
    manifest = project.parent / "vindr_external_v1/vindr_test_manifest.csv"
    rows = read_rows(manifest)
    config = json.loads((manifest.parent / "download_config.json").read_text("utf-8"))
    manifest_sha = file_sha256(manifest)
    if manifest_sha != config["manifest_sha256"]:
        raise ValueError("VinDr manifestosu kayıtlı resmi test kümesiyle uyuşmuyor")
    if len(rows) != 3000 or len({r["image_id"] for r in rows}) != 3000:
        raise ValueError("Invalid external manifest")
    cache = project / "outputs/preprocessing/vindr"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache / "prepare.lock")):
        image_path = cache / "images.npy"
        index_path = cache / "index.json"
        expected = {"manifest": manifest_sha, "analysis": file_sha256(project / "configs/publication_analysis_v1.json"),
                    "conversion_source": file_sha256(project / "src/aur_net/engine/evaluation_data.py")}
        state = json.loads(index_path.read_text("utf-8")) if index_path.exists() else {"binding": expected, "files": {}}
        if state["binding"] != expected:
            raise ValueError("External preprocessing protocol or manifest changed")
        images = np.lib.format.open_memmap(image_path, mode="r+" if image_path.exists() else "w+",
                                           shape=(len(rows), 224, 224), dtype=np.uint8)
        counts = Counter()
        retry_rows = []
        for i, row in enumerate(rows):
            item = row["image_id"]
            path = source / row["relative_path"]
            if not path.is_file():
                status = "missing"
                state["files"].pop(item, None)
            else:
                before = path.stat()
                signature = [before.st_size, before.st_mtime_ns]
                prior = state["files"].get(item, {})
                if (prior.get("signature") == signature and prior.get("source") == str(path)
                    and prior.get("status") == "ready" and prior.get("image_sha256") == hashlib.sha256(images[i]).hexdigest()):
                    status = "ready"
                else:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            image, geometry = vindr_image(path)
                        sha = file_sha256(path)
                        after = path.stat()
                        if signature != [after.st_size, after.st_mtime_ns]:
                            raise OSError("File changed while decoding")
                        images[i] = image
                        status = "ready"
                        state["files"][item] = {"source": str(path), "signature": signature, "source_sha256": sha,
                            "image_sha256": hashlib.sha256(image).hexdigest(), "geometry": list(geometry), "status": status}
                    except (InvalidDicomError, ValueError, OSError, AttributeError, RuntimeError, NotImplementedError) as err:
                        status = "unreadable"
                        state["files"][item] = {"source": str(path), "signature": signature,
                                                "status": status, "error_type": type(err).__name__}
            counts[status] += 1
            if status != "ready":
                retry_rows.append({"image_id": item, "relative_path": row["relative_path"],
                                   "download_url": row["download_url"], "status": status,
                                   "error_type": state["files"].get(item, {}).get("error_type", "")})
            if (i + 1) % 300 == 0:
                images.flush()
                atomic_json(index_path, state)
        images.flush()
        del images
        atomic_json(index_path, state)
        retry_path = cache / "retry_manifest.csv"
        tmp = retry_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image_id", "relative_path", "download_url", "status", "error_type"])
            writer.writeheader()
            writer.writerows(retry_rows)
        os.replace(tmp, retry_path)
        summary = {"binding": expected, "counts": dict(counts), "expected_images": len(rows),
                   "complete": counts["ready"] == len(rows), "index_sha256": file_sha256(index_path),
                   "retry_manifest_sha256": file_sha256(retry_path)}
        if summary["complete"]:
            summary["images_sha256"] = file_sha256(image_path)
        atomic_json(cache / "integrity.json", summary)
        print(json.dumps(summary["counts"]), flush=True)
        return summary


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=project.parents[1] / "VinDr-CXR")
    prepare(project, parser.parse_args().source)
