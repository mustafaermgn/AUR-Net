"""Sınıflandırma ve lokalizasyon için aynı doğrulanmış VinDr görüntülerini açar."""

from contextlib import contextmanager
import json

from filelock import FileLock

from aur_net.engine.evaluation_data import HeldOutImages
from aur_net.metrics.prediction_provenance import file_sha256


@contextmanager
def verified_vindr(root):
    cache = root / "project/outputs/preprocessing/vindr"
    receipt_path = cache / "integrity.json"
    if not cache.is_dir():
        raise FileNotFoundError("VinDr-CXR hazırlık dizini bulunamadı")
    with FileLock(str(cache / "prepare.lock")):
        if not receipt_path.is_file():
            raise FileNotFoundError("VinDr-CXR bütünlük raporu bulunamadı")
        receipt = json.loads(receipt_path.read_text("utf-8"))
        if not receipt["complete"]:
            raise FileNotFoundError("VinDr-CXR hazırlığı tamamlanmadı")
        config = json.loads((root / "vindr_external_v1/download_config.json").read_text("utf-8"))
        if receipt["binding"]["manifest"] != config["manifest_sha256"]:
            raise ValueError("VinDr manifestosu kayıtlı test kümesiyle uyuşmuyor")
        index_path = cache / "index.json"
        if file_sha256(index_path) != receipt["index_sha256"]:
            raise ValueError("VinDr görüntü indeksinin özeti uyuşmuyor")
        index = json.loads(index_path.read_text("utf-8"))
        # HeldOutImages ayrıca görüntü dizisini, manifestoyu ve dönüşüm kodunu doğrular.
        dataset = HeldOutImages(root, "external")
        rows = dataset.rows
        if (index["binding"] != receipt["binding"] or receipt["expected_images"] != len(rows)
                or receipt["counts"].get("ready") != len(rows) or len(index["files"]) != len(rows)):
            raise ValueError("VinDr indeks kapsamı uyuşmuyor")
        geometry = []
        for row in rows:
            entry = index["files"].get(row["image_id"], {})
            if entry.get("status") != "ready":
                raise ValueError("VinDr indeksinde doğrulanmamış görüntü var")
            geometry.append(tuple(entry["geometry"]))
        yield dataset, geometry, file_sha256(receipt_path)
