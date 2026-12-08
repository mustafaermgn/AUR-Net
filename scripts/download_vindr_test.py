"""VinDr-CXR resmi test kümesini PhysioNet'ten güvenli ve devam ettirilebilir biçimde indirir.

Tasarım ilkeleri
----------------
* Dosyalar önce ``<ad>.dicom.part`` olarak yazılır; PhysioNet'in resmi
  ``SHA256SUMS.txt`` özetiyle doğrulandıktan sonra atomik olarak ``.dicom``
  adına taşınır. Böylece ``prepare_vindr_test.py`` hiçbir zaman yarım dosya görmez.
* Kopan veya takılan bağlantılar zaman aşımıyla kesilir ve HTTP Range ile
  kaldığı yerden yeniden denenir (üstel bekleme).
* Var olan ``.dicom`` dosyaları da SHA-256 ile denetlenir; bozuk olanlar
  yeniden indirilir. Doğrulama sonuçları dosya boyutu/zamanına göre önbelleğe alınır.
* Şifre komut satırına yazılmaz: ``PHYSIONET_PASSWORD`` ortam değişkeni ya da
  ekranda görünmeyen ``getpass`` istemi kullanılır.

Kullanım (``D:\\Datasets\\AUR-Net`` dizininden)::

    .\\envs\\aur-net\\python.exe project/scripts/download_vindr_test.py --user <physionet_kullanici_adi>
    .\\envs\\aur-net\\python.exe project/scripts/download_vindr_test.py --user <ad> --verify-only
"""

import argparse
import base64
import csv
import getpass
import hashlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://physionet.org/files/vindr-cxr/1.0.0/"
CHUNK = 1 << 20
_print_lock = threading.Lock()


class AuthError(RuntimeError):
    """Kimlik doğrulama / erişim izni hatası: yeniden denemenin anlamı yoktur."""


def log(message):
    with _print_lock:
        print(message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_checksums(text):
    """``<sha256> <yol>`` satırlarını {göreli_yol: sha256} sözlüğüne çevirir."""
    sums = {}
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and len(parts[0]) == 64:
            sums[parts[1].lstrip("*").strip()] = parts[0].lower()
    return sums


def make_request(url, auth_header, start=0):
    request = urllib.request.Request(url, headers={"Authorization": auth_header,
                                                   "User-Agent": "Wget/1.21 (research-download)"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    return request


def open_url(url, auth_header, timeout, start=0):
    try:
        return urllib.request.urlopen(make_request(url, auth_header, start), timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            raise AuthError(f"HTTP {error.code}: kullanıcı adı/şifre hatalı ya da VinDr-CXR "
                            "veri kullanım sözleşmesi bu hesapta imzalı değil") from error
        raise


def fetch_text(url, auth_header, timeout, retries=5):
    for attempt in range(1, retries + 1):
        try:
            with open_url(url, auth_header, timeout) as response:
                return response.read().decode("utf-8")
        except AuthError:
            raise
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            if attempt == retries:
                raise
            log(f"  ! {url}: {type(error).__name__} -> yeniden deneniyor")
            time.sleep(min(60, 5 * attempt))


def download_one(url, target, expected_sha, auth_header, timeout, retries):
    """Tek dosyayı .part üzerinden indirir, doğrular ve yerine taşır."""
    part = target.with_name(target.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            start = part.stat().st_size if part.exists() else 0
            expected_size = None
            try:
                response = open_url(url, auth_header, timeout, start)
            except urllib.error.HTTPError as error:
                if error.code != 416:  # 416: .part zaten tam boyda olabilir
                    raise
                response = None
            if response is not None:
                with response:
                    resumed = start and response.status == 206
                    length = response.headers.get("Content-Length")
                    expected_size = (start if resumed else 0) + int(length) if length else None
                    with open(part, "ab" if resumed else "wb") as handle:
                        for block in iter(lambda: response.read(CHUNK), b""):
                            handle.write(block)
                if expected_size is not None and part.stat().st_size < expected_size:
                    # Bağlantı erken kapandı: .part korunur, sonraki deneme Range ile devam eder
                    raise http.client.IncompleteRead(b"", expected_size - part.stat().st_size)
            if sha256_file(part) == expected_sha:
                os.replace(part, target)
                return attempt
            part.unlink()  # bozuk içerik: baştan indir
            raise ValueError("SHA-256 uyuşmuyor")
        except AuthError:
            raise
        except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException) as error:
            if attempt == retries:
                raise RuntimeError(f"{retries} denemede indirilemedi: {error}") from error
            wait = min(300, 5 * 2 ** (attempt - 1))
            log(f"  ! {target.name}: {type(error).__name__}: {error} -> {wait}s sonra deneme {attempt + 1}")
            time.sleep(wait)
    raise AssertionError("unreachable")


def verify_existing(rows, dest, sums, cache_path):
    """Var olan .dicom dosyalarını SHA-256 ile denetler; eksik/bozuk satırları döndürür."""
    cache = json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
    todo, ok = [], 0
    for row in rows:
        rel = row["relative_path"]
        path = dest / rel
        if path.is_file():
            stat = path.stat()
            signature = [stat.st_size, stat.st_mtime_ns, sums[rel]]
            if cache.get(rel) != signature:
                if sha256_file(path) == sums[rel]:
                    cache[rel] = signature
                else:
                    cache.pop(rel, None)
                    part = path.with_name(path.name + ".part")
                    if not part.exists():
                        os.replace(path, part)  # Range ile devam etmeyi dene; olmazsa baştan iner
                    else:
                        path.unlink()
                    todo.append(row)
                    continue
            ok += 1
        else:
            cache.pop(rel, None)
            todo.append(row)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache), "utf-8")
    os.replace(tmp, cache_path)
    return ok, todo


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True, help="PhysioNet kullanıcı adı")
    parser.add_argument("--dest", type=Path, default=Path(r"D:\Datasets\VinDr-CXR"))
    parser.add_argument("--manifest", type=Path, default=root / "vindr_external_v1/vindr_test_manifest.csv")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60, help="takılan bağlantı için saniye")
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--verify-only", action="store_true", help="indirmeden yalnızca denetle")
    args = parser.parse_args(argv)

    password = os.environ.get("PHYSIONET_PASSWORD") or getpass.getpass("PhysioNet şifresi (görünmez): ")
    auth_header = "Basic " + base64.b64encode(f"{args.user}:{password}".encode()).decode()

    with open(args.manifest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 3000 or len({r["image_id"] for r in rows}) != 3000:
        sys.exit("Manifesto 3000 benzersiz resmi test görüntüsü içermiyor")

    sums_path = args.dest / "SHA256SUMS.txt"
    if not sums_path.exists():
        log("Resmi SHA256SUMS.txt indiriliyor...")
        try:
            text = fetch_text(args.base_url + "SHA256SUMS.txt", auth_header, args.timeout)
        except AuthError as error:
            sys.exit(str(error))
        sums_path.write_text(text, "utf-8")
    sums = parse_checksums(sums_path.read_text("utf-8"))
    missing_sums = [r["relative_path"] for r in rows if r["relative_path"] not in sums]
    if missing_sums:
        sys.exit(f"{len(missing_sums)} dosyanın resmi özeti bulunamadı, ör. {missing_sums[0]}")

    log("Var olan dosyalar SHA-256 ile denetleniyor (ilk çalıştırmada birkaç dakika sürebilir)...")
    ok, todo = verify_existing(rows, args.dest, sums, args.dest / ".sha256_verified.json")
    log(f"Doğrulanmış: {ok} / 3000   İndirilecek: {len(todo)}")
    if args.verify_only or not todo:
        return 0 if not todo else 1

    (args.dest / "test").mkdir(parents=True, exist_ok=True)
    failures, done, began = [], 0, time.time()
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = {pool.submit(download_one, args.base_url + r["relative_path"], args.dest / r["relative_path"],
                           sums[r["relative_path"]], auth_header, args.timeout, args.retries): r
               for r in todo}
    try:
        for future in as_completed(futures):
            row = futures[future]
            try:
                future.result()
                done += 1
                rate = done / max(time.time() - began, 1e-9) * 3600
                log(f"[{ok + done}/3000] {row['image_id']} tamam  (~{rate:.0f} dosya/saat)")
            except AuthError as error:
                pool.shutdown(wait=False, cancel_futures=True)
                log(str(error))
                os._exit(2)
            except Exception as error:  # noqa: BLE001 - diğer dosyalar devam etsin
                failures.append((row["image_id"], str(error)))
                log(f"  X {row['image_id']}: {error}")
    except KeyboardInterrupt:
        # Ağ okumasında bekleyen iş parçacıkları beklenmez; .part dosyaları
        # yalnızca SHA-256 doğrulamasından sonra yerine taşındığı için güvenle kesilebilir.
        pool.shutdown(wait=False, cancel_futures=True)
        log(f"\nDurduruldu. Bu oturumda {done} dosya indi; yarım dosyalar bir sonraki çalıştırmada devam eder.")
        os._exit(130)
    pool.shutdown()
    log(f"\nBitti. Doğrulanmış toplam: {ok + done} / 3000. Başarısız: {len(failures)}")
    if failures:
        log("Betiği yeniden çalıştırmak yalnızca eksik dosyaları dener.")
        return 1
    log("Sonraki adım: .\\envs\\aur-net\\python.exe project/scripts/prepare_vindr_test.py --source D:\\Datasets\\VinDr-CXR")
    return 0


if __name__ == "__main__":
    sys.exit(main())
