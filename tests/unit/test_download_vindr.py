"""download_vindr_test.py için yerel sahte HTTP sunucusuyla testler (ağ erişimi gerektirmez)."""

import base64
import csv
import hashlib
import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_vindr_test.py"
spec = importlib.util.spec_from_file_location("download_vindr_test", SCRIPT)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)

AUTH = "Basic " + base64.b64encode(b"user:secret").decode()


def make_server(files, state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            state["requests"].append((self.path, self.headers.get("Range")))
            if self.headers.get("Authorization") != AUTH:
                self.send_response(401)
                self.end_headers()
                return
            body = files.get(self.path.lstrip("/"))
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            start = 0
            if self.headers.get("Range"):
                start = int(self.headers["Range"].split("=")[1].rstrip("-"))
                if start >= len(body):
                    self.send_response(416)
                    self.end_headers()
                    return
                self.send_response(206)
            else:
                self.send_response(200)
            payload = body[start:]
            if self.path.lstrip("/") in state.get("truncate_once", set()) and not start:
                state["truncate_once"].discard(self.path.lstrip("/"))
                payload = payload[: len(payload) // 2]  # bağlantı yarıda kopmuş gibi
                self.send_header("Content-Length", str(len(body) - start))
                self.end_headers()
                self.wfile.write(payload)
                self.close_connection = True
                return
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ids = [f"{i:032x}" for i in range(3000)]
    blobs = {f"test/{i}.dicom": hashlib.sha256(i.encode()).digest() * 50 for i in ids[:5]}
    sums = "\n".join(f"{hashlib.sha256(b).hexdigest()}  {p}" for p, b in blobs.items())
    sums += "\n" + "\n".join(f"{'0' * 64}  test/{i}.dicom" for i in ids[5:])
    files = dict(blobs, **{"SHA256SUMS.txt": sums.encode()})
    state = {"requests": []}
    server = make_server(files, state)
    dest = tmp_path / "vindr"
    (dest / "test").mkdir(parents=True)
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, ["image_id", "relative_path"])
        writer.writeheader()
        writer.writerows({"image_id": i, "relative_path": f"test/{i}.dicom"} for i in ids)
    # Kalan 2995 dosya "zaten inmiş ve doğru" kabul edilir: boş dosya + boş içeriğin özeti.
    # Böylece test yalnızca ilk 5 dosyanın indirilmesine odaklanır.
    for i in ids[5:]:
        (dest / f"test/{i}.dicom").write_bytes(b"")
    empty = hashlib.sha256(b"").hexdigest()
    sums = sums.replace("0" * 64, empty)
    files["SHA256SUMS.txt"] = sums.encode()
    monkeypatch.setenv("PHYSIONET_PASSWORD", "secret")
    base = f"http://127.0.0.1:{server.server_address[1]}/"
    yield dest, manifest, base, blobs, state
    server.shutdown()


def run(dest, manifest, base, *extra):
    return dl.main(["--user", "user", "--dest", str(dest), "--manifest", str(manifest),
                    "--base-url", base, "--timeout", "5", "--retries", "3", *extra])


def test_parse_checksums():
    text = f"{'a' * 64} test/x.dicom\n{'b' * 64} *test/y.dicom\nbozuk satir\n"
    assert dl.parse_checksums(text) == {"test/x.dicom": "a" * 64, "test/y.dicom": "b" * 64}


def test_downloads_and_verifies_all(setup):
    dest, manifest, base, blobs, _ = setup
    assert run(dest, manifest, base) == 0
    for rel, body in blobs.items():
        assert (dest / rel).read_bytes() == body
        assert not (dest / (rel + ".part")).exists()
    assert run(dest, manifest, base, "--verify-only") == 0


def test_resumes_partial_and_replaces_corrupt(setup):
    dest, manifest, base, blobs, state = setup
    rels = sorted(blobs)
    (dest / (rels[0] + ".part")).write_bytes(blobs[rels[0]][:100])  # yarım .part
    (dest / rels[1]).write_bytes(b"X" * len(blobs[rels[1]]))  # bozuk tam dosya
    assert run(dest, manifest, base) == 0
    for rel, body in blobs.items():
        assert (dest / rel).read_bytes() == body
    assert ("/" + rels[0], "bytes=100-") in state["requests"]


def test_recovers_from_dropped_connection(setup, monkeypatch):
    dest, manifest, base, blobs, state = setup
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    target = sorted(blobs)[2]
    state["truncate_once"] = {"SHA256SUMS.txt", target}  # hem özet dosyası hem DICOM yarıda kopar
    assert run(dest, manifest, base, "--workers", "1") == 0
    for rel, body in blobs.items():
        assert (dest / rel).read_bytes() == body
    assert any(p == "/" + target and r is not None for p, r in state["requests"])  # Range ile devam etti


def test_bad_password_aborts(setup, monkeypatch):
    dest, manifest, base, _, _ = setup
    monkeypatch.setenv("PHYSIONET_PASSWORD", "yanlis")
    with pytest.raises(SystemExit, match="401"):
        run(dest, manifest, base)
