"""Tests for the FastAPI upload endpoint (src/web/app.py)."""
import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.web.app import app

FIXTURES = Path(__file__).parent / "fixtures"
client = TestClient(app)


def zip_dir(directory: Path, prefix: str = "") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for path in directory.rglob("*.py"):
            zf.write(path, prefix + str(path.relative_to(directory)))
    return buf.getvalue()


def post_zip(data: bytes, name: str = "project.zip", **params):
    return client.post(
        "/analyze",
        files={"file": (name, data, "application/zip")},
        params=params,
    )


def test_analyze_returns_cli_report_shape():
    resp = post_zip(zip_dir(FIXTURES / "simple_cycle"))
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "project.zip"
    assert body["total_files"] >= 2
    assert len(body["cycles"]) == 1
    cycle = body["cycles"][0]
    assert {"cycle_id", "files", "severity", "score"} <= cycle.keys()
    assert "numeric_score" in cycle["score"]


def test_single_top_level_folder_is_used_as_root():
    # GitHub "Download ZIP" wraps everything in one folder
    resp = post_zip(zip_dir(FIXTURES / "simple_cycle", prefix="repo-main/"))
    assert resp.status_code == 200
    assert len(resp.json()["cycles"]) == 1


def test_rejects_non_zip():
    resp = post_zip(b"not a zip file", name="x.zip")
    assert resp.status_code == 400


@pytest.mark.parametrize("bad_name", ["../escape.py", "/abs/escape.py", "a/../../escape.py"])
def test_rejects_paths_outside_archive(bad_name):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(bad_name, "x = 1\n")
    resp = post_zip(buf.getvalue())
    assert resp.status_code == 400
    assert "outside" in resp.json()["detail"]


def test_rejects_oversized_archive(monkeypatch):
    import src.web.app as api
    monkeypatch.setattr(api, "MAX_UNCOMPRESSED_BYTES", 10)
    resp = post_zip(zip_dir(FIXTURES / "simple_cycle"))
    assert resp.status_code == 413


def test_exclude_tests_param():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("pkg/__init__.py", "")
        zf.writestr("pkg/a.py", "x = 1\n")
        zf.writestr("tests/test_a.py", "from pkg import a\n")
        zf.writestr("tests/helper.py", "from tests import test_a\n")
    data = buf.getvalue()
    with_tests = post_zip(data).json()["total_files"]
    without = post_zip(data, exclude_tests=True).json()["total_files"]
    assert without < with_tests


def test_rejects_request_body_over_limit():
    import src.web.app as api
    resp = post_zip(b"x" * (api.MAX_REQUEST_BYTES + 1))
    assert resp.status_code == 413


def test_rejects_too_many_imports(monkeypatch):
    import src.web.app as api
    monkeypatch.setattr(api, "MAX_IMPORTS", 1)
    resp = post_zip(zip_dir(FIXTURES / "simple_cycle"))
    assert resp.status_code == 413
    assert "imports" in resp.json()["detail"]


def test_rejects_chunked_body_over_limit():
    """No Content-Length (chunked transfer): the limit still applies while streaming."""
    import src.web.app as api

    def body():
        yield b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"p.zip\"\r\n\r\n"
        chunk = b"x" * 2**20
        for _ in range(api.MAX_REQUEST_BYTES // len(chunk) + 2):
            yield chunk
        yield b"\r\n--b--\r\n"

    resp = client.post("/analyze", content=body(),
                       headers={"content-type": "multipart/form-data; boundary=b"})
    assert "content-length" not in resp.request.headers
    assert resp.status_code == 413
    assert resp.json()["detail"] == "Content Too Large"  # framework limit, not the endpoint's check
