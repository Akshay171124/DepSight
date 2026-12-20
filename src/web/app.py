"""HTTP API for Circular Dependency Detective.

Run with:  uvicorn src.web.app:app --port 8000
"""
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from ..report import ProjectTooLarge, analyze_project as run_analysis, build_report

MAX_UPLOAD_BYTES = 50 * 1024 * 1024           # compressed .zip
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 2**20   # plus multipart framing; enforced while
                                               # the body streams in, before it is spooled to disk
MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024    # .py files once extracted
MAX_FILES = 5_000      # exact betweenness on 5k files takes ~20 s
MAX_IMPORTS = 25_000

app = FastAPI(title="Circular Dependency Detective")


def _save_upload(upload: UploadFile, dest: Path) -> None:
    """Copy the upload to disk, refusing anything over MAX_UPLOAD_BYTES."""
    written = 0
    with dest.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"Upload is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
            out.write(chunk)


def _extract_python_files(archive: Path, dest: Path) -> int:
    """Extract only the .py files, rejecting entries that would land outside dest."""
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile:
        raise HTTPException(400, "Upload is not a valid .zip file")

    with zf:
        members = []
        for info in zf.infolist():
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or ":" in info.filename:
                raise HTTPException(400, f"Archive entry points outside the archive: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise HTTPException(400, f"Archive contains a symbolic link: {info.filename}")
            if info.is_dir() or path.suffix != ".py" or "__MACOSX" in path.parts:
                continue
            members.append((info, path))

        if len(members) > MAX_FILES:
            raise HTTPException(413, f"Archive has more than {MAX_FILES} Python files")
        # zipfile stops reading each entry at its declared size, so this caps disk use
        if sum(info.file_size for info, _ in members) > MAX_UNCOMPRESSED_BYTES:
            raise HTTPException(413, f"Python files exceed {MAX_UNCOMPRESSED_BYTES // 2**20} MB uncompressed")

        for info, path in members:
            target = dest.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
    return len(members)


def _project_root(extracted: Path) -> Path:
    """Use the single top-level folder (as in GitHub's "Download ZIP") as the root."""
    entries = list(extracted.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extracted


@app.post("/analyze", max_body_size=MAX_REQUEST_BYTES)
def analyze(file: UploadFile = File(...), exclude_tests: bool = False):
    """Analyze a zipped Python project; returns the same JSON as `cdd analyze -o`.

    A plain `def` so FastAPI runs this CPU-bound work in its thread pool.
    """
    with tempfile.TemporaryDirectory(prefix="cdd-upload-") as tmp:
        tmp = Path(tmp)
        archive = tmp / "upload.zip"
        extracted = tmp / "project"
        extracted.mkdir()

        _save_upload(file, archive)
        if _extract_python_files(archive, extracted) == 0:
            raise HTTPException(400, "Archive contains no .py files")

        try:
            result = run_analysis(_project_root(extracted), exclude_tests=exclude_tests,
                                  max_imports=MAX_IMPORTS)
        except ProjectTooLarge as e:
            raise HTTPException(413, str(e))
        return build_report(result, project_label=file.filename or "upload.zip")


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
        <head><title>Circular Dependency Detective</title></head>
        <body>
            <h1>Upload a Python project to analyze</h1>
            <form action="/analyze" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept=".zip">
                <button type="submit">Analyze</button>
            </form>
        </body>
    </html>
    """
