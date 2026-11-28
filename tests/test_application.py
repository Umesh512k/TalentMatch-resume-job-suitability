"""Tests for PDF text extraction, Streamlit dashboard rendering, and startup."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import extract_text_from_pdf

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(body)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_pdf_text_extraction_success_and_error_handling() -> None:
    pdf_bytes = _build_minimal_pdf("Python Developer with 3 years experience in SQL and Docker")
    extracted, err = extract_text_from_pdf(pdf_bytes)
    assert err is None
    assert "Python Developer" in extracted
    assert "Docker" in extracted

    bad_text, bad_err = extract_text_from_pdf(b"not-a-valid-pdf")
    assert bad_text == ""
    assert bad_err is not None


def test_streamlit_dashboard_renders_and_predicts_via_apptest() -> None:
    at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.tabs) == 3

    # Load preset from sidebar, then click Analyse Candidate Suitability
    load_btn = [b for b in at.button if b.label == "Load Selected Preset"][0]
    load_btn.click().run(timeout=30)
    assert len(at.exception) == 0

    analyse_btn = [b for b in at.button if b.label == "Analyse Candidate Suitability"][0]
    analyse_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.info) >= 1


def test_streamlit_application_starts_headless(tmp_path: Path) -> None:
    port = _free_port()
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["USERPROFILE"] = str(tmp_path)
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
            f"--server.port={port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        healthy = False
        for _ in range(40):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as resp:
                    if resp.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.5)
        if not healthy:
            out, err = proc.communicate(timeout=5) if proc.poll() is not None else (b"", b"")
            raise AssertionError(
                f"Streamlit app failed to respond on /_stcore/health. "
                f"stdout={out.decode(errors='ignore')} stderr={err.decode(errors='ignore')}"
            )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
