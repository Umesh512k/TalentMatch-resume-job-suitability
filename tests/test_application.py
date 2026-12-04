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

from app import PRESETS, extract_text_from_pdf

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
    assert len(at.tabs) == 4

    # Verify Dark Mode toggle switches cleanly without exceptions
    dark_toggle = [t for t in at.toggle if t.label == "Dark Mode"][0]
    dark_toggle.set_value(True).run(timeout=30)
    assert len(at.exception) == 0

    # Loading a sample JD must NEVER populate resume or allow prediction without a resume
    jd_btn = [b for b in at.button if b.label == "Load Sample JD"][0]
    jd_btn.click().run(timeout=30)
    assert at.text_area(key="candidate_resume_input").value == ""
    analyse_btn = [b for b in at.button if b.label == "Analyse Candidate Suitability"][0]
    analyse_btn.click().run(timeout=30)
    assert len(at.error) >= 1
    # Tab 3 displays a single empty-session prompt via st.info; no single-candidate prediction info banner should appear
    assert len(at.info) == 1

    # Once user provides a resume, prediction succeeds cleanly
    sample_resume, _ = PRESETS["ML Engineer (Strong Match)"]
    at.text_area(key="candidate_resume_input").set_value(sample_resume).run(timeout=30)
    analyse_btn = [b for b in at.button if b.label == "Analyse Candidate Suitability"][0]
    analyse_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    assert any("**Prediction Explanation**" in m.value for m in at.markdown)
    assert len(at.info) == 1


def test_streamlit_blocks_prediction_when_no_resume_provided() -> None:
    at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    # Initial state has 1 static Skill Alias table in Tab 3 and zero ranked tables
    initial_df_count = len(at.dataframe)
    assert initial_df_count == 1

    # 1. Click Analyse without uploading or entering a resume
    analyse_btn = [b for b in at.button if b.label == "Analyse Candidate Suitability"][0]
    analyse_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.error) >= 1
    assert len(at.info) == 1  # Only Tab 3's empty-session info prompt, no prediction explanation

    # 2. Fill JD in Batch tab, click Screen & Rank without uploaded/pasted resumes -> error & no new table
    fill_jd_btn = [b for b in at.button if b.label == "Fill Sample ML Engineer JD"][0]
    fill_jd_btn.click().run(timeout=30)
    batch_btn = [b for b in at.button if b.label == "Screen & Rank Candidates"][0]
    batch_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.error) >= 1
    assert len(at.dataframe) == initial_df_count

    # 3. After producing a prediction, clearing resume hides stale output
    sample_resume, sample_jd = PRESETS["ML Engineer (Strong Match)"]
    at.text_area(key="candidate_resume_input").set_value(sample_resume).run(timeout=30)
    at.text_area(key="target_jd_input").set_value(sample_jd).run(timeout=30)
    analyse_btn = [b for b in at.button if b.label == "Analyse Candidate Suitability"][0]
    analyse_btn.click().run(timeout=30)
    assert len(at.info) >= 1

    clear_btn = [b for b in at.button if b.label == "Clear"][0]
    clear_btn.click().run(timeout=30)
    # Only Tab 3's session info (now a dataframe is added to Tab 3 for eval_history)
    assert len(at.info) == 0


def test_batch_ranking_and_analytics_tabs_end_to_end() -> None:
    at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert len(at.exception) == 0

    # Tab 3 Skill Alias table should be populated cleanly
    assert len(at.dataframe) == 1

    # Tab 2: Fill sample JD + paste 2 candidate resumes separated by --- -> Screen & Rank Candidates
    fill_jd_btn = [b for b in at.button if b.label == "Fill Sample ML Engineer JD"][0]
    fill_jd_btn.click().run(timeout=30)

    r1, _ = PRESETS["ML Engineer (Strong Match)"]
    r2, _ = PRESETS["Unrelated Profile (Sales -> DevOps)"]
    at.text_area(key="batch_pasted_resumes").set_value(f"{r1}\n---\n{r2}").run(timeout=30)

    batch_btn = [b for b in at.button if b.label == "Screen & Rank Candidates"][0]
    batch_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    # 1 batch ranked shortlist table + 1 Tab 3 Session Overview table + 1 Tab 3 Skill Alias table
    assert len(at.dataframe) == 3
    ranked_df = at.dataframe[0].value
    assert len(ranked_df) == 2
    assert list(ranked_df["Rank"]) == [1, 2]

    # Non-resume text in Candidate Evaluator must inform user and block scoring
    at.text_area(key="candidate_resume_input").set_value(
        "TAX INVOICE #8841\nSubtotal: $250\nGrand Total: $295\nAmount Due: $295\nGSTIN: 29ABCDE1234F1Z5"
    ).run(timeout=30)
    at.text_area(key="target_jd_input").set_value(PRESETS["ML Engineer (Strong Match)"][1]).run(timeout=30)
    analyse_btn = [b for b in at.button if b.label == "Analyse Candidate Suitability"][0]
    analyse_btn.click().run(timeout=30)
    assert any("non-resume" in e.value.lower() or "does not appear to be" in e.value.lower() for e in at.error)

    # Mixed valid + non-resume in Batch Shortlist skips non-resume with warning and only ranks valid resume
    at.text_area(key="batch_pasted_resumes").set_value(
        f"{r1}\n---\nAssignment Submission Guidelines: Question 1 Maximum Marks 100 Due Date Friday."
    ).run(timeout=30)
    batch_btn = [b for b in at.button if b.label == "Screen & Rank Candidates"][0]
    batch_btn.click().run(timeout=30)
    assert len(at.exception) == 0
    assert any("not recognized as a resume" in w.value.lower() for w in at.warning)
    assert len(at.dataframe[0].value) == 1

    # Verify Sample Job Loader was removed from Sidebar and favicon exists
    assert not any(b.label == "Load Sample Job Description" for b in at.sidebar.button)
    assert (APP_PATH.parent / "assets" / "favicon.png").exists()

    # Verify custom 404 query route & recovery button
    at_404 = AppTest.from_file(str(APP_PATH))
    at_404.query_params["page"] = "unknown-route"
    at_404.run(timeout=30)
    assert any("404" in e.value for e in at_404.error)
    back_btn = [b for b in at_404.button if b.label == "Back to TalentMatch Home"][0]
    back_btn.click().run(timeout=30)
    assert len(at_404.tabs) == 4

    # Verify ATS Score Checker tab: blocks empty/non-resume and renders ATS breakdown on valid resume + optional JD
    ats_tab_at = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    ats_btn = [b for b in ats_tab_at.button if b.label == "Check ATS Score"][0]
    ats_btn.click().run(timeout=30)
    assert any("no resume provided" in e.value.lower() for e in ats_tab_at.error)

    rich_resume = (
        "UMESH C K\n"
        "Email: umeshck082@gmail.com | +91-9380823742 | github.com/Umesh512k\n"
        "PROFESSIONAL SUMMARY\n"
        "Python & Machine Learning Engineer experienced with Scikit-learn, Streamlit, SQL, and Docker.\n"
        "EDUCATION\n"
        "Bachelor of Engineering in Computer Science (2023-2027)\n"
        "TECHNICAL SKILLS\n"
        "Python, Scikit-learn, SQL, Docker, Git, Pandas, NumPy, FastAPI\n"
        "PROJECTS\n"
        "- Built an ML pipeline evaluated across 1,800 pairs achieving 81.94% accuracy.\n"
        "- Deployed a web app verified by 19 tests and reduced screening time by 60%.\n"
        "- Engineered REST APIs and automated validation scripts.\n"
    )
    ats_tab_at.text_area(key="ats_resume_input").set_value(rich_resume).run(timeout=30)
    fill_ats_jd = [b for b in ats_tab_at.button if b.label == "Fill Target JD (Optional)"][0]
    fill_ats_jd.click().run(timeout=30)
    ats_btn = [b for b in ats_tab_at.button if b.label == "Check ATS Score"][0]
    ats_btn.click().run(timeout=30)
    assert len(ats_tab_at.exception) == 0
    assert any("ATS Readiness Verdict" in m.value for m in ats_tab_at.markdown)

    # Verify department JD switcher (e.g., ECE, MECH, CIVIL) and saving a custom JD/circular
    ats_tab_at.selectbox(key="inline_dept_select").select("ECE").run(timeout=30)
    load_btn = [b for b in ats_tab_at.button if b.label == "Load Sample JD"][0]
    load_btn.click().run(timeout=30)
    assert "Embedded" in ats_tab_at.text_area(key="target_jd_input").value

    ats_tab_at.selectbox(key="custom_jd_dept").select("Custom / Circulars").run(timeout=30)
    ats_tab_at.text_input(key="custom_jd_role").set_value("Kaizentrix - Trainee Engineer").run(timeout=30)
    ats_tab_at.text_area(key="custom_jd_body").set_value(
        "Job Title: Trainee Engineer\nMandatory Requirements: Python, Git, SQL, REST APIs"
    ).run(timeout=30)
    save_btn = [b for b in ats_tab_at.button if b.label == "Save & Load Custom JD"][0]
    save_btn.click().run(timeout=30)
    assert len(ats_tab_at.exception) == 0
    assert "Trainee Engineer" in ats_tab_at.text_area(key="target_jd_input").value
    assert "Custom / Circulars" in ats_tab_at.selectbox(key="inline_dept_select").options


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
