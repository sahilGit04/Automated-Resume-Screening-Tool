"""Choose the configured HTTP backend or the in-process screening service."""

import mimetypes
from typing import Sequence

import requests

from src.config import get_setting
from src.scorer import SHORTLIST_SIZE


def run_screening(
    job_description: str,
    uploaded_resumes: Sequence[tuple[str, bytes]],
    *,
    use_llm: bool = True,
    top_k: int = SHORTLIST_SIZE,
    demo_mode: bool = False,
) -> list[dict]:
    """Run screening through BACKEND_URL when set, otherwise in-process."""
    backend_url = str(get_setting("BACKEND_URL", "")).strip().rstrip("/")
    if not backend_url:
        from src.service import screen_uploaded_resumes

        return screen_uploaded_resumes(
            job_description,
            uploaded_resumes,
            use_llm=use_llm,
            top_k=top_k,
            demo_mode=demo_mode,
        )

    files = [
        (
            "files",
            (
                filename,
                content,
                mimetypes.guess_type(filename)[0] or "application/octet-stream",
            ),
        )
        for filename, content in uploaded_resumes
    ]
    response = requests.post(
        f"{backend_url}/analyze",
        files=files,
        data={
            "jd": job_description,
            "top_k": top_k,
            "analyze_jd": use_llm,
            "demo_mode": demo_mode,
        },
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload["results"]
