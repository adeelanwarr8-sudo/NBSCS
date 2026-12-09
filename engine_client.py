"""Client for the full-engine runner (plan step 10): starts the GitHub Actions workflow full_engine.yml
for one scenario, follows it, and reads its result.

Needs a GitHub token with "Actions: read and write" on the repository, stored in the Streamlit secrets:

    [github]
    token = "github_pat_..."
    repo = "owner/NBSCS"
    branch = "main"
"""

import io
import json
import time
import uuid
import zipfile

API = "https://api.github.com"


def config(secrets) -> dict | None:
    try:
        g = secrets["github"]
        return {"token": g["token"], "repo": g["repo"], "branch": g.get("branch", "main")}
    except Exception:  # no secrets file or no [github] section
        return None


def _headers(cfg):
    return {"Authorization": f"Bearer {cfg['token']}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def dispatch(cfg: dict, settings: dict) -> str:
    import requests
    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    r = requests.post(f"{API}/repos/{cfg['repo']}/actions/workflows/full_engine.yml/dispatches",
                      headers=_headers(cfg), timeout=20,
                      json={"ref": cfg["branch"], "inputs": {"job_id": job_id, "settings": json.dumps(settings)}})
    r.raise_for_status()
    return job_id


def status(cfg: dict, job_id: str) -> dict:
    """{'state': 'queued' | 'in_progress' | 'completed' | 'not_found', 'conclusion': ..., 'run_id': ..., 'url': ...}"""
    import requests
    r = requests.get(f"{API}/repos/{cfg['repo']}/actions/workflows/full_engine.yml/runs",
                     headers=_headers(cfg), params={"per_page": 30, "event": "workflow_dispatch"}, timeout=20)
    r.raise_for_status()
    for run in r.json().get("workflow_runs", []):
        if run.get("display_title", "").endswith(job_id):
            return {"state": run["status"], "conclusion": run.get("conclusion"), "run_id": run["id"],
                    "url": run["html_url"]}
    return {"state": "not_found", "conclusion": None, "run_id": None, "url": None}


def result(cfg: dict, run_id: int) -> dict | None:
    import requests
    r = requests.get(f"{API}/repos/{cfg['repo']}/actions/runs/{run_id}/artifacts", headers=_headers(cfg), timeout=20)
    r.raise_for_status()
    arts = r.json().get("artifacts", [])
    if not arts:
        return None
    z = requests.get(arts[0]["archive_download_url"], headers=_headers(cfg), timeout=60)
    z.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
        return json.loads(zf.read("result.json"))
