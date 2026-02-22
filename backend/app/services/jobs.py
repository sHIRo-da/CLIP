import uuid
from typing import Dict

JOBS: Dict[str, dict] = {}

def create_job():
    job_id = str(uuid.uuid4())
    JOBS[job_id] = {"state": "running", "progress": 0, "message": "starting"}
    return job_id

def update_job(job_id: str, progress: int, message: str):
    if job_id in JOBS:
        JOBS[job_id].update({"progress": progress, "message": message})

def finish_job(job_id: str, message: str = "done"):
    if job_id in JOBS:
        JOBS[job_id].update({"state": "done", "progress": 100, "message": message})

def fail_job(job_id: str, message: str):
    if job_id in JOBS:
        JOBS[job_id].update({"state": "error", "message": message})
