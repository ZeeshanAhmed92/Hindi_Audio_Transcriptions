"""Thin HTTP client for the ffmpeg_recorder_v2 API (read-only consumer).

Every recorder interaction goes through here so the ingest loop and the
dashboard routes share one timeout/error policy. The recorder may live on
another machine — set RECORDER_BASE_URL accordingly.
"""
import os
import requests

BASE_URL = os.environ.get("RECORDER_BASE_URL", "http://127.0.0.1:5005").rstrip("/")
TIMEOUT = 10


class RecorderUnavailable(Exception):
    pass


def _get(path, params=None, timeout=TIMEOUT):
    try:
        r = requests.get(f"{BASE_URL}{path}", params=params, timeout=timeout)
        r.raise_for_status()
        return r
    except requests.RequestException as e:
        raise RecorderUnavailable(f"GET {path}: {e}") from e


def list_sources() -> list:
    """[{id, name, url, record_folder_name, wav_export, state, logo_url, ...}]"""
    return _get("/api/sources").json()


def recording_dates(slug: str) -> list:
    """['2026-06-12', ...] newest first."""
    return _get("/api/recording_dates", {"source": slug}).json()


def recording_slots(slug: str, date: str) -> list:
    """date is 'YYYY-MM-DD'. One entry per slot of the day:
    {slot_idx, slot_start_sec, slot_start_hms, slot_length_sec,
     has_file, in_progress, is_live, duration_sec}"""
    return _get("/api/recording_slots", {"source": slug, "date": date}).json()


def recording_playback(slug: str, date: str, slot_idx: int) -> dict:
    """{url, type, is_live, duration_sec, [snapshot_key|preview_token]}"""
    return _get("/api/recording",
                {"source": slug, "date": date, "slot_idx": slot_idx}).json()


def snapshot_status(key: str) -> dict:
    return _get("/api/snapshot_status", {"key": key}).json()


def preview_status(token: str) -> dict:
    return _get("/api/preview_status", {"token": token}).json()


def exists(relpath: str) -> bool:
    """HEAD-check a file under the recorder's recording_folder."""
    try:
        r = requests.head(f"{BASE_URL}/rec/{relpath}", timeout=TIMEOUT)
        return r.status_code == 200
    except requests.RequestException as e:
        raise RecorderUnavailable(f"HEAD /rec/{relpath}: {e}") from e


def download(relpath: str, dest_path: str) -> bool:
    """Stream a file from /rec/<relpath> to dest_path.
    Returns False on 404 (file not there); raises RecorderUnavailable on
    network trouble."""
    try:
        with requests.get(f"{BASE_URL}/rec/{relpath}", stream=True,
                          timeout=TIMEOUT) as r:
            if r.status_code == 404:
                return False
            r.raise_for_status()
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            tmp = dest_path + ".part"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            os.replace(tmp, dest_path)
            return True
    except requests.RequestException as e:
        raise RecorderUnavailable(f"GET /rec/{relpath}: {e}") from e


def set_wav_export(source_id: int, on: bool):
    try:
        r = requests.patch(f"{BASE_URL}/api/sources/{source_id}",
                           json={"wav_export": 1 if on else 0}, timeout=TIMEOUT)
        r.raise_for_status()
    except requests.RequestException as e:
        raise RecorderUnavailable(f"PATCH /api/sources/{source_id}: {e}") from e


def thumbnail(source_id: int):
    """Returns (bytes, content_type) or None when the recorder has no logo."""
    try:
        r = requests.get(f"{BASE_URL}/api/sources/{source_id}/thumbnail",
                         timeout=TIMEOUT)
        if r.status_code != 200:
            return None
        return r.content, r.headers.get("Content-Type", "image/jpeg")
    except requests.RequestException:
        return None


def range_build(slug: str, date: str, start_hms: str, end_hms: str) -> dict:
    """Kick off (or look up) the recorder's MP4 export for a time window.
    Returns {job_id, state, progress, url, download_url, ...}."""
    try:
        r = requests.post(f"{BASE_URL}/api/recordings/range_build",
                          json={"source": slug, "date": date,
                                "start_hms": start_hms, "end_hms": end_hms},
                          timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        raise RecorderUnavailable(f"POST range_build: {e}") from e


def range_status(job_id: str) -> dict:
    return _get("/api/recordings/range_status", {"job_id": job_id}).json()
