"""Polite, cached HTTP access shared by all scrapers.

Every raw response is stored under data/external/cache/, so
- re-running a notebook never hits the server twice (fast, reproducible),
- the exact raw data we analysed can be submitted with the project.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import requests

from src import config
from src.utils import log

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": config.USER_AGENT})


def _cache_path(url: str, params: dict | None, data: str | None, ext: str) -> Path:
    key = json.dumps([url, params, data], sort_keys=True, default=str)
    return config.EXTERNAL / "cache" / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.{ext}"


def fetch(url: str, params: dict | None = None, data: str | None = None, as_json: bool = True,
          sleep: float = 1.0, retries: int = 4, timeout: int = 120):
    """GET (or POST when `data` is given) with caching, retries and back-off."""
    path = _cache_path(url, params, data, "json" if as_json else "html")
    if path.exists():
        txt = path.read_text(encoding="utf-8")
        return json.loads(txt) if as_json else txt
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            r = (SESSION.post(url, data={"data": data}, timeout=timeout) if data
                 else SESSION.get(url, params=params, timeout=timeout))
            if r.status_code in (429, 502, 503, 504):        # rate-limited / busy
                raise requests.HTTPError(f"status {r.status_code}")
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
            time.sleep(sleep)                                 # be polite
            return r.json() if as_json else r.text
        except (requests.RequestException, ValueError) as e:
            wait = 5 * 2 ** attempt
            log.warning("%s failed (%s), retry in %ds", url, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")
