"""ClinicalTrials.gov API v2 client: pagination, rate limiting, retries and local caching."""

from __future__ import annotations

import datetime as dt
import random
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from ctrp.data.cache import PageCache

BASE_URL = "https://clinicaltrials.gov/api/v2"
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class ClinicalTrialsAPIError(RuntimeError):
    """Raised for non-retryable HTTP errors or when retries are exhausted."""


class IncompleteDownloadError(RuntimeError):
    """Raised when the number of downloaded records does not match the API's totalCount."""


class RateLimiter:
    """Enforces a minimum interval between requests (clock and sleep are injectable)."""

    def __init__(
        self,
        per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / per_minute
        self._clock, self._sleep = clock, sleep
        self._next_allowed = 0.0

    def wait(self) -> None:
        now = self._clock()
        if now < self._next_allowed:
            self._sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self.interval


class ClinicalTrialsClient:
    def __init__(
        self,
        cache_root: str,
        *,
        http: httpx.Client | None = None,
        rate_per_minute: float = 40.0,
        max_retries: int = 5,
        backoff_base: float = 1.0,
        max_backoff: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cache_root = cache_root
        self._http = http or httpx.Client(
            timeout=30, headers={"User-Agent": "clinical-trial-risk-predictor/0.1"}
        )
        self._limiter = RateLimiter(rate_per_minute, clock=clock, sleep=sleep)
        self.max_retries = max_retries
        self.backoff_base, self.max_backoff = backoff_base, max_backoff
        self._sleep = sleep

    # -- low level -----------------------------------------------------------------------
    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        retry_after = response.headers.get("Retry-After") if response is not None else None
        if retry_after is not None:
            try:
                return min(float(retry_after), self.max_backoff)
            except ValueError:
                pass
        backoff = min(self.backoff_base * 2**attempt, self.max_backoff)
        return backoff * random.uniform(0.5, 1.0)  # jitter

    def get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET with rate limiting; retries 429/5xx/transport errors; fails fast on other 4xx."""
        url = f"{BASE_URL}{path}"
        last_problem = ""
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            response: httpx.Response | None = None
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as exc:
                last_problem = f"transport error: {exc!r}"
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in RETRYABLE_STATUS:
                    raise ClinicalTrialsAPIError(
                        f"HTTP {response.status_code} for {url}: {response.text[:200]}"
                    )
                last_problem = f"HTTP {response.status_code}"
            if attempt < self.max_retries:
                self._sleep(self._delay(attempt, response))
        raise ClinicalTrialsAPIError(
            f"Giving up on {url} after {self.max_retries + 1} attempts ({last_problem})"
        )

    # -- pagination + cache --------------------------------------------------------------
    def iter_pages(
        self,
        params: dict[str, Any],
        *,
        snapshot_date: str | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield result pages, reading from the local cache when possible.

        Cached pages are chained via their stored ``nextPageToken``, so an interrupted download
        resumes where it stopped. After the last page, the record count is checked against
        ``totalCount``; a mismatch raises :class:`IncompleteDownloadError`.
        """
        snapshot = snapshot_date or dt.datetime.now(dt.UTC).date().isoformat()
        query = {**params, "pageSize": params.get("pageSize", 1000), "countTotal": "true"}
        cache = PageCache(self.cache_root, snapshot, query)

        token: str | None = None
        total_count: int | None = None
        n_records = 0
        page_number = 0
        finished = False
        while max_pages is None or page_number < max_pages:
            page_number += 1
            page = cache.read_page(page_number)
            if page is None:
                request = dict(query)
                if token:
                    request["pageToken"] = token
                page = self.get_json("/studies", request)
                cache.write_page(page_number, page)
            if page_number == 1:
                total_count = page.get("totalCount")
            n_records += len(page["studies"])
            yield page
            token = page.get("nextPageToken")
            if not token:
                finished = True
                break

        if finished:
            if total_count is not None and n_records != total_count:
                raise IncompleteDownloadError(
                    f"Downloaded {n_records} records but API reported totalCount={total_count}"
                )
            cache.write_manifest(
                {
                    "snapshot_date": snapshot,
                    "params": query,
                    "total_count": total_count,
                    "n_records": n_records,
                    "n_pages": page_number,
                    "complete": True,
                    "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                }
            )

    def fetch_studies(self, params: dict[str, Any], **kwargs: Any) -> list[dict[str, Any]]:
        """Convenience wrapper returning all studies as a flat list."""
        return [s for page in self.iter_pages(params, **kwargs) for s in page["studies"]]
