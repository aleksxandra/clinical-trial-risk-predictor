import httpx
import pytest
import respx

from ctrp.data.cache import PageCache
from ctrp.data.client import (
    BASE_URL,
    ClinicalTrialsAPIError,
    ClinicalTrialsClient,
    IncompleteDownloadError,
    RateLimiter,
)

URL = f"{BASE_URL}/studies"
PARAMS = {"filter.overallStatus": "COMPLETED"}
SNAP = "2026-01-01"


def studies(n, start=0):
    return [{"protocolSection": {"id": start + i}} for i in range(n)]


def make_client(tmp_path, sleeps=None, **kw):
    sleeps = sleeps if sleeps is not None else []
    return ClinicalTrialsClient(
        str(tmp_path), sleep=sleeps.append, rate_per_minute=6000, backoff_base=1.0, **kw
    )


@respx.mock
def test_pagination_follows_tokens_and_matches_total(tmp_path):
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(
                200, json={"studies": studies(3), "nextPageToken": "t2", "totalCount": 5}
            ),
            httpx.Response(200, json={"studies": studies(2, 3)}),
        ]
    )
    result = make_client(tmp_path).fetch_studies(PARAMS, snapshot_date=SNAP)
    assert len(result) == 5
    assert route.call_count == 2
    assert "pageToken" not in route.calls[0].request.url.params
    assert route.calls[1].request.url.params["pageToken"] == "t2"
    assert route.calls[0].request.url.params["countTotal"] == "true"


@respx.mock
def test_count_mismatch_raises(tmp_path):
    respx.get(URL).mock(
        return_value=httpx.Response(200, json={"studies": studies(2), "totalCount": 5})
    )
    with pytest.raises(IncompleteDownloadError):
        make_client(tmp_path).fetch_studies(PARAMS, snapshot_date=SNAP)


@respx.mock
def test_retries_429_honouring_retry_after(tmp_path):
    sleeps = []
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={"studies": studies(1), "totalCount": 1}),
        ]
    )
    result = make_client(tmp_path, sleeps).fetch_studies(PARAMS, snapshot_date=SNAP)
    assert len(result) == 1
    assert 7.0 in sleeps


@respx.mock
def test_retries_5xx_with_exponential_backoff(tmp_path):
    sleeps = []
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(200, json={"studies": [], "totalCount": 0}),
        ]
    )
    make_client(tmp_path, sleeps).fetch_studies(PARAMS, snapshot_date=SNAP)
    backoffs = [s for s in sleeps if s >= 0.5]
    assert len(backoffs) == 2
    assert backoffs[0] <= 1.0 and backoffs[1] <= 2.0 and backoffs[1] > backoffs[0] * 0.5


@respx.mock
def test_retries_transport_errors(tmp_path):
    respx.get(URL).mock(
        side_effect=[
            httpx.ConnectError("boom"),
            httpx.Response(200, json={"studies": [], "totalCount": 0}),
        ]
    )
    assert make_client(tmp_path).fetch_studies(PARAMS, snapshot_date=SNAP) == []


@respx.mock
def test_404_fails_immediately_without_retry(tmp_path):
    route = respx.get(URL).mock(return_value=httpx.Response(404, text="not found"))
    with pytest.raises(ClinicalTrialsAPIError, match="404"):
        make_client(tmp_path).fetch_studies(PARAMS, snapshot_date=SNAP)
    assert route.call_count == 1


@respx.mock
def test_exhausted_retries_raise_clear_error(tmp_path):
    route = respx.get(URL).mock(return_value=httpx.Response(500))
    with pytest.raises(ClinicalTrialsAPIError, match="Giving up"):
        make_client(tmp_path, max_retries=2).fetch_studies(PARAMS, snapshot_date=SNAP)
    assert route.call_count == 3


@respx.mock
def test_cache_hit_makes_no_http_requests(tmp_path):
    route = respx.get(URL).mock(
        return_value=httpx.Response(200, json={"studies": studies(2), "totalCount": 2})
    )
    first = make_client(tmp_path).fetch_studies(PARAMS, snapshot_date=SNAP)
    assert route.call_count == 1
    second = make_client(tmp_path).fetch_studies(PARAMS, snapshot_date=SNAP)
    assert route.call_count == 1
    assert first == second


@respx.mock
def test_corrupt_cache_page_is_refetched(tmp_path):
    route = respx.get(URL).mock(
        return_value=httpx.Response(200, json={"studies": studies(2), "totalCount": 2})
    )
    client = make_client(tmp_path)
    client.fetch_studies(PARAMS, snapshot_date=SNAP)
    cache = PageCache(tmp_path, SNAP, {**PARAMS, "pageSize": 1000, "countTotal": "true"})
    cache.page_path(1).write_text("garbage")
    assert len(client.fetch_studies(PARAMS, snapshot_date=SNAP)) == 2
    assert route.call_count == 2


@respx.mock
def test_interrupted_download_resumes_from_cache(tmp_path):
    page1 = {"studies": studies(3), "nextPageToken": "t2", "totalCount": 5}
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(200, json=page1),
            httpx.Response(200, json={"studies": studies(2, 3)}),
        ]
    )
    client = make_client(tmp_path)
    list(client.iter_pages(PARAMS, snapshot_date=SNAP, max_pages=1))  # "interrupted"
    assert len(client.fetch_studies(PARAMS, snapshot_date=SNAP)) == 5
    assert respx.calls.call_count == 2  # page 1 was not re-requested


@respx.mock
def test_manifest_written_on_completion(tmp_path):
    respx.get(URL).mock(
        return_value=httpx.Response(200, json={"studies": studies(2), "totalCount": 2})
    )
    client = make_client(tmp_path)
    client.fetch_studies(PARAMS, snapshot_date=SNAP)
    cache = PageCache(tmp_path, SNAP, {**PARAMS, "pageSize": 1000, "countTotal": "true"})
    manifest = cache.read_manifest()
    assert manifest["complete"] and manifest["n_records"] == 2 and manifest["snapshot_date"] == SNAP


def test_rate_limiter_enforces_min_interval():
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(per_minute=60, clock=lambda: now[0], sleep=sleep)  # 1 req/s
    limiter.wait()
    limiter.wait()
    limiter.wait()
    assert slept == [pytest.approx(1.0), pytest.approx(1.0)]
