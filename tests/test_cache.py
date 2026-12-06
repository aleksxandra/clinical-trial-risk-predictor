import json

from ctrp.data.cache import PageCache, query_hash

PARAMS = {"filter.overallStatus": "COMPLETED", "pageSize": 10}


def test_query_hash_ignores_key_order_and_detects_changes():
    assert query_hash({"a": 1, "b": 2}) == query_hash({"b": 2, "a": 1})
    assert query_hash({"a": 1}) != query_hash({"a": 2})


def test_roundtrip_and_layout(tmp_path):
    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    page = {"studies": [{"x": 1}], "totalCount": 1}
    cache.write_page(1, page)
    assert cache.read_page(1) == page
    assert cache.page_path(1).parent.parent.name == "2026-01-01"
    assert cache.page_path(1).name == "page_0001.json"


def test_missing_page_is_none(tmp_path):
    assert PageCache(tmp_path, "2026-01-01", PARAMS).read_page(1) is None


def test_corrupt_page_is_detected_and_removed(tmp_path):
    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    cache.write_page(1, {"studies": []})
    cache.page_path(1).write_text("{truncated")
    assert cache.read_page(1) is None
    assert not cache.page_path(1).exists()


def test_page_without_studies_key_is_treated_as_corrupt(tmp_path):
    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    cache.write_page(1, {"unexpected": True})
    assert cache.read_page(1) is None


def test_write_is_atomic_no_temp_files_left(tmp_path):
    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    cache.write_page(1, {"studies": []})
    assert [p.name for p in cache.dir.iterdir()] == ["page_0001.json"]


def test_different_snapshot_dates_do_not_share_cache(tmp_path):
    PageCache(tmp_path, "2026-01-01", PARAMS).write_page(1, {"studies": []})
    assert PageCache(tmp_path, "2026-02-01", PARAMS).read_page(1) is None


def test_manifest_roundtrip(tmp_path):
    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    assert cache.read_manifest() is None
    cache.write_manifest({"n_records": 3})
    assert json.loads(cache.manifest_path.read_text()) == {"n_records": 3}


def test_read_all_studies_requires_complete_manifest(tmp_path):
    import pytest

    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    cache.write_page(1, {"studies": [{"a": 1}]})
    with pytest.raises(FileNotFoundError):
        cache.read_all_studies()
    cache.write_page(2, {"studies": [{"a": 2}]})
    cache.write_manifest({"complete": True, "n_pages": 2, "n_records": 2})
    assert cache.read_all_studies() == [{"a": 1}, {"a": 2}]


def test_read_all_studies_detects_missing_page_and_count_mismatch(tmp_path):
    import pytest

    cache = PageCache(tmp_path, "2026-01-01", PARAMS)
    cache.write_page(1, {"studies": [{"a": 1}]})
    cache.write_manifest({"complete": True, "n_pages": 2, "n_records": 2})
    with pytest.raises(FileNotFoundError, match="page 2"):
        cache.read_all_studies()
    cache.write_manifest({"complete": True, "n_pages": 1, "n_records": 5})
    with pytest.raises(ValueError, match="count"):
        cache.read_all_studies()
