"""Step 0 spike: can we recover the *registration-time* (v0) record via the documented API v2?

Uses only documented public endpoints and default client identification (no header spoofing).
Run:  python scripts/spike_version_history.py
"""

from __future__ import annotations

import collections

import httpx

BASE = "https://clinicaltrials.gov/api/v2"
QUERY = {
    "filter.advanced": (
        "AREA[Phase](PHASE2 OR PHASE3) AND AREA[StudyType]INTERVENTIONAL "
        "AND AREA[StartDate]RANGE[2012-01-01,2014-12-31]"
    ),
    "filter.overallStatus": "COMPLETED|TERMINATED|WITHDRAWN",
    "fields": (
        "NCTId,OverallStatus,StudyFirstSubmitDate,PrimaryCompletionDate,"
        "PrimaryCompletionDateType,EnrollmentInfo"
    ),
    "pageSize": 300,
    "countTotal": "true",
}


def main() -> None:
    with httpx.Client(timeout=30, headers={"User-Agent": "ctrp-spike/0.1"}) as c:
        # 1. Is there a documented history endpoint?
        probe = c.get(f"{BASE}/studies/NCT01614470/history")
        print(f"[1] GET /studies/{{nct}}/history -> HTTP {probe.status_code}")
        meta = c.get(f"{BASE}/version").json()
        print(f"    API {meta.get('apiVersion')}, data timestamp {meta.get('dataTimestamp')}")

        # 2. How much of the 'planned' info is already overwritten in the current record?
        r = c.get(f"{BASE}/studies", params=QUERY)
        r.raise_for_status()
        data = r.json()
        n = len(data["studies"])
        print(f"[2] cohort (2012-2014 starts): {data.get('totalCount')}; sampled {n}")

        stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for s in data["studies"]:
            ps = s["protocolSection"]
            status = ps["statusModule"]["overallStatus"]
            pcd = ps["statusModule"].get("primaryCompletionDateStruct", {}).get("type", "MISSING")
            enr = ps.get("designModule", {}).get("enrollmentInfo", {}).get("type", "MISSING")
            stats[status][f"primaryCompletion={pcd}"] += 1
            stats[status][f"enrollment={enr}"] += 1
        for status, cnt in stats.items():
            print(f"    {status}:")
            for k, v in sorted(cnt.items()):
                print(f"        {k}: {v}")


if __name__ == "__main__":
    main()
