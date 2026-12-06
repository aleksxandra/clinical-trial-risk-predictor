import json
from pathlib import Path

import pandas as pd
import pytest

from ctrp.data.parse import parse_studies
from tests.synthetic import make_synthetic_cohort

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_studies() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(FIXTURES.glob("*.json"))]


@pytest.fixture
def parsed_fixtures(fixture_studies) -> pd.DataFrame:
    return parse_studies(fixture_studies)


@pytest.fixture
def synthetic_cohort() -> pd.DataFrame:
    return make_synthetic_cohort()
