"""``list_schema_options`` lists existing schemas, the default among them."""

from __future__ import annotations

import pytest

from chronotranscriber.llm.prompts import DEFAULT_SCHEMA_PATH, list_schema_options


@pytest.mark.unit
def test_the_listed_schemas_exist_and_include_the_default() -> None:
    paths = [path for _, path in list_schema_options()]
    assert DEFAULT_SCHEMA_PATH in paths
    assert [path for path in paths if not path.exists()] == []
