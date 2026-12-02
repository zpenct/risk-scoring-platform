import re

import riskplat


def test_version_is_a_version_string() -> None:
    assert isinstance(riskplat.__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", riskplat.__version__)
