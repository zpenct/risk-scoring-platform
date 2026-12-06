"""Request and response models of the scoring API (docs/ARCHITECTURE.md section 8).

JSON field names are the lower-case dataset column names (``transaction_amt``, ``p_emaildomain``,
``c1``). ``FIELD_TO_COLUMN`` maps them to the schema column names used by ``riskplat.features``.

Fields the dataset never leaves empty are required; fields that are sometimes empty in the
data (``card2``, ``addr1``, ``d2``, ``device_type`` and so on) may be omitted or ``null``.
Unknown fields and values of the wrong JSON type are rejected (HTTP 422). Category values are
not restricted to a list: a category unseen in training maps to the ``unknown`` code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from riskplat.data import schema

# Upper bounds of the "sensible range" checks.
MAX_TRANSACTION_DT = 10**10  # seconds, about 317 years; also keeps values exact as doubles
MAX_AMOUNT = 10**9
MAX_TEXT_LENGTH = 64

# Dataset column -> JSON field.
FIELD_TO_COLUMN: dict[str, str] = {
    "transaction_id": schema.ID_COLUMN,
    "transaction_dt": schema.TIME_COLUMN,
    "transaction_amt": "TransactionAmt",
    "product_cd": "ProductCD",
    "p_emaildomain": "P_emaildomain",
    "r_emaildomain": "R_emaildomain",
    "device_type": "DeviceType",
    **{name.lower(): name for name in ("card1", "card2", "card3", "card4", "card5", "card6")},
    **{name.lower(): name for name in ("addr1", "addr2")},
    **{f"c{n}": f"C{n}" for n in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)},
    **{f"d{n}": f"D{n}" for n in (1, 2, 3, 4, 10, 15)},
}

Decision = Literal["allow", "block"]

_Count = Annotated[float, Field(ge=0, allow_inf_nan=False)]
_OptionalNumber = Annotated[float | None, Field(ge=0, allow_inf_nan=False)]
_OptionalDelta = Annotated[float | None, Field(allow_inf_nan=False)]  # D4 and D15 can be negative
_Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)]
_OptionalText = Annotated[str | None, Field(min_length=1, max_length=MAX_TEXT_LENGTH)]


class ScoreRequest(BaseModel):
    """One raw transaction. The API computes the derived features itself."""

    model_config = ConfigDict(extra="forbid", strict=True)

    transaction_id: Annotated[int, Field(ge=0)]
    transaction_dt: Annotated[int, Field(ge=0, le=MAX_TRANSACTION_DT)]
    transaction_amt: Annotated[float, Field(gt=0, le=MAX_AMOUNT, allow_inf_nan=False)]
    product_cd: _Text
    card1: Annotated[int, Field(ge=0)]
    card2: _OptionalNumber = None
    card3: _OptionalNumber = None
    card4: _OptionalText = None
    card5: _OptionalNumber = None
    card6: _OptionalText = None
    addr1: _OptionalNumber = None
    addr2: _OptionalNumber = None
    p_emaildomain: _OptionalText = None
    r_emaildomain: _OptionalText = None
    c1: _Count
    c2: _Count
    c4: _Count
    c5: _Count
    c6: _Count
    c7: _Count
    c8: _Count
    c9: _Count
    c10: _Count
    c11: _Count
    c12: _Count
    c13: _Count
    c14: _Count
    d1: _OptionalNumber = None
    d2: _OptionalNumber = None
    d3: _OptionalNumber = None
    d4: _OptionalDelta = None
    d10: _OptionalNumber = None
    d15: _OptionalDelta = None
    device_type: _OptionalText = None

    _frame: pd.DataFrame | None = PrivateAttr(default=None)

    def to_frame(self) -> pd.DataFrame:
        """One-row DataFrame with the schema column names and dtypes (missing values are NaN).

        Built once per request and reused (building it takes about 1 ms). Callers must not modify
        it; ``compute_features`` copies what it needs.
        """
        if self._frame is None:
            values = self.model_dump()
            columns: dict[str, Any] = {}
            for field, column in FIELD_TO_COLUMN.items():
                dtype, value = schema.DTYPES[column], values[field]
                if dtype == "str":
                    columns[column] = pd.Series([value], dtype="str")
                elif dtype == "int64":
                    columns[column] = np.array([value], dtype="int64")
                else:
                    columns[column] = np.array(
                        [np.nan if value is None else value], dtype="float64"
                    )
            self._frame = pd.DataFrame(columns)
        return self._frame


class ScoreResponse(BaseModel):
    transaction_id: int
    score: Annotated[float, Field(ge=0, le=1)]
    decision: Decision
    model_version: str
    cached: bool
    degraded: bool


def payload_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Request body for one dataset row (a dict or a Series with the schema column names).

    Missing values become ``None`` and numpy scalars become Python numbers, so the result can be
    sent as JSON. Used by the tests and the load test.
    """
    payload: dict[str, Any] = {}
    for field, column in FIELD_TO_COLUMN.items():
        value = row[column]
        if value is None or pd.isna(value):
            payload[field] = None
        elif field in ("transaction_id", "transaction_dt", "card1"):
            payload[field] = int(value)
        elif isinstance(value, str):
            payload[field] = value
        else:
            payload[field] = float(value)
    return payload
