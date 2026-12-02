"""Raw column schema (docs/ARCHITECTURE.md section 4.1).

Column names are exactly those of the IEEE-CIS ``train_transaction`` / ``train_identity`` files.
"""

from __future__ import annotations

ID_COLUMN = "TransactionID"
TIME_COLUMN = "TransactionDT"
LABEL_COLUMN = "isFraud"

# String-valued columns. Missing values are NaN.
CATEGORICAL_COLUMNS: list[str] = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
]

# Numeric feature columns (card1 and the addr columns are numeric codes in the real data).
NUMERIC_COLUMNS: list[str] = [
    "TransactionAmt",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "C1",
    "C2",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "C9",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D10",
    "D15",
]

# Column order of a raw transaction table.
RAW_COLUMNS: list[str] = [
    ID_COLUMN,
    TIME_COLUMN,
    LABEL_COLUMN,
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "C1",
    "C2",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "C9",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D10",
    "D15",
    "DeviceType",
]

# pandas dtypes of a raw transaction table (pandas >= 3: "str" is the string dtype).
DTYPES: dict[str, str] = {
    ID_COLUMN: "int64",
    TIME_COLUMN: "int64",
    LABEL_COLUMN: "int64",
    "card1": "int64",
    **{name: "float64" for name in NUMERIC_COLUMNS if name != "card1"},
    **{name: "str" for name in CATEGORICAL_COLUMNS},
}
