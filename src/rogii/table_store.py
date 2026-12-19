"""Fast table persistence helpers for experiment pair tables.

CSV remains convenient for small summaries, but event-pair candidate tables are
large enough that repeated CSV parsing dominates iteration time.  This module
stores DataFrames as columnar NPZ files while preserving enough dtype metadata
for the current numeric/string pair-table schema.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _column_key(i: int) -> str:
    return f"c{i:04d}"


def write_dataframe_npz(df: pd.DataFrame, path: Path) -> None:
    """Write a pandas DataFrame as an uncompressed columnar NPZ file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    columns_meta = []
    for i, col in enumerate(df.columns):
        key = _column_key(i)
        s = df[col]
        if pd.api.types.is_bool_dtype(s.dtype):
            arrays[key] = s.fillna(False).to_numpy(dtype=np.bool_)
            columns_meta.append({"name": str(col), "kind": "bool"})
        elif pd.api.types.is_numeric_dtype(s.dtype):
            arrays[key] = s.to_numpy()
            columns_meta.append({"name": str(col), "kind": "numeric", "dtype": str(s.dtype)})
        else:
            missing = s.isna().to_numpy(dtype=np.bool_)
            values = s.fillna("").astype(str).to_numpy(dtype=np.str_)
            arrays[key] = values
            arrays[f"{key}_missing"] = missing
            columns_meta.append({"name": str(col), "kind": "string"})

    meta = {"columns": columns_meta}
    arrays["__meta__"] = np.array(json.dumps(meta), dtype=np.str_)
    np.savez(path, **arrays)


def read_dataframe_npz(path: Path) -> pd.DataFrame:
    """Read a DataFrame saved with :func:`write_dataframe_npz`."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["__meta__"].item()))
        out: dict[str, Any] = {}
        for i, col_meta in enumerate(meta["columns"]):
            key = _column_key(i)
            name = col_meta["name"]
            kind = col_meta["kind"]
            values = data[key]
            if kind == "string":
                arr = values.astype(object)
                missing = data[f"{key}_missing"].astype(bool)
                arr[missing] = np.nan
                out[name] = arr
            else:
                out[name] = values
    return pd.DataFrame(out)


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or NPZ table based on file suffix."""

    path = Path(path)
    if path.suffix.lower() == ".npz":
        return read_dataframe_npz(path)
    return pd.read_csv(path)


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame as CSV or NPZ based on file suffix."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npz":
        write_dataframe_npz(df, path)
    else:
        df.to_csv(path, index=False)
