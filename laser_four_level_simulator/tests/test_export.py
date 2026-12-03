from __future__ import annotations

from io import BytesIO

import pandas as pd

from src.export import dataframe_to_csv_bytes, dataframes_to_excel_bytes


def test_dataframe_to_csv_bytes_serializes_without_index() -> None:
    df = pd.DataFrame({"a": [1], "b": [2]})

    csv_bytes = dataframe_to_csv_bytes(df)

    assert csv_bytes.decode("utf-8") == "a,b\n1,2\n"


def test_dataframes_to_excel_bytes_contains_named_sheets() -> None:
    sheets = {
        "time_solution": pd.DataFrame({"t": [0.0], "N1": [1.0]}),
        "stationary": pd.DataFrame({"N_total": [1.0]}),
    }

    excel_bytes = dataframes_to_excel_bytes(sheets)
    workbook = pd.ExcelFile(BytesIO(excel_bytes))

    assert set(workbook.sheet_names) == {"time_solution", "stationary"}
