"""Вспомогательные функции экспорта результатов симуляции."""

from __future__ import annotations

from io import BytesIO

import pandas as pd


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Сериализовать DataFrame в CSV-байты UTF-8."""
    return df.to_csv(index=False).encode("utf-8")


def dataframes_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Сериализовать именованные DataFrame в Excel-книгу в памяти."""
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return buffer.getvalue()
