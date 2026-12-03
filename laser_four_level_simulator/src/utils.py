"""Вспомогательные функции валидации и разбора ввода."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence


DISTRIBUTION_TOLERANCE = 1e-9


def validate_positive(value: float, name: str) -> float:
    """Вернуть *value* как float, если значение конечно и строго положительно."""
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} должно быть конечным числом.")
    if numeric_value <= 0:
        raise ValueError(f"{name} должно быть больше 0.")
    return numeric_value


def validate_finite(value: float, name: str) -> float:
    """Вернуть *value* как float, если значение конечно."""
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} должно быть конечным числом.")
    return numeric_value


def validate_non_negative(value: float, name: str) -> float:
    """Вернуть *value* как float, если значение конечно и неотрицательно."""
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{name} должно быть конечным числом.")
    if numeric_value < 0:
        raise ValueError(f"{name} должно быть больше или равно 0.")
    return numeric_value


def validate_n_values(values: Sequence[float]) -> list[float]:
    """Проверить и вернуть положительные значения полной концентрации."""
    if len(values) == 0:
        raise ValueError("Нужно указать хотя бы одно значение N_total.")
    return [validate_positive(value, f"N_total[{index}]") for index, value in enumerate(values)]


def validate_g0_values(values: Sequence[float]) -> list[float]:
    if len(values) == 0:
        raise ValueError("Нужно указать хотя бы одно значение G0.")
    return [validate_non_negative(value, f"G0[{index}]") for index, value in enumerate(values)]


def normalize_distribution(
    distribution: Sequence[float],
) -> tuple[tuple[float, float, float, float], bool]:
    """Проверить и нормализовать четыре начальные доли населенностей.

    Возвращает нормализованное распределение и флаг, была ли нужна нормализация.
    """
    if len(distribution) != 4:
        raise ValueError("Начальное распределение должно содержать ровно четыре доли.")

    fractions = tuple(
        validate_non_negative(value, f"initial_distribution[{index}]")
        for index, value in enumerate(distribution)
    )
    total = sum(fractions)
    if total <= 0:
        raise ValueError("Сумма начальных долей должна быть больше 0.")

    was_normalized = not math.isclose(total, 1.0, rel_tol=DISTRIBUTION_TOLERANCE, abs_tol=DISTRIBUTION_TOLERANCE)
    if was_normalized:
        fractions = tuple(value / total for value in fractions)

    normalized = (fractions[0], fractions[1], fractions[2], fractions[3])
    return normalized, was_normalized


def parse_n_values(text: str) -> list[float]:
    """Разобрать значения N_total, разделенные запятыми, точками с запятой, пробелами или переносами строк."""
    return validate_n_values(_parse_values(text, "N_total"))


def parse_g0_values(text: str) -> list[float]:
    """Разобрать значения скорости накачки, включая нулевую."""
    return validate_g0_values(_parse_values(text, "G0"))


def _parse_values(text: str, name: str) -> list[float]:
    if not text or not text.strip():
        raise ValueError(f"Введите хотя бы одно значение {name}.")

    tokens = [token for token in re.split(r"[,;\s]+", text.strip()) if token]
    values: list[float] = []
    for token in tokens:
        try:
            values.append(float(token))
        except ValueError as exc:
            raise ValueError(f"Не удалось разобрать значение {name}: {token!r}.") from exc

    return values
