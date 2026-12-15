from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from .plotting import REGIME_COLORS, REGIME_LABELS


PROFILE_LABELS = {"constant": "Постоянная", "gaussian": "Гауссова"}
SERIES_COLORS = ["#8b63d9", "#06a38c", "#ef8736", "#3467ed", "#b48210", "#377b9e", "#ce4e87", "#506678"]


def sample_curve(frame: pd.DataFrame, column: str, limit: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame

    positions = [0, len(frame) - 1]
    values = frame[column].to_numpy(dtype=float)
    for bucket in np.array_split(np.arange(1, len(frame) - 1), max(1, (limit - 2) // 2)):
        finite = bucket[np.isfinite(values[bucket])]
        if finite.size:
            positions.extend([finite[values[finite].argmin()], finite[values[finite].argmax()]])
    return frame.iloc[np.unique(positions)]


def time_unit(size: float) -> tuple[float, str]:
    scales = [(1.0, "с"), (1e-3, "мс"), (1e-6, "мкс"), (1e-9, "нс"), (1e-12, "пс"), (1e-15, "фс")]
    return next(((factor, unit) for factor, unit in scales if size >= factor), scales[-1])


def time_axis(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    factor, unit = time_unit(frame["t"].abs().max())
    return frame.assign(x=frame["t"] / factor), f"Время, {unit}"


def _data(frame: pd.DataFrame) -> alt.Data:
    clean = frame.replace([np.inf, -np.inf], np.nan).astype(object)
    return alt.Data(values=clean.where(clean.notna(), None).to_dict("records"))


def line_chart(
    frame: pd.DataFrame, x_label: str, y_label: str, *, axis_scale: str = "linear",
    threshold: float | None = None, points_only: bool = False,
) -> alt.LayerChart:
    compare = "profile" in frame and frame["profile"].nunique() > 1
    labels = frame["series"].drop_duplicates().tolist()
    color = alt.Color("series:N", title=None, sort=labels, scale=alt.Scale(range=SERIES_COLORS))
    tooltip = [
        alt.Tooltip("series:N", title="Серия"),
        alt.Tooltip("x:Q", title=x_label, format=".5~g"),
        alt.Tooltip("value:Q", title=y_label, format=".5~g"),
    ]
    base = alt.Chart(_data(frame)).encode(
        x=alt.X("x:Q", title=x_label, scale=alt.Scale(zero=False, nice=points_only),
                axis=alt.Axis(format=".4~g", tickCount=10, grid=False)),
        y=alt.Y("value:Q", title=y_label, scale=alt.Scale(type=axis_scale), axis=alt.Axis(format=".4~g", tickCount=6)),
        color=color,
    )
    if compare:
        tooltip.insert(1, alt.Tooltip("profile:N", title="Накачка"))
        domain = list(PROFILE_LABELS.values())
        if points_only:
            base = base.encode(shape=alt.Shape("profile:N", title="Накачка", sort=domain))
        else:
            base = base.encode(strokeDash=alt.StrokeDash(
                "profile:N", title="Накачка", scale=alt.Scale(domain=domain, range=[[1, 0], [6, 4]]),
                legend=alt.Legend(symbolType="stroke", symbolStrokeWidth=2, symbolSize=420),
            ))
    scatter = base.mark_point(filled=True, size=100).encode(tooltip=tooltip)
    layers = [scatter] if points_only else [
        base.mark_line(strokeWidth=2.7, clip=True),
        base.mark_point(opacity=0.01, filled=True, size=54, clip=True, aria=False).encode(tooltip=tooltip),
    ]
    if threshold is not None:
        layers.insert(0, alt.Chart(alt.Data(values=[{"limit": threshold}])).mark_rule(
            color="#b76e2c", strokeDash=[6, 4], opacity=0.9,
        ).encode(
            y="limit:Q", tooltip=alt.Tooltip("limit:Q", title="Порог", format=".5~g"),
        ))
    zoom = alt.selection_interval(bind="scales", encodings=["x"], name="horizontal_zoom")
    return alt.layer(*layers).add_params(zoom).properties(height=355, background="transparent").configure_legend(
        orient="bottom", titleFontSize=13, labelFontSize=13, symbolOpacity=1, symbolSize=95,
        columnPadding=18, labelOffset=7, offset=16,
    ).configure_axis(labelFontSize=12, titleFontSize=13, titlePadding=12, gridDash=[3, 4]).configure_view(stroke=None)


def regime_chart(frame: pd.DataFrame, metric: str, metric_label: str) -> alt.LayerChart:
    data = frame.assign(
        pump_tick=frame["G0"].map(str),
        loss_tick=frame["loss_rate"].map(str),
        regime_label=frame["regime"].map(REGIME_LABELS),
    )
    format_pumps = data.sort_values("G0")["pump_tick"].drop_duplicates().tolist()
    format_losses = data.sort_values("loss_rate")["loss_tick"].drop_duplicates().tolist()
    tooltip = [
        alt.Tooltip("G0:Q", title="Накачка G₀, см⁻³·с⁻¹", format=".5~g"),
        alt.Tooltip("loss_rate:Q", title="Потери κ, с⁻¹", format=".5~g"),
        alt.Tooltip("regime_label:N", title="Режим"),
        alt.Tooltip("power_w:Q", title="Мощность, Вт", format=".5~g"),
        alt.Tooltip("threshold_inversion:Q", title="Пороговая инверсия, см⁻³", format=".5~g"),
    ]
    if "output_energy_j" in data.columns:
        tooltip.append(alt.Tooltip("output_energy_j:Q", title="Энергия, Дж", format=".5~g"))

    base = alt.Chart(_data(data)).mark_rect(stroke="#ffffff", strokeWidth=2, cornerRadius=5).encode(
        x=alt.X("pump_tick:O", title="Накачка G₀, см⁻³·с⁻¹", sort=format_pumps,
                axis=alt.Axis(labelAngle=-25, labelExpr="format(+datum.label, '.4~g')")),
        y=alt.Y("loss_tick:O", title="Потери κ, с⁻¹", sort=list(reversed(format_losses)),
                axis=alt.Axis(labelExpr="format(+datum.label, '.4~g')")),
        tooltip=tooltip,
    )
    if metric == "regime":
        regimes = [key for key in REGIME_LABELS if key in data["regime"].values]
        layers = [base.encode(color=alt.Color("regime_label:N", title=None, scale=alt.Scale(
            domain=[REGIME_LABELS[key] for key in regimes], range=[REGIME_COLORS[key] for key in regimes],
        )))]
    else:
        layers = [
            base.encode(color=alt.value("#b0b8bd")),
            base.transform_filter(alt.FieldValidPredicate(field=metric, valid=True)).encode(
                color=alt.Color(f"{metric}:Q", title=metric_label, scale=alt.Scale(scheme="tealblues")),
            ),
        ]
    return alt.layer(*layers).properties(height=340).configure_legend(orient="bottom").configure_view(stroke=None)
