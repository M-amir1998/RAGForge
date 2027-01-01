"""Dependency-free SVG charts for benchmark reports.

Three forms cover what the reports need: horizontal bars (one or a few series
across systems), stacked horizontal bars (outcome breakdowns) and a labelled
scatter (quality against cost). Styling is fixed: thin bars with a rounded
data end, hairline grid, text in neutral inks, a legend whenever there is more
than one series, and a native ``<title>`` tooltip on every mark. Charts are
drawn on a white surface so they stay legible in light and dark viewers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

_CHAR = 6.4  # approximate glyph width at 12px, for layout only


@dataclass(frozen=True)
class Series:
    name: str
    values: Sequence[float | None]


def _text(x: float, y: float, content: str, *, size: int = 12, anchor: str = "start",
          fill: str = INK_SECONDARY, weight: str = "400") -> str:  # fmt: skip
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{fill}" font-weight="{weight}">{escape(content)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, *, axis: bool = False) -> str:
    """Hairline: the baseline/axis colour when ``axis`` is true, else a gridline."""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{AXIS if axis else GRID}" stroke-width="1"/>'
    )


def _with_tip(element: str, tip: str) -> str:
    """Wrap a self-closing mark so that it carries a native hover tooltip."""
    tag = element.split(" ", 1)[0].lstrip("<")
    return f"{element.removesuffix('/>')}><title>{escape(tip)}</title></{tag}>"


def _frame(width: float, height: float, title: str, subtitle: str, body: list[str]) -> str:
    # Widen the canvas when the title or subtitle would not fit.
    width = max(width, len(subtitle) * 5.8 + 32, len(title) * 8.6 + 32)
    label = escape(f"{title}. {subtitle}", {'"': "&quot;"})
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="{label}" '
        f"font-family='{FONT}'>",
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="{SURFACE}"/>',
        _text(16, 26, title, size=15, fill=INK, weight="600"),
        _text(16, 44, subtitle, size=11),
        *body,
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


def _nice_max(value: float) -> float:
    """Smallest 'round' axis maximum at or above ``value``."""
    if value <= 0:
        return 1.0
    magnitude = 10 ** len(str(int(value))) / 10 if value >= 1 else 1.0
    while magnitude > value:
        magnitude /= 10
    for step in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if step * magnitude >= value:
            return step * magnitude
    return 10 * magnitude


def _format(value: float, unit: str) -> str:
    if unit == "%":
        return f"{value * 100:.1f}%"
    if abs(value) >= 100:
        return f"{value:,.0f}{unit}"
    if abs(value) >= 10:
        return f"{value:.1f}{unit}"
    return f"{value:.3f}{unit}" if abs(value) < 1 and unit == "" else f"{value:.2f}{unit}"


def _bar_path(x: float, y: float, width: float, height: float) -> str:
    """Bar with a square baseline end and a rounded (4px) data end."""
    radius = min(4.0, width, height / 2)
    return (
        f"M{x:.1f},{y:.1f} h{width - radius:.1f} q{radius:.1f},0 {radius:.1f},{radius:.1f} "
        f"v{height - 2 * radius:.1f} q0,{radius:.1f} -{radius:.1f},{radius:.1f} "
        f"h-{width - radius:.1f} z"
    )


def _legend(names: Sequence[str], x: float, y: float) -> list[str]:
    parts = []
    cursor = x
    for index, name in enumerate(names):
        parts.append(
            f'<rect x="{cursor:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2" '
            f'fill="{SERIES[index]}"/>'
        )
        parts.append(_text(cursor + 15, y, name, size=11))
        cursor += 15 + len(name) * _CHAR + 18
    return parts


def bar_chart(
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[Series],
    *,
    unit: str = "",
    maximum: float | None = None,
    axis_label: str = "",
) -> str:
    """Horizontal bars: one row group per category, one bar per series.

    ``unit="%"`` formats fractions as percentages. ``None`` values are shown
    as "n/a" instead of a zero-length bar. At most three series are accepted
    so that the categorical colours stay distinguishable.
    """
    if not 1 <= len(series) <= 3:
        raise ValueError("bar_chart takes one to three series")
    known = [v for s in series for v in s.values if v is not None]
    top = maximum if maximum is not None else _nice_max(max(known, default=1.0))
    left = max((len(name) for name in categories), default=4) * _CHAR + 24
    bar = 16 if len(series) > 1 else 20
    group = len(series) * (bar + 2) + 14
    plot_width = 460
    top_pad = 62 + (22 if len(series) > 1 else 0)
    bottom = top_pad + len(categories) * group
    height = bottom + 40
    width = left + plot_width + 80
    body: list[str] = []
    if len(series) > 1:
        body.extend(_legend([s.name for s in series], left, 64))
    for tick in range(5):
        x = left + plot_width * tick / 4
        body.append(_line(x, top_pad, x, bottom, axis=tick == 0))
        body.append(_text(x, bottom + 16, _format(top * tick / 4, unit), size=11, anchor="middle"))
    if axis_label:
        body.append(_text(left + plot_width / 2, height - 6, axis_label, size=11, anchor="middle"))
    for row, category in enumerate(categories):
        y0 = top_pad + row * group + 7
        middle = y0 + (len(series) * (bar + 2) - 2) / 2 + 4
        body.append(_text(left - 10, middle, category, anchor="end", fill=INK))
        for index, item in enumerate(series):
            y = y0 + index * (bar + 2)
            measured = item.values[row]
            if measured is None:
                body.append(_text(left + 6, y + bar - 4, "n/a", size=11))
                continue
            length = max(plot_width * min(measured, top) / top, 1.0)
            shown = _format(measured, unit)
            mark = f'<path d="{_bar_path(left, y, length, bar)}" fill="{SERIES[index]}"/>'
            body.append(_with_tip(mark, f"{category} - {item.name}: {shown}"))
            body.append(_text(left + length + 6, y + bar - 4, shown, size=11, fill=INK))
    return _frame(width, height, title, subtitle, body)


def stacked_bar_chart(
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[Series],
    *,
    axis_label: str = "",
) -> str:
    """Horizontal bars split into segments (counts), with a legend.

    Segments are separated by a 2px gap in the surface colour. Each segment
    has a tooltip; counts are written inside a segment only when they fit.
    """
    if not 1 <= len(series) <= len(SERIES):
        raise ValueError(f"stacked_bar_chart takes one to {len(SERIES)} series")
    totals = [sum(float(s.values[row] or 0) for s in series) for row in range(len(categories))]
    top = max(totals, default=1.0) or 1.0
    left = max((len(name) for name in categories), default=4) * _CHAR + 24
    bar, group, plot_width, top_pad = 20, 34, 460, 84
    bottom = top_pad + len(categories) * group
    height = bottom + 40
    width = left + plot_width + 40
    body = _legend([s.name for s in series], left, 64)
    body.append(_line(left, top_pad, left, bottom, axis=True))
    if axis_label:
        body.append(_text(left + plot_width / 2, height - 6, axis_label, size=11, anchor="middle"))
    for row, category in enumerate(categories):
        y = top_pad + row * group + 7
        body.append(_text(left - 10, y + bar - 6, category, anchor="end", fill=INK))
        cursor = float(left)
        for index, item in enumerate(series):
            count = float(item.values[row] or 0)
            if count <= 0:
                continue
            length = plot_width * count / top
            drawn = max(length - 2, 1.0)  # 2px surface gap between segments
            mark = (
                f'<rect x="{cursor:.1f}" y="{y}" width="{drawn:.1f}" height="{bar}" rx="2" '
                f'fill="{SERIES[index]}"/>'
            )
            body.append(_with_tip(mark, f"{category} - {item.name}: {count:g}"))
            if drawn > len(f"{count:g}") * _CHAR + 10:
                ink = "#0b0b0b" if SERIES[index] == "#f2a600" else "#ffffff"
                middle = cursor + drawn / 2
                body.append(
                    _text(middle, y + bar - 6, f"{count:g}", size=11, anchor="middle", fill=ink)
                )
            cursor += length
    return _frame(width, height, title, subtitle, body)


def scatter_chart(
    title: str,
    subtitle: str,
    points: Sequence[tuple[str, float, float]],
    *,
    x_label: str,
    y_label: str,
    x_unit: str = "",
    y_unit: str = "",
    y_maximum: float | None = None,
) -> str:
    """Labelled points ``(name, x, y)``. Every point carries its name, so one
    colour is enough and no legend is needed.

    Points at the same position share one dot and one label ("a, b"). When a
    label has to move to avoid another one, a thin leader line ties it to its
    dot, so a label can never be read against the wrong point.
    """
    left, top_pad, plot_width, plot_height = 64, 84, 520, 300
    width, height = left + plot_width + 190, top_pad + plot_height + 52
    floor = top_pad + plot_height
    x_top = _nice_max(max((x for _, x, _ in points), default=1.0))
    y_top = y_maximum or _nice_max(max((y for _, _, y in points), default=1.0))
    body: list[str] = []
    for tick in range(5):
        gx = left + plot_width * tick / 4
        gy = top_pad + plot_height * (1 - tick / 4)
        body.append(_line(gx, top_pad, gx, floor, axis=tick == 0))
        body.append(_line(left, gy, left + plot_width, gy, axis=tick == 0))
        body.append(
            _text(gx, floor + 16, _format(x_top * tick / 4, x_unit), size=11, anchor="middle")
        )
        body.append(
            _text(left - 8, gy + 4, _format(y_top * tick / 4, y_unit), size=11, anchor="end")
        )
    body.append(_text(left + plot_width / 2, height - 8, x_label, size=11, anchor="middle"))
    body.append(_text(left, top_pad - 12, y_label, size=11))

    groups: dict[tuple[int, int], list[tuple[str, float, float]]] = {}
    for name, x, y in points:
        cx = left + plot_width * min(x, x_top) / x_top
        cy = top_pad + plot_height * (1 - min(y, y_top) / y_top)
        groups.setdefault((round(cx), round(cy)), []).append((name, x, y))

    placed: list[tuple[float, float]] = []  # (label x, label y) already used
    for (cx, cy), members in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        label = ", ".join(name for name, _, _ in members)
        label_x, label_y = cx + 10.0, cy + 4.0
        reach = len(label) * _CHAR + 28  # horizontal room the label may need

        def blocked(y: float, cx: int = cx, cy: int = cy, reach: float = reach) -> bool:
            """True when a label at height ``y`` would sit on another label or dot."""
            on_label = any(abs(y - py) < 13 and abs(cx - px) < 150 for px, py in placed)
            on_dot = any(
                (ox, oy) != (cx, cy) and abs(y - 4 - oy) < 10 and 0 < ox - cx < reach
                for ox, oy in groups
            )
            return on_label or on_dot

        while blocked(label_y):
            label_y += 13
        moved = label_y - (cy + 4.0) > 1
        if moved:
            label_x = cx + 22.0
            body.append(
                f'<line x1="{cx + 6:.1f}" y1="{cy:.1f}" x2="{label_x - 3:.1f}" '
                f'y2="{label_y - 4:.1f}" stroke="{AXIS}" stroke-width="1"/>'
            )
        placed.append((float(cx), label_y))
        _, x, y = members[0]
        mark = (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{SERIES[0]}" '
            f'stroke="{SURFACE}" stroke-width="2"/>'
        )
        tip = f"{label}: {x_label} {_format(x, x_unit)}, {y_label} {_format(y, y_unit)}"
        body.append(_with_tip(mark, tip))
        body.append(_text(label_x, label_y, label, size=11, fill=INK))
    return _frame(width, height, title, subtitle, body)
