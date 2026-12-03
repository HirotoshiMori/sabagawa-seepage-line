"""
水位・降雨・堤体内水位のグラフ描画。
"""
from __future__ import annotations

from typing import Any, Iterable

import matplotlib.pyplot as plt

_LEGEND_PARTS_ORDER = ["front", "shoulder", "slope", "toe"]
_LEGEND_DISPLAY_NAMES = {
    "front": "River slope",
    "shoulder": "Back shoulder",
    "slope": "Back slope",
    "toe": "Back toe",
}
# 凡例列のために軸幅を残す割合（残りを右側の外側凡例へ）
_AXES_WIDTH_FRAC = 0.78
# ylabel（Rainfall (mm/h) など）が切れないよう左端を確保
_LEFT_MARGIN = 0.10


def _place_legends_outside(fig, legend_axes: Iterable) -> None:
    """全軸を同じ幅に縮め、指定軸の凡例を右側外側に置く。左余白で軸ラベルの見切れを防ぐ。"""
    fig.tight_layout()
    for ax in fig.axes:
        box = ax.get_position()
        width = box.width * _AXES_WIDTH_FRAC
        x0 = max(box.x0, _LEFT_MARGIN)
        ax.set_position([x0, box.y0, width, box.height])
    for ax in legend_axes:
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            continue
        ax.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            frameon=True,
        )


def _draw_rainfall(
    ax,
    stacked2,
    width2: float,
    start_date,
    end_date,
    rain_miny: float | None,
    rain_maxy: float | None,
    *,
    show_xlabel: bool = False,
) -> None:
    if stacked2 is not None and not stacked2.empty:
        ax.bar(stacked2.index, stacked2["値"].values, width=width2, color="blue")
        if rain_miny is not None and rain_maxy is not None:
            ax.set_ylim(rain_miny, rain_maxy)
        else:
            ax.set_ylim(ax.get_ylim()[::-1])
    ax.set_ylabel("Rainfall (mm/h)")
    ax.set_xlim(start_date, end_date)
    ax.grid(True)
    if show_xlabel:
        ax.set_xlabel("Date")
    else:
        ax.tick_params(labelbottom=False)


def _draw_waterlevel(
    ax,
    stacked1,
    stacked3,
    stacked4,
    offset: float,
    prefix: str,
    start_date,
    end_date,
    miny: float,
    maxy: float,
    *,
    show_xlabel: bool = True,
) -> None:
    if stacked1 is not None and not stacked1.empty:
        ax.plot(
            stacked1.index,
            stacked1["値"] + offset,
            label=f"{prefix} River water",
            color="black",
        )
    for part in _LEGEND_PARTS_ORDER:
        col_name = f"{prefix} {part}"
        for src in (stacked3, stacked4):
            if src is not None and not src.empty and col_name in src.columns:
                ax.plot(
                    src.index,
                    src[col_name],
                    label=f"{prefix} {_LEGEND_DISPLAY_NAMES[part]}",
                )
                break
    ax.set_ylabel("Water level (m)")
    ax.set_xlim(start_date, end_date)
    ax.set_ylim(miny, maxy)
    ax.grid(True)
    if show_xlabel:
        ax.set_xlabel("Date")
    else:
        ax.tick_params(labelbottom=False)


def _save_or_show(fig, out: Any, fig_name: str | None, legend_axes: Iterable) -> None:
    _place_legends_outside(fig, legend_axes)
    if out is not None and fig_name is not None:
        fig.savefig(out.fig_path(fig_name), bbox_inches="tight", pad_inches=0.35)
        plt.close(fig)
    else:
        plt.show()


def _plt_wl_rf_single(
    stacked1,
    stacked2,
    stacked3,
    stacked4,
    offset: float,
    prefix: str,
    width2: float,
    start_date,
    end_date,
    miny: float,
    maxy: float,
    rain_miny: float | None,
    rain_maxy: float | None,
    out: Any = None,
    fig_name: str | None = None,
) -> None:
    """単一断面の図。上: 降雨、下: 水位＋堤体内水位。凡例は外側。"""
    fig, (ax_rain, ax_wl) = plt.subplots(2, 1, height_ratios=[1, 2], sharex=True)
    _draw_rainfall(
        ax_rain, stacked2, width2, start_date, end_date, rain_miny, rain_maxy
    )
    _draw_waterlevel(
        ax_wl,
        stacked1,
        stacked3,
        stacked4,
        offset,
        prefix,
        start_date,
        end_date,
        miny,
        maxy,
    )
    _save_or_show(fig, out, fig_name, legend_axes=[ax_wl])


def _plt_wl_rf_combined(
    stacked1,
    stacked2,
    stacked3,
    stacked4,
    offset1: float,
    offset2: float,
    width2: float,
    start_date,
    end_date,
    miny: float,
    maxy: float,
    rain_miny: float | None,
    rain_maxy: float | None,
    out: Any = None,
    fig_name: str = "waterlevel-combined.png",
) -> None:
    """7.8k 図（降雨+7.8k）の下に 8.0k を足した合成図。

    断面別図の height_ratios=[1, 2] を保ち、8.0k も水位パネルと同じ 2 で足す。
    全体高さは従来図の (1+2)/(1+2) に 2 を加えた (1+2+2)/(1+2) 倍。
    """
    base_w, base_h = plt.rcParams["figure.figsize"]
    # 従来: 1+2=3 パート。合成: 1+2+2=5 パート → 各パネルの縦方向スケールは不変
    fig, (ax_rain, ax_78, ax_80) = plt.subplots(
        3,
        1,
        figsize=(base_w, base_h * 5 / 3),
        height_ratios=[1, 2, 2],
        sharex=True,
    )
    _draw_rainfall(
        ax_rain,
        stacked2,
        width2,
        start_date,
        end_date,
        rain_miny,
        rain_maxy,
        show_xlabel=False,
    )
    _draw_waterlevel(
        ax_78,
        stacked1,
        stacked3,
        stacked4,
        offset1,
        "7.8k",
        start_date,
        end_date,
        miny,
        maxy,
        show_xlabel=False,
    )
    _draw_waterlevel(
        ax_80,
        stacked1,
        stacked3,
        stacked4,
        offset2,
        "8.0k",
        start_date,
        end_date,
        miny,
        maxy,
        show_xlabel=True,
    )
    _save_or_show(fig, out, fig_name, legend_axes=[ax_78, ax_80])


def plt_wl_rf(
    stacked1=None,
    stacked2=None,
    stacked3=None,
    stacked4=None,
    start_date=None,
    end_date=None,
    miny=None,
    maxy=None,
    rain_miny=None,
    rain_maxy=None,
    offset1=0,
    offset2=0,
    width2=0.042,
    out=None,
    fig_name_7_8k="waterlevel-7.8k.png",
    fig_name_8_0k="waterlevel-8.0k.png",
    fig_name_combined="waterlevel-combined.png",
):
    """断面別図と、降雨+7.8k+8.0k の合成図を描画する。"""
    _plt_wl_rf_single(
        stacked1,
        stacked2,
        stacked3,
        stacked4,
        offset1,
        "7.8k",
        width2,
        start_date,
        end_date,
        miny,
        maxy,
        rain_miny,
        rain_maxy,
        out,
        fig_name_7_8k,
    )
    _plt_wl_rf_single(
        stacked1,
        stacked2,
        stacked3,
        stacked4,
        offset2,
        "8.0k",
        width2,
        start_date,
        end_date,
        miny,
        maxy,
        rain_miny,
        rain_maxy,
        out,
        fig_name_8_0k,
    )
    _plt_wl_rf_combined(
        stacked1,
        stacked2,
        stacked3,
        stacked4,
        offset1,
        offset2,
        width2,
        start_date,
        end_date,
        miny,
        maxy,
        rain_miny,
        rain_maxy,
        out,
        fig_name_combined,
    )
