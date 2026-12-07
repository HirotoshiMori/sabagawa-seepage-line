"""
断面図（7k800 / 8k000）に、各年の最高河川水位時点の浸潤線を追記する。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

_PARTS = ("front", "shoulder", "slope", "toe")
_BLUE = (0, 102, 204, 255)
_BLUE_SOFT = (0, 102, 204, 220)


def _resolve_path(base_dir: str | Path, maybe_relative: str) -> Path:
    p = Path(maybe_relative)
    if p.is_absolute():
        return p
    return (Path(base_dir) / p).resolve()


def elev_to_y(elev: float, elev_ref: float, y_ref: float, px_per_m: float) -> float:
    """標高 [m] → 画像 Y（上が小さい）。"""
    return float(y_ref) - (float(elev) - float(elev_ref)) * float(px_per_m)


def find_max_river_time(
    river: pd.DataFrame | None,
    slide: float,
    start_date,
    end_date,
) -> tuple[pd.Timestamp | None, float | None]:
    """期間内の最高表示河川水位（真尾 + slide）とその時刻。"""
    if river is None or river.empty or "値" not in river.columns:
        return None, None
    s = river["値"].astype(float) + float(slide)
    s = s.loc[(s.index >= pd.Timestamp(start_date)) & (s.index <= pd.Timestamp(end_date))]
    s = s.dropna()
    if s.empty:
        return None, None
    t = s.idxmax()
    return pd.Timestamp(t), float(s.loc[t])


def gwl_at_time(
    groundwater: pd.DataFrame | None,
    when: pd.Timestamp,
    prefix: str,
) -> dict[str, float]:
    """指定時刻（最近傍）の堤体内水位。欠損は除く。"""
    out: dict[str, float] = {}
    if groundwater is None or groundwater.empty or when is None:
        return out
    row = groundwater.reindex([when], method="nearest").iloc[0]
    for part in _PARTS:
        col = f"{prefix} {part}"
        if col not in groundwater.columns:
            continue
        val = row[col]
        if pd.isna(val):
            continue
        out[part] = float(val)
    return out


def _intersect_slope(
    slope_pts: Sequence[Sequence[float]],
    y_target: float,
) -> tuple[float, float] | None:
    """川表法面ポリラインと水平水位 y_target の交点（左から最初）。"""
    if not slope_pts or len(slope_pts) < 2:
        return None
    pts = [(float(x), float(y)) for x, y in slope_pts]
    # y は下向き増加。水位が法面より上（y が小さい）側から交わる
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 - y_target) * (y1 - y_target) > 0:
            continue
        if y0 == y1:
            return (x0, y_target)
        t = (y_target - y0) / (y1 - y0)
        if t < -1e-6 or t > 1 + 1e-6:
            continue
        return (x0 + t * (x1 - x0), y_target)
    return None


def _draw_water_symbol(draw: ImageDraw.ImageDraw, x: float, y: float, color=_BLUE) -> None:
    """水位記号（頂点を水面に合わせた逆三角形 ▽ + その下の横線3本）。"""
    cx = float(x)
    cy = float(round(y))  # 頂点を水位ライン上にスナップ
    half = 7.0
    height = 10.0
    # 頂点を水位ライン上、底辺は上方
    draw.polygon(
        [(cx - half, cy - height), (cx + half, cy - height), (cx, cy)],
        outline=color,
    )
    # 頂点の下（水面下）に、上から順に短くなる横線
    for i, w in enumerate((8.0, 5.0, 2.5)):
        yy = cy + 3 + i * 3
        draw.line([(cx - w, yy), (cx + w, yy)], fill=color, width=1)


def _font_candidates() -> list[str]:
    """Mac / Colab で同じ字形になるよう、matplotlib 同梱 DejaVu を最優先する。"""
    names: list[str] = []
    try:
        import matplotlib

        bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if bundled.is_file():
            names.append(str(bundled))
    except Exception:
        pass
    names.extend(
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "DejaVuSans.ttf",
            "Arial.ttf",
        )
    )
    return names


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    for name in _font_candidates():
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _font_for_pixel_height(sample: str, target_h: float) -> ImageFont.ImageFont:
    """描画後の文字高さが target_h [px] に近づくフォントを返す（環境差を吸収）。"""
    target = max(8.0, float(target_h))
    lo, hi = 8, 72
    best = _load_font(14)
    best_err = 1e9
    while lo <= hi:
        mid = (lo + hi) // 2
        font = _load_font(mid)
        bbox = font.getbbox(sample)
        h = float(bbox[3] - bbox[1])
        err = abs(h - target)
        if err < best_err:
            best, best_err = font, err
        if h < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _well_bottom_y(gray, x: float, *, min_run: int = 20) -> float | None:
    """観測井戸の縦線下端 Y を返す。見つからなければ None。"""
    import numpy as np

    xi = int(round(float(x)))
    if xi < 0 or xi >= gray.shape[1]:
        return None
    col = gray[:, xi] < 100
    padded = np.concatenate([[False], col, [False]])
    d = np.diff(padded.astype(np.int8))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    runs = [(int(s), int(e), int(e - s)) for s, e in zip(starts, ends) if e - s >= min_run]
    if not runs:
        return None
    # 上〜中腹から伸びる最長の縦線の下端を井戸底とする
    h = int(gray.shape[0])
    cand = [r for r in runs if r[0] < h * 0.75] or runs
    return float(max(cand, key=lambda r: r[2])[1])


def _remove_outer_frame(im: Image.Image) -> Image.Image:
    """外周の黒い枠線を白で塗りつぶす。"""
    import numpy as np

    arr = np.array(im.convert("RGBA"), copy=True)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3]
    # 枠線は alpha=0 の黒もあるため、RGB のみで判定
    black = (rgb < 40).all(axis=2)

    def whiten_row(y: int) -> None:
        if black[y].mean() > 0.7:
            arr[y, :, :] = (255, 255, 255, 255)

    def whiten_col(x: int) -> None:
        if black[:, x].mean() > 0.7:
            arr[:, x, :] = (255, 255, 255, 255)

    whiten_row(0)
    whiten_row(h - 1)
    whiten_col(0)
    whiten_col(w - 1)
    return Image.fromarray(arr, mode="RGBA")


def _draw_text_fit(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    *,
    font: ImageFont.ImageFont,
    fill,
    canvas_w: int,
    canvas_h: int,
    margin: int = 2,
) -> tuple[int, int, int, int]:
    """文字を描き、キャンバス内に収まるよう必要ならずらす。戻り値は最終 bbox。"""
    x, y = float(xy[0]), float(xy[1])
    bbox = draw.textbbox((x, y), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    # 左上基準で描いている想定: はみ出し分だけ平行移動
    dx = 0.0
    dy = 0.0
    if bbox[0] < margin:
        dx = margin - bbox[0]
    if bbox[2] > canvas_w - margin:
        dx = (canvas_w - margin) - bbox[2]
    if bbox[1] < margin:
        dy = margin - bbox[1]
    if bbox[3] > canvas_h - margin:
        dy = (canvas_h - margin) - bbox[3]
    x2, y2 = x + dx, y + dy
    draw.text((x2, y2), text, fill=fill, font=font)
    return draw.textbbox((x2, y2), text, font=font)


def render_seepage_on_section(
    image_path: Path,
    out_path: Path,
    *,
    elev_ref: float,
    y_ref: float,
    px_per_m: float,
    river_elev: float,
    river_x_left: float,
    river_slope: Sequence[Sequence[float]] | None,
    sensor_x: dict[str, float],
    sensor_elev: dict[str, float],
    when: pd.Timestamp | None = None,
    section_title: str | None = None,
    elev_label_height_px: float | None = None,
    color: tuple[int, int, int, int] = _BLUE,
) -> Path:
    """断面 PNG に浸潤線・水位記号・標高ラベルを描いて保存する。"""
    base = _remove_outer_frame(Image.open(image_path)).convert("RGBA")
    bw, bh = base.size
    # 文字サイズは「画像上の目標高さ[px]」で決める（OS フォント差を吸収）
    elev_h = float(elev_label_height_px) if elev_label_height_px else max(12.0, bh * 0.06)
    font = _font_for_pixel_height("+12.495m", elev_h)
    font_r = _font_for_pixel_height("+12.56m", elev_h * 1.05)
    font_meta = _font_for_pixel_height("7k800  2022-09-19 13:00", elev_h * 0.75)
    black = (0, 0, 0, 255)

    sample = "+00.000m"
    sb0 = font.getbbox(sample)
    th0 = int(sb0[3] - sb0[1])
    label_gap = 6
    stagger = th0 + 4

    import numpy as np

    gray = np.asarray(base.convert("L"))

    y_river = elev_to_y(river_elev, elev_ref, y_ref, px_per_m)
    meet = _intersect_slope(river_slope or [], y_river)
    if meet is None:
        # 法面未指定時は最左センサーより少し左で水平線を止める
        xs = [sensor_x[p] for p in _PARTS if p in sensor_x]
        meet_x = (min(xs) - 40) if xs else float(river_x_left) + 80
        meet = (meet_x, y_river)

    line_pts: list[tuple[float, float]] = [
        (float(river_x_left), y_river),
        (float(meet[0]), y_river),
    ]
    label_pts: list[tuple[str, float, float, float]] = []
    for part in _PARTS:
        if part not in sensor_x or part not in sensor_elev:
            continue
        x = float(sensor_x[part])
        y = elev_to_y(sensor_elev[part], elev_ref, y_ref, px_per_m)
        line_pts.append((x, y))
        label_pts.append((part, x, y, sensor_elev[part]))

    # 井戸底のすぐ下を共通の高さ帯にする（一番低い井戸底に合わせる）
    bottoms: list[float] = []
    for _part, x, y, _elev in label_pts:
        yb = _well_bottom_y(gray, x)
        if yb is None:
            yb = max(y + 24.0, float(bh) * 0.6)
        bottoms.append(max(float(yb), float(y)))
    y_band0 = (max(bottoms) if bottoms else float(bh) * 0.65) + label_gap
    y_band1 = y_band0 + stagger
    # ラベルが画像下端をはみ出す分だけ白帯を足す
    pad_bottom = max(0, int(y_band1 + sb0[3] + 8 - bh))
    im = Image.new("RGBA", (bw, bh + pad_bottom), (255, 255, 255, 255))
    im.paste(base, (0, 0))
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    canvas_w, canvas_h = im.size

    # 浸潤線
    if len(line_pts) >= 2:
        draw.line(line_pts, fill=color, width=4)

    # 左上: 断面位置 + 日時（黒字）
    title = section_title or Path(image_path).stem
    if when is not None:
        meta = f"{title}  {pd.Timestamp(when).strftime('%Y-%m-%d %H:%M')}"
    else:
        meta = str(title)
    _draw_text_fit(draw, (8, 4), meta, font=font_meta, fill=black, canvas_w=canvas_w, canvas_h=canvas_h)

    # 河川水位記号・標高（逆三角形の真上）
    sym_x = float(river_x_left) + 36
    _draw_water_symbol(draw, sym_x, y_river, color)
    river_label = f"+{river_elev:.2f}m"
    rb = font_r.getbbox(river_label)
    tw_r = rb[2] - rb[0]
    tri_top = y_river - 10  # _draw_water_symbol の三角形上端
    _draw_text_fit(
        draw,
        (sym_x - tw_r / 2, tri_top - 3 - rb[3]),
        river_label,
        font=font_r,
        fill=color,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        margin=2,
    )

    # 観測点ラベル: 観測井戸の縦線下端付近。隣接は左右・段違い。
    side_sign = {"front": -1, "shoulder": -1, "slope": 1, "toe": 1}
    for i, (part, x, y, elev) in enumerate(label_pts):
        draw.ellipse([(x - 2, y - 2), (x + 2, y + 2)], fill=color)
        text = f"+{elev:.3f}m"
        tb = font.getbbox(text)
        tw = tb[2] - tb[0]
        label_y = y_band0 if i % 2 == 0 else y_band1
        sign = side_sign.get(part, 1 if i % 2 else -1)
        x_text = x + sign * (tw / 2 + 6)
        x_text = min(max(x_text, tw / 2 + 2), canvas_w - tw / 2 - 2)
        mid_y = label_y + tb[1] + th0 / 2
        draw.line(
            [(x, y + 3), (x, mid_y), (x_text, mid_y)],
            fill=_BLUE_SOFT,
            width=1,
        )
        _draw_text_fit(
            draw,
            (x_text - tw / 2, label_y),
            text,
            font=font,
            fill=color,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            margin=2,
        )

    composed = Image.alpha_composite(im, overlay)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_path, format="PNG")
    return out_path


def plot_seepage_sections(
    *,
    section_params: dict[str, Any] | None,
    base_dir: str | Path,
    stacked1: pd.DataFrame | None,
    stacked3: pd.DataFrame | None,
    rwl_slides: Sequence[float],
    start_date,
    end_date,
    out_dir: Path,
    verbose: bool = False,
) -> list[Path]:
    """設定に従い 7.8k / 8.0k 断面へ浸潤線を描画する。"""
    if not section_params or not section_params.get("enabled", True):
        return []
    sections = section_params.get("sections") or []
    if not sections:
        return []

    saved: list[Path] = []
    rows_for_csv: list[dict[str, Any]] = []
    base = Path(base_dir)

    for sec in sections:
        if not isinstance(sec, dict):
            continue
        sid = str(sec.get("id", ""))
        img = _resolve_path(base, sec["image"])
        if not img.is_file():
            print(f"  [seepage] 画像なし: {img}")
            continue
        slide_i = int(sec.get("rwl_slide_index", 0))
        slide = float(rwl_slides[slide_i]) if slide_i < len(rwl_slides) else float(rwl_slides[0])
        when, river_elev = find_max_river_time(stacked1, slide, start_date, end_date)
        if when is None or river_elev is None:
            print(f"  [seepage] {sid}: 最高河川水位を決定できません")
            continue
        gwl = gwl_at_time(stacked3, when, sid)
        if not gwl:
            print(f"  [seepage] {sid}: 堤体内水位がありません ({when})")
            continue

        sensors_cfg = sec.get("sensors") or {}
        sensor_x = {p: float(sensors_cfg[p]["x"]) for p in _PARTS if p in sensors_cfg and "x" in sensors_cfg[p]}
        # sensors 省略時は flat map
        if not sensor_x and all(k in sec for k in ("x_front", "x_shoulder", "x_slope", "x_toe")):
            sensor_x = {
                "front": float(sec["x_front"]),
                "shoulder": float(sec["x_shoulder"]),
                "slope": float(sec["x_slope"]),
                "toe": float(sec["x_toe"]),
            }

        fig_name = sec.get("fig_name") or f"seepage-{sid.replace('.', '')}.png"
        out_path = Path(out_dir) / fig_name
        section_title = str(sec.get("title") or Path(sec["image"]).stem)
        elev_h = section_params.get("elev_label_height_px", sec.get("elev_label_height_px"))
        render_seepage_on_section(
            img,
            out_path,
            elev_ref=float(sec["elev_ref"]),
            y_ref=float(sec["y_ref"]),
            px_per_m=float(sec["px_per_m"]),
            river_elev=river_elev,
            river_x_left=float(sec.get("river_x_left", 20)),
            river_slope=sec.get("river_slope"),
            sensor_x=sensor_x,
            sensor_elev=gwl,
            when=when,
            section_title=section_title,
            elev_label_height_px=None if elev_h is None else float(elev_h),
        )
        saved.append(out_path)
        row = {
            "section": sid,
            "max_rwl_time": when.isoformat(sep=" "),
            "river_elev_m": round(river_elev, 3),
            **{
                f"gwl_{p}_m": (None if p not in gwl else round(gwl[p], 3))
                for p in _PARTS
            },
        }
        rows_for_csv.append(row)
        if verbose:
            print(f"  [seepage] {sid} @ {when} RWL={river_elev:.3f} -> {out_path.name}")

    if rows_for_csv:
        # figures と同じケース配下の tables へ
        tables_dir = Path(out_dir).parent / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        csv_path = tables_dir / "seepage-max-rwl.csv"
        pd.DataFrame(rows_for_csv).to_csv(csv_path, index=False)
    return saved
