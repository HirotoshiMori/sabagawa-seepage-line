"""年次 CSV（河川水位・降雨）読み込みの最小テスト。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from com_fs_wl_inc import parse_mlit_datetime, process_data


def test_parse_mlit_datetime_hour24() -> None:
    s = pd.Series(["2025/08/11 13:00", "2025/12/31 24:00"])
    out = parse_mlit_datetime(s)
    assert out.iloc[0] == pd.Timestamp("2025-08-11 13:00:00")
    assert out.iloc[1] == pd.Timestamp("2026-01-01 00:00:00")


def test_process_riverlevel_csv() -> None:
    root = Path(__file__).resolve().parents[2]
    folder = root / "data" / "sabagawa" / "riverlevel"
    if not folder.is_dir():
        return
    df = process_data(1, str(folder), verbose=False)
    assert df is not None and not df.empty
    assert "値" in df.columns
    # 2025 年の最高水位（生値）は 2.68 m
    s = df.loc["2025-01-01":"2025-12-31", "値"].dropna()
    assert abs(float(s.max()) - 2.68) < 1e-9


if __name__ == "__main__":
    test_parse_mlit_datetime_hour24()
    test_process_riverlevel_csv()
    print("ok")
