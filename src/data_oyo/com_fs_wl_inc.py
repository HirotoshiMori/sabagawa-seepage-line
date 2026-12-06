import os, re, math
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import pandas as pd
import numpy as np
from natsort import natsorted

try:
    import com_fs_ftr
except ImportError:
    com_fs_ftr = None  # 傾斜データのフィルタ用。河川水位・堤体内水位のみ使う場合は不要


def _oyo_serial_from_header(lines) -> int:
    """OYO ヘッダ行から 7 桁シリアル番号を取り出す。"""
    return int(re.search(r"(\d{7})", lines[12]).group(1))


def _read_oyo_file(file_path: str, parts, SNs) -> pd.DataFrame:
    """1 本の .oyo を読み、部位名列・datetime index の DataFrame を返す。

    日時は日付列 + 時:分をベクトル結合して一括パースする（秒未満は切り捨て）。
    """
    header_lines = None
    data_lines = None
    for enc in ("utf-8", "cp932"):
        try:
            with open(file_path, "r", encoding=enc) as f:
                all_lines = f.readlines()
            header_lines = all_lines[:45]
            # 従来どおり末尾1行（フッタ）を除外
            data_lines = all_lines[45:-1] if len(all_lines) > 46 else all_lines[45:]
            break
        except UnicodeDecodeError:
            continue
    if header_lines is None:
        with open(file_path, "r", encoding="cp932", errors="replace") as f:
            all_lines = f.readlines()
        header_lines = all_lines[:45]
        data_lines = all_lines[45:-1] if len(all_lines) > 46 else all_lines[45:]

    serial_number = _oyo_serial_from_header(header_lines)
    try:
        part_name = parts[SNs.index(serial_number)]
    except ValueError:
        raise ValueError(f"No part name found for serial number: {serial_number}")

    if not data_lines:
        return pd.DataFrame(columns=[part_name])

    df = pd.read_csv(StringIO("".join(data_lines)), sep=r"\s+", header=None, engine="c")
    if df.empty or df.shape[1] < 3:
        return pd.DataFrame(columns=[part_name])

    # col0=日付, col1=時刻(HH:MM:SS.s) → 分単位でベクトルパース
    dates = df.iloc[:, 0].astype(str)
    times = df.iloc[:, 1].astype(str).str.slice(0, 5)  # HH:MM
    dt_index = pd.to_datetime(dates + " " + times, format="%Y/%m/%d %H:%M", errors="coerce")
    values = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    out = pd.DataFrame({part_name: values.to_numpy()}, index=dt_index)
    out = out[out.index.notna()]
    out.index.name = "datetime"
    return out


def _confirm_and_delete(folder_path, filenames, data_label="データ"):
    """削除可能ファイルのリストを表示し、確認後に削除する。filenames は削除対象のファイル名のリスト（重複なし）。"""
    if not filenames:
        return
    folder_path = os.path.abspath(folder_path)
    try:
        reply = input(f"[{data_label}] 上記の削除可能ファイル {len(filenames)} 件を削除しますか？ (y/n): ").strip().lower()
    except EOFError:
        reply = "n"
    if reply not in ("y", "yes"):
        return
    for fname in filenames:
        path = os.path.join(folder_path, fname)
        if os.path.isfile(path):
            try:
                os.remove(path)
                print(f"  削除しました: {fname}")
            except OSError as e:
                print(f"  削除失敗: {fname} ({e})")
        else:
            print(f"  ファイルがありません: {fname}")


def _report_overlaps_conflicts_wl_rf(stacked_with_file, data_label="データ"):
    """河川水位・降雨: 包含関係にある重複（削除可能ファイル）と衝突（2ファイル名）を検出。"""
    if stacked_with_file.empty or "_file" not in stacked_with_file.columns:
        return [], []
    stacked_with_file = stacked_with_file.dropna(subset=["値"])
    if stacked_with_file.empty:
        return [], []
    file_ranges = stacked_with_file.groupby("_file", sort=False).agg(
        start=("日付", "min"), end=("日付", "max")
    ).reset_index()
    # 一方が他方を包含または同一の場合のみ「削除可能」として列挙
    deletable = []
    for i in range(len(file_ranges)):
        for j in range(i + 1, len(file_ranges)):
            r1, r2 = file_ranges.iloc[i], file_ranges.iloc[j]
            s1, e1, s2, e2 = r1["start"], r1["end"], r2["start"], r2["end"]
            if s1 >= s2 and e1 <= e2:
                deletable.append((r1["_file"], r2["_file"]))  # r1 は r2 に包含 → r1 削除可能
            elif s2 >= s1 and e2 <= e1:
                deletable.append((r2["_file"], r1["_file"]))  # r2 は r1 に包含 → r2 削除可能
    # 同一時刻で異なる値（衝突）— 値の種類数でベクトル判定
    nunique = stacked_with_file.groupby("日付", sort=False)["値"].nunique()
    conflict_dts = nunique.index[nunique > 1]
    conflicts = []
    if len(conflict_dts) > 0:
        hit = stacked_with_file[stacked_with_file["日付"].isin(conflict_dts)]
        for dt, grp in hit.groupby("日付", sort=False):
            conflicts.append({"datetime": dt, "files": grp["_file"].unique().tolist()})
    return deletable, conflicts


def _format_overlap_conflict_reports(deletable, conflicts, data_label="データ"):
    """重複（削除可能リスト）・衝突（2ファイル名）の報告を表示用テキストに整形。"""
    lines = []
    if deletable:
        lines.append(f"[{data_label}] 削除可能なファイル（他ファイルに包含または同一）:")
        for del_f, in_f in deletable:
            lines.append(f"  {del_f} （{in_f} に包含）")
    if conflicts:
        lines.append(f"[{data_label}] 衝突しているファイル:")
        for c in conflicts:
            fnames = " と ".join(c["files"])
            lines.append(f"  {fnames}")
    return "\n".join(lines) if lines else None


def parse_mlit_datetime(series: pd.Series) -> pd.Series:
    """水文水質DB系の日時列を Timestamp にする。`YYYY/MM/DD 24:00` は翌日 00:00。"""
    text = series.astype(str).str.strip()
    is_24 = text.str.contains(r"\s24:", regex=True, na=False)
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if (~is_24).any():
        out.loc[~is_24] = pd.to_datetime(text.loc[~is_24], format="%Y/%m/%d %H:%M", errors="coerce")
    if is_24.any():
        date_part = text.loc[is_24].str.split().str[0]
        out.loc[is_24] = pd.to_datetime(date_part, format="%Y/%m/%d", errors="coerce") + pd.Timedelta(days=1)
    return out


def _read_wl_rf_csv(file_path: str) -> pd.DataFrame:
    """年次 CSV（日時,データ,属性,暫定フラグ）を読み、日付 index・値 列の DataFrame を返す。"""
    df = pd.read_csv(file_path, encoding="cp932")
    if "日時" not in df.columns or "データ" not in df.columns:
        raise ValueError(f"想定外の列です（日時/データが必要）: {file_path} -> {list(df.columns)}")
    out = pd.DataFrame(
        {
            "日付": parse_mlit_datetime(df["日時"]),
            "値": pd.to_numeric(df["データ"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["日付"])
    # 欠測コード・空白を NaN に揃える（旧 .dat 互換）
    out["値"] = out["値"].replace([-9999.99, -9999.0], float("nan"))
    return out


def _read_wl_rf_dat_wide(file_path: str) -> pd.DataFrame:
    """旧形式の月次 .dat（横持ち・header=9）を読み込む。"""
    df = pd.read_csv(file_path, encoding="shift_jis", header=9)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "日付"})
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
    return df


def proc_wl_rf_df(df):
    """旧形式の横持ち DataFrame（日付 + N時列）を縦持ち（日付 index, 値）に変換する。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=["値"])
    # 既に縦持ち（値列のみ）ならそのまま返す
    if list(df.columns) == ["値"] or (len(df.columns) == 1 and "値" in df.columns):
        out = df[["値"]].copy()
        out.index = pd.to_datetime(out.index)
        return out.sort_index().astype(float)

    stacked = df.stack().reset_index()
    stacked.columns = ["日付", "時間", "値"]
    stacked["時間"] = stacked["時間"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    stacked["日付"] = pd.to_datetime(stacked["日付"])
    mask = stacked["時間"] == 24
    stacked.loc[mask, "日付"] += pd.Timedelta(days=1)
    stacked.loc[mask, "時間"] = 0
    stacked["日付"] = pd.to_datetime(
        stacked["日付"].dt.strftime("%Y-%m-%d") + " " + stacked["時間"].astype(str) + ":00"
    )
    stacked = stacked.set_index("日付").sort_index()
    stacked = stacked.drop(columns="時間")
    stacked.replace(["閉局", "　", " ", "", -9999.99, -9999.0], float("nan"), inplace=True)
    return stacked.astype(float)


def proc_wl_rf_files(folder_path, report_overlaps_conflicts=False, verbose=True):
    """河川水位・降雨フォルダを読み、日付 index・値 列の DataFrame を返す。

    優先: 年次 CSV（日時,データ,...）。無ければ旧月次 .dat。
    report_overlaps_conflicts は通常オフ（必要時のみ True）。
    """
    if not os.path.isdir(folder_path):
        return pd.DataFrame(columns=["値"])

    csv_files = natsorted([f for f in os.listdir(folder_path) if f.lower().endswith(".csv")])
    dat_files = natsorted([f for f in os.listdir(folder_path) if f.lower().endswith(".dat")])
    label = "河川水位" if "riverlevel" in folder_path else "降雨"

    if csv_files:
        rows = []
        for name in csv_files:
            path = os.path.join(folder_path, name)
            part = _read_wl_rf_csv(path)
            part["_file"] = name
            rows.append(part)
        long = pd.concat(rows, ignore_index=True)
        if report_overlaps_conflicts and verbose and len(csv_files) > 1:
            deletable, conflicts = _report_overlaps_conflicts_wl_rf(long)
            report = _format_overlap_conflict_reports(deletable, conflicts, label)
            if report:
                print(report)
        long = long.drop(columns=["_file"], errors="ignore")
        long = long.dropna(subset=["日付"]).set_index("日付").sort_index()
        # 同一時刻が複数年ファイルに跨る場合は後勝ち
        long = long[~long.index.duplicated(keep="last")]
        return long[["値"]].astype(float)

    if not dat_files:
        return pd.DataFrame(columns=["値"])

    dfs = []
    for dat_file in dat_files:
        path = os.path.join(folder_path, dat_file)
        df = _read_wl_rf_dat_wide(path)
        df["_file"] = dat_file
        dfs.append(df)
    merged_df = pd.concat(dfs, ignore_index=True)

    if report_overlaps_conflicts and verbose and len(dfs) > 1:
        time_cols = [c for c in merged_df.columns if c not in ("日付", "_file")]
        long = merged_df.melt(
            id_vars=["日付", "_file"], value_vars=time_cols, var_name="時間", value_name="値"
        )
        long["時間"] = long["時間"].astype(str).str.extract(r"(\d+)")[0].astype(int)
        long["日付"] = pd.to_datetime(long["日付"])
        mask24 = long["時間"] == 24
        long.loc[mask24, "日付"] = long.loc[mask24, "日付"] + pd.Timedelta(days=1)
        long.loc[mask24, "時間"] = 0
        long["日付"] = pd.to_datetime(
            long["日付"].dt.strftime("%Y-%m-%d") + " " + long["時間"].astype(str) + ":00"
        )
        long = long.drop(columns="時間")
        deletable, conflicts = _report_overlaps_conflicts_wl_rf(long)
        report = _format_overlap_conflict_reports(deletable, conflicts, label)
        if report:
            print(report)

    merged_df = merged_df.drop(columns=["_file"], errors="ignore")
    merged_df = merged_df.set_index("日付")
    return proc_wl_rf_df(merged_df)


def _report_overlaps_conflicts_oyo(file_dfs):
    """堤体内水位: 同じ部位で一方が他方を包含する場合の削除可能ファイルと、衝突している2ファイル名を検出。"""
    if len(file_dfs) < 2:
        return [], []
    deletable = []
    long_rows = []
    for fname, df in file_dfs:
        for c in df.columns:
            if c == "balo":
                continue
            long = df[[c]].reset_index()
            long.columns = ["datetime", "値"]
            long["part"] = c
            long["_file"] = fname
            long_rows.append(long)
    long_all = pd.concat(long_rows, ignore_index=True)
    long_all = long_all.dropna(subset=["値"])

    file_part_ranges = long_all.groupby(["_file", "part"], sort=False).agg(
        start=("datetime", "min"), end=("datetime", "max")
    ).reset_index()
    # 同じ部位で一方が他方を包含または同一の場合のみ削除可能として列挙
    for part, sub in file_part_ranges.groupby("part", sort=False):
        sub = sub.reset_index(drop=True)
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                r1, r2 = sub.iloc[i], sub.iloc[j]
                s1, e1, s2, e2 = r1["start"], r1["end"], r2["start"], r2["end"]
                if s1 >= s2 and e1 <= e2:
                    deletable.append({"part": part, "deletable": r1["_file"], "contained_in": r2["_file"]})
                elif s2 >= s1 and e2 <= e1:
                    deletable.append({"part": part, "deletable": r2["_file"], "contained_in": r1["_file"]})

    # 同一 (日時, 部位) で異なる値 — nunique でベクトル判定
    nunique = long_all.groupby(["datetime", "part"], sort=False)["値"].nunique()
    conflict_idx = nunique.index[nunique > 1]
    conflicts = []
    if len(conflict_idx) > 0:
        keys = pd.MultiIndex.from_frame(long_all[["datetime", "part"]])
        hit = long_all.loc[keys.isin(conflict_idx)]
        for (dt, part), grp in hit.groupby(["datetime", "part"], sort=False):
            conflicts.append({"datetime": dt, "part": part, "files": grp["_file"].unique().tolist()})
    return deletable, conflicts


def _format_oyo_overlap_conflict_reports(deletable, conflicts):
    """堤体内水位の削除可能リスト・衝突（2ファイル名）を表示用テキストに整形。"""
    lines = []
    if deletable:
        lines.append("[堤体内水位] 削除可能なファイル（他ファイルに包含または同一）:")
        for d in deletable:
            lines.append(f"  部位 {d['part']}: {d['deletable']} （{d['contained_in']} に包含）")
    if conflicts:
        lines.append("[堤体内水位] 衝突しているファイル:")
        for c in conflicts:
            fnames = " と ".join(c["files"])
            lines.append(f"  {fnames}")
    return "\n".join(lines) if lines else None


def proc_files_oyo(
    folder_path,
    parts,
    SNs,
    gw_elevs,
    nd=None,
    report_overlaps_conflicts=False,
    verbose=True,
    n_jobs: int = 1,
):
    """指定したフォルダ内の.oyoファイルを読み込んで結合したdataframeを返す関数。

    report_overlaps_conflicts=True のとき、重複・衝突を検出して表示する（通常実行はオフ）。
    n_jobs>1 ならファイル読みをスレッド並列化する（Colab / ローカルディスク向け）。
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(
            f"堤体内水位フォルダが存在しません: {folder_path}\n"
            "データは groundwater/ 直下、または groundwater/{{年}}/ に .oyo ファイルを置いてください。"
        )

    dat_files = natsorted([f for f in os.listdir(folder_path) if f.endswith(".oyo")])
    if not dat_files:
        empty = pd.DataFrame()
        return empty, empty

    def _one(fname: str):
        path = os.path.join(folder_path, fname)
        return fname, _read_oyo_file(path, parts, SNs)

    workers = max(1, int(n_jobs or 1))
    if workers > 1 and len(dat_files) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(dat_files))) as pool:
            file_dfs = list(pool.map(_one, dat_files))
    else:
        file_dfs = [_one(f) for f in dat_files]
    dfs = [df for _, df in file_dfs]

    if report_overlaps_conflicts and verbose and len(file_dfs) > 1:
        deletable, conflicts = _report_overlaps_conflicts_oyo(file_dfs)
        report = _format_oyo_overlap_conflict_reports(deletable, conflicts)
        if report:
            print(report)

    merged_df = dfs[0].copy()
    for df in dfs[1:]:
        merged_df = merged_df.combine_first(df)

    # balo 補正なし用（減算前のコピー）。図化で waterlevel-*-nobalo.png に保存する際に使用
    merged_df_nobalo = merged_df.copy()

    if "balo" in merged_df.columns:
        reference_values = merged_df["balo"]
        adjusted_columns = []
        for column in merged_df.columns:
            if column != "balo":  # 参照列自体からは引かない
                # baloがNaNの場所で、他の列もNaNに設定
                merged_df.loc[reference_values.isna(), column] = np.nan
                # NaNでない場所だけ減算を行う（大気圧の影響をキャンセル）
                mask = ~reference_values.isna()
                merged_df.loc[mask, column] -= reference_values[mask]
                adjusted_columns.append(column)
        if adjusted_columns and verbose:
            print("[堤体内水位] 各観測値から balo（大気圧）を減算し、大気圧の影響をキャンセルしました。対象:", ", ".join(adjusted_columns))
            print("[堤体内水位] ※ 図化に使用する堤体内水位は、上記 balo 減算後のデータです。")
    elif verbose:
        print("[堤体内水位] balo データがありません。大気圧キャンセルは行っていません。")

    merged_df.drop("balo", axis=1, inplace=True)
    merged_df_nobalo.drop("balo", axis=1, inplace=True, errors="ignore")

    if nd is not None:
        merged_df = merged_df.where(merged_df > nd)
        merged_df_nobalo = merged_df_nobalo.where(merged_df_nobalo > nd)

    for part, elev in zip(parts, gw_elevs):
        if part in merged_df.columns:
            merged_df[part] = merged_df[part] + elev
        if part in merged_df_nobalo.columns:
            merged_df_nobalo[part] = merged_df_nobalo[part] + elev

    # (balo 補正済み, balo 補正なし) のタプルで返す。両方とも図化に使用する。
    return merged_df, merged_df_nobalo


# フィルター（com_fs_ftr が利用可能な場合のみ。傾斜データ用）
def proc_ftr_inc(df, ord, fs, f1, f2, fltr_type, sect, thresh, wndw):
    if com_fs_ftr is None:
        raise ImportError("傾斜データのフィルタには com_fs_ftr が必要です。河川水位・堤体内水位のみの場合は proc_ftr_inc は使いません。")
    df = com_fs_ftr.freq_ftr(ord, df, fs, f1=f1, f2=f2, fltr_type=fltr_type, inc=1)
    df = com_fs_ftr.remove_outliers(df, section=sect, threshold=thresh, inc=1)
    df = com_fs_ftr.rolling_mean(df, wndw)

    return df


# 関数を定義: 角度計算
def compute_angles(df, prefix):
    datax = df.iloc[:, 0]
    datay = df.iloc[:, 1]
    dataz = df.iloc[:, 2]
    df[f'{prefix} theta'] = 180 / math.pi * np.arctan(datax / np.sqrt(datay**2 + dataz**2))
    df[f'{prefix} psi'] = 180 / math.pi * np.arctan(datay / np.sqrt(datax**2 + dataz**2))
    df[f'{prefix} phi'] = 180 / math.pi * np.arctan(np.sqrt(datax**2 + datay**2) / dataz)
    return df.iloc[:, [3, 4, 5]]


# 関数を定義: セグメント処理
def process_segment_inc(segment):
    mean = segment.mean()
    return segment - mean


# 関数を定義: セグメントに分割して処理
def process_segments_inc(df, df_temp, maint_dates):
    result_df = pd.DataFrame(index=df.index, columns=df.columns)
    result_df_temp = pd.DataFrame(index=df_temp.index, columns=df_temp.columns)

    for date in maint_dates:
        start_time = date.replace(hour=0, minute=0, second=0)
        end_time = date.replace(hour=23, minute=59, second=59)
        df.loc[start_time:end_time] = np.nan
        df_temp.loc[start_time:end_time] = np.nan

    for i, date in enumerate(maint_dates):
        if i == 0:
            # 最初の日付の前のセグメントを処理
            segment = df.loc[:date - pd.Timedelta(minutes=10)]
            result_df.loc[segment.index] = process_segment_inc(segment)
            segment_temp = df_temp.loc[:date - pd.Timedelta(minutes=10)]
            result_df_temp.loc[segment_temp.index] = process_segment_inc(segment_temp)
        else:
            # 以前の日付と現在の日付の間のセグメントを処理
            previous_date = maint_dates[i-1]
            segment = df.loc[previous_date + pd.Timedelta(minutes=10):date - pd.Timedelta(minutes=10)]
            result_df.loc[segment.index] = process_segment_inc(segment)
            segment_temp = df_temp.loc[previous_date + pd.Timedelta(minutes=10):date - pd.Timedelta(minutes=10)]
            result_df_temp.loc[segment_temp.index] = process_segment_inc(segment_temp)

        if i == len(maint_dates) - 1 and date != df.index[-1]:
            # 最後の日付の後のセグメントを処理
            segment = df.loc[date + pd.Timedelta(minutes=10):]
            result_df.loc[segment.index] = process_segment_inc(segment)
            segment_temp = df_temp.loc[date + pd.Timedelta(minutes=10):]
            result_df_temp.loc[segment_temp.index] = process_segment_inc(segment_temp)

        # 結果を元のDataFrameに戻す
        df.update(result_df)
        df_temp.update(result_df_temp)


# 傾きに変換し，平均からの変動を求めるとともに，作業日の反映，フィルタの適用
def proc_files_inc(folder_path, parts, fnames, maint_dates, t_inc_params):
    dat_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    dat_files = natsorted(dat_files)
    all_dfs = []
    all_dfs_ftr = []
    all_dfs_temp = []

    for file_name in dat_files:
        file_path = os.path.join(folder_path, file_name)
        df = pd.read_csv(file_path, encoding="shift_jis", sep=",", header=0)
        df[df.columns[0]] = pd.to_datetime(df.iloc[:,0])
        df_temp = df.iloc[:, [0, 10]].copy()
        df = df.iloc[:, [0, 1, 2, 3]]
        df.set_index(df.columns[0], inplace=True)
        df_temp.set_index(df_temp.columns[0], inplace=True)
        full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='10T')
        df = df.reindex(full_range)
        df_temp = df_temp.reindex(full_range)

        part_prefix = None
        for fname, part in zip(fnames, parts):
            if fname in file_name:
                part_prefix = part
                break

        if part_prefix is not None:
            df.columns = [f'{part_prefix} {col.replace("センサー1", "")}' for col in df.columns]
            df_temp.columns = [f'{part_prefix} {col.replace("センサー1", "").replace("温度", "Temp.")}' for col in df_temp.columns]
        else:
            print(f'No matching keyword found in {file_name}')

        df = compute_angles(df, part_prefix)
        maint_dates = pd.to_datetime(maint_dates)
        process_segments_inc(df, df_temp, maint_dates)

        # 傾きのフィルター処理（周波数フィルター，異常値除去，移動平均）
        df_ftr = proc_ftr_inc(df, *t_inc_params)

        # 処理したDataFrameをリストに追加
        all_dfs.append(df)
        all_dfs_ftr.append(df_ftr)
        all_dfs_temp.append(df_temp)

    # 全てのDataFrameを結合する
    final_df = pd.concat(all_dfs, axis=1)
    final_df_ftr = pd.concat(all_dfs_ftr, axis=1)
    final_df_temp = pd.concat(all_dfs_temp, axis=1)

    return final_df, final_df_ftr, final_df_temp


def process_data(flag, folder_path, verbose=True, report_overlaps_conflicts=False):
    """河川水位・降雨フォルダを読み、日付 index・値 列の DataFrame を返す。"""
    if flag == 1:
        # proc_wl_rf_files は CSV/旧.dat とも縦持ちで返す
        return proc_wl_rf_files(
            folder_path,
            report_overlaps_conflicts=report_overlaps_conflicts,
            verbose=verbose,
        )
    return None


def process_data_oyo(
    flag,
    folder_path,
    parts,
    SNs,
    gw_elevs,
    ND,
    verbose=True,
    report_overlaps_conflicts=False,
    n_jobs: int = 1,
):
    """データ処理を一般化するためのヘルパー関数。
    戻り値: (balo 補正済み DataFrame, balo 補正なし DataFrame)。補正なしは図化の waterlevel-*-nobalo.png 用。
    """
    if flag == 1:
        merged_corrected, merged_nobalo = proc_files_oyo(
            folder_path,
            parts,
            SNs,
            gw_elevs,
            nd=ND,
            report_overlaps_conflicts=report_overlaps_conflicts,
            verbose=verbose,
            n_jobs=n_jobs,
        )
        return merged_corrected, merged_nobalo
    return None, None


def process_data_inc(flag, folder_path, parts, fnames, maint_dates, *t_inc_params):
    """データ処理を一般化するためのヘルパー関数"""
    if flag == 1:
        stacked1, stacked2, stacked3 = proc_files_inc(folder_path, parts, fnames, maint_dates, t_inc_params)
        return stacked1, stacked2, stacked3
    return None, None, None


def filter_columns(df, keyword1, keyword2, keyword3):
    filtered_cols = []
    for col in df.columns:
        if (keyword1 is None or keyword1 in col) and \
        (keyword2 is None or keyword2 in col) and \
        (keyword3 is None or keyword3 in col):
            filtered_cols.append(col)
    return df[filtered_cols]


def resolve_duplicate_columns(df):
    """重複列を統合し、新しいデータフレームを返す関数"""
    df = df.copy()  # 元のデータフレームを変更しないようにコピーを作成
    duplicate_columns = df.columns[df.columns.duplicated()].unique()  # 重複列を検索

    for column in duplicate_columns:
        duplicated_cols = df.loc[:, df.columns == column]  # 重複する各列に対する処理
        new_column = duplicated_cols.ffill(axis=1).iloc[:, -1]  # 統合する新しい列を作成
        df[column] = new_column  # 新しい列でデータフレームを更新

    return df.loc[:, ~df.columns.duplicated()]  # 重複する列を削除して結果を返す
