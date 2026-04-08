import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

INPUT_FILE = r"RAW_DATA\联合重复值检测结果.xlsx"
ANOMALY_DETAIL_BASE = "PROCESS_DATA/step2_anomaly_detail/#7-1峡阳B_20240315-20241224_with_sum_scheme_B_anomaly_detail"

SEGMENT_OUTPUT_BASE = "PROCESS_DATA/step3_segments/freeze_count_segments"
DETAIL_OUTPUT_BASE = "PROCESS_DATA/step3_segments/freeze_count_segments_detail"

TARGET_LINES = ["BING", "DING", "WU"]

# =========================
# 厂商 / 集电线路映射
# =========================
MINGYANG = set(range(63, 110)) | set(range(153, 169))
DONGQI = set(range(110, 153))
JINFENG = set(range(169, 200))


def get_manufacturer(fan_num):
    try:
        fan_num = int(fan_num)
    except Exception:
        return "未知"

    if fan_num in MINGYANG:
        return "明阳"
    if fan_num in DONGQI:
        return "东气"
    if fan_num in JINFENG:
        return "金风"
    return "未知"


def get_line(fan_num):
    try:
        fan_num = int(fan_num)
    except Exception:
        return "未知"

    if 63 <= fan_num <= 109:
        return "WU"
    if 110 <= fan_num <= 152:
        return "DING"
    if 153 <= fan_num <= 199:
        return "BING"
    return "未知"


# =========================
# 解析重复值组合
# 预期格式：
# (status, active_power, reactive_power, windspeed, winddirection)
# =========================
def parse_combo(combo):
    try:
        vals = str(combo).strip("()").split(",")
        vals = [v.strip() for v in vals]

        def to_float(x):
            if x is None or x == "":
                return None
            return float(x)

        status = to_float(vals[0]) if len(vals) > 0 else None
        active_power = to_float(vals[1]) if len(vals) > 1 else None
        windspeed = to_float(vals[3]) if len(vals) > 3 else None
        return status, active_power, windspeed
    except Exception:
        return None, None, None


def safe_nonnegative_power(x):
    if pd.isna(x):
        return 0.0
    try:
        return max(float(x), 0.0)
    except Exception:
        return 0.0


def format_detail_row(row):
    fan = row["风机编号"]
    manu = row["厂商"]
    line = row["集电线路"]
    status = row["状态码"]
    p = row["冻结有功kW"]
    ws = row["冻结风速ms"]
    return f"{fan}[{manu},{line},status={status},P={p},WS={ws}]"


def read_csv_auto(path: str) -> pd.DataFrame:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"文件不存在：{path_obj}")

    last_err = None
    for encoding in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path_obj, encoding=encoding)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"读取失败：{path_obj}\n最后一次报错：{last_err}")


def parse_bool_like(val) -> bool:
    if pd.isna(val):
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)

    s = str(val).strip().lower()
    if s in {"true", "1", "yes", "y", "是", "异常", "true."}:
        return True
    if s in {"false", "0", "no", "n", "否", "正常", ""}:
        return False
    return False


def resolve_anomaly_detail_path(anomaly_detail_base: str, line_code: str) -> Path:
    """
    优先读取分线路明细：<base>_<LINE>.csv。
    若 base 本身就是文件且存在，则回退兼容旧版单文件明细。
    """
    base_path = Path(anomaly_detail_base)
    line_path = base_path.with_name(f"{base_path.name}_{line_code}").with_suffix(".csv")
    if line_path.exists():
        return line_path

    if base_path.suffix.lower() == ".csv" and base_path.exists():
        return base_path

    fallback_csv = base_path.with_suffix(".csv")
    if fallback_csv.exists():
        return fallback_csv

    raise FileNotFoundError(
        f"未找到 {line_code} 的异常明细文件。尝试路径：{line_path}、{base_path}、{fallback_csv}"
    )


def build_line_status_minute_table(anomaly_detail_base: str, line_code: str, seg_min: pd.Timestamp, seg_max: pd.Timestamp) -> pd.DataFrame:
    """
    读取当前线路自己的异常明细，生成按分钟索引的状态表。
    输出列：
      - 原是否异常
      - 修正后是否异常（由“是否异常”列承载）
      - 原负损耗
      - 修正后负损耗
    """
    anomaly_detail_path = resolve_anomaly_detail_path(anomaly_detail_base, line_code)
    anomaly_df = read_csv_auto(str(anomaly_detail_path))

    required_cols = {"时间", "原是否异常", "是否异常", "原损耗", "修正后损耗"}
    missing = required_cols - set(anomaly_df.columns)
    if missing:
        raise ValueError(f"异常明细文件缺少必要列：{missing}，文件：{anomaly_detail_path}")

    use_cols = ["时间", "原是否异常", "是否异常", "原损耗", "修正后损耗"] + (["线路"] if "线路" in anomaly_df.columns else [])
    anomaly_df = anomaly_df[use_cols].copy()
    anomaly_df["时间"] = pd.to_datetime(anomaly_df["时间"], errors="coerce")
    anomaly_df = anomaly_df.dropna(subset=["时间"]).copy()

    if "线路" in anomaly_df.columns:
        anomaly_df["线路"] = anomaly_df["线路"].astype(str).str.strip().str.upper()
        anomaly_df = anomaly_df[anomaly_df["线路"] == line_code].copy()

    anomaly_df["原是否异常"] = anomaly_df["原是否异常"].apply(parse_bool_like).astype(int)
    anomaly_df["是否异常"] = anomaly_df["是否异常"].apply(parse_bool_like).astype(int)
    anomaly_df["原损耗"] = pd.to_numeric(anomaly_df["原损耗"], errors="coerce")
    anomaly_df["修正后损耗"] = pd.to_numeric(anomaly_df["修正后损耗"], errors="coerce")
    anomaly_df["原负损耗"] = (anomaly_df["原损耗"] < 0).fillna(False).astype(int)
    anomaly_df["修正后负损耗"] = (anomaly_df["修正后损耗"] < 0).fillna(False).astype(int)

    full_index = pd.date_range(start=seg_min, end=seg_max, freq="min")
    if len(anomaly_df) == 0:
        return pd.DataFrame(
            index=full_index,
            data={
                "原是否异常": 0,
                "是否异常": 0,
                "原负损耗": 0,
                "修正后负损耗": 0,
            },
        )

    minute_df = (
        anomaly_df.groupby("时间", as_index=False)[["原是否异常", "是否异常", "原负损耗", "修正后负损耗"]]
        .max()
        .set_index("时间")
        .sort_index()
    )
    minute_df = minute_df.reindex(full_index, fill_value=0)
    return minute_df[["原是否异常", "是否异常", "原负损耗", "修正后负损耗"]].astype(int)


def append_current_line_status_stats(segment_df: pd.DataFrame, line_code: str, anomaly_detail_base: str) -> pd.DataFrame:
    """
    给当前线路分段补充：
      - 修正前异常分钟数/占比
      - 修正后异常分钟数/占比
      - 修正前负损耗分钟数/占比
      - 修正后负损耗分钟数/占比
    同时保留“异常分钟数/异常占比”作为修正后别名，方便沿用旧分析习惯。
    """
    if len(segment_df) == 0:
        return segment_df.copy()

    seg_min = pd.to_datetime(segment_df["开始时间"]).min()
    seg_max = pd.to_datetime(segment_df["结束时间"]).max()
    minute_df = build_line_status_minute_table(anomaly_detail_base, line_code, seg_min, seg_max)
    cum_df = minute_df.cumsum()

    out = segment_df.copy()
    add_cols = [
        "原异常分钟数", "原异常占比",
        "修正后异常分钟数", "修正后异常占比",
        "原负损耗分钟数", "原负损耗占比",
        "修正后负损耗分钟数", "修正后负损耗占比",
        "异常分钟数", "异常占比",
    ]
    for col in add_cols:
        out[col] = 0.0 if "占比" in col else 0

    def calc_count(seg_start, seg_end, col_name):
        end_val = int(cum_df.loc[seg_end, col_name])
        prev_t = seg_start - pd.Timedelta(minutes=1)
        start_val = int(cum_df.loc[prev_t, col_name]) if prev_t in cum_df.index else 0
        return end_val - start_val

    for idx, row in out.iterrows():
        seg_start = pd.to_datetime(row["开始时间"])
        seg_end = pd.to_datetime(row["结束时间"])
        duration_min = int(row["持续时长(min)"])

        if pd.isna(seg_start) or pd.isna(seg_end) or duration_min <= 0:
            continue

        raw_abn = calc_count(seg_start, seg_end, "原是否异常")
        corr_abn = calc_count(seg_start, seg_end, "是否异常")
        raw_neg = calc_count(seg_start, seg_end, "原负损耗")
        corr_neg = calc_count(seg_start, seg_end, "修正后负损耗")

        out.at[idx, "原异常分钟数"] = raw_abn
        out.at[idx, "原异常占比"] = round(raw_abn / duration_min, 6)
        out.at[idx, "修正后异常分钟数"] = corr_abn
        out.at[idx, "修正后异常占比"] = round(corr_abn / duration_min, 6)
        out.at[idx, "原负损耗分钟数"] = raw_neg
        out.at[idx, "原负损耗占比"] = round(raw_neg / duration_min, 6)
        out.at[idx, "修正后负损耗分钟数"] = corr_neg
        out.at[idx, "修正后负损耗占比"] = round(corr_neg / duration_min, 6)
        out.at[idx, "异常分钟数"] = corr_abn
        out.at[idx, "异常占比"] = round(corr_abn / duration_min, 6)

    return out


def build_segments_for_one_line(df_line: pd.DataFrame, line_code: str):
    if df_line is None or len(df_line) == 0:
        return [], []

    events = defaultdict(int)
    start_map = defaultdict(list)
    end_map = defaultdict(list)

    for idx, row in df_line.iterrows():
        start = row["开始时间"]
        end = row["结束时间"]
        events[start] += 1
        events[end + pd.Timedelta(minutes=1)] -= 1
        start_map[start].append(idx)
        end_map[end + pd.Timedelta(minutes=1)].append(idx)

    sorted_times = sorted(events.keys())
    if len(sorted_times) < 2:
        return [], []

    active_set = set()
    segments = []
    detail_rows = []
    next_local_id = 1

    for i, t in enumerate(sorted_times):
        for idx in start_map.get(t, []):
            active_set.add(idx)
        for idx in end_map.get(t, []):
            active_set.discard(idx)

        current_count = len(active_set)
        if i >= len(sorted_times) - 1:
            continue

        next_t = sorted_times[i + 1]
        if not (t < next_t):
            continue

        seg_start = t
        seg_end = next_t - pd.Timedelta(minutes=1)
        duration_min = int((seg_end - seg_start).total_seconds() / 60) + 1
        active_indices = sorted(active_set, key=lambda x: int(df_line.loc[x, "风机编号"]))

        if active_indices:
            active_df = df_line.loc[active_indices].copy()
            fan_list = [str(x) for x in active_df["风机编号"].tolist()]
            manu_list = sorted(set(active_df["厂商"].tolist()))
            detail_list = [format_detail_row(active_df.loc[idx]) for idx in active_df.index]
            power_sum_mw = round(active_df["非负冻结有功kW"].sum() / 1000.0, 6)
        else:
            fan_list = []
            manu_list = []
            detail_list = []
            power_sum_mw = 0.0

        segment_row = {
            "分段ID": next_local_id,
            "开始时间": seg_start,
            "结束时间": seg_end,
            "持续时长(min)": duration_min,
            "冻结风机数": current_count,
            "重复风机功率之和MW": power_sum_mw,
            "风机编号列表": "、".join(fan_list),
            "厂商列表": "、".join(manu_list),
            "重复详情": " 、 ".join(detail_list),
        }
        segments.append(segment_row)

        if active_indices:
            for idx in active_indices:
                detail_rows.append({
                    "分段ID": next_local_id,
                    "开始时间": seg_start,
                    "结束时间": seg_end,
                    "持续时长(min)": duration_min,
                    "冻结风机数": current_count,
                    "重复风机功率之和MW": power_sum_mw,
                    "风机编号": df_line.loc[idx, "风机编号"],
                    "厂商": df_line.loc[idx, "厂商"],
                    "状态码": df_line.loc[idx, "状态码"],
                    "冻结有功kW": df_line.loc[idx, "冻结有功kW"],
                    "非负冻结有功kW": df_line.loc[idx, "非负冻结有功kW"],
                    "冻结风速ms": df_line.loc[idx, "冻结风速ms"],
                    "重复值组合": df_line.loc[idx, "重复值组合"],
                    "原始开始时间": df_line.loc[idx, "开始时间"],
                    "原始结束时间": df_line.loc[idx, "结束时间"],
                    "原始持续长度(min)": df_line.loc[idx, "持续长度"],
                })
        next_local_id += 1

    return segments, detail_rows


def write_line_outputs(segment_df: pd.DataFrame, detail_df: pd.DataFrame, line_code: str, segment_output_base: str, detail_output_base: str):
    seg_path = f"{segment_output_base}_{line_code}.csv"
    detail_path = f"{detail_output_base}_{line_code}.csv"

    Path(seg_path).parent.mkdir(parents=True, exist_ok=True)
    segment_cols = [
        "分段ID", "开始时间", "结束时间", "持续时长(min)",
        "冻结风机数", "重复风机功率之和MW",
        "原异常分钟数", "原异常占比",
        "修正后异常分钟数", "修正后异常占比",
        "原负损耗分钟数", "原负损耗占比",
        "修正后负损耗分钟数", "修正后负损耗占比",
        "异常分钟数", "异常占比",
        "风机编号列表", "厂商列表", "重复详情",
    ]
    detail_cols = [
        "分段ID", "开始时间", "结束时间", "持续时长(min)",
        "冻结风机数", "重复风机功率之和MW",
        "原异常分钟数", "原异常占比",
        "修正后异常分钟数", "修正后异常占比",
        "原负损耗分钟数", "原负损耗占比",
        "修正后负损耗分钟数", "修正后负损耗占比",
        "风机编号", "厂商", "状态码",
        "冻结有功kW", "非负冻结有功kW", "冻结风速ms", "重复值组合",
        "原始开始时间", "原始结束时间", "原始持续长度(min)",
    ]

    segment_out = segment_df.copy()
    if len(segment_out) == 0:
        segment_out = pd.DataFrame(columns=segment_cols)
    else:
        segment_out = segment_out[segment_cols].copy()

    detail_out = detail_df.copy()
    if len(detail_out) == 0:
        detail_out = pd.DataFrame(columns=detail_cols)
    else:
        detail_out = detail_out[detail_cols].copy()

    segment_out.to_csv(seg_path, index=False, encoding="utf-8-sig")
    detail_out.to_csv(detail_path, index=False, encoding="utf-8-sig")
    return seg_path, detail_path


def main():
    parser = argparse.ArgumentParser(description="按 BING/DING/WU 三条线路分别生成冻结分段表和分段明细表，并统计修正前/后异常占比与负损耗占比")
    parser.add_argument("--input-file", default=INPUT_FILE, help="联合重复值检测结果.xlsx 路径")
    parser.add_argument(
        "--anomaly-detail-base",
        default=ANOMALY_DETAIL_BASE,
        help="detect_anomalies_B_only_cn_插值点版_v8.py 输出的异常明细文件前缀（不含 _BING/_DING/_WU）",
    )
    parser.add_argument("--segment-output-base", default=SEGMENT_OUTPUT_BASE, help="分段表输出前缀")
    parser.add_argument("--detail-output-base", default=DETAIL_OUTPUT_BASE, help="分段明细表输出前缀")
    args = parser.parse_args()

    df = pd.read_excel(args.input_file)
    df["开始时间"] = pd.to_datetime(df["开始时间"])
    df["结束时间"] = pd.to_datetime(df["结束时间"])

    df = df.dropna(subset=["开始时间", "结束时间"]).copy()
    df = df[df["结束时间"] >= df["开始时间"]].copy()
    df = df.reset_index(drop=True)

    parsed = df["重复值组合"].apply(parse_combo)
    parsed_df = pd.DataFrame(parsed.tolist(), columns=["状态码", "冻结有功kW", "冻结风速ms"], index=df.index)
    df = pd.concat([df, parsed_df], axis=1)
    df["厂商"] = df["风机编号"].apply(get_manufacturer)
    df["集电线路"] = df["风机编号"].apply(get_line)
    df["非负冻结有功kW"] = df["冻结有功kW"].apply(safe_nonnegative_power)
    df["集电线路"] = df["集电线路"].astype(str).str.strip().str.upper()

    print("完成：")
    print(f"- 使用异常明细前缀：{args.anomaly_detail_base}")
    print("- 不再保存 freeze_count_timeseries.csv")

    for line_code in TARGET_LINES:
        df_line = df[df["集电线路"] == line_code].copy()
        segs, details = build_segments_for_one_line(df_line=df_line, line_code=line_code)

        segment_df = pd.DataFrame(segs)
        if len(segment_df) > 0:
            segment_df = segment_df.sort_values(["开始时间", "结束时间", "分段ID"]).reset_index(drop=True)
            segment_df = append_current_line_status_stats(segment_df, line_code, args.anomaly_detail_base)
        else:
            segment_df = pd.DataFrame(columns=[
                "分段ID", "开始时间", "结束时间", "持续时长(min)", "冻结风机数",
                "重复风机功率之和MW",
                "原异常分钟数", "原异常占比",
                "修正后异常分钟数", "修正后异常占比",
                "原负损耗分钟数", "原负损耗占比",
                "修正后负损耗分钟数", "修正后负损耗占比",
                "异常分钟数", "异常占比", "风机编号列表", "厂商列表", "重复详情",
            ])

        detail_df = pd.DataFrame(details)
        if len(detail_df) > 0:
            detail_df = detail_df.sort_values(["开始时间", "结束时间", "分段ID", "风机编号"], na_position="last").reset_index(drop=True)
            # 把分段级统计列并回 detail，方便逐分段对照
            stats_cols = [
                "分段ID",
                "原异常分钟数", "原异常占比",
                "修正后异常分钟数", "修正后异常占比",
                "原负损耗分钟数", "原负损耗占比",
                "修正后负损耗分钟数", "修正后负损耗占比",
            ]
            detail_df = detail_df.merge(segment_df[stats_cols], on="分段ID", how="left")
        else:
            detail_df = pd.DataFrame(columns=[
                "分段ID", "开始时间", "结束时间", "持续时长(min)", "冻结风机数",
                "重复风机功率之和MW",
                "原异常分钟数", "原异常占比",
                "修正后异常分钟数", "修正后异常占比",
                "原负损耗分钟数", "原负损耗占比",
                "修正后负损耗分钟数", "修正后负损耗占比",
                "风机编号", "厂商", "状态码", "冻结有功kW",
                "非负冻结有功kW", "冻结风速ms", "重复值组合", "原始开始时间", "原始结束时间", "原始持续长度(min)",
            ])

        seg_path, detail_path = write_line_outputs(
            segment_df=segment_df,
            detail_df=detail_df,
            line_code=line_code,
            segment_output_base=args.segment_output_base,
            detail_output_base=args.detail_output_base,
        )
        print(f"- {line_code} 分段表：{seg_path}")
        print(f"- {line_code} 分段明细表：{detail_path}")

        if len(segment_df) > 0:
            print(f"\n{line_code} 分段表示例：")
            print(segment_df.head().to_string(index=False))


if __name__ == "__main__":
    main()
