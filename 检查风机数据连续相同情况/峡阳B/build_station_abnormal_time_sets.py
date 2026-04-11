#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd


DEFAULT_SEGMENT_BASE = "freeze_count_segments"
DEFAULT_INPUT_CSV = r"RAW_DATA\#7-1峡阳B_20240315-20241224_with_sum.csv"

LINE_THRESHOLDS = {
    "BING": 0.16,
    "DING": 0.16,
    "WU": 0.13,
}

TARGET_LINES = ["BING", "DING", "WU"]


def read_csv_auto(path: str) -> pd.DataFrame:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"文件不存在：{path_obj}")

    last_err = None
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
        try:
            return pd.read_csv(path_obj, encoding=enc)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"读取失败：{path_obj}\n最后一次报错：{last_err}")


def normalize_segment_df(df: pd.DataFrame, line_code: str) -> pd.DataFrame:
    out = df.copy()

    required = {"分段ID", "开始时间", "结束时间", "持续时长(min)", "重复风机功率之和MW", "原异常占比", "修正后异常占比"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"{line_code} 文件缺少必要列：{missing}")

    out["线路"] = line_code
    out["开始时间"] = pd.to_datetime(out["开始时间"], errors="coerce")
    out["结束时间"] = pd.to_datetime(out["结束时间"], errors="coerce")
    out["持续时长(min)"] = pd.to_numeric(out["持续时长(min)"], errors="coerce").fillna(0).clip(lower=0)
    out["重复风机功率之和MW"] = pd.to_numeric(out["重复风机功率之和MW"], errors="coerce").fillna(0)

    out["原异常占比"] = pd.to_numeric(out["原异常占比"], errors="coerce").fillna(0).clip(lower=0)
    out["修正后异常占比"] = pd.to_numeric(out["修正后异常占比"], errors="coerce").fillna(0).clip(lower=0)

    if "原异常分钟数" in out.columns:
        out["原异常分钟数"] = pd.to_numeric(out["原异常分钟数"], errors="coerce").fillna(0).clip(lower=0)
    else:
        out["原异常分钟数"] = (out["原异常占比"] * out["持续时长(min)"]).round(0)

    if "修正后异常分钟数" in out.columns:
        out["修正后异常分钟数"] = pd.to_numeric(out["修正后异常分钟数"], errors="coerce").fillna(0).clip(lower=0)
    else:
        out["修正后异常分钟数"] = (out["修正后异常占比"] * out["持续时长(min)"]).round(0)

    for col in ["冻结风机数", "风机编号列表", "厂商列表", "重复详情"]:
        if col not in out.columns:
            out[col] = None

    out = out.dropna(subset=["开始时间", "结束时间"]).copy()
    out = out[out["结束时间"] >= out["开始时间"]].copy()
    out = out.sort_values(["开始时间", "结束时间", "分段ID"]).reset_index(drop=True)
    return out


def is_bad(ratio: float, abn_minutes: float, threshold: float, min_abn_minutes: int) -> bool:
    if pd.isna(ratio):
        return False
    if ratio < threshold:
        return False
    if abn_minutes < min_abn_minutes:
        return False
    return True


def classify_segment(row: pd.Series, threshold: float, min_abn_minutes: int) -> str:
    repeat_power = float(row["重复风机功率之和MW"])
    raw_ratio = float(row["原异常占比"])
    corr_ratio = float(row["修正后异常占比"])
    raw_abn_min = float(row["原异常分钟数"])
    corr_abn_min = float(row["修正后异常分钟数"])

    raw_bad = is_bad(raw_ratio, raw_abn_min, threshold, min_abn_minutes)
    corr_bad = is_bad(corr_ratio, corr_abn_min, threshold, min_abn_minutes)

    if repeat_power > 0:
        if raw_bad and corr_bad:
            return "标记为异常分段"
        elif raw_bad and (not corr_bad):
            return "修正后保留"
        elif (not raw_bad) and corr_bad:
            return "保留（不修正）"
        else:
            return "修正后保留" if corr_ratio < raw_ratio else "保留（不修正）"
    else:
        return "标记为异常分段" if raw_bad else "保留（不修正）"


def expand_segment_to_minutes(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> Set[pd.Timestamp]:
    if pd.isna(start_ts) or pd.isna(end_ts) or end_ts < start_ts:
        return set()
    rng = pd.date_range(start=start_ts, end=end_ts, freq="min")
    return set(rng.to_pydatetime())


def build_abnormal_time_set(df: pd.DataFrame, threshold: float, min_abn_minutes: int) -> Tuple[pd.DataFrame, Set[pd.Timestamp]]:
    out = df.copy()
    out["阈值"] = threshold
    out["处理方式"] = out.apply(lambda r: classify_segment(r, threshold, min_abn_minutes), axis=1)
    out["是否异常分段"] = out["处理方式"] == "标记为异常分段"

    abn_times: Set[pd.Timestamp] = set()
    abnormal_rows = out[out["是否异常分段"]].copy()

    for _, row in abnormal_rows.iterrows():
        abn_times |= expand_segment_to_minutes(row["开始时间"], row["结束时间"])

    return out, abn_times


def load_total_time_set(input_csv: str) -> Set[pd.Timestamp]:
    df = read_csv_auto(input_csv)
    if "timestamp" not in df.columns:
        raise ValueError(f"{input_csv} 缺少 timestamp 列")
    ts = pd.to_datetime(df["timestamp"], errors="coerce").dropna().drop_duplicates().sort_values()
    return set(ts.dt.to_pydatetime())


def write_time_set_csv(times: Set[pd.Timestamp], path: Path):
    if len(times) == 0:
        pd.DataFrame(columns=["时间"]).to_csv(path, index=False, encoding="utf-8-sig")
        return
    arr = sorted(times)
    pd.DataFrame({"时间": arr}).to_csv(path, index=False, encoding="utf-8-sig")


def ratio(numer: int, denom: int) -> float:
    return float(numer / denom) if denom > 0 else np.nan


def main():
    parser = argparse.ArgumentParser(description="基于分段阈值，生成 BING/DING/WU 异常时刻集合，并计算并集/交集")
    parser.add_argument("--segment-base", default=DEFAULT_SEGMENT_BASE, help="分段文件前缀，例如 freeze_count_segments")
    parser.add_argument("--input-csv", default=DEFAULT_INPUT_CSV, help="原始 with_sum CSV，用于统计总时刻数")
    parser.add_argument("--output-dir", default=".", help="输出目录")
    parser.add_argument("--min-abn-minutes", type=int, default=0, help="最小异常分钟数门槛，默认0")
    parser.add_argument("--bing-threshold", type=float, default=LINE_THRESHOLDS["BING"])
    parser.add_argument("--ding-threshold", type=float, default=LINE_THRESHOLDS["DING"])
    parser.add_argument("--wu-threshold", type=float, default=LINE_THRESHOLDS["WU"])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = {
        "BING": float(args.bing_threshold),
        "DING": float(args.ding_threshold),
        "WU": float(args.wu_threshold),
    }

    all_time_set = load_total_time_set(args.input_csv)
    total_minutes = len(all_time_set)

    line_abn_sets: Dict[str, Set[pd.Timestamp]] = {}
    decision_tables: Dict[str, pd.DataFrame] = {}
    summary_rows: List[Dict[str, object]] = []

    print("=" * 72)
    print("开始按线路阈值生成异常时刻集合")
    print("=" * 72)
    print(f"总时刻数: {total_minutes:,}")
    print(f"阈值: {thresholds}")
    print(f"最小异常分钟数门槛: {args.min_abn_minutes}")

    for line in TARGET_LINES:
        seg_path = f"{args.segment_base}_{line}.csv"
        df = read_csv_auto(seg_path)
        df = normalize_segment_df(df, line)

        decision_df, abn_set = build_abnormal_time_set(df, thresholds[line], args.min_abn_minutes)
        decision_tables[line] = decision_df
        line_abn_sets[line] = abn_set

        decision_path = out_dir / f"segment_decision_{line}.csv"
        times_path = out_dir / f"abnormal_times_{line}.csv"

        decision_df.to_csv(decision_path, index=False, encoding="utf-8-sig")
        write_time_set_csv(abn_set, times_path)

        summary_rows.append({
            "对象": line,
            "阈值": thresholds[line],
            "异常时刻数": len(abn_set),
            "异常时刻占总时刻比例": ratio(len(abn_set), total_minutes),
            "异常分段数": int((decision_df["是否异常分段"]).sum()),
            "修正后保留分段数": int((decision_df["处理方式"] == "修正后保留").sum()),
            "保留（不修正）分段数": int((decision_df["处理方式"] == "保留（不修正）").sum()),
        })

        print(f"  ✅ {line}: 异常时刻 {len(abn_set):,} 个, 异常分段 {(decision_df['是否异常分段']).sum():,} 个")

    # 并集 / 两两交集 / 三者交集
    bing = line_abn_sets["BING"]
    ding = line_abn_sets["DING"]
    wu = line_abn_sets["WU"]

    union_all = bing | ding | wu
    inter_all3 = bing & ding & wu
    inter_bd = bing & ding
    inter_bw = bing & wu
    inter_dw = ding & wu

    write_time_set_csv(union_all, out_dir / "abnormal_times_union_all.csv")
    write_time_set_csv(inter_all3, out_dir / "abnormal_times_intersection_all3.csv")
    write_time_set_csv(inter_bd, out_dir / "abnormal_times_intersection_BING_DING.csv")
    write_time_set_csv(inter_bw, out_dir / "abnormal_times_intersection_BING_WU.csv")
    write_time_set_csv(inter_dw, out_dir / "abnormal_times_intersection_DING_WU.csv")

    summary_rows.extend([
        {
            "对象": "并集(任一线路异常)",
            "阈值": "",
            "异常时刻数": len(union_all),
            "异常时刻占总时刻比例": ratio(len(union_all), total_minutes),
            "异常分段数": np.nan,
            "修正后保留分段数": np.nan,
            "保留（不修正）分段数": np.nan,
        },
        {
            "对象": "交集(三条线路同时异常)",
            "阈值": "",
            "异常时刻数": len(inter_all3),
            "异常时刻占总时刻比例": ratio(len(inter_all3), total_minutes),
            "异常分段数": np.nan,
            "修正后保留分段数": np.nan,
            "保留（不修正）分段数": np.nan,
        },
        {
            "对象": "交集(BING∩DING)",
            "阈值": "",
            "异常时刻数": len(inter_bd),
            "异常时刻占总时刻比例": ratio(len(inter_bd), total_minutes),
            "异常分段数": np.nan,
            "修正后保留分段数": np.nan,
            "保留（不修正）分段数": np.nan,
        },
        {
            "对象": "交集(BING∩WU)",
            "阈值": "",
            "异常时刻数": len(inter_bw),
            "异常时刻占总时刻比例": ratio(len(inter_bw), total_minutes),
            "异常分段数": np.nan,
            "修正后保留分段数": np.nan,
            "保留（不修正）分段数": np.nan,
        },
        {
            "对象": "交集(DING∩WU)",
            "阈值": "",
            "异常时刻数": len(inter_dw),
            "异常时刻占总时刻比例": ratio(len(inter_dw), total_minutes),
            "异常分段数": np.nan,
            "修正后保留分段数": np.nan,
            "保留（不修正）分段数": np.nan,
        },
    ])

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "station_abnormal_time_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n输出文件：")
    for line in TARGET_LINES:
        print(f"  - segment_decision_{line}.csv")
        print(f"  - abnormal_times_{line}.csv")
    print("  - abnormal_times_union_all.csv")
    print("  - abnormal_times_intersection_all3.csv")
    print("  - abnormal_times_intersection_BING_DING.csv")
    print("  - abnormal_times_intersection_BING_WU.csv")
    print("  - abnormal_times_intersection_DING_WU.csv")
    print(f"  - {summary_path}")

    print("\n汇总：")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()