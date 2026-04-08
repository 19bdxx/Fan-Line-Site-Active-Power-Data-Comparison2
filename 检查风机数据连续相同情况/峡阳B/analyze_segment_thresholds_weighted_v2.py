#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
辅助分析脚本：
1. 保留“重复风机功率之和MW > 0”的可修正分段分析
2. 新增“全部分段”的最终分类分析

分类规则：
A. 当 重复风机功率之和MW > 0
   - 原异常占比 >= 阈值 且 修正后异常占比 >= 阈值 -> 标记为异常分段
   - 原异常占比 >= 阈值 且 修正后异常占比 <  阈值 -> 修正后保留
   - 原异常占比 <  阈值 且 修正后异常占比 >= 阈值 -> 保留（不修正）
   - 原异常占比 <  阈值 且 修正后异常占比 <  阈值 -> 选异常占比更小的版本
       * 修正后更小 -> 修正后保留
       * 否则       -> 保留（不修正）

B. 当 重复风机功率之和MW <= 0
   - 原异常占比 >= 阈值 -> 标记为异常分段
   - 原异常占比 <  阈值 -> 保留（不修正）

输出：
- threshold_scan_all_segments_summary_BING.csv / DING / WU
- threshold_scan_all_segments_scored_BING.csv / DING / WU
- threshold_scan_all_segments_summary_all.csv
- threshold_scan_all_segments_scored_all.csv
"""

import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd


TARGET_LINES = ["BING", "DING", "WU"]
DEFAULT_SEGMENT_BASE = "PROCESS_DATA/step3_segments/freeze_count_segments"
DEFAULT_THRESHOLDS = "0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.19,0.20,0.25,0.30,0.40,0.50"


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


def parse_thresholds(s: str) -> List[float]:
    vals = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(float(x))
    vals = sorted(set(vals))
    return vals


def to_numeric_series(df: pd.DataFrame, col: str, default=np.nan) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def normalize_segment_df(df: pd.DataFrame, line_code: str) -> pd.DataFrame:
    out = df.copy()

    # 必需列
    required = {"分段ID", "持续时长(min)", "重复风机功率之和MW", "原异常占比", "修正后异常占比"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"{line_code} 文件缺少必要列：{missing}")

    out["线路"] = line_code
    out["分段ID"] = out["分段ID"]
    out["持续时长(min)"] = pd.to_numeric(out["持续时长(min)"], errors="coerce").fillna(0).clip(lower=0)
    out["重复风机功率之和MW"] = pd.to_numeric(out["重复风机功率之和MW"], errors="coerce").fillna(0)

    out["原异常占比"] = pd.to_numeric(out["原异常占比"], errors="coerce").fillna(0).clip(lower=0)
    out["修正后异常占比"] = pd.to_numeric(out["修正后异常占比"], errors="coerce").fillna(0).clip(lower=0)

    # 若已有分钟数，优先使用；否则用 占比 * 持续时长 反推
    if "原异常分钟数" in out.columns:
        out["原异常分钟数"] = pd.to_numeric(out["原异常分钟数"], errors="coerce").fillna(0).clip(lower=0)
    else:
        out["原异常分钟数"] = (out["原异常占比"] * out["持续时长(min)"]).round(0)

    if "修正后异常分钟数" in out.columns:
        out["修正后异常分钟数"] = pd.to_numeric(out["修正后异常分钟数"], errors="coerce").fillna(0).clip(lower=0)
    else:
        out["修正后异常分钟数"] = (out["修正后异常占比"] * out["持续时长(min)"]).round(0)

    # 其余列按需保留
    for col in ["开始时间", "结束时间", "冻结风机数", "风机编号列表", "厂商列表", "重复详情"]:
        if col not in out.columns:
            out[col] = None

    return out


def is_bad_segment(ratio: float, abn_minutes: float, threshold: float, min_abn_minutes: int) -> bool:
    if pd.isna(ratio):
        return False
    if ratio < threshold:
        return False
    if abn_minutes < min_abn_minutes:
        return False
    return True


def classify_one_row(row: pd.Series, threshold: float, min_abn_minutes: int) -> Dict[str, object]:
    duration = float(row["持续时长(min)"])
    repeat_power = float(row["重复风机功率之和MW"])
    raw_ratio = float(row["原异常占比"])
    corr_ratio = float(row["修正后异常占比"])
    raw_abn_min = float(row["原异常分钟数"])
    corr_abn_min = float(row["修正后异常分钟数"])

    raw_bad = is_bad_segment(raw_ratio, raw_abn_min, threshold, min_abn_minutes)
    corr_bad = is_bad_segment(corr_ratio, corr_abn_min, threshold, min_abn_minutes)

    if repeat_power > 0:
        group_type = "可修正分段"
        if raw_bad and corr_bad:
            decision = "标记为异常分段"
        elif raw_bad and (not corr_bad):
            decision = "修正后保留"
        elif (not raw_bad) and corr_bad:
            decision = "保留（不修正）"
        else:
            # 两者都不过阈值时，选异常占比更小的版本
            if corr_ratio < raw_ratio:
                decision = "修正后保留"
            else:
                decision = "保留（不修正）"
    else:
        group_type = "重复功率=0分段"
        if raw_bad:
            decision = "标记为异常分段"
        else:
            decision = "保留（不修正）"

    return {
        "线路": row["线路"],
        "分段ID": row["分段ID"],
        "阈值": threshold,
        "分段类型": group_type,
        "持续时长(min)": duration,
        "重复风机功率之和MW": repeat_power,
        "原异常分钟数": raw_abn_min,
        "原异常占比": raw_ratio,
        "修正后异常分钟数": corr_abn_min,
        "修正后异常占比": corr_ratio,
        "原是否过阈值": raw_bad,
        "修正后是否过阈值": corr_bad,
        "原异常占比-修正后异常占比": raw_ratio - corr_ratio,
        "处理方式": decision,
        "开始时间": row.get("开始时间"),
        "结束时间": row.get("结束时间"),
        "冻结风机数": row.get("冻结风机数"),
        "风机编号列表": row.get("风机编号列表"),
        "厂商列表": row.get("厂商列表"),
        "重复详情": row.get("重复详情"),
    }


def summarize_scored_df(scored_df: pd.DataFrame, line_code: str, threshold: float) -> Dict[str, object]:
    total_segments = len(scored_df)
    total_minutes = float(scored_df["持续时长(min)"].sum())

    repairable_mask = scored_df["重复风机功率之和MW"] > 0
    zero_mask = ~repairable_mask

    repairable_segments = int(repairable_mask.sum())
    repairable_minutes = float(scored_df.loc[repairable_mask, "持续时长(min)"].sum())

    zero_segments = int(zero_mask.sum())
    zero_minutes = float(scored_df.loc[zero_mask, "持续时长(min)"].sum())

    def seg_count(label: str) -> int:
        return int((scored_df["处理方式"] == label).sum())

    def minute_sum(label: str) -> float:
        return float(scored_df.loc[scored_df["处理方式"] == label, "持续时长(min)"].sum())

    abnormal_seg = seg_count("标记为异常分段")
    keep_corr_seg = seg_count("修正后保留")
    keep_raw_seg = seg_count("保留（不修正）")

    abnormal_min = minute_sum("标记为异常分段")
    keep_corr_min = minute_sum("修正后保留")
    keep_raw_min = minute_sum("保留（不修正）")

    repairable_abnormal_min = float(
        scored_df.loc[repairable_mask & (scored_df["处理方式"] == "标记为异常分段"), "持续时长(min)"].sum()
    )
    repairable_keep_corr_min = float(
        scored_df.loc[repairable_mask & (scored_df["处理方式"] == "修正后保留"), "持续时长(min)"].sum()
    )
    repairable_keep_raw_min = float(
        scored_df.loc[repairable_mask & (scored_df["处理方式"] == "保留（不修正）"), "持续时长(min)"].sum()
    )

    return {
        "线路": line_code,
        "阈值": threshold,

        "全部分段数": total_segments,
        "全部总分钟数": total_minutes,

        "可修正分段数": repairable_segments,
        "可修正总分钟数": repairable_minutes,
        "重复功率=0分段数": zero_segments,
        "重复功率=0总分钟数": zero_minutes,

        "标记为异常分段数": abnormal_seg,
        "修正后保留分段数": keep_corr_seg,
        "保留（不修正）分段数": keep_raw_seg,

        "异常分钟数": abnormal_min,
        "修正后保留分钟数": keep_corr_min,
        "保留（不修正）分钟数": keep_raw_min,

        "异常分钟占总分钟比例": abnormal_min / total_minutes if total_minutes > 0 else np.nan,
        "修正后保留分钟占总分钟比例": keep_corr_min / total_minutes if total_minutes > 0 else np.nan,
        "保留（不修正）分钟占总分钟比例": keep_raw_min / total_minutes if total_minutes > 0 else np.nan,

        "异常分钟占可修正分钟比例": repairable_abnormal_min / repairable_minutes if repairable_minutes > 0 else np.nan,
        "修正后保留分钟占可修正分钟比例": repairable_keep_corr_min / repairable_minutes if repairable_minutes > 0 else np.nan,
        "保留（不修正）分钟占可修正分钟比例": repairable_keep_raw_min / repairable_minutes if repairable_minutes > 0 else np.nan,
    }


def process_one_line(df: pd.DataFrame, line_code: str, thresholds: List[float], min_abn_minutes: int):
    all_scored = []
    all_summary = []

    for th in thresholds:
        rows = [classify_one_row(row, th, min_abn_minutes) for _, row in df.iterrows()]
        scored_df = pd.DataFrame(rows)
        summary_row = summarize_scored_df(scored_df, line_code, th)
        all_scored.append(scored_df)
        all_summary.append(summary_row)

    scored_all = pd.concat(all_scored, ignore_index=True) if all_scored else pd.DataFrame()
    summary_all = pd.DataFrame(all_summary)
    return scored_all, summary_all


def main():
    parser = argparse.ArgumentParser(description="对全部分段做阈值分析，同时保留可修正分段分析结果")
    parser.add_argument("--segment-base", default=DEFAULT_SEGMENT_BASE, help="分段文件前缀，例如 freeze_count_segments")
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS, help="逗号分隔阈值列表")
    parser.add_argument("--min-abn-minutes", type=int, default=0, help="最小异常分钟数门槛，默认0")
    parser.add_argument("--output-dir", default="PROCESS_DATA/step4_threshold_scan", help="输出目录")
    args = parser.parse_args()

    thresholds = parse_thresholds(args.thresholds)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_scored_parts = []
    all_summary_parts = []

    print("=" * 72)
    print("开始进行全部分段阈值分析")
    print("=" * 72)
    print(f"阈值列表: {thresholds}")
    print(f"最小异常分钟数门槛: {args.min_abn_minutes}")

    for line_code in TARGET_LINES:
        seg_path = f"{args.segment_base}_{line_code}.csv"
        df = read_csv_auto(seg_path)
        df = normalize_segment_df(df, line_code=line_code)

        scored_df, summary_df = process_one_line(
            df=df,
            line_code=line_code,
            thresholds=thresholds,
            min_abn_minutes=args.min_abn_minutes,
        )

        scored_path = out_dir / f"threshold_scan_all_segments_scored_{line_code}.csv"
        summary_path = out_dir / f"threshold_scan_all_segments_summary_{line_code}.csv"

        scored_df.to_csv(scored_path, index=False, encoding="utf-8-sig")
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

        all_scored_parts.append(scored_df)
        all_summary_parts.append(summary_df)

        print(f"  ✅ {line_code}")
        print(f"     - 明细: {scored_path}")
        print(f"     - 汇总: {summary_path}")

    scored_all_df = pd.concat(all_scored_parts, ignore_index=True) if all_scored_parts else pd.DataFrame()
    summary_all_df = pd.concat(all_summary_parts, ignore_index=True) if all_summary_parts else pd.DataFrame()

    scored_all_path = out_dir / "threshold_scan_all_segments_scored_all.csv"
    summary_all_path = out_dir / "threshold_scan_all_segments_summary_all.csv"

    scored_all_df.to_csv(scored_all_path, index=False, encoding="utf-8-sig")
    summary_all_df.to_csv(summary_all_path, index=False, encoding="utf-8-sig")

    print("\n全部线路输出：")
    print(f"  - 明细: {scored_all_path}")
    print(f"  - 汇总: {summary_all_path}")


if __name__ == "__main__":
    main()