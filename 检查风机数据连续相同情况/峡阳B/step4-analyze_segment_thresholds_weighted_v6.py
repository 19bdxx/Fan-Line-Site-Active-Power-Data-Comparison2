#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
辅助分析脚本（重构版 v6）：
将输出拆成三块，分别回答三个问题：
1. 三类分段在修正前的原始统计特征是什么？
2. 对于“重复功率>0分段”，修正到底起了什么作用（8分类）？
3. 最终全量决策下，异常 / 修正后保留 / 保留（不修正）各占多少？

本版重点更新：
- 凡是涉及“分钟数”的地方，都同时给出“覆盖分钟数 + 真实异常分钟数”双口径。
- 其中：
  * 覆盖分钟数：该类分段的持续时长直接相加（整段口径）
  * 真实异常分钟数：仅累加该类分段内部真正异常的分钟数（逐分钟口径）

输出：
- threshold_scan_raw_profile_<LINE>.csv
- threshold_scan_repair_effect_<LINE>.csv
- threshold_scan_final_decision_<LINE>.csv
- threshold_scan_scored_<LINE>.csv
- 以及对应的 *_all.csv
"""

import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

TARGET_LINES = ["BING", "DING", "WU"]
DEFAULT_SEGMENT_BASE = "freeze_count_segments"
DEFAULT_THRESHOLDS = "0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.19,0.20,0.25,0.30,0.40,0.50"
DEFAULT_RATIO_EPS = 1e-9

CLASS_1 = "重复功率>0分段"
CLASS_2 = "重复功率=0分段，且重复风机数=0"
CLASS_3 = "重复功率=0分段，且重复风机数>0"

CASE_1 = "情况1：修正前正常，修正后异常，保留（不修正）"
CASE_2 = "情况2：修正前异常，修正后正常，修正后保留"
CASE_3 = "情况3：修正前正常，修正后正常，修正后异常占比减小，修正后保留"
CASE_4 = "情况4：修正前正常，修正后正常，修正后异常占比不变，保留（不修正）"
CASE_5 = "情况5：修正前正常，修正后正常，修正后异常占比增大，保留（不修正）"
CASE_6 = "情况6：修正前异常，修正后异常，异常占比减小，标记为异常分段"
CASE_7 = "情况7：修正前异常，修正后异常，异常占比不变，标记为异常分段"
CASE_8 = "情况8：修正前异常，修正后异常，异常占比增大，标记为异常分段"

DEC_ABN = "标记为异常分段"
DEC_KEEP_CORR = "修正后保留"
DEC_KEEP_RAW = "保留（不修正）"

CASE_TO_DECISION = {
    CASE_1: DEC_KEEP_RAW,
    CASE_2: DEC_KEEP_CORR,
    CASE_3: DEC_KEEP_CORR,
    CASE_4: DEC_KEEP_RAW,
    CASE_5: DEC_KEEP_RAW,
    CASE_6: DEC_ABN,
    CASE_7: DEC_ABN,
    CASE_8: DEC_ABN,
}

CASE_ORDER = [CASE_1, CASE_2, CASE_3, CASE_4, CASE_5, CASE_6, CASE_7, CASE_8]
FINAL_ORDER = [DEC_ABN, DEC_KEEP_CORR, DEC_KEEP_RAW]
CLASS_ORDER = [CLASS_1, CLASS_2, CLASS_3]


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
        if x:
            vals.append(float(x))
    return sorted(set(vals))


def resolve_segment_path(base: str, line_code: str) -> Path:
    """兼容 freeze_count_segments_BING.csv 与 freeze_count_segments_BING_v4.csv 两种命名。"""
    p1 = Path(f"{base}_{line_code}.csv")
    p2 = Path(f"{base}_{line_code}_v4.csv")
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    raise FileNotFoundError(f"未找到 {line_code} 分段文件：{p1} 或 {p2}")


def normalize_segment_df(df: pd.DataFrame, line_code: str) -> pd.DataFrame:
    out = df.copy()
    required = {"分段ID", "持续时长(min)", "重复风机功率之和MW", "原异常占比", "修正后异常占比"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"{line_code} 文件缺少必要列：{missing}")

    out["线路"] = line_code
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

    if "重复风机数" in out.columns:
        out["重复风机数"] = pd.to_numeric(out["重复风机数"], errors="coerce").fillna(0).clip(lower=0)
    elif "冻结风机数" in out.columns:
        out["重复风机数"] = pd.to_numeric(out["冻结风机数"], errors="coerce").fillna(0).clip(lower=0)
    else:
        out["重复风机数"] = 0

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


def classify_segment_group(row: pd.Series) -> str:
    repeat_power = float(row["重复风机功率之和MW"])
    repeat_fan_count = float(row["重复风机数"])
    if repeat_power > 0:
        return CLASS_1
    if repeat_fan_count <= 0:
        return CLASS_2
    return CLASS_3


def compare_ratio_direction(raw_ratio: float, corr_ratio: float, ratio_eps: float) -> str:
    diff = corr_ratio - raw_ratio
    if diff < -ratio_eps:
        return "减小"
    if diff > ratio_eps:
        return "增大"
    return "不变"


def classify_repair_case(row: pd.Series, threshold: float, min_abn_minutes: int, ratio_eps: float) -> Optional[str]:
    if classify_segment_group(row) != CLASS_1:
        return None

    raw_ratio = float(row["原异常占比"])
    corr_ratio = float(row["修正后异常占比"])
    raw_abn_min = float(row["原异常分钟数"])
    corr_abn_min = float(row["修正后异常分钟数"])

    raw_bad = is_bad_segment(raw_ratio, raw_abn_min, threshold, min_abn_minutes)
    corr_bad = is_bad_segment(corr_ratio, corr_abn_min, threshold, min_abn_minutes)
    direction = compare_ratio_direction(raw_ratio, corr_ratio, ratio_eps)

    if (not raw_bad) and corr_bad:
        return CASE_1
    if raw_bad and (not corr_bad):
        return CASE_2
    if (not raw_bad) and (not corr_bad):
        if direction == "减小":
            return CASE_3
        if direction == "不变":
            return CASE_4
        return CASE_5
    if direction == "减小":
        return CASE_6
    if direction == "不变":
        return CASE_7
    return CASE_8


def classify_final_decision(row: pd.Series, threshold: float, min_abn_minutes: int, ratio_eps: float) -> str:
    group_type = classify_segment_group(row)
    raw_ratio = float(row["原异常占比"])
    corr_ratio = float(row["修正后异常占比"])
    raw_abn_min = float(row["原异常分钟数"])
    corr_abn_min = float(row["修正后异常分钟数"])

    raw_bad = is_bad_segment(raw_ratio, raw_abn_min, threshold, min_abn_minutes)
    corr_bad = is_bad_segment(corr_ratio, corr_abn_min, threshold, min_abn_minutes)

    if group_type == CLASS_1:
        if raw_bad and corr_bad:
            return DEC_ABN
        if raw_bad and (not corr_bad):
            return DEC_KEEP_CORR
        if (not raw_bad) and corr_bad:
            return DEC_KEEP_RAW
        direction = compare_ratio_direction(raw_ratio, corr_ratio, ratio_eps)
        return DEC_KEEP_CORR if direction == "减小" else DEC_KEEP_RAW

    return DEC_ABN if raw_bad else DEC_KEEP_RAW


def build_scored_df(df: pd.DataFrame, line_code: str, threshold: float, min_abn_minutes: int, ratio_eps: float) -> pd.DataFrame:
    out = df.copy()
    out["线路"] = line_code
    out["阈值"] = threshold
    out["分段类别"] = out.apply(classify_segment_group, axis=1)
    out["原是否异常分段"] = out.apply(
        lambda r: is_bad_segment(float(r["原异常占比"]), float(r["原异常分钟数"]), threshold, min_abn_minutes),
        axis=1,
    )
    out["修正后是否异常分段"] = out.apply(
        lambda r: is_bad_segment(float(r["修正后异常占比"]), float(r["修正后异常分钟数"]), threshold, min_abn_minutes),
        axis=1,
    )
    out["异常占比变化方向"] = out.apply(
        lambda r: compare_ratio_direction(float(r["原异常占比"]), float(r["修正后异常占比"]), ratio_eps),
        axis=1,
    )
    out["修正作用情况"] = out.apply(lambda r: classify_repair_case(r, threshold, min_abn_minutes, ratio_eps), axis=1)
    out["最终处理方式"] = out.apply(lambda r: classify_final_decision(r, threshold, min_abn_minutes, ratio_eps), axis=1)
    out["原异常占比-修正后异常占比"] = out["原异常占比"] - out["修正后异常占比"]
    return out


def _safe_ratio(n: float, d: float) -> float:
    return float(n / d) if d > 0 else np.nan


def summarize_raw_profile(scored_df: pd.DataFrame, line_code: str, threshold: float) -> pd.DataFrame:
    rows = []
    for class_name in CLASS_ORDER:
        sub = scored_df[scored_df["分段类别"] == class_name].copy()
        seg_cnt = int(len(sub))
        abn_seg_cnt = int(sub["原是否异常分段"].sum())

        cover_min = float(sub["持续时长(min)"].sum())
        abn_seg_cover_min = float(sub.loc[sub["原是否异常分段"], "持续时长(min)"].sum())
        raw_true_abn_min = float(sub["原异常分钟数"].sum())

        rows.append({
            "线路": line_code,
            "阈值": threshold,
            "分段类别": class_name,
            "分段数": seg_cnt,
            "异常分段数": abn_seg_cnt,
            "异常分段占比": _safe_ratio(abn_seg_cnt, seg_cnt),
            "覆盖分钟数": cover_min,
            "异常分段覆盖分钟数": abn_seg_cover_min,
            "异常分段覆盖分钟占比": _safe_ratio(abn_seg_cover_min, cover_min),
            "原真实异常分钟数": raw_true_abn_min,
            "原真实异常分钟占覆盖分钟比例": _safe_ratio(raw_true_abn_min, cover_min),
        })
    return pd.DataFrame(rows)


def summarize_repair_effect(scored_df: pd.DataFrame, line_code: str, threshold: float) -> pd.DataFrame:
    sub = scored_df[scored_df["分段类别"] == CLASS_1].copy()
    total_seg = int(len(sub))
    total_cover_min = float(sub["持续时长(min)"].sum())
    total_raw_true_abn_min = float(sub["原异常分钟数"].sum())
    total_corr_true_abn_min = float(sub["修正后异常分钟数"].sum())

    rows = []
    for case_name in CASE_ORDER:
        case_df = sub[sub["修正作用情况"] == case_name].copy()
        seg_cnt = int(len(case_df))
        cover_min = float(case_df["持续时长(min)"].sum())
        raw_true_abn_min = float(case_df["原异常分钟数"].sum())
        corr_true_abn_min = float(case_df["修正后异常分钟数"].sum())
        rows.append({
            "线路": line_code,
            "阈值": threshold,
            "修正作用情况": case_name,
            "对应最终处理方式": CASE_TO_DECISION[case_name],
            "分段数": seg_cnt,
            "分段占比": _safe_ratio(seg_cnt, total_seg),
            "覆盖分钟数": cover_min,
            "覆盖分钟占比": _safe_ratio(cover_min, total_cover_min),
            "原真实异常分钟数": raw_true_abn_min,
            "原真实异常分钟占本类覆盖分钟比例": _safe_ratio(raw_true_abn_min, cover_min),
            "修正后真实异常分钟数": corr_true_abn_min,
            "修正后真实异常分钟占本类覆盖分钟比例": _safe_ratio(corr_true_abn_min, cover_min),
            "真实异常分钟变化量(修正后-修正前)": corr_true_abn_min - raw_true_abn_min,
            "重复功率>0总分段数": total_seg,
            "重复功率>0总覆盖分钟数": total_cover_min,
            "重复功率>0总原真实异常分钟数": total_raw_true_abn_min,
            "重复功率>0总修正后真实异常分钟数": total_corr_true_abn_min,
        })
    return pd.DataFrame(rows)


def summarize_final_decision(scored_df: pd.DataFrame, line_code: str, threshold: float) -> pd.DataFrame:
    total_seg = int(len(scored_df))
    total_cover_min = float(scored_df["持续时长(min)"].sum())
    total_raw_true_abn_min = float(scored_df["原异常分钟数"].sum())
    total_corr_true_abn_min = float(scored_df["修正后异常分钟数"].sum())

    rows = []
    for dec_name in FINAL_ORDER:
        dec_df = scored_df[scored_df["最终处理方式"] == dec_name].copy()
        seg_cnt = int(len(dec_df))
        cover_min = float(dec_df["持续时长(min)"].sum())
        raw_true_abn_min = float(dec_df["原异常分钟数"].sum())
        corr_true_abn_min = float(dec_df["修正后异常分钟数"].sum())
        rows.append({
            "线路": line_code,
            "阈值": threshold,
            "最终处理方式": dec_name,
            "分段数": seg_cnt,
            "分段占比": _safe_ratio(seg_cnt, total_seg),
            "覆盖分钟数": cover_min,
            "覆盖分钟占比": _safe_ratio(cover_min, total_cover_min),
            "原真实异常分钟数": raw_true_abn_min,
            "原真实异常分钟占本类覆盖分钟比例": _safe_ratio(raw_true_abn_min, cover_min),
            "修正后真实异常分钟数": corr_true_abn_min,
            "修正后真实异常分钟占本类覆盖分钟比例": _safe_ratio(corr_true_abn_min, cover_min),
            "真实异常分钟变化量(修正后-修正前)": corr_true_abn_min - raw_true_abn_min,
            "总分段数": total_seg,
            "总覆盖分钟数": total_cover_min,
            "总原真实异常分钟数": total_raw_true_abn_min,
            "总修正后真实异常分钟数": total_corr_true_abn_min,
        })
    return pd.DataFrame(rows)


def process_one_line(df: pd.DataFrame, line_code: str, thresholds: List[float], min_abn_minutes: int, ratio_eps: float):
    scored_parts = []
    raw_parts = []
    repair_parts = []
    final_parts = []

    for th in thresholds:
        scored_df = build_scored_df(df, line_code, th, min_abn_minutes, ratio_eps)
        scored_parts.append(scored_df)
        raw_parts.append(summarize_raw_profile(scored_df, line_code, th))
        repair_parts.append(summarize_repair_effect(scored_df, line_code, th))
        final_parts.append(summarize_final_decision(scored_df, line_code, th))

    return (
        pd.concat(scored_parts, ignore_index=True) if scored_parts else pd.DataFrame(),
        pd.concat(raw_parts, ignore_index=True) if raw_parts else pd.DataFrame(),
        pd.concat(repair_parts, ignore_index=True) if repair_parts else pd.DataFrame(),
        pd.concat(final_parts, ignore_index=True) if final_parts else pd.DataFrame(),
    )


def main():
    parser = argparse.ArgumentParser(description="按三块结构输出阈值分析结果：原始特征 / 修正作用(8类) / 最终决策（双口径分钟数）")
    parser.add_argument("--segment-base", default=DEFAULT_SEGMENT_BASE, help="分段文件前缀，例如 freeze_count_segments")
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS, help="逗号分隔阈值列表")
    parser.add_argument("--min-abn-minutes", type=int, default=0, help="最小异常分钟数门槛，默认0")
    parser.add_argument("--ratio-eps", type=float, default=DEFAULT_RATIO_EPS, help="判断异常占比“不变”的容差，默认1e-9")
    parser.add_argument("--output-dir", default=".", help="输出目录")
    args = parser.parse_args()

    thresholds = parse_thresholds(args.thresholds)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_scored_parts = []
    all_raw_parts = []
    all_repair_parts = []
    all_final_parts = []

    print("=" * 72)
    print("开始进行阈值分析（按三块结构输出，修正作用8分类，双口径分钟数）")
    print("=" * 72)
    print(f"阈值列表: {thresholds}")
    print(f"最小异常分钟数门槛: {args.min_abn_minutes}")
    print(f"异常占比不变容差: {args.ratio_eps}")

    for line_code in TARGET_LINES:
        seg_path = resolve_segment_path(args.segment_base, line_code)
        df = read_csv_auto(str(seg_path))
        df = normalize_segment_df(df, line_code)

        scored_df, raw_df, repair_df, final_df = process_one_line(
            df=df,
            line_code=line_code,
            thresholds=thresholds,
            min_abn_minutes=args.min_abn_minutes,
            ratio_eps=args.ratio_eps,
        )

        scored_path = out_dir / f"threshold_scan_scored_{line_code}.csv"
        raw_path = out_dir / f"threshold_scan_raw_profile_{line_code}.csv"
        repair_path = out_dir / f"threshold_scan_repair_effect_{line_code}.csv"
        final_path = out_dir / f"threshold_scan_final_decision_{line_code}.csv"

        scored_df.to_csv(scored_path, index=False, encoding="utf-8-sig")
        raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")
        repair_df.to_csv(repair_path, index=False, encoding="utf-8-sig")
        final_df.to_csv(final_path, index=False, encoding="utf-8-sig")

        all_scored_parts.append(scored_df)
        all_raw_parts.append(raw_df)
        all_repair_parts.append(repair_df)
        all_final_parts.append(final_df)

        print(f"  ✅ {line_code}")
        print(f"     - 明细: {scored_path.name}")
        print(f"     - 原始特征: {raw_path.name}")
        print(f"     - 修正作用: {repair_path.name}")
        print(f"     - 最终决策: {final_path.name}")

    scored_all_df = pd.concat(all_scored_parts, ignore_index=True) if all_scored_parts else pd.DataFrame()
    raw_all_df = pd.concat(all_raw_parts, ignore_index=True) if all_raw_parts else pd.DataFrame()
    repair_all_df = pd.concat(all_repair_parts, ignore_index=True) if all_repair_parts else pd.DataFrame()
    final_all_df = pd.concat(all_final_parts, ignore_index=True) if all_final_parts else pd.DataFrame()

    scored_all_path = out_dir / "threshold_scan_scored_all.csv"
    raw_all_path = out_dir / "threshold_scan_raw_profile_all.csv"
    repair_all_path = out_dir / "threshold_scan_repair_effect_all.csv"
    final_all_path = out_dir / "threshold_scan_final_decision_all.csv"

    scored_all_df.to_csv(scored_all_path, index=False, encoding="utf-8-sig")
    raw_all_df.to_csv(raw_all_path, index=False, encoding="utf-8-sig")
    repair_all_df.to_csv(repair_all_path, index=False, encoding="utf-8-sig")
    final_all_df.to_csv(final_all_path, index=False, encoding="utf-8-sig")

    print("\n全部线路输出：")
    print(f"  - 明细: {scored_all_path}")
    print(f"  - 原始特征: {raw_all_path}")
    print(f"  - 修正作用: {repair_all_path}")
    print(f"  - 最终决策: {final_all_path}")


if __name__ == "__main__":
    main()
