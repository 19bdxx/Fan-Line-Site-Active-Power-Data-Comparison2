#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


# =========================
# 1. 参数区
# =========================
xlsx_path = r"C:\Users\29949\Desktop\#7-3检查风机数据连续相同情况\峡阳B\RAW_DATA\#7-1峡阳B_20240315-20241224_with_sum.xlsx"   # 改成你的主数据文件路径
abnormal_xlsx_path = r"C:\Users\29949\Desktop\#7-3检查风机数据连续相同情况\峡阳B\RAW_DATA\联合重复值检测结果.xlsx"  # 改成异常段文件路径

output_dir = "低功率分箱分析结果_已剔除异常段"

power_min = 0.0
power_max = 310.0
bin_width = 0.1

# 是否显示图片窗口；只想保存图片可改成 False
show_plots = True

# 是否额外剔除近零停机点（默认不剔除）
remove_shutdown_near_zero = False
shutdown_abs_threshold = 0.1

sheet_configs = [
    {
        "sheet_name": "BING",
        "time_col": "timestamp",
        "ct_col": "ACTIVE_POWER_BING",
        "power_col": "BING_ACTIVE_POWER_SUM_S2",
        "loss_col": "BING损耗",
        "line_name": "BING",
    },
    {
        "sheet_name": "DING",
        "time_col": "timestamp",
        "ct_col": "ACTIVE_POWER_DING",
        "power_col": "DING_ACTIVE_POWER_SUM_S2",
        "loss_col": "DING损耗",
        "line_name": "DING",
    },
    {
        "sheet_name": "WU",
        "time_col": "timestamp",
        "ct_col": "ACTIVE_POWER_WU",
        "power_col": "WU_ACTIVE_POWER_SUM_S2",
        "loss_col": "WU损耗",
        "line_name": "WU",
    },
]


# =========================
# 2. 中文字体
# =========================
def set_chinese_font() -> None:
    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
    ]
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}

    for font_name in candidate_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            print(f"已设置中文字体: {font_name}")
            return

    plt.rcParams["axes.unicode_minus"] = False
    print("未找到常用中文字体，中文可能显示异常。")


# =========================
# 3. 工具函数
# =========================
def normalize_ts(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def get_line_by_fan_num(fan_num) -> str:
    if pd.isna(fan_num):
        return "未知"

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


def build_exclude_mask(ts_series: pd.Series, segs: pd.DataFrame) -> np.ndarray:
    """
    给定时间序列和异常时间段，返回是否落入异常段的布尔 mask。
    匹配规则：开始时间 <= timestamp <= 结束时间
    """
    mask = np.zeros(len(ts_series), dtype=bool)

    if segs is None or len(segs) == 0:
        return mask

    t_int = normalize_ts(ts_series).values.astype("datetime64[ns]").astype("int64")

    for _, row in segs.iterrows():
        s = pd.to_datetime(row["开始时间"]).to_datetime64().astype("datetime64[ns]").astype("int64")
        e = pd.to_datetime(row["结束时间"]).to_datetime64().astype("datetime64[ns]").astype("int64")
        mask |= (t_int >= s) & (t_int <= e)

    return mask


def find_sheet_name(xlsx_path: str, target_name: str) -> str:
    xls = pd.ExcelFile(xlsx_path)
    actual_sheets = xls.sheet_names
    print("当前Excel中的工作表:", actual_sheets)

    if target_name in actual_sheets:
        return target_name

    stripped_map = {s.strip(): s for s in actual_sheets}
    if target_name.strip() in stripped_map:
        return stripped_map[target_name.strip()]

    lower_map = {s.strip().lower(): s for s in actual_sheets}
    if target_name.strip().lower() in lower_map:
        return lower_map[target_name.strip().lower()]

    raise ValueError(f"未找到工作表: {target_name}，实际工作表为: {actual_sheets}")


def load_anomaly_segments(abnormal_xlsx_path: str) -> pd.DataFrame:
    if not os.path.exists(abnormal_xlsx_path):
        raise FileNotFoundError(f"未找到异常段文件：{abnormal_xlsx_path}")

    xls = pd.ExcelFile(abnormal_xlsx_path)
    sheet_names = xls.sheet_names
    print("异常段文件工作表:", sheet_names)

    parts = []
    required_cols = {"开始时间", "结束时间", "风机编号"}

    for sheet in sheet_names:
        tmp = pd.read_excel(abnormal_xlsx_path, sheet_name=sheet)
        if required_cols.issubset(set(tmp.columns)):
            part = tmp[["开始时间", "结束时间", "风机编号"]].copy()
            parts.append(part)

    if not parts:
        raise ValueError(
            f"异常段文件中未找到必要列 {required_cols}，请检查：{abnormal_xlsx_path}"
        )

    anom_df = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
    anom_df["开始时间"] = pd.to_datetime(anom_df["开始时间"], errors="coerce")
    anom_df["结束时间"] = pd.to_datetime(anom_df["结束时间"], errors="coerce")
    anom_df = anom_df.dropna(subset=["开始时间", "结束时间", "风机编号"]).copy()

    anom_df["line"] = anom_df["风机编号"].apply(get_line_by_fan_num)
    anom_df = anom_df[anom_df["line"].isin(["BING", "DING", "WU"])].copy()

    print(f"异常段总数: {len(anom_df)}")
    print(anom_df["line"].value_counts(dropna=False).to_string())

    return anom_df[["开始时间", "结束时间", "风机编号", "line"]].copy()


# =========================
# 4. 单个工作表分析
# =========================
def analyze_one_sheet(
    xlsx_path: str,
    config: dict,
    anom_df: pd.DataFrame,
    power_min: float = 0.0,
    power_max: float = 310.0,
    bin_width: float = 0.1,
    remove_shutdown_near_zero: bool = False,
    shutdown_abs_threshold: float = 0.1,
):
    target_sheet_name = config["sheet_name"]
    time_col = config["time_col"]
    ct_col = config["ct_col"]
    power_col = config["power_col"]
    loss_col = config["loss_col"]
    line_name = config["line_name"]

    actual_sheet_name = find_sheet_name(xlsx_path, target_sheet_name)
    print(f"\n开始分析工作表: {actual_sheet_name}")

    df = pd.read_excel(xlsx_path, sheet_name=actual_sheet_name)
    df = df[[time_col, ct_col, power_col, loss_col]].copy()

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df[ct_col] = pd.to_numeric(df[ct_col], errors="coerce")
    df[power_col] = pd.to_numeric(df[power_col], errors="coerce")
    df[loss_col] = pd.to_numeric(df[loss_col], errors="coerce")

    before_clean = len(df)
    df = df.dropna(subset=[time_col, power_col, loss_col]).copy()
    print(f"{line_name} 原始样本数: {before_clean}")
    print(f"{line_name} 去空值后样本数: {len(df)}")

    segs = (
        anom_df.loc[anom_df["line"] == line_name, ["开始时间", "结束时间"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    exclude_mask = build_exclude_mask(df[time_col], segs)
    removed_by_anomaly = int(exclude_mask.sum())
    df["是否异常段"] = exclude_mask
    df = df[~df["是否异常段"]].copy()

    print(f"{line_name} 异常段数量: {len(segs)}")
    print(f"{line_name} 因异常段剔除样本数: {removed_by_anomaly}")
    print(f"{line_name} 剔除异常段后样本数: {len(df)}")

    if remove_shutdown_near_zero:
        shutdown_mask = (
            (df[ct_col].abs() < shutdown_abs_threshold) &
            (df[power_col].abs() < shutdown_abs_threshold)
        )
        removed_by_shutdown = int(shutdown_mask.sum())
        df = df[~shutdown_mask].copy()
        print(f"{line_name} 因近零停机剔除样本数: {removed_by_shutdown}")
        print(f"{line_name} 剔除近零停机后样本数: {len(df)}")

    df_sub = df[(df[power_col] >= power_min) & (df[power_col] < power_max)].copy()
    print(f"{line_name} 在 {power_min}~{power_max} 区间样本数: {len(df_sub)}")

    if len(df_sub) == 0:
        detail_cols = ["时间", "CT功率", "风机汇总功率", "损耗", "功率分箱", "箱左边界", "箱右边界", "分箱中点", "线路", "损耗率"]
        stats_cols = [
            "功率分箱", "样本数", "损耗均值", "损耗中位数", "损耗标准差", "损耗最小值", "损耗最大值",
            "损耗P5", "损耗P25", "损耗P75", "损耗P95",
            "损耗率均值", "损耗率中位数", "损耗率标准差", "损耗率最小值", "损耗率最大值",
            "损耗率P5", "损耗率P25", "损耗率P75", "损耗率P95",
            "箱左边界", "箱右边界", "分箱中点", "损耗IQR", "损耗率IQR", "线路"
        ]
        return pd.DataFrame(columns=detail_cols), pd.DataFrame(columns=stats_cols)

    bins = np.arange(power_min, power_max + bin_width, bin_width)
    df_sub["功率分箱"] = pd.cut(
        df_sub[power_col],
        bins=bins,
        right=False,
        include_lowest=True
    )

    df_sub["箱左边界"] = df_sub["功率分箱"].map(
        lambda x: float(x.left) if pd.notna(x) else np.nan
    ).astype(float)

    df_sub["箱右边界"] = df_sub["功率分箱"].map(
        lambda x: float(x.right) if pd.notna(x) else np.nan
    ).astype(float)

    df_sub["分箱中点"] = (df_sub["箱左边界"] + bin_width / 2).astype(float)
    df_sub["线路"] = line_name

    eps = 1e-6
    df_sub["损耗率"] = df_sub[loss_col] / np.maximum(df_sub[power_col], eps)

    stats_loss = df_sub.groupby("功率分箱", observed=False)[loss_col].agg(
        样本数="count",
        损耗均值="mean",
        损耗中位数="median",
        损耗标准差="std",
        损耗最小值="min",
        损耗最大值="max"
    ).reset_index()

    q_loss = df_sub.groupby("功率分箱", observed=False)[loss_col].quantile([0.05, 0.25, 0.75, 0.95]).unstack()
    q_loss.columns = ["损耗P5", "损耗P25", "损耗P75", "损耗P95"]
    q_loss = q_loss.reset_index()

    stats_ratio = df_sub.groupby("功率分箱", observed=False)["损耗率"].agg(
        损耗率均值="mean",
        损耗率中位数="median",
        损耗率标准差="std",
        损耗率最小值="min",
        损耗率最大值="max"
    ).reset_index()

    q_ratio = df_sub.groupby("功率分箱", observed=False)["损耗率"].quantile([0.05, 0.25, 0.75, 0.95]).unstack()
    q_ratio.columns = ["损耗率P5", "损耗率P25", "损耗率P75", "损耗率P95"]
    q_ratio = q_ratio.reset_index()

    stats = stats_loss.merge(q_loss, on="功率分箱", how="left")
    stats = stats.merge(stats_ratio, on="功率分箱", how="left")
    stats = stats.merge(q_ratio, on="功率分箱", how="left")

    stats["箱左边界"] = stats["功率分箱"].map(
        lambda x: float(x.left) if pd.notna(x) else np.nan
    ).astype(float)

    stats["箱右边界"] = stats["功率分箱"].map(
        lambda x: float(x.right) if pd.notna(x) else np.nan
    ).astype(float)

    stats["分箱中点"] = (stats["箱左边界"] + bin_width / 2).astype(float)
    stats["损耗IQR"] = stats["损耗P75"] - stats["损耗P25"]
    stats["损耗率IQR"] = stats["损耗率P75"] - stats["损耗率P25"]
    stats["线路"] = line_name

    stats = stats.sort_values("箱左边界").reset_index(drop=True)

    df_sub = df_sub.rename(columns={
        time_col: "时间",
        ct_col: "CT功率",
        power_col: "风机汇总功率",
        loss_col: "损耗"
    })

    detail_keep_cols = [
        "时间", "CT功率", "风机汇总功率", "损耗",
        "功率分箱", "箱左边界", "箱右边界", "分箱中点", "线路", "损耗率"
    ]
    df_sub = df_sub[detail_keep_cols].copy()

    return df_sub, stats


# =========================
# 5. 作图函数
# =========================
def save_and_show(fig_path: str) -> None:
    print(f"已保存图片: {fig_path}")
    if show_plots:
        plt.show()
    plt.close()


def plot_all(all_stats_df: pd.DataFrame, output_dir: str) -> None:
    if len(all_stats_df) == 0:
        print("合并统计为空，跳过画图。")
        return

    lines = ["BING", "DING", "WU"]

    plt.figure(figsize=(14, 6))
    for line_name in lines:
        tmp = all_stats_df[all_stats_df["线路"] == line_name].copy()
        if len(tmp) > 0:
            plt.plot(tmp["分箱中点"], tmp["损耗中位数"], label=f"{line_name} 损耗中位数")
    plt.xlabel("风机汇总功率分箱中点")
    plt.ylabel("损耗中位数")
    plt.title("0~310区间按0.1分箱：三条线路损耗中位数对比（已剔除异常段）")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path_1 = os.path.join(output_dir, "三条线路_损耗中位数对比_已剔除异常段.png")
    plt.savefig(fig_path_1, dpi=200, bbox_inches="tight")
    save_and_show(fig_path_1)

    plt.figure(figsize=(14, 6))
    for line_name in lines:
        tmp = all_stats_df[all_stats_df["线路"] == line_name].copy()
        if len(tmp) > 0:
            plt.plot(tmp["分箱中点"], tmp["损耗率中位数"], label=f"{line_name} 损耗率中位数")
    plt.xlabel("风机汇总功率分箱中点")
    plt.ylabel("损耗率中位数")
    plt.title("0~310区间按0.1分箱：三条线路损耗率中位数对比（已剔除异常段）")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path_2 = os.path.join(output_dir, "三条线路_损耗率中位数对比_已剔除异常段.png")
    plt.savefig(fig_path_2, dpi=200, bbox_inches="tight")
    save_and_show(fig_path_2)

    plt.figure(figsize=(14, 6))
    for line_name in lines:
        tmp = all_stats_df[all_stats_df["线路"] == line_name].copy()
        if len(tmp) > 0:
            plt.plot(tmp["分箱中点"], tmp["样本数"], label=f"{line_name} 样本数")
    plt.xlabel("风机汇总功率分箱中点")
    plt.ylabel("样本数")
    plt.title("0~310区间按0.1分箱：三条线路样本数对比（已剔除异常段）")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path_3 = os.path.join(output_dir, "三条线路_样本数对比_已剔除异常段.png")
    plt.savefig(fig_path_3, dpi=200, bbox_inches="tight")
    save_and_show(fig_path_3)


# =========================
# 6. 主程序
# =========================
def main() -> None:
    set_chinese_font()
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("开始读取异常段文件，并按线路剔除异常段后做低功率分箱分析")
    print("=" * 80)

    anom_df = load_anomaly_segments(abnormal_xlsx_path)

    all_details = []
    all_stats = []

    for config in sheet_configs:
        detail_df, stats_df = analyze_one_sheet(
            xlsx_path=xlsx_path,
            config=config,
            anom_df=anom_df,
            power_min=power_min,
            power_max=power_max,
            bin_width=bin_width,
            remove_shutdown_near_zero=remove_shutdown_near_zero,
            shutdown_abs_threshold=shutdown_abs_threshold,
        )

        line_name = config["line_name"]

        detail_path = os.path.join(output_dir, f"{line_name}_0到310按0.1分箱_明细_已剔除异常段.csv")
        stats_path = os.path.join(output_dir, f"{line_name}_0到310按0.1分箱_统计_已剔除异常段.csv")

        detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
        stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

        print(f"已输出: {detail_path}")
        print(f"已输出: {stats_path}")

        all_details.append(detail_df)
        all_stats.append(stats_df)

    all_details_df = pd.concat(all_details, ignore_index=True) if all_details else pd.DataFrame()
    all_stats_df = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()

    all_details_path = os.path.join(output_dir, "三条线路_0到310按0.1分箱_合并明细_已剔除异常段.csv")
    all_stats_path = os.path.join(output_dir, "三条线路_0到310按0.1分箱_合并统计_已剔除异常段.csv")

    all_details_df.to_csv(all_details_path, index=False, encoding="utf-8-sig")
    all_stats_df.to_csv(all_stats_path, index=False, encoding="utf-8-sig")

    print(f"\n已输出合并明细: {all_details_path}")
    print(f"已输出合并统计: {all_stats_path}")

    plot_all(all_stats_df, output_dir)

    print("\n全部完成。")


if __name__ == "__main__":
    main()
