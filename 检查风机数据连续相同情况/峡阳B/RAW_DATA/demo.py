import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# =========================
# 中文字体设置
# =========================
def set_chinese_font():
    """
    尽量自动选择系统里可用的中文字体
    Windows 常见：Microsoft YaHei / SimHei
    """
    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS"
    ]

    available_fonts = {f.name for f in font_manager.fontManager.ttflist}

    for font_name in candidate_fonts:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            print(f"已设置中文字体: {font_name}")
            return

    # 如果没找到，就给出提示
    plt.rcParams["axes.unicode_minus"] = False
    print("未找到常用中文字体，图片中的中文可能无法正常显示。")

set_chinese_font()
# =========================
# 1. 参数区
# =========================
xlsx_path = r"C:\Users\29949\Desktop\#7-3检查风机数据连续相同情况\峡阳B\RAW_DATA\#7-1峡阳B_20240315-20241224_with_sum.xlsx"   # 改成你的xlsx文件路径
output_dir = "低功率分箱分析结果"
os.makedirs(output_dir, exist_ok=True)

power_min = 0.0
power_max = 310.0
bin_width = 0.1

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


def find_sheet_name(xlsx_path, target_name):
    """
    更稳妥地匹配工作表名：
    1) 完全匹配
    2) 忽略首尾空格
    3) 忽略大小写 + 首尾空格
    """
    xls = pd.ExcelFile(xlsx_path)
    actual_sheets = xls.sheet_names
    print("当前Excel中的工作表:", actual_sheets)

    # 完全匹配
    if target_name in actual_sheets:
        return target_name

    # 去空格匹配
    stripped_map = {s.strip(): s for s in actual_sheets}
    if target_name.strip() in stripped_map:
        return stripped_map[target_name.strip()]

    # 忽略大小写匹配
    lower_map = {s.strip().lower(): s for s in actual_sheets}
    if target_name.strip().lower() in lower_map:
        return lower_map[target_name.strip().lower()]

    raise ValueError(f"未找到工作表: {target_name}，实际工作表为: {actual_sheets}")


def analyze_one_sheet(xlsx_path, config, power_min=0.0, power_max=310.0, bin_width=0.1):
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

    # 数据类型处理
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df[ct_col] = pd.to_numeric(df[ct_col], errors="coerce")
    df[power_col] = pd.to_numeric(df[power_col], errors="coerce")
    df[loss_col] = pd.to_numeric(df[loss_col], errors="coerce")

    # 去空
    df = df.dropna(subset=[power_col, loss_col]).copy()

    # 过滤功率区间
    df_sub = df[(df[power_col] >= power_min) & (df[power_col] < power_max)].copy()
    print(f"{line_name} 在 {power_min}~{power_max} 区间样本数: {len(df_sub)}")

    # 建立分箱
    bins = np.arange(power_min, power_max + bin_width, bin_width)
    df_sub["功率分箱"] = pd.cut(
        df_sub[power_col],
        bins=bins,
        right=False,
        include_lowest=True
    )

    # 这里一定要强制转成 float，避免 Categorical + float 报错
    df_sub["箱左边界"] = df_sub["功率分箱"].map(
        lambda x: float(x.left) if pd.notna(x) else np.nan
    ).astype(float)

    df_sub["箱右边界"] = df_sub["功率分箱"].map(
        lambda x: float(x.right) if pd.notna(x) else np.nan
    ).astype(float)

    df_sub["分箱中点"] = (df_sub["箱左边界"] + bin_width / 2).astype(float)
    df_sub["线路"] = line_name

    # 增加损耗率列
    eps = 1e-6
    df_sub["损耗率"] = df_sub[loss_col] / np.maximum(df_sub[power_col], eps)

    # 每箱统计：损耗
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

    # 每箱统计：损耗率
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

    # 合并统计
    stats = stats_loss.merge(q_loss, on="功率分箱", how="left")
    stats = stats.merge(stats_ratio, on="功率分箱", how="left")
    stats = stats.merge(q_ratio, on="功率分箱", how="left")

    # stats 这里同样强制转 float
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

    # 列名中文化
    df_sub = df_sub.rename(columns={
        time_col: "时间",
        ct_col: "CT功率",
        power_col: "风机汇总功率",
        loss_col: "损耗"
    })

    return df_sub, stats


# =========================
# 3. 批量分析三个工作表
# =========================
all_details = []
all_stats = []

for config in sheet_configs:
    detail_df, stats_df = analyze_one_sheet(
        xlsx_path=xlsx_path,
        config=config,
        power_min=power_min,
        power_max=power_max,
        bin_width=bin_width
    )

    line_name = config["line_name"]

    detail_path = os.path.join(output_dir, f"{line_name}_0到310按0.1分箱_明细.csv")
    stats_path = os.path.join(output_dir, f"{line_name}_0到310按0.1分箱_统计.csv")

    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

    print(f"已输出: {detail_path}")
    print(f"已输出: {stats_path}")

    all_details.append(detail_df)
    all_stats.append(stats_df)

# 合并输出
all_details_df = pd.concat(all_details, ignore_index=True)
all_stats_df = pd.concat(all_stats, ignore_index=True)

all_details_path = os.path.join(output_dir, "三条线路_0到310按0.1分箱_合并明细.csv")
all_stats_path = os.path.join(output_dir, "三条线路_0到310按0.1分箱_合并统计.csv")

all_details_df.to_csv(all_details_path, index=False, encoding="utf-8-sig")
all_stats_df.to_csv(all_stats_path, index=False, encoding="utf-8-sig")

print(f"\n已输出合并明细: {all_details_path}")
print(f"已输出合并统计: {all_stats_path}")

# =========================
# 4. 画图：三条线路对比（保存图片）
# =========================

# 4.1 损耗中位数对比图
plt.figure(figsize=(14, 6))
for line_name in ["BING", "DING", "WU"]:
    tmp = all_stats_df[all_stats_df["线路"] == line_name].copy()
    plt.plot(tmp["分箱中点"], tmp["损耗中位数"], label=f"{line_name} 损耗中位数")

plt.xlabel("风机汇总功率分箱中点")
plt.ylabel("损耗中位数")
plt.title("0~310区间按0.1分箱：三条线路损耗中位数对比")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

fig_path_1 = os.path.join(output_dir, "三条线路_损耗中位数对比.png")
plt.savefig(fig_path_1, dpi=200, bbox_inches="tight")
print(f"已保存图片: {fig_path_1}")
plt.show()
plt.close()


# 4.2 损耗率中位数对比图
plt.figure(figsize=(14, 6))
for line_name in ["BING", "DING", "WU"]:
    tmp = all_stats_df[all_stats_df["线路"] == line_name].copy()
    plt.plot(tmp["分箱中点"], tmp["损耗率中位数"], label=f"{line_name} 损耗率中位数")

plt.xlabel("风机汇总功率分箱中点")
plt.ylabel("损耗率中位数")
plt.title("0~310区间按0.1分箱：三条线路损耗率中位数对比")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

fig_path_2 = os.path.join(output_dir, "三条线路_损耗率中位数对比.png")
plt.savefig(fig_path_2, dpi=200, bbox_inches="tight")
print(f"已保存图片: {fig_path_2}")
plt.show()
plt.close()


# 4.3 各箱样本数对比图
plt.figure(figsize=(14, 6))
for line_name in ["BING", "DING", "WU"]:
    tmp = all_stats_df[all_stats_df["线路"] == line_name].copy()
    plt.plot(tmp["分箱中点"], tmp["样本数"], label=f"{line_name} 样本数")

plt.xlabel("风机汇总功率分箱中点")
plt.ylabel("样本数")
plt.title("0~310区间按0.1分箱：三条线路样本数对比")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

fig_path_3 = os.path.join(output_dir, "三条线路_样本数对比.png")
plt.savefig(fig_path_3, dpi=200, bbox_inches="tight")
print(f"已保存图片: {fig_path_3}")
plt.show()
plt.close()