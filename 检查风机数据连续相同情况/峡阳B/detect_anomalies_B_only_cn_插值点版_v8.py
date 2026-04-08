import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


DEFAULT_LINE_CT_COL = {
    "BING": "ACTIVE_POWER_BING",
    "DING": "ACTIVE_POWER_DING",
    "WU": "ACTIVE_POWER_WU",
}
DEFAULT_LINE_FAN_COL = {
    "BING": "BING_ACTIVE_POWER_SUM_S2",
    "DING": "DING_ACTIVE_POWER_SUM_S2",
    "WU": "WU_ACTIVE_POWER_SUM_S2",
}

DEFAULT_INPUT_CSV = r"RAW_DATA\#7-1峡阳B_20240315-20241224_with_sum.csv"
DEFAULT_SUMMARY_CSV = "PROCESS_DATA/step1_fit_model/fit_model_summary.csv"
DEFAULT_SIGMA_CSV = "PROCESS_DATA/step1_fit_model/fit_model_sigma_bins.csv"
DEFAULT_LOW_LOOKUP_CSV = "PROCESS_DATA/step1_fit_model/fit_model_low_power_lookup.csv"
DEFAULT_INTERP_POINTS_CSV = "PROCESS_DATA/step1_fit_model/fit_model_interp_points.csv"
DEFAULT_REPEAT_INPUT_FILE = r"RAW_DATA\联合重复值检测结果.xlsx"
FIXED_SCHEME = "B"

ULTRA_LOW_POWER_THRESHOLDS = {
    "BING": 2.0,
    "DING": 1.5,
    "WU": 3.0,
}
DEFAULT_ULTRA_LOW_LOSS_RATIO = 0.9
TARGET_LINES = ["BING", "DING", "WU"]


DETAIL_RENAME_MAP = {
    "timestamp": "时间",
    "line": "线路",
    "scheme": "方案",
    "CT": "CT功率",
    "FAN_SUM_S2": "原风机汇总功率",
    "repeat_power_mw": "重复风机功率之和MW",
    "FAN_SUM_S2_corr": "修正后风机汇总功率",
    "CT_eff": "CT有效功率",
    "FAN_eff_raw": "原风机有效功率",
    "FAN_eff": "修正后风机有效功率",
    "L_raw": "原损耗",
    "L": "修正后损耗",
    "power_value_raw": "原预测功率值",
    "region_raw": "原区间",
    "is_valid_for_detection_raw": "原是否参与检测",
    "anomaly_rule_raw": "原判异规则",
    "L_hat_raw": "原预测损耗",
    "sigma_local_raw": "原局部sigma",
    "residual_raw": "原残差",
    "is_anomaly_raw": "原是否异常",
    "power_value": "修正后预测功率值",
    "region": "修正后区间",
    "is_valid_for_detection": "修正后是否参与检测",
    "anomaly_rule": "修正后判异规则",
    "L_hat": "修正后预测损耗",
    "sigma_local": "修正后局部sigma",
    "residual": "修正后残差",
    "is_anomaly": "是否异常",
}

SUMMARY_RENAME_MAP = {
    "line": "线路",
    "scheme": "方案",
    "ultra_low_power_threshold": "超低功率阈值",
    "ultra_low_loss_ratio": "超低功率损耗比例阈值",
    "total_rows": "总行数",
    "corrected_rows": "重复功率修正行数",
    "negative_loss_rows_raw": "原负损耗行数",
    "negative_loss_rows": "修正后负损耗行数",
    "ultra_low_rule_rows_raw": "原超低功率比例判异区行数",
    "ultra_low_rule_anomaly_rows_raw": "原超低功率比例规则异常行数",
    "valid_rows_raw": "原有效检测行数",
    "anomaly_rows_raw": "原异常行数",
    "anomaly_rate_raw": "原异常率",
    "ultra_low_rule_rows": "修正后超低功率比例判异区行数",
    "ultra_low_rule_anomaly_rows": "修正后超低功率比例规则异常行数",
    "valid_rows": "修正后有效检测行数",
    "anomaly_rows": "修正后异常行数",
    "anomaly_rate": "修正后异常率",
}


def localize_detail_columns(detail_df: pd.DataFrame) -> pd.DataFrame:
    def _translate_region(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "region_raw" in out.columns:
            out["region_raw"] = out["region_raw"].replace({"low": "低功率区", "high": "高功率区"})
        if "region" in out.columns:
            out["region"] = out["region"].replace({"low": "低功率区", "high": "高功率区"})
        for col in ["anomaly_rule_raw", "anomaly_rule"]:
            if col in out.columns:
                out[col] = out[col].replace({
                    "ultra_low_ratio_rule": "超低功率比例规则",
                    "default_interp_z_rule": "插值+Z分数规则",
                    "invalid_or_no_model": "无效点",
                })
        return out

    return _translate_region(detail_df).rename(columns=DETAIL_RENAME_MAP)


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


def ensure_timestamp(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    out = df.copy()
    if timestamp_col not in out.columns:
        raise ValueError(f"输入数据缺少时间列：{timestamp_col}")
    out[timestamp_col] = pd.to_datetime(out[timestamp_col], errors="coerce")
    return out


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


def load_repeat_segments(path: str) -> pd.DataFrame:
    path_obj = Path(path)
    if not path_obj.exists():
        return pd.DataFrame(columns=["开始时间", "结束时间", "line", "重复功率MW"])

    df = pd.read_excel(path_obj)
    required_cols = {"开始时间", "结束时间", "风机编号", "重复值组合"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"重复值检测结果文件缺少必要列：{missing}")

    df["开始时间"] = pd.to_datetime(df["开始时间"], errors="coerce")
    df["结束时间"] = pd.to_datetime(df["结束时间"], errors="coerce")
    df = df.dropna(subset=["开始时间", "结束时间"]).copy()
    df = df[df["结束时间"] >= df["开始时间"]].copy()
    if len(df) == 0:
        return pd.DataFrame(columns=["开始时间", "结束时间", "line", "重复功率MW"])

    parsed = df["重复值组合"].apply(parse_combo)
    parsed_df = pd.DataFrame(parsed.tolist(), columns=["状态码", "冻结有功kW", "冻结风速ms"], index=df.index)
    df = pd.concat([df, parsed_df], axis=1)
    df["line"] = df["风机编号"].apply(get_line_by_fan_num).astype(str).str.upper()
    df = df[df["line"].isin(TARGET_LINES)].copy()
    df["重复功率MW"] = df["冻结有功kW"].apply(safe_nonnegative_power) / 1000.0
    return df[["开始时间", "结束时间", "line", "重复功率MW"]].copy()


def build_repeat_power_minute_tables(repeat_df: pd.DataFrame, full_timestamps: pd.Series) -> Dict[str, pd.Series]:
    full_index = pd.DatetimeIndex(pd.to_datetime(full_timestamps, errors="coerce").dropna().drop_duplicates().sort_values())
    if len(full_index) == 0:
        return {line: pd.Series(dtype=float) for line in TARGET_LINES}

    tables: Dict[str, pd.Series] = {}
    for line in TARGET_LINES:
        df_line = repeat_df[repeat_df["line"] == line].copy() if len(repeat_df) > 0 else pd.DataFrame()
        if len(df_line) == 0:
            tables[line] = pd.Series(0.0, index=full_index, dtype=float)
            continue

        delta_map: Dict[pd.Timestamp, float] = defaultdict(float)
        for _, row in df_line.iterrows():
            start = pd.to_datetime(row["开始时间"])
            end = pd.to_datetime(row["结束时间"])
            power_mw = float(row["重复功率MW"])
            if not np.isfinite(power_mw) or power_mw == 0:
                continue
            delta_map[start] += power_mw
            delta_map[end + pd.Timedelta(minutes=1)] -= power_mw

        if not delta_map:
            tables[line] = pd.Series(0.0, index=full_index, dtype=float)
            continue

        delta_s = pd.Series(delta_map, dtype=float).sort_index()
        power_s = delta_s.cumsum()
        power_s = power_s.reindex(full_index, method="ffill").fillna(0.0)
        power_s = power_s.clip(lower=0.0)
        tables[line] = power_s.astype(float)

    return tables


def interp_1d_with_hold(values: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)

    out = np.full(len(values), np.nan)
    keep = np.isfinite(xp) & np.isfinite(fp)
    xp = xp[keep]
    fp = fp[keep]

    if len(xp) == 0:
        return out
    if len(xp) == 1:
        out[np.isfinite(values)] = fp[0]
        return out

    order = np.argsort(xp)
    xp = xp[order]
    fp = fp[order]

    valid_values = np.isfinite(values)
    if np.any(valid_values):
        out[valid_values] = np.interp(values[valid_values], xp, fp, left=fp[0], right=fp[-1])
    return out


def prepare_interp_points_df(interp_points_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if interp_points_df is None or len(interp_points_df) == 0:
        return pd.DataFrame(columns=["P_med", "L_med", "sigma_local", "var_local"])

    out = interp_points_df.copy()
    out = out.dropna(subset=["P_med"]).copy()

    if "var_local" not in out.columns:
        out["var_local"] = pd.to_numeric(out.get("sigma_local"), errors="coerce") ** 2

    out["P_med"] = pd.to_numeric(out["P_med"], errors="coerce")
    out["L_med"] = pd.to_numeric(out["L_med"], errors="coerce")
    out["sigma_local"] = pd.to_numeric(out.get("sigma_local"), errors="coerce")
    out["var_local"] = pd.to_numeric(out["var_local"], errors="coerce")

    sort_cols = ["P_med"]
    if "interp_order" in out.columns:
        sort_cols.append("interp_order")
    out = out.sort_values(sort_cols).reset_index(drop=True)

    if len(out) > 1 and out["P_med"].duplicated().any():
        agg = {"L_med": "mean", "sigma_local": "mean", "var_local": "mean"}
        keep_cols = [c for c in out.columns if c not in agg and c != "P_med"]
        for c in keep_cols:
            agg[c] = "first"
        out = out.groupby("P_med", as_index=False).agg(agg)
        out = out.sort_values(["P_med"]).reset_index(drop=True)

    return out


def predict_loss_sigma_by_interp_points(
    p_vals: np.ndarray,
    interp_points_df: Optional[pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p_vals, dtype=float)
    point_df = prepare_interp_points_df(interp_points_df)

    if len(point_df) == 0:
        nan_arr = np.full(len(p), np.nan)
        return nan_arr, nan_arr

    l_hat = interp_1d_with_hold(p, point_df["P_med"].values, point_df["L_med"].values)
    var_hat = interp_1d_with_hold(p, point_df["P_med"].values, point_df["var_local"].values)
    sigma_hat = np.sqrt(np.clip(var_hat, a_min=0.0, a_max=None))
    return l_hat, sigma_hat


def build_line_df(
    raw_df: pd.DataFrame,
    line: str,
    ct_col: str,
    fan_col: str,
    repeat_power_series: Optional[pd.Series] = None,
) -> pd.DataFrame:
    req = {"timestamp", ct_col, fan_col}
    missing = req - set(raw_df.columns)
    if missing:
        raise ValueError(f"{line} 缺少列：{missing}")

    out = raw_df[["timestamp", ct_col, fan_col]].copy()
    out.rename(columns={ct_col: "CT", fan_col: "FAN_SUM_S2"}, inplace=True)
    out["CT"] = pd.to_numeric(out["CT"], errors="coerce")
    out["FAN_SUM_S2"] = pd.to_numeric(out["FAN_SUM_S2"], errors="coerce")

    if repeat_power_series is None or len(repeat_power_series) == 0:
        out["repeat_power_mw"] = 0.0
    else:
        s = repeat_power_series.copy()
        s.index = pd.to_datetime(s.index)
        out["repeat_power_mw"] = s.reindex(pd.to_datetime(out["timestamp"])).fillna(0.0).values

    out["repeat_power_mw"] = pd.to_numeric(out["repeat_power_mw"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["FAN_SUM_S2_corr"] = np.where(
        np.isfinite(out["FAN_SUM_S2"]),
        np.maximum(out["FAN_SUM_S2"] - out["repeat_power_mw"], 0.0),
        np.nan,
    )
    out["CT_eff"] = out["CT"].clip(lower=0)
    out["FAN_eff_raw"] = out["FAN_SUM_S2"].clip(lower=0)
    out["FAN_eff"] = pd.to_numeric(out["FAN_SUM_S2_corr"], errors="coerce").clip(lower=0)
    out["L_raw"] = out["FAN_eff_raw"] - out["CT_eff"]
    out["L"] = out["FAN_eff"] - out["CT_eff"]
    out["is_negative_loss_raw"] = np.isfinite(out["L_raw"]) & (out["L_raw"] < 0)
    out["is_negative_loss"] = np.isfinite(out["L"]) & (out["L"] < 0)
    out["line"] = line
    return out


def _compute_detection_track(
    p: np.ndarray,
    loss_vals: np.ndarray,
    is_negative_loss: np.ndarray,
    switch_threshold: float,
    ultra_low_power_threshold: float,
    interp_points_df: pd.DataFrame,
    z_threshold: float,
    sigma_floor: float,
    residual_abs_threshold: float,
    ultra_low_loss_ratio: float,
) -> Dict[str, np.ndarray]:
    p = np.asarray(p, dtype=float)
    loss_vals = np.asarray(loss_vals, dtype=float)
    is_negative_loss = np.asarray(is_negative_loss, dtype=bool)

    l_hat, sigma_local = predict_loss_sigma_by_interp_points(
        p_vals=p,
        interp_points_df=interp_points_df,
    )
    region = np.where(
        np.isfinite(p) & np.isfinite(switch_threshold) & (p <= switch_threshold),
        "low",
        "high",
    )
    sigma_used = np.maximum(sigma_local.astype(float), sigma_floor) if sigma_floor > 0 else sigma_local.astype(float)
    residual = loss_vals - l_hat
    with np.errstate(divide="ignore", invalid="ignore"):
        z_local = residual / sigma_used

    valid_mask = (
        np.isfinite(p)
        & np.isfinite(loss_vals)
        & np.isfinite(l_hat)
        & np.isfinite(sigma_used)
        & (sigma_used > 0)
    )

    ultra_low_rule_mask = (
        np.isfinite(p)
        & np.isfinite(loss_vals)
        & np.isfinite(ultra_low_power_threshold)
        & (p >= 0)
        & (p <= ultra_low_power_threshold)
    )
    default_rule_mask = valid_mask & (~ultra_low_rule_mask)

    abs_residual = np.abs(residual)
    abs_z_local = np.abs(z_local)

    cols_to_clear_mask = ultra_low_rule_mask.copy()
    l_hat_out = l_hat.copy()
    sigma_local_out = sigma_local.copy()
    residual_out = residual.copy()
    sigma_used_out = sigma_used.copy()
    abs_residual_out = abs_residual.copy()
    z_local_out = z_local.copy()
    abs_z_local_out = abs_z_local.copy()
    l_hat_out[cols_to_clear_mask] = np.nan
    sigma_local_out[cols_to_clear_mask] = np.nan
    residual_out[cols_to_clear_mask] = np.nan
    sigma_used_out[cols_to_clear_mask] = np.nan
    abs_residual_out[cols_to_clear_mask] = np.nan
    z_local_out[cols_to_clear_mask] = np.nan
    abs_z_local_out[cols_to_clear_mask] = np.nan

    ultra_low_anomaly = ultra_low_rule_mask & (loss_vals < float(ultra_low_loss_ratio) * p)
    default_anomaly = default_rule_mask & (
        is_negative_loss
        | ((abs_z_local_out >= z_threshold) & (abs_residual_out >= residual_abs_threshold))
    )
    is_anomaly = ultra_low_anomaly | default_anomaly
    anomaly_rule = np.where(
        ultra_low_rule_mask,
        "ultra_low_ratio_rule",
        np.where(default_rule_mask, "default_interp_z_rule", "invalid_or_no_model"),
    )

    return {
        "power_value": p,
        "region": region,
        "is_valid_for_detection": (valid_mask | ultra_low_rule_mask),
        "anomaly_rule": anomaly_rule,
        "L_hat": l_hat_out,
        "sigma_local": sigma_local_out,
        "residual": residual_out,
        "is_anomaly": is_anomaly,
        "ultra_low_rule_rows": ultra_low_rule_mask,
    }


def detect_for_b_model(
    line_df: pd.DataFrame,
    model_row: pd.Series,
    interp_points_df: pd.DataFrame,
    z_threshold: float,
    sigma_floor: float,
    residual_abs_threshold: float,
    ultra_low_loss_ratio: float,
) -> pd.DataFrame:
    scheme = str(model_row["scheme"])
    line = str(model_row["line"])
    if scheme != FIXED_SCHEME:
        raise ValueError(f"该脚本只支持方案 {FIXED_SCHEME}，当前为 {scheme}")

    p_col = str(model_row["power_col_for_prediction"])
    switch_threshold = pd.to_numeric(model_row.get("power_switch_threshold"), errors="coerce")
    ultra_low_power_threshold = float(ULTRA_LOW_POWER_THRESHOLDS.get(line, np.nan))

    out = line_df.copy()

    raw_track = _compute_detection_track(
        p=out["FAN_eff_raw"].values.astype(float),
        loss_vals=out["L_raw"].values.astype(float),
        is_negative_loss=out["is_negative_loss_raw"].values.astype(bool),
        switch_threshold=switch_threshold,
        ultra_low_power_threshold=ultra_low_power_threshold,
        interp_points_df=interp_points_df,
        z_threshold=z_threshold,
        sigma_floor=sigma_floor,
        residual_abs_threshold=residual_abs_threshold,
        ultra_low_loss_ratio=ultra_low_loss_ratio,
    )

    corr_track = _compute_detection_track(
        p=out["FAN_eff"].values.astype(float),
        loss_vals=out["L"].values.astype(float),
        is_negative_loss=out["is_negative_loss"].values.astype(bool),
        switch_threshold=switch_threshold,
        ultra_low_power_threshold=ultra_low_power_threshold,
        interp_points_df=interp_points_df,
        z_threshold=z_threshold,
        sigma_floor=sigma_floor,
        residual_abs_threshold=residual_abs_threshold,
        ultra_low_loss_ratio=ultra_low_loss_ratio,
    )

    out["scheme"] = scheme
    out["line"] = line
    out["power_col_for_prediction"] = p_col
    out["power_switch_threshold"] = switch_threshold
    out["ultra_low_power_threshold"] = ultra_low_power_threshold
    out["ultra_low_loss_ratio"] = float(ultra_low_loss_ratio)

    # 原始检测结果
    out["power_value_raw"] = raw_track["power_value"]
    out["region_raw"] = raw_track["region"]
    out["is_valid_for_detection_raw"] = raw_track["is_valid_for_detection"]
    out["anomaly_rule_raw"] = raw_track["anomaly_rule"]
    out["L_hat_raw"] = raw_track["L_hat"]
    out["sigma_local_raw"] = raw_track["sigma_local"]
    out["residual_raw"] = raw_track["residual"]
    out["is_anomaly_raw"] = raw_track["is_anomaly"]

    # 修正后检测结果（保留通用列，兼容后续 demo）
    out["power_value"] = corr_track["power_value"]
    out["region"] = corr_track["region"]
    out["is_valid_for_detection"] = corr_track["is_valid_for_detection"]
    out["anomaly_rule"] = corr_track["anomaly_rule"]
    out["L_hat"] = corr_track["L_hat"]
    out["sigma_local"] = corr_track["sigma_local"]
    out["residual"] = corr_track["residual"]
    out["is_anomaly"] = corr_track["is_anomaly"]

    keep_cols = [
        "timestamp", "line", "scheme",
        "CT", "FAN_SUM_S2", "repeat_power_mw", "FAN_SUM_S2_corr",
        "CT_eff", "FAN_eff_raw", "FAN_eff", "L_raw", "L",
        "power_value_raw", "region_raw", "is_valid_for_detection_raw", "anomaly_rule_raw",
        "L_hat_raw", "sigma_local_raw", "residual_raw", "is_anomaly_raw",
        "power_value", "region", "is_valid_for_detection", "anomaly_rule",
        "L_hat", "sigma_local", "residual", "is_anomaly",
    ]
    return out[keep_cols].copy()


def infer_available_line_mapping(
    raw_df: pd.DataFrame,
    custom_line: Optional[str],
    custom_ct_col: Optional[str],
    custom_fan_col: Optional[str],
) -> Dict[str, Tuple[str, str]]:
    mapping: Dict[str, Tuple[str, str]] = {}

    for line, ct_col in DEFAULT_LINE_CT_COL.items():
        fan_col = DEFAULT_LINE_FAN_COL[line]
        if ct_col in raw_df.columns and fan_col in raw_df.columns:
            mapping[line] = (ct_col, fan_col)

    if custom_line and custom_ct_col and custom_fan_col:
        if custom_ct_col not in raw_df.columns:
            raise ValueError(f"自定义 CT 列不存在：{custom_ct_col}")
        if custom_fan_col not in raw_df.columns:
            raise ValueError(f"自定义 FAN 列不存在：{custom_fan_col}")
        mapping[custom_line] = (custom_ct_col, custom_fan_col)

    return mapping


def main():
    parser = argparse.ArgumentParser(description="基于 fit_model_* 输出文件做异常检测（仅方案 B，统一中位点插值版）")
    parser.add_argument("--input-csv", default=DEFAULT_INPUT_CSV, help="待检测 CSV 路径")
    parser.add_argument("--summary-csv", default=DEFAULT_SUMMARY_CSV, help="fit_model_summary.csv 路径")
    parser.add_argument("--interp-points-csv", default=DEFAULT_INTERP_POINTS_CSV, help="fit_model_interp_points.csv 路径")
    parser.add_argument("--repeat-input-file", default=DEFAULT_REPEAT_INPUT_FILE, help="联合重复值检测结果.xlsx 路径")
    parser.add_argument("--sigma-csv", default=DEFAULT_SIGMA_CSV, help="兼容保留参数，当前版本不再使用")
    parser.add_argument("--low-lookup-csv", default=DEFAULT_LOW_LOOKUP_CSV, help="兼容保留参数，当前版本不再使用")
    parser.add_argument("--output-dir", default="PROCESS_DATA/step2_anomaly_detail", help="输出目录")
    parser.add_argument("--line", default=None, help="仅检测某条线路，例如 BING / DING / WU")
    parser.add_argument("--custom-line", default=None, help="自定义线路编码")
    parser.add_argument("--ct-col", default=None, help="自定义 CT 列名")
    parser.add_argument("--fan-col", default=None, help="自定义 FAN 汇总列名")
    parser.add_argument("--z-threshold", type=float, default=2.0, help="|z_local| 异常阈值，默认 2.0")
    parser.add_argument("--sigma-floor", type=float, default=1e-6, help="sigma 下限，避免除零")
    parser.add_argument("--residual-abs-threshold", type=float, default=0.0, help="|residual| 绝对阈值(MW)")
    parser.add_argument("--ultra-low-loss-ratio", type=float, default=DEFAULT_ULTRA_LOW_LOSS_RATIO, help="超低功率段比例判异阈值，默认 0.9")
    args = parser.parse_args()

    raw_df = ensure_timestamp(read_csv_auto(args.input_csv))
    summary_df = read_csv_auto(args.summary_csv)
    interp_all_df = read_csv_auto(args.interp_points_csv)
    repeat_df = load_repeat_segments(args.repeat_input_file)
    repeat_power_tables = build_repeat_power_minute_tables(repeat_df, raw_df["timestamp"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    line_mapping = infer_available_line_mapping(
        raw_df=raw_df,
        custom_line=args.custom_line,
        custom_ct_col=args.ct_col,
        custom_fan_col=args.fan_col,
    )
    if not line_mapping:
        raise RuntimeError(
            "输入 CSV 中没有发现可用的线路列。\n"
            "若不是标准列名，请通过 --custom-line / --ct-col / --fan-col 指定。"
        )

    for df in [summary_df, interp_all_df]:
        df["line"] = df["line"].astype(str)
        df["scheme"] = df["scheme"].astype(str)

    model_df = summary_df[
        summary_df["line"].isin(line_mapping.keys()) & (summary_df["scheme"] == FIXED_SCHEME)
    ].copy()
    if args.line:
        model_df = model_df[model_df["line"] == args.line].copy()

    if len(model_df) == 0:
        raise RuntimeError(f"在模型汇总文件中没有找到匹配的 {FIXED_SCHEME} 方案。")


    print("=" * 72)
    print(f"开始异常检测（仅方案 {FIXED_SCHEME}）")
    print("=" * 72)
    print(f"输入文件: {args.input_csv}")
    print(f"重复值来源: {args.repeat_input_file}")
    print(f"可用线路: {sorted(line_mapping.keys())}")
    print(f"待检测模型数: {len(model_df)}")
    print(f"插值点文件: {args.interp_points_csv}")
    print(
        f"超低功率比例规则: BING<=2.0MW, DING<=1.5MW, WU<=3.0MW（含 0 MW）时，若 L < {args.ultra_low_loss_ratio} * 风机功率和 则异常"
    )
    print(
        f"其余区间判异常阈值: 修正后负损耗直接异常；或 |z_local| >= {args.z_threshold} 且 |residual| >= {args.residual_abs_threshold}"
    )

    stem = Path(args.input_csv).stem

    for _, model_row in model_df.iterrows():
        line = str(model_row["line"])
        ct_col, fan_col = line_mapping[line]
        repeat_power_series = repeat_power_tables.get(line)

        line_df = build_line_df(
            raw_df=raw_df,
            line=line,
            ct_col=ct_col,
            fan_col=fan_col,
            repeat_power_series=repeat_power_series,
        )
        interp_points_df = interp_all_df[(interp_all_df["line"] == line) & (interp_all_df["scheme"] == FIXED_SCHEME)].copy()
        if len(interp_points_df) == 0:
            raise RuntimeError(f"{line}-{FIXED_SCHEME} 在插值点文件中没有可用记录：{args.interp_points_csv}")

        result_df = detect_for_b_model(
            line_df=line_df,
            model_row=model_row,
            interp_points_df=interp_points_df,
            z_threshold=args.z_threshold,
            sigma_floor=args.sigma_floor,
            residual_abs_threshold=args.residual_abs_threshold,
            ultra_low_loss_ratio=args.ultra_low_loss_ratio,
        )

        valid_cnt_raw = int(result_df["is_valid_for_detection_raw"].sum())
        anomaly_cnt_raw = int(result_df["is_anomaly_raw"].sum())
        anomaly_rate_raw = float(anomaly_cnt_raw / valid_cnt_raw) if valid_cnt_raw > 0 else np.nan
        valid_cnt = int(result_df["is_valid_for_detection"].sum())
        anomaly_cnt = int(result_df["is_anomaly"].sum())
        anomaly_rate = float(anomaly_cnt / valid_cnt) if valid_cnt > 0 else np.nan
        corrected_rows = int((line_df["repeat_power_mw"] > 0).sum())
        neg_cnt_raw = int(line_df["is_negative_loss_raw"].sum())
        neg_cnt_corr = int(line_df["is_negative_loss"].sum())
        ultra_cnt_raw = int((result_df["anomaly_rule_raw"] == "ultra_low_ratio_rule").sum())
        ultra_anom_cnt_raw = int(((result_df["anomaly_rule_raw"] == "ultra_low_ratio_rule") & result_df["is_anomaly_raw"]).sum())
        ultra_cnt = int((result_df["anomaly_rule"] == "ultra_low_ratio_rule").sum())
        ultra_anom_cnt = int(((result_df["anomaly_rule"] == "ultra_low_ratio_rule") & result_df["is_anomaly"]).sum())

        if valid_cnt > 0 or valid_cnt_raw > 0:
            print(
                f"  ✅ {line}-{FIXED_SCHEME}: corrected_rows={corrected_rows:,}, "
                f"raw_valid={valid_cnt_raw:,}, raw_anomaly={anomaly_cnt_raw:,}, raw_rate={anomaly_rate_raw:.4%} | "
                f"corr_valid={valid_cnt:,}, corr_anomaly={anomaly_cnt:,}, corr_rate={anomaly_rate:.4%} | "
                f"negative_raw={neg_cnt_raw:,}, negative_corr={neg_cnt_corr:,}"
            )
        else:
            print(f"  ✅ {line}-{FIXED_SCHEME}: 无有效点")

        detail_cn_df = localize_detail_columns(result_df)
        detail_path = out_dir / f"{stem}_scheme_B_anomaly_detail_{line}_v8.csv"
        detail_cn_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
        print(f"    输出明细: {detail_path}")


if __name__ == "__main__":
    main()
