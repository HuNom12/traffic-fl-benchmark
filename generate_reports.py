"""generate_reports.py
Task 3.3: Module Xuất Báo Cáo & Trực Quan Hóa Kết Quả Benchmark Trên Log Thực Nghiệm Thật.

Đọc toàn bộ kết quả thực nghiệm từ:
- logs/summary.csv
- logs/*_seed42_*.json
- checkpoints/*.pt

Tạo các báo cáo và biểu đồ khoa học:
1. reports/benchmark_summary.csv & reports/benchmark_summary.md
2. reports/convergence_comparison.png
3. reports/fairness_error_distribution.png
4. reports/prediction_vs_ground_truth.png
5. reports/model_comparison.png
"""

import os
import sys
import glob
import json
import argparse
from typing import Dict, List, Any, Optional, Tuple

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Đảm bảo đường dẫn import src hoạt động đúng
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import torch
from src.data.dataset import load_metr_la
from src.utils.metrics import load_scaler, denormalize, masked_mae, masked_rmse, masked_mape
from src.utils.post_process import (
    compute_per_node_errors,
    compute_fairness_metrics,
    evaluate_experiment_horizons,
    export_benchmark_reports,
    _df_to_markdown,
)
from run import build_model


# =====================================================================
# 1. HÀM NẠP DỮ LIỆU LOG THẬT
# =====================================================================

def load_real_logs(log_dir: str = "logs") -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Đọc dữ liệu summary.csv và toàn bộ file json log thật trong logs/."""
    summary_path = os.path.join(log_dir, "summary.csv")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Không tìm thấy file tóm tắt: {summary_path}")

    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    if "timestamp" in summary_df.columns and not summary_df.empty:
        summary_df = (
            summary_df.sort_values("timestamp", ascending=True)
            .drop_duplicates(subset=["model", "mode", "scenario", "algo"], keep="last")
            .sort_values(["model", "mode", "scenario", "algo"])
            .reset_index(drop=True)
        )

    json_files = glob.glob(os.path.join(log_dir, "*_seed42_*.json"))
    logs_dict = {}
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
                run_name = data.get("run_name", os.path.basename(jf).replace(".json", ""))
                logs_dict[run_name] = data
        except Exception as e:
            print(f"  [Cảnh báo] Lỗi khi đọc {jf}: {e}")

    return summary_df, logs_dict


def find_latest_run_name(
    logs_dict: Dict[str, Dict[str, Any]],
    model: str,
    mode: str,
    scenario: str,
    algo: str,
) -> Optional[str]:
    """Tìm run_name mới nhất khớp (model, mode, scenario, algo), ưu tiên log có history đầy đủ."""
    target_model = model.strip().upper()
    target_mode = mode.strip().lower()
    target_scenario = "none" if target_mode == "centralized" or scenario.strip().lower() in ("none", "global", "central", "") else scenario.strip().lower()
    target_algo = algo.strip().lower() if target_mode == "federated" else "none"

    candidates = []
    for run_name, data in logs_dict.items():
        cfg = data.get("config", {})
        c_model = str(cfg.get("model", {}).get("name", "")).strip().upper()
        c_mode = str(cfg.get("training", {}).get("mode", "")).strip().lower()
        if c_mode == "centralized":
            c_scenario = "none"
        else:
            c_scenario = str(cfg.get("non_iid", {}).get("scenario", "")).strip().lower()
        c_algo = str(cfg.get("federated", {}).get("algorithm", "")).strip().lower() if c_mode == "federated" else "none"

        if (c_model, c_mode, c_scenario, c_algo) == (target_model, target_mode, target_scenario, target_algo):
            hist = data.get("history", [])
            ts = str(data.get("timestamp", ""))
            candidates.append((len(hist) > 0, len(hist), ts, run_name))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][3]


# =====================================================================
# 2. SUY LUẬN TEST SET & TÍNH TOÁN ĐA CHÂN TRỜI (MULTI-HORIZON)
# =====================================================================

def evaluate_models_horizons(
    cfg: Dict[str, Any],
    data_dict: Dict[str, Any],
    scaler: Tuple[float, float],
    logs_dict: Dict[str, Dict[str, Any]],
    models: Tuple[str, ...] = ("STGCN", "GRU", "LSTM"),
    cache_dir: str = "logs",
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], np.ndarray]:
    """Chạy suy luận trên tập Test để đánh giá chi tiết theo 15m, 30m, 60m và Overall cho các mô hình."""
    mean, std = scaler
    test_x = data_dict["test_x"]
    test_y = data_dict["test_y"]
    adj_global = data_dict["adjacency"]

    y_true_real = denormalize(test_y, mean, std)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adj_tensor = torch.as_tensor(adj_global, dtype=torch.float32, device=device)

    target_specs = [
        ("Centralized (Upper-bound)", "centralized", "none", "Adam"),
        ("FedAvg (Spatial Skew)", "federated", "spatial_skew", "FedAvg"),
        ("FedProx (Spatial Skew)", "federated", "spatial_skew", "FedProx"),
        ("Local (Spatial Skew - Lower)", "local", "spatial_skew", "Adam"),
        ("FedAvg (Temporal Shift)", "federated", "temporal_shift", "FedAvg"),
        ("FedProx (Temporal Shift)", "federated", "temporal_shift", "FedProx"),
        ("Local (Temporal Shift)", "local", "temporal_shift", "Adam"),
    ]

    horizon_table_rows: List[Dict[str, Any]] = []
    predictions_24h_dict: Dict[str, np.ndarray] = {}

    print(f"\n[ĐÁNH GIÁ ĐA CHÂN TRỜI] Thiết bị: {device} | Mô hình: {', '.join(models)}")

    for model_name in models:
        print(f"\n--- Đánh giá đa chân trời: {model_name} ---")
        for display_label, mode, scenario, algo in target_specs:
            rname = find_latest_run_name(logs_dict, model_name, mode, scenario, algo)
            ckpt_path = ""
            if rname and rname in logs_dict:
                raw_ckpt = logs_dict[rname].get("checkpoint_path", "")
                ckpt_path = raw_ckpt.replace("\\", os.sep) if raw_ckpt else os.path.join("checkpoints", f"{rname}.pt")
            if not ckpt_path or not os.path.exists(ckpt_path):
                print(f"  ! Bỏ qua {model_name} | {display_label}: không tìm thấy checkpoint ({ckpt_path or 'chưa có log'})")
                continue

            base_stem = os.path.basename(ckpt_path).replace(".pt", "")
            horizons_cache = os.path.join(cache_dir, f"{base_stem}_horizons_cache.npz")
            legacy_local_cache = os.path.join(cache_dir, f"{base_stem}_global_preds.npz")
            legacy_preds_cache = os.path.join(cache_dir, f"{base_stem}_preds.npz")

            y_pred_24h: Optional[np.ndarray] = None
            h_results: Optional[List[Dict[str, Any]]] = None

            if os.path.exists(horizons_cache):
                loaded = np.load(horizons_cache)
                y_pred_24h = loaded["y_pred_24h"]
                h_results = json.loads(str(loaded["h_results_json"]))
            elif mode == "local" and os.path.exists(legacy_local_cache):
                loaded = np.load(legacy_local_cache)
                y_pred_24h = loaded["y_pred_24h_mean"]
                h_results = json.loads(str(loaded["h_results_json"]))
            elif mode != "local" and os.path.exists(legacy_preds_cache):
                loaded = np.load(legacy_preds_cache)
                y_pred_real = loaded["y_pred_real"]
                y_pred_24h = y_pred_real[:288]
                h_results = evaluate_experiment_horizons(y_true_real, y_pred_real)
            else:
                print(f"  + Đang suy luận: {model_name} | {display_label} ...")
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                bs = 128

                if mode == "local":
                    local_weights = ckpt["local_models"]
                    client_h_results = []
                    preds_24h_clients = []

                    for c_weight in local_weights:
                        sub_m = build_model(model_name, 207, adj_global, cfg).to(device)
                        sub_m.load_state_dict(c_weight)
                        sub_m.eval()

                        preds_c = []
                        with torch.no_grad():
                            for b_i in range(0, len(test_x), bs):
                                bx = torch.from_numpy(test_x[b_i:b_i + bs].astype(np.float32)).to(device)
                                out = sub_m(bx, adj=adj_tensor) if model_name == "STGCN" else sub_m(bx)
                                preds_c.append(out.detach().cpu().numpy())
                        y_pred_c_real = denormalize(np.concatenate(preds_c, axis=0), mean, std)
                        preds_24h_clients.append(y_pred_c_real[:288])
                        client_h_results.append(evaluate_experiment_horizons(y_true_real, y_pred_c_real))

                    y_pred_24h = np.mean(preds_24h_clients, axis=0)
                    h_results = []
                    for h_idx in range(len(client_h_results[0])):
                        h_name = client_h_results[0][h_idx]["horizon"]
                        h_results.append({
                            "horizon": h_name,
                            "mae": round(float(np.mean([r[h_idx]["mae"] for r in client_h_results])), 4),
                            "rmse": round(float(np.mean([r[h_idx]["rmse"] for r in client_h_results])), 4),
                            "mape": round(float(np.mean([r[h_idx]["mape"] for r in client_h_results])), 2),
                            "worst_node_mae": round(float(np.mean([r[h_idx]["worst_node_mae"] for r in client_h_results])), 4),
                            "worst_decile_mae": round(float(np.mean([r[h_idx]["worst_decile_mae"] for r in client_h_results])), 4),
                            "fairness_gap": round(float(np.mean([r[h_idx]["fairness_gap"] for r in client_h_results])), 4),
                        })
                else:
                    model = build_model(model_name, 207, adj_global, cfg).to(device)
                    model.load_state_dict(ckpt)
                    model.eval()

                    preds_list = []
                    with torch.no_grad():
                        for b_i in range(0, len(test_x), bs):
                            bx = torch.from_numpy(test_x[b_i:b_i + bs].astype(np.float32)).to(device)
                            out = model(bx, adj=adj_tensor) if model_name == "STGCN" else model(bx)
                            preds_list.append(out.detach().cpu().numpy())
                    y_pred_norm = np.concatenate(preds_list, axis=0)
                    y_pred_real = denormalize(y_pred_norm, mean, std)

                    y_pred_24h = y_pred_real[:288]
                    h_results = evaluate_experiment_horizons(y_true_real, y_pred_real)

                np.savez_compressed(
                    horizons_cache,
                    y_pred_24h=y_pred_24h,
                    h_results_json=json.dumps(h_results),
                )

            if model_name == "STGCN" and y_pred_24h is not None:
                predictions_24h_dict[display_label] = y_pred_24h

            for row in h_results or []:
                horizon_table_rows.append({
                    "Model": model_name,
                    "Mode": mode,
                    "Algorithm": algo,
                    "Scenario": scenario,
                    "Horizon": row["horizon"],
                    "MAE (mph)": row["mae"],
                    "RMSE (mph)": row["rmse"],
                    "MAPE (%)": row["mape"],
                    "Worst-Node MAE": row["worst_node_mae"],
                    "Worst-Decile MAE": row["worst_decile_mae"],
                    "Fairness Gap": row["fairness_gap"],
                })

    return horizon_table_rows, predictions_24h_dict, y_true_real[:288]


def evaluate_stgcn_models_horizons(
    cfg: Dict[str, Any],
    data_dict: Dict[str, Any],
    scaler: Tuple[float, float],
    logs_dict: Dict[str, Dict[str, Any]],
    cache_dir: str = "logs",
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], np.ndarray]:
    """Hàm tương thích ngược chỉ đánh giá đa chân trời cho mô hình STGCN."""
    return evaluate_models_horizons(
        cfg=cfg,
        data_dict=data_dict,
        scaler=scaler,
        logs_dict=logs_dict,
        models=("STGCN",),
        cache_dir=cache_dir,
    )


# =====================================================================
# 3. TẠO CÁC BIỂU ĐỒ TRỰC QUAN HÓA KHOA HỌC
# =====================================================================

def compute_local_val_baselines(
    cfg: Dict[str, Any],
    data_dict: Dict[str, Any],
    scaler: Tuple[float, float],
    logs_dict: Dict[str, Dict[str, Any]],
    cache_dir: str = "logs",
) -> Dict[str, float]:
    """Tính Validation MAE dự phòng cho các log Local cũ chưa có history theo từng epoch."""
    target_locals = [
        rname
        for rname in (
            find_latest_run_name(logs_dict, "STGCN", "local", "spatial_skew", "none"),
            find_latest_run_name(logs_dict, "STGCN", "local", "temporal_shift", "none"),
        )
        if rname and len(logs_dict[rname].get("history", [])) == 0
    ]

    if not target_locals:
        return {}

    cache_path = os.path.join(cache_dir, "local_val_baselines.json")
    baselines: Dict[str, float] = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if all(rname in cached for rname in target_locals):
                return cached
            baselines.update(cached)
        except Exception:
            pass

    mean, std = scaler
    val_x = data_dict["val_x"]
    val_y = data_dict["val_y"]
    adj_global = data_dict["adjacency"]
    val_y_real = denormalize(val_y, mean, std)
    adj_tensor = torch.as_tensor(adj_global, dtype=torch.float32)

    for rname in target_locals:
        if rname in baselines:
            continue
        raw_ckpt = logs_dict[rname].get("checkpoint_path", "")
        ckpt_path = raw_ckpt.replace("\\", os.sep) if raw_ckpt else os.path.join("checkpoints", f"{rname}.pt")
        if not os.path.exists(ckpt_path):
            baselines[rname] = float(logs_dict[rname].get("test_metrics", {}).get("MAE", float("nan")))
            continue

        print(f"  + Đang tính Validation MAE toàn cục dự phòng cho log Local cũ: {rname} ...")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        local_weights = ckpt["local_models"]

        client_val_maes = []
        for c_weight in local_weights:
            sub_m = build_model("STGCN", 207, adj_global, cfg)
            sub_m.load_state_dict(c_weight)
            sub_m.eval()

            preds_c = []
            bs = 128
            with torch.no_grad():
                for b_i in range(0, len(val_x), bs):
                    bx = torch.from_numpy(val_x[b_i:b_i + bs].astype(np.float32))
                    preds_c.append(sub_m(bx, adj=adj_tensor).numpy())
            y_pred_c_real = denormalize(np.concatenate(preds_c, axis=0), mean, std)
            client_val_maes.append(float(masked_mae(val_y_real, y_pred_c_real)))

        baselines[rname] = round(float(np.mean(client_val_maes)), 4)
        print(f"    -> Local Val MAE ({rname}): {baselines[rname]:.4f} mph")

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(baselines, f, indent=4)

    return baselines


def plot_real_convergence(
    logs_dict: Dict[str, Dict[str, Any]],
    report_dir: str,
    local_val_baselines: Optional[Dict[str, float]] = None,
):
    """Vẽ đường cong hội tụ so sánh giữa Centralized, Local, FedAvg, FedProx từ history thực tế."""
    os.makedirs(report_dir, exist_ok=True)
    save_path = os.path.join(report_dir, "convergence_comparison.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)

    styles = {
        "Centralized (Upper-bound)": {"color": "#7570b3", "linestyle": ":", "linewidth": 2.2},
        "Local (Lower-bound)":       {"color": "#e7298a", "linestyle": "--", "linewidth": 2.0},
        "FedAvg":                    {"color": "#1b9e77", "linestyle": "-.", "linewidth": 2.0},
        "FedProx (mu=0.01)":         {"color": "#d95f02", "linestyle": "-", "linewidth": 2.2},
    }

    # Tự động tìm run_name mới nhất (ưu tiên log có history đầy đủ)
    spatial_runs = {
        "Centralized (Upper-bound)": find_latest_run_name(logs_dict, "STGCN", "centralized", "none", "none"),
        "Local (Lower-bound)":       find_latest_run_name(logs_dict, "STGCN", "local", "spatial_skew", "none"),
        "FedAvg":                    find_latest_run_name(logs_dict, "STGCN", "federated", "spatial_skew", "FedAvg"),
        "FedProx (mu=0.01)":         find_latest_run_name(logs_dict, "STGCN", "federated", "spatial_skew", "FedProx"),
    }

    temporal_runs = {
        "Centralized (Upper-bound)": find_latest_run_name(logs_dict, "STGCN", "centralized", "none", "none"),
        "Local (Lower-bound)":       find_latest_run_name(logs_dict, "STGCN", "local", "temporal_shift", "none"),
        "FedAvg":                    find_latest_run_name(logs_dict, "STGCN", "federated", "temporal_shift", "FedAvg"),
        "FedProx (mu=0.01)":         find_latest_run_name(logs_dict, "STGCN", "federated", "temporal_shift", "FedProx"),
    }

    def _plot_panel(ax, runs_map: Dict[str, Optional[str]], panel_title: str, show_ylabel: bool = True):
        for label, rname in runs_map.items():
            if not rname or rname not in logs_dict:
                continue
            st = styles.get(label, {})
            hist = logs_dict[rname].get("history", [])
            if len(hist) > 0:
                val_maes = [step.get("val_mae", float("nan")) for step in hist]
                x_axis = range(1, len(val_maes) + 1)
                ax.plot(x_axis, val_maes, label=label, **st, alpha=0.9)
            else:
                # Dự phòng cho log cũ chưa ghi history theo epoch: vẽ đường tham chiếu ngang
                baseline_val = None
                if local_val_baselines and rname in local_val_baselines:
                    baseline_val = local_val_baselines[rname]
                else:
                    baseline_val = logs_dict[rname].get("test_metrics", {}).get("MAE")

                if baseline_val is not None and np.isfinite(baseline_val):
                    ax.axhline(
                        y=baseline_val,
                        label=f"{label} (Val MAE: {baseline_val:.2f} mph)",
                        **st,
                        alpha=0.9,
                    )

        ax.set_title(panel_title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Vòng Giao Tiếp / Epoch", fontsize=11)
        if show_ylabel:
            ax.set_ylabel("Validation MAE (mph)", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", frameon=True, fontsize=9)

    _plot_panel(ax1, spatial_runs, "(a) Kịch Bản Spatial Skew (Lệch Không Gian)", show_ylabel=True)
    _plot_panel(ax2, temporal_runs, "(b) Kịch Bản Temporal Shift (Lệch Thời Gian)", show_ylabel=False)

    plt.suptitle("Đường Cong Hội Tụ So Sánh Giữa Các Chế Độ Học (Mô hình STGCN)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()
    print(f"-> Đã lưu biểu đồ hội tụ tại: {save_path}")


def plot_real_fairness_distribution(logs_dict: Dict[str, Dict[str, Any]], report_dir: str):
    """Vẽ biểu đồ hộp (Boxplot) thể hiện phân phối sai số 207 nút thực tế giữa các phương pháp."""
    os.makedirs(report_dir, exist_ok=True)
    save_path = os.path.join(report_dir, "fairness_error_distribution.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    spatial_keys = [
        ("Centralized", find_latest_run_name(logs_dict, "STGCN", "centralized", "none", "none")),
        ("Local",       find_latest_run_name(logs_dict, "STGCN", "local", "spatial_skew", "none")),
        ("FedAvg",      find_latest_run_name(logs_dict, "STGCN", "federated", "spatial_skew", "FedAvg")),
        ("FedProx",     find_latest_run_name(logs_dict, "STGCN", "federated", "spatial_skew", "FedProx")),
    ]

    temporal_keys = [
        ("Centralized", find_latest_run_name(logs_dict, "STGCN", "centralized", "none", "none")),
        ("Local",       find_latest_run_name(logs_dict, "STGCN", "local", "temporal_shift", "none")),
        ("FedAvg",      find_latest_run_name(logs_dict, "STGCN", "federated", "temporal_shift", "FedAvg")),
        ("FedProx",     find_latest_run_name(logs_dict, "STGCN", "federated", "temporal_shift", "FedProx")),
    ]

    palette = ["#bcbddc", "#fdae6b", "#a1d99b", "#9ecae1"]

    # Subplot 1: Spatial Skew
    data_1, labels_1, p90_1 = [], [], []
    for lbl, rk in spatial_keys:
        if rk in logs_dict:
            maes = np.array(logs_dict[rk].get("per_node_mae", []))
            data_1.append(maes)
            labels_1.append(lbl)
            p90_1.append(np.percentile(maes, 90))

    bp1 = ax1.boxplot(data_1, tick_labels=labels_1, patch_artist=True, showmeans=True, meanline=True)
    for idx, patch in enumerate(bp1["boxes"]):
        patch.set_facecolor(palette[idx % len(palette)])
        patch.set_alpha(0.8)
    for idx, p_val in enumerate(p90_1, start=1):
        ax1.hlines(p_val, xmin=idx-0.25, xmax=idx+0.25, colors="#b2182b", linestyles=":", linewidth=2.0)

    ax1.set_title("(a) Kịch Bản Spatial Skew (207 Cảm Biến)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Sai Số MAE (mph)", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")

    # Subplot 2: Temporal Shift
    data_2, labels_2, p90_2 = [], [], []
    for lbl, rk in temporal_keys:
        if rk in logs_dict:
            maes = np.array(logs_dict[rk].get("per_node_mae", []))
            data_2.append(maes)
            labels_2.append(lbl)
            p90_2.append(np.percentile(maes, 90))

    bp2 = ax2.boxplot(data_2, tick_labels=labels_2, patch_artist=True, showmeans=True, meanline=True)
    for idx, patch in enumerate(bp2["boxes"]):
        patch.set_facecolor(palette[idx % len(palette)])
        patch.set_alpha(0.8)
    for idx, p_val in enumerate(p90_2, start=1):
        ax2.hlines(p_val, xmin=idx-0.25, xmax=idx+0.25, colors="#b2182b", linestyles=":", linewidth=2.0,
                   label="Ngưỡng Worst-Decile (P90)" if idx == 1 else None)

    ax2.set_title("(b) Kịch Bản Temporal Shift (207 Cảm Biến)", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax2.legend(loc="upper right", frameon=True, fontsize=10)

    plt.suptitle("Phân Bố Sai Số Per-Node MAE (Đánh Giá Tính Công Bằng Giữa Các Cảm Biến)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()
    print(f"-> Đã lưu biểu đồ phân bố sai số Fairness tại: {save_path}")


def plot_real_time_series(
    y_true: np.ndarray,
    predictions_dict: Dict[str, np.ndarray],
    save_path: str = "reports/prediction_vs_ground_truth.png",
):
    """Vẽ chuỗi thời gian 24h dự báo vận tốc vs thực tế tại 3 cảm biến đặc trưng."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 3 nút giao thông đặc trưng:
    # Sensor #66: Nút ùn tắc biến động mạnh
    # Sensor #57: Nút biến động trung bình
    # Sensor #16: Nút ổn định
    sensor_indices = [66, 57, 16]
    sensor_labels = [
        "Sensor #66 (Nút Ùn Tắc Biến Động Mạnh)",
        "Sensor #57 (Nút Lưu Lượng Trung Bình)",
        "Sensor #16 (Nút Cao Tốc Lưu Lượng Ổn Định)",
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10.5), sharex=True)

    styles = {
        "Ground Truth":              {"color": "#111111", "linestyle": "-",  "linewidth": 2.2},
        "Centralized (Upper-bound)": {"color": "#7570b3", "linestyle": ":",  "linewidth": 1.8},
        "FedProx (Spatial Skew)":    {"color": "#d95f02", "linestyle": "-",  "linewidth": 1.8},
        "FedAvg (Spatial Skew)":     {"color": "#1b9e77", "linestyle": "-.", "linewidth": 1.8},
        "Local (Spatial Skew - Lower)": {"color": "#e7298a", "linestyle": "--", "linewidth": 1.6},
    }

    t_axis = np.arange(288) * 5.0 / 60.0  # 0 đến 24 giờ

    for ax_idx, (node_id, lbl) in enumerate(zip(sensor_indices, sensor_labels)):
        ax = axes[ax_idx]

        # Ground Truth tại bước t+3 (15 phút tới)
        gt_series = y_true[:, 2, node_id, 0]
        ax.plot(t_axis, gt_series, label="Thực tế (Ground Truth)", **styles["Ground Truth"])

        for model_label, y_pred in predictions_dict.items():
            if model_label in styles:
                pred_series = y_pred[:, 2, node_id, 0]
                ax.plot(t_axis, pred_series, label=model_label, **styles[model_label], alpha=0.9)

        ax.set_title(f"Dự Báo Vận Tốc 15 Phút Tới Tại {lbl}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Vận tốc (mph)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.6)
        if ax_idx == 0:
            ax.legend(loc="lower left", frameon=True, fontsize=9, ncol=3)

    axes[-1].set_xlabel("Thời gian trong ngày (Giờ - 24 Hours)", fontsize=11)
    plt.suptitle("So Sánh Chuỗi Thời Gian Thực Tế vs Dự Báo (Prediction vs Ground Truth)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()
    print(f"-> Đã lưu biểu đồ chuỗi thời gian tại: {save_path}")


def plot_model_comparison(summary_df: pd.DataFrame, report_dir: str):
    """Vẽ biểu đồ cột so sánh tổng thể giữa 3 mô hình STGCN vs GRU vs LSTM."""
    os.makedirs(report_dir, exist_ok=True)
    save_path = os.path.join(report_dir, "model_comparison.png")

    fig, ax = plt.subplots(figsize=(12, 6))

    # Lọc 3 kịch bản cốt lõi: Centralized, FedProx Spatial, FedProx Temporal
    cases = [
        ("Centralized", "centralized", "none", "none"),
        ("Local (Spatial)", "local", "spatial_skew","none"),
        ("Local (Temporal)", "local", "temporal_shift", "none"),
        ("FedProx (Spatial)", "federated", "spatial_skew", "FedProx"),
        ("FedProx (Temporal)", "federated", "temporal_shift", "FedProx"),
        ("FedAvg (Spatial)", "federated", "spatial_skew", "FedAvg"),
        ("FedAvg (Temporal)", "federated", "temporal_shift", "FedAvg")
    ]

    models = ["STGCN", "GRU", "LSTM"]
    bar_width = 0.25
    x_indices = np.arange(len(cases))

    colors = {"STGCN": "#2b5c8f", "GRU": "#e66101", "LSTM": "#5e3c99"}

    for m_idx, m_name in enumerate(models):
        maes = []
        for case_label, mode, scenario, algo in cases:
            matched = summary_df[
                (summary_df["model"] == m_name) &
                (summary_df["mode"] == mode) &
                (summary_df["scenario"] == scenario) &
                (summary_df["algo"] == algo)
            ]
            if not matched.empty:
                maes.append(float(matched.iloc[0]["test_mae"]))
            else:
                maes.append(0.0)

        offset = (m_idx - 1) * bar_width
        rects = ax.bar(x_indices + offset, maes, bar_width, label=m_name, color=colors[m_name], alpha=0.85)

        # Hiển thị giá trị trên đỉnh cột
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f"{height:.2f}",
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("So Sánh Hiệu Năng Dự Báo (MAE - mph) Giữa STGCN, GRU và LSTM", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x_indices)
    ax.set_xticklabels([c[0] for c in cases], fontsize=11, fontweight="bold")
    ax.set_ylabel("Test MAE (mph - càng thấp càng tốt)", fontsize=11)
    ax.set_ylim(0, max(summary_df["test_mae"].astype(float)) * 1.15)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()
    print(f"-> Đã lưu biểu đồ so sánh mô hình tại: {save_path}")


# =====================================================================
# 4. TỔNG HỢP VÀ XUẤT BÁO CÁO TOÀN DIỆN
# =====================================================================

def build_and_export_real_benchmark_reports(
    summary_df: pd.DataFrame,
    logs_dict: Dict[str, Dict[str, Any]],
    horizon_rows: List[Dict[str, Any]],
    report_dir: str = "reports",
):
    """Xuất các bảng báo cáo tóm tắt ra CSV và Markdown chuẩn khoa học."""
    os.makedirs(report_dir, exist_ok=True)

    # 1. Bảng 1: Đa chân trời dự báo (STGCN, GRU, LSTM)
    h_all_df = pd.DataFrame(horizon_rows)
    h_all_csv_path = os.path.join(report_dir, "benchmark_horizons_all.csv")
    h_all_df.to_csv(h_all_csv_path, index=False)

    per_model_horizon_dfs: Dict[str, pd.DataFrame] = {}
    per_model_csv_paths: List[str] = []
    for m_name in ("STGCN", "GRU", "LSTM"):
        m_df = h_all_df[h_all_df["Model"] == m_name].reset_index(drop=True)
        per_model_horizon_dfs[m_name] = m_df
        m_csv_path = os.path.join(report_dir, f"benchmark_horizons_{m_name.lower()}.csv")
        m_df.to_csv(m_csv_path, index=False)
        per_model_csv_paths.append(m_csv_path)

    # 2. Bảng 2: Bảng tổng hợp toàn bộ 21 thực nghiệm (kèm tính công bằng Fairness)
    full_rows = []
    for _, row in summary_df.iterrows():
        rname = row["run_name"]
        m_name = row["model"]
        mode = row["mode"]
        scenario = row["scenario"]
        algo = row["algo"]
        mae = float(row["test_mae"])
        rmse = float(row["test_rmse"])
        mape = float(row["test_mape"])

        # Tính toán Fairness từ per_node_mae có trong json
        worst_node = "-"
        worst_decile = "-"
        fairness_gap = "-"

        if rname in logs_dict:
            pnm = np.array(logs_dict[rname].get("per_node_mae", []))
            if len(pnm) == 207:
                fm = compute_fairness_metrics(pnm)
                worst_node = f"{fm['worst_node_mae']:.4f}"
                worst_decile = f"{fm['worst_decile_mae']:.4f}"
                fairness_gap = f"{fm['fairness_gap']:.4f}"

        full_rows.append({
            "Model": m_name,
            "Mode": mode,
            "Algorithm": algo if algo != "none" else "Adam",
            "Scenario": scenario if scenario != "none" else "Global",
            "MAE (mph)": f"{mae:.4f}",
            "RMSE (mph)": f"{rmse:.4f}",
            "MAPE (%)": f"{mape:.2f}",
            "Worst-Node MAE": worst_node,
            "Worst-Decile MAE": worst_decile,
            "Fairness Gap": fairness_gap,
        })

    full_df = pd.DataFrame(full_rows)
    full_csv_path = os.path.join(report_dir, "benchmark_summary.csv")
    full_df.to_csv(full_csv_path, index=False)

    # 3. Tạo file Markdown hoàn chỉnh
    md_path = os.path.join(report_dir, "benchmark_summary.md")
    md_content = "# Báo Cáo Nghiệm Thu Thực Nghiệm (Traffic FL Benchmark - METR-LA)\n\n"
    md_content += "> Đơn vị đo lường: Vận tốc tính theo dặm/giờ (mph), MAPE tính theo phần trăm (%).\n"
    md_content += "> Dữ liệu thực nghiệm thu thập từ 21 luồng huấn luyện thực tế trên đồ thị METR-LA (207 cảm biến).\n\n"

    md_content += "## 1. Bảng So Sánh Hiệu Năng Đa Chân Trời (Multi-Horizon Benchmark)\n\n"
    for idx, m_name in enumerate(("STGCN", "GRU", "LSTM"), start=1):
        md_content += f"### 1.{idx} Mô hình {m_name}\n\n"
        m_df = per_model_horizon_dfs.get(m_name, pd.DataFrame())
        if not m_df.empty:
            md_content += _df_to_markdown(m_df) + "\n\n"
        else:
            md_content += f"*Chưa có dữ liệu đánh giá đa chân trời cho {m_name}.*\n\n"
    md_content += "*Ghi chú:* Chân trời 15 min (bước 3), 30 min (bước 6), 60 min (bước 12) và Overall (trung bình 12 bước).\n\n"

    md_content += "## 2. Bảng Tổng Hợp 21 Luồng Huấn Luyện Toàn Mạng (STGCN vs GRU vs LSTM)\n\n"
    md_content += _df_to_markdown(full_df)
    md_content += "\n\n"
    md_content += "- **Worst-Decile MAE**: Sai số trung bình tại 10% nút có lỗi dự báo lớn nhất toàn mạng (21 nút).\n"
    md_content += "- **Fairness Gap**: Tỷ số Worst-Decile MAE / Best-Decile MAE (giá trị càng nhỏ mô hình càng công bằng).\n\n"

    md_content += "## 3. Các Biểu Đồ Trực Quan Hóa Đi Kèm\n\n"
    md_content += "1. **Đường cong hội tụ so sánh**: `reports/convergence_comparison.png`\n"
    md_content += "2. **Phân phối sai số & tính công bằng (Boxplot)**: `reports/fairness_error_distribution.png`\n"
    md_content += "3. **Dự báo chuỗi thời gian 24h vs Thực tế**: `reports/prediction_vs_ground_truth.png`\n"
    md_content += "4. **So sánh tương quan giữa các mô hình**: `reports/model_comparison.png`\n"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\n[XUẤT BÁO CÁO] Đã lưu thành công các báo cáo chuẩn khoa học tại:")
    print(f"  + {full_csv_path}")
    print(f"  + {h_all_csv_path}")
    for p in per_model_csv_paths:
        print(f"  + {p}")
    print(f"  + {md_path}")


# =====================================================================
# 5. MAIN PIPELINE
# =====================================================================

def run_reports_pipeline(log_dir: str = "logs", report_dir: str = "reports", force_mock: bool = False):
    """Điểm kích hoạt toàn bộ quy trình Task 3.3 trên dữ liệu log thật."""
    os.makedirs(report_dir, exist_ok=True)

    summary_file = os.path.join(log_dir, "summary.csv")
    if not os.path.exists(summary_file) or force_mock:
        print("[THÔNG BÁO] Chưa tìm thấy file log thật summary.csv hoặc bật cờ --mock.")
        return

    print("\n" + "=" * 70)
    print(" TASK 3.3: PIPELINE PHÂN TÍCH & TRỰC QUAN HÓA TRÊN LOG THẬT")
    print("=" * 70)

    # 1. Nạp log và config
    cfg = yaml.safe_load(open("configs/config.yaml", "r", encoding="utf-8"))
    summary_df, logs_dict = load_real_logs(log_dir)
    print(f"-> Đã nạp thành công summary.csv ({len(summary_df)} runs) và {len(logs_dict)} tệp json chi tiết.")

    # 2. Nạp dữ liệu đồ thị và scaler
    data_dict = load_metr_la("data/processed/METR-LA")
    scaler = load_scaler("data/processed/METR-LA/scaler.pkl")

    # 3. Đánh giá đa chân trời (STGCN, GRU, LSTM) và chuẩn bị chuỗi thời gian 24h
    horizon_rows, predictions_24h_dict, y_true_24h = evaluate_models_horizons(
        cfg=cfg,
        data_dict=data_dict,
        scaler=scaler,
        logs_dict=logs_dict,
        models=("STGCN", "GRU", "LSTM"),
        cache_dir=log_dir,
    )

    # 4. Tính mốc tham chiếu Local (Validation MAE) và xuất các biểu đồ trực quan hóa
    print("\n[TRỰC QUAN HÓA] Đang tính mốc tham chiếu Local và tạo biểu đồ vào reports/ ...")
    local_val_baselines = compute_local_val_baselines(
        cfg=cfg,
        data_dict=data_dict,
        scaler=scaler,
        logs_dict=logs_dict,
        cache_dir=log_dir,
    )
    plot_real_convergence(logs_dict, report_dir, local_val_baselines=local_val_baselines)
    plot_real_fairness_distribution(logs_dict, report_dir)
    plot_real_time_series(y_true_24h, predictions_24h_dict, os.path.join(report_dir, "prediction_vs_ground_truth.png"))
    plot_model_comparison(summary_df, report_dir)

    # 5. Xuất các bảng báo cáo
    build_and_export_real_benchmark_reports(summary_df, logs_dict, horizon_rows, report_dir)

    print("\n" + "=" * 70)
    print(" HOÀN THÀNH TOÀN DIỆN TASK 3.3 TRÊN LOG THẬT!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 3.3: Benchmark Reports on Real Logs")
    parser.add_argument("--log-dir", type=str, default="logs", help="Thư mục chứa log")
    parser.add_argument("--report-dir", type=str, default="reports", help="Thư mục xuất báo cáo")
    parser.add_argument("--mock", action="store_true", help="Bắt buộc chạy với dữ liệu giả lập mẫu")
    args = parser.parse_args()

    run_reports_pipeline(log_dir=args.log_dir, report_dir=args.report_dir, force_mock=args.mock)
