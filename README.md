# Traffic FL Benchmark 

Hệ thống Benchmark Federated Learning (Học liên kết) cho bài toán dự báo chuỗi thời gian không-thời gian trên mạng lưới giao thông (Spatio-Temporal Traffic Forecasting trên tập dữ liệu METR-LA).

---

## 1. Cấu trúc Dự án

```text
traffic-fl-benchmark/
├── configs/                  # File cấu hình trung tâm (YAML)
│   ├── config.yaml           # Cấu hình siêu tham số toàn hệ thống
│   ├── dataset/              # Cấu hình tập dữ liệu
│   └── non_iid/              # Cấu hình các kịch bản Non-IID (spatial_skew.yaml, temporal_shift.yaml)
├── data/
│   ├── raw/
    |    |-METR-LA/           # Dữ liệu gốc
│   └── processed/            # Dữ liệu sau khi xử lý & chuẩn hóa
├── splits/                   # Chỉ số phân chia dữ liệu Non-IID (.json) và biểu đồ phân phối (.png)
├── src/
│   ├── data/
│   │   ├── dataset.py        # Tiền xử lý, Z-score, sliding window, ma trận kề A
│   │   └── partition.py      # Phân rã đồ thị K-client, sinh kịch bản Spatial Skew & Temporal Shift
│   ├── models/
│   │   ├── base.py           # BaseForecaster trừu tượng (chuẩn hóa tensor 4D)
│   │   ├── temporal.py       # GRU / LSTM
│   │   └── spatio_temporal.py# STGCN
│   ├── federated/
│   │   ├── client.py         # ClientNode (hỗ trợ FedAvg & FedProx)
│   │   ├── server.py         # FederatedServer (Tổng hợp mô hình FedAvg)
│   │   └── trainer.py        # Quản lý vòng lặp huấn luyện FL
│   └── utils/
│       ├── seed.py           # Khóa seed ngẫu nhiên (Reproducibility)
│       ├── metrics.py        # Các hàm đánh giá (MAE, RMSE, MAPE)
│       └── post_process.py   # Xử lý hậu kỳ, tính Fairness metrics, đa chân trời & trực quan hóa
├── reports/                  # Báo cáo tổng hợp (.md, .csv) & biểu đồ khoa học (.png)
│   └── LaTeX/                # Báo cáo đồ án dưới dạng LaTeX
├── run.py                    # Script điều phối huấn luyện (Centralized, Local, Federated)
├── generate_reports.py       # Script tự động tổng hợp benchmark & xuất biểu đồ từ log
└── tests/                    # Bộ kiểm thử đơn vị mô-đun
    ├── test_fl_core.py       # Kiểm thử hạ tầng FL, ClientNode, FedAvg, FedProx
    ├── test_patrition.py     # Kiểm thử kịch bản Non-IID tích hợp với PeMS pipeline
    ├── test_partition.py     # Kiểm thử độc lập thuật toán phân rã Non-IID và vẽ biểu đồ
    └── test_post_process.py  # Kiểm thử module xử lý hậu kỳ, chỉ số công bằng & vẽ biểu đồ
```

---

## 2. Hướng dẫn Cài đặt Môi trường

Yêu cầu Python >= 3.10. Cài đặt các thư viện phụ thuộc:

```bash
pip install -r requirements.txt
```

---

## 3. Hướng dẫn Chạy Kiểm thử (Running Tests)

> [!IMPORTANT]
> Khi chạy các script kiểm thử từ thư mục gốc, cần thiết lập `PYTHONPATH=.` để Python nhận diện được package `src`.
> Trên Windows PowerShell, khuyến nghị thiết lập thêm `PYTHONIOENCODING="utf-8"` để hiển thị đúng ký tự tiếng Việt.

### 3.1. Chạy trên Windows (PowerShell)

#### Test 1: Kiểm thử Hạ tầng FL Cốt lõi 
Kiểm tra khả năng tái lập (Seed), interface `BaseForecaster`, kích thước tensor 4D, huấn luyện `ClientNode` (cả FedAvg và FedProx) và tổng hợp `FederatedServer`:
```powershell
$env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"; python tests/test_fl_core.py
```

#### Test 2: Kiểm thử Pipeline Tiền xử lý Dữ liệu PeMS 
Kiểm tra hàm tính ma trận kề ngưỡng Gaussian $A$, phân chia Train/Val/Test tuần tự, Z-score và tạo Sliding Window:
```powershell
$env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"; python tests/test_data_pipeline.py
```
*(Lưu ý: Yêu cầu hoàn thiện Task 1.2 trong `src/data/dataset.py`)*

#### Test 3: Kiểm thử Kịch bản Phân chia Non-IID 
* **Chạy kiểm thử tích hợp:**
  ```powershell
  $env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"; python tests/test_patrition.py
  ```
* **Chạy kiểm thử độc lập & sinh biểu đồ phân bố minh chứng:**
  ```powershell
  $env:PYTHONPATH="."; $env:PYTHONIOENCODING="utf-8"; python tests/test_partition_example.py
  ```
  Lệnh này sẽ tự động:
  1. Kiểm tra gom cụm Spectral Clustering trên đồ thị.
  2. Tạo tệp cấu hình chỉ số `splits/spatial_skew.json` và `splits/temporal_shift.json`.
  3. Đo lường định lượng độ lệch phân phối bằng khoảng cách Wasserstein.
  4. Xuất 2 biểu đồ trực quan hóa tại `splits/spatial_skew_dist.png` và `splits/temporal_shift_dist.png`.

---

### 3.2. Chạy trên Linux / macOS (Bash)

```bash
# 1. FL Core test
PYTHONPATH=. python tests/test_fl_core.py

# 2. Data pipeline test
...
# 3. Non-IID Partition tests
PYTHONPATH=. python tests/test_patrition.py
PYTHONPATH=. python tests/test_partition.py
```

Hoặc chạy toàn bộ test thông qua `pytest`:
```bash
PYTHONPATH=. pytest tests/
```

## 4.Chạy luồng huấn luyện (GRU, LSTM, STGCN) -> 21 lệnh chạy
python run.py --model GRU --mode centralized

python run.py --model GRU --mode local --scenario spatial_skew

python run.py --model GRU --mode local --scenario temporal_shift

python run.py --model GRU --mode federated --algo FedAvg --scenario spatial_skew 

python run.py --model GRU --mode federated --algo FedAvg --scenario temporal_shift

python run.py --model GRU --mode federated --algo FedProx --scenario spatial_skew

python run.py --model GRU --mode federated --algo FedProx --scenario temporal_shift

**Lưu ý: Với model khác chỉ cần đổi tên model sau --model trong lệnh. VD: python run.py --model LSTM --mode federated --algo FedAvg --scenario temporal_shift**

---

## 5. Xuất Báo Cáo & Trực Quan Hóa Kết Quả (Task 3.3 - Reports & Visualizations)

Sau khi chạy xong các luồng huấn luyện từ `run.py`, toàn bộ lịch sử loss, metrics kiểm thử và checkpoint sẽ được lưu tại `logs/` và `checkpoints/`. Script `generate_reports.py` sẽ tự động phân tích dữ liệu log thật, đánh giá đa chân trời và xuất toàn bộ bảng biểu, biểu đồ khoa học vào thư mục `reports/`.

### 5.1. Lệnh Thực Thi

* **Trên Windows (PowerShell):**
  ```powershell
  $env:PYTHONPATH="."
  python generate_reports.py
  ```

* **Trên Linux / macOS (Bash):**
  ```bash
  PYTHONPATH=. python generate_reports.py
  ```

* **Các tham số tùy chọn:**
  - `--log-dir`: Thư mục chứa các tệp log và `summary.csv` (mặc định: `logs`).
  - `--report-dir`: Thư mục xuất báo cáo và biểu đồ (mặc định: `reports`).
  - `--mock`: Bắt buộc chạy ở chế độ giả lập mẫu (dành cho kiểm thử khi chưa có log huấn luyện).

---

### 5.2. Các Sản Phẩm Kết Quả Xuất Ra (`reports/`)

#### 1. Bảng Dữ Liệu Nghiệm Thu
* **[`reports/benchmark_summary.md`](reports/benchmark_summary.md)**: Báo cáo định dạng Markdown chuẩn khoa học, gồm:
  - *Bảng 1 (STGCN Multi-Horizon)*: Đánh giá chi tiết hiệu năng theo từng mốc chân trời dự báo: 15 phút (bước 3), 30 phút (bước 6), 60 phút (bước 12) và Overall (trung bình 12 bước).
  - *Bảng 2 (Full Benchmark Table)*: Tổng hợp toàn bộ 21 luồng thực nghiệm so sánh đối đầu giữa **STGCN vs GRU vs LSTM** qua các chế độ **Centralized, Local, FedAvg, FedProx** trên cả 2 kịch bản Non-IID **Spatial Skew** và **Temporal Shift**.
* **[`reports/benchmark_summary.csv`](reports/benchmark_summary.csv)**: Bảng dữ liệu tổng hợp 21 luồng thực nghiệm dạng CSV.
* **[`reports/benchmark_horizons_stgcn.csv`](reports/benchmark_horizons_stgcn.csv)**: Bảng bóc tách chi tiết đa chân trời của STGCN dạng CSV.

#### 2. Hệ Thống 4 Biểu Đồ Trực Quan Hóa Khoa Học
* **[`reports/convergence_comparison.png`](reports/convergence_comparison.png)**: Đồ thị đường cong hội tụ (Validation MAE) qua các vòng giao tiếp (Rounds/Epochs) trên cả 2 kịch bản Spatial Skew và Temporal Shift, thể hiện tính ổn định vượt trội của FedProx so với FedAvg.
* **[`reports/fairness_error_distribution.png`](reports/fairness_error_distribution.png)**: Biểu đồ hộp (Boxplot) thể hiện phân phối sai số MAE của toàn bộ $207$ nút cảm biến, kèm vạch phân vị $90\%$ (Worst-Decile) minh chứng tính công bằng của mô hình giữa các khu vực.
* **[`reports/prediction_vs_ground_truth.png`](reports/prediction_vs_ground_truth.png)**: Chuỗi thời gian 24 giờ ($288$ bước) so sánh Thực tế (Ground Truth) vs Centralized vs FedProx vs FedAvg vs Local tại 3 nút giao thông đặc trưng:
  - *Sensor #66*: Nút giao thông ùn tắc biến động mạnh.
  - *Sensor #57*: Nút lưu lượng trung bình.
  - *Sensor #16*: Nút cao tốc lưu lượng ổn định.
* **[`reports/model_comparison.png`](reports/model_comparison.png)**: Biểu đồ cột nhóm so sánh hiệu năng trực diện giữa **STGCN, GRU và LSTM** trên các chế độ học, khẳng định ưu thế của mạng tích chập đồ thị STGCN trong việc nắm bắt cấu trúc không gian.


