# Báo Cáo Nghiệm Thu Thực Nghiệm (Traffic FL Benchmark - METR-LA)

> Đơn vị đo lường: Vận tốc tính theo dặm/giờ (mph), MAPE tính theo phần trăm (%).
> Dữ liệu thực nghiệm thu thập từ 21 luồng huấn luyện thực tế trên đồ thị METR-LA (207 cảm biến).

## 1. Bảng So Sánh Hiệu Năng Đa Chân Trời (Multi-Horizon Benchmark)

### 1.1 Mô hình STGCN

| Model | Mode        | Algorithm | Scenario       | Horizon | MAE (mph) | RMSE (mph) | MAPE (%) | Worst-Node MAE | Worst-Decile MAE | Fairness Gap |
| ----- | ----------- | --------- | -------------- | ------- | --------- | ---------- | -------- | -------------- | ---------------- | ------------ |
| STGCN | centralized | Adam      | none           | 15 min  | 3.5524    | 7.2869     | 9.05     | 6.4791         | 5.4147           | 2.527        |
| STGCN | centralized | Adam      | none           | 30 min  | 4.4202    | 8.941      | 11.72    | 8.2239         | 6.9087           | 2.6927       |
| STGCN | centralized | Adam      | none           | 60 min  | 5.6867    | 10.6159    | 15.37    | 10.6413        | 9.0491           | 2.7585       |
| STGCN | centralized | Adam      | none           | Overall | 4.4322    | 8.8509     | 11.68    | 8.1212         | 6.8673           | 2.6138       |
| STGCN | federated   | FedAvg    | spatial_skew   | 15 min  | 5.0657    | 8.0106     | 11.4     | 8.4831         | 6.9105           | 1.9879       |
| STGCN | federated   | FedAvg    | spatial_skew   | 30 min  | 5.8696    | 9.7329     | 13.89    | 10.2205        | 8.4382           | 2.1649       |
| STGCN | federated   | FedAvg    | spatial_skew   | 60 min  | 7.9102    | 11.8956    | 18.7     | 13.1453        | 11.2693          | 2.0694       |
| STGCN | federated   | FedAvg    | spatial_skew   | Overall | 6.0451    | 9.7577     | 14.13    | 10.1282        | 8.517            | 2.0634       |
| STGCN | federated   | FedProx   | spatial_skew   | 15 min  | 4.7661    | 8.0162     | 11.61    | 9.6019         | 6.9895           | 2.0964       |
| STGCN | federated   | FedProx   | spatial_skew   | 30 min  | 6.0522    | 9.9737     | 15.25    | 11.6623        | 9.0397           | 2.1512       |
| STGCN | federated   | FedProx   | spatial_skew   | 60 min  | 7.4325    | 11.9963    | 19.58    | 14.6006        | 11.5816          | 2.3289       |
| STGCN | federated   | FedProx   | spatial_skew   | Overall | 5.8625    | 9.8777     | 14.91    | 11.6417        | 8.8617           | 2.2007       |
| STGCN | local       | Adam      | spatial_skew   | 15 min  | 6.2745    | 9.6781     | 14.88    | 13.3238        | 9.6726           | 2.8216       |
| STGCN | local       | Adam      | spatial_skew   | 30 min  | 7.4955    | 11.5246    | 17.9     | 15.0171        | 11.4119          | 2.8225       |
| STGCN | local       | Adam      | spatial_skew   | 60 min  | 9.4303    | 13.7802    | 22.51    | 17.9373        | 14.2595          | 2.8748       |
| STGCN | local       | Adam      | spatial_skew   | Overall | 7.5609    | 11.5749    | 18.0     | 15.144         | 11.4643          | 2.7988       |
| STGCN | federated   | FedAvg    | temporal_shift | 15 min  | 3.5626    | 7.2763     | 8.98     | 6.3389         | 5.4082           | 2.4273       |
| STGCN | federated   | FedAvg    | temporal_shift | 30 min  | 4.5134    | 8.9634     | 11.79    | 8.0555         | 6.8995           | 2.5076       |
| STGCN | federated   | FedAvg    | temporal_shift | 60 min  | 5.7137    | 10.5791    | 15.3     | 10.4081        | 8.9099           | 2.6248       |
| STGCN | federated   | FedAvg    | temporal_shift | Overall | 4.4533    | 8.8468     | 11.63    | 7.9538         | 6.8007           | 2.5038       |
| STGCN | federated   | FedProx   | temporal_shift | 15 min  | 3.6327    | 7.5199     | 8.98     | 6.3758         | 5.4518           | 2.4175       |
| STGCN | federated   | FedProx   | temporal_shift | 30 min  | 4.6446    | 9.3194     | 11.9     | 8.0159         | 7.0037           | 2.457        |
| STGCN | federated   | FedProx   | temporal_shift | 60 min  | 6.0416    | 11.2234    | 16.05    | 11.3751        | 9.3018           | 2.598        |
| STGCN | federated   | FedProx   | temporal_shift | Overall | 4.615     | 9.2628     | 11.89    | 7.9892         | 6.9737           | 2.4708       |
| STGCN | local       | Adam      | temporal_shift | 15 min  | 3.7194    | 7.6586     | 9.33     | 6.5069         | 5.5954           | 2.438        |
| STGCN | local       | Adam      | temporal_shift | 30 min  | 4.6396    | 9.5363     | 12.13    | 8.3337         | 7.134            | 2.5943       |
| STGCN | local       | Adam      | temporal_shift | 60 min  | 6.0177    | 11.4248    | 16.46    | 11.5713        | 9.5497           | 2.7872       |
| STGCN | local       | Adam      | temporal_shift | Overall | 4.6604    | 9.4578     | 12.23    | 8.3544         | 7.1493           | 2.5726       |

### 1.2 Mô hình GRU

| Model | Mode        | Algorithm | Scenario       | Horizon | MAE (mph) | RMSE (mph) | MAPE (%) | Worst-Node MAE | Worst-Decile MAE | Fairness Gap |
| ----- | ----------- | --------- | -------------- | ------- | --------- | ---------- | -------- | -------------- | ---------------- | ------------ |
| GRU   | centralized | Adam      | none           | 15 min  | 3.7257    | 7.5757     | 9.87     | 6.6109         | 5.8239           | 2.6562       |
| GRU   | centralized | Adam      | none           | 30 min  | 4.7647    | 9.5113     | 12.93    | 8.7492         | 7.5655           | 2.7418       |
| GRU   | centralized | Adam      | none           | 60 min  | 6.4455    | 11.6464    | 17.74    | 12.7624        | 10.2957          | 2.7026       |
| GRU   | centralized | Adam      | none           | Overall | 4.8121    | 9.4742     | 13.03    | 8.8579         | 7.5765           | 2.6648       |
| GRU   | federated   | FedAvg    | spatial_skew   | 15 min  | 4.5071    | 7.7948     | 10.59    | 7.5258         | 6.2807           | 2.0803       |
| GRU   | federated   | FedAvg    | spatial_skew   | 30 min  | 5.7351    | 9.6326     | 13.86    | 9.9056         | 8.0071           | 2.0797       |
| GRU   | federated   | FedAvg    | spatial_skew   | 60 min  | 7.2218    | 11.4894    | 18.02    | 12.9561        | 10.3977          | 2.1307       |
| GRU   | federated   | FedAvg    | spatial_skew   | Overall | 5.6283    | 9.5262     | 13.67    | 9.7643         | 7.8891           | 2.0754       |
| GRU   | federated   | FedProx   | spatial_skew   | 15 min  | 4.256     | 7.9345     | 10.21    | 6.7765         | 6.0422           | 2.0499       |
| GRU   | federated   | FedProx   | spatial_skew   | 30 min  | 5.5074    | 9.9603     | 13.49    | 9.3042         | 7.8545           | 2.1227       |
| GRU   | federated   | FedProx   | spatial_skew   | 60 min  | 7.4993    | 12.1774    | 18.71    | 13.2759        | 10.8277          | 2.1769       |
| GRU   | federated   | FedProx   | spatial_skew   | Overall | 5.5561    | 9.9402     | 13.62    | 9.3999         | 7.8967           | 2.0972       |
| GRU   | local       | Adam      | spatial_skew   | 15 min  | 5.403     | 8.9522     | 11.92    | 8.9585         | 7.9045           | 2.4959       |
| GRU   | local       | Adam      | spatial_skew   | 30 min  | 6.26      | 10.5401    | 14.62    | 10.4597        | 9.1057           | 2.4657       |
| GRU   | local       | Adam      | spatial_skew   | 60 min  | 8.2542    | 12.7995    | 19.74    | 14.1552        | 11.9698          | 2.4609       |
| GRU   | local       | Adam      | spatial_skew   | Overall | 6.3934    | 10.5861    | 14.88    | 10.6746        | 9.2551           | 2.423        |
| GRU   | federated   | FedAvg    | temporal_shift | 15 min  | 3.8171    | 7.5464     | 9.75     | 6.4911         | 5.7626           | 2.2942       |
| GRU   | federated   | FedAvg    | temporal_shift | 30 min  | 4.9215    | 9.4125     | 13.01    | 9.0083         | 7.5459           | 2.3584       |
| GRU   | federated   | FedAvg    | temporal_shift | 60 min  | 6.4831    | 11.3822    | 17.61    | 12.6798        | 10.1074          | 2.4044       |
| GRU   | federated   | FedAvg    | temporal_shift | Overall | 4.9189    | 9.3617     | 12.98    | 8.9769         | 7.5015           | 2.3223       |
| GRU   | federated   | FedProx   | temporal_shift | 15 min  | 3.757     | 7.7417     | 9.48     | 6.527          | 5.7175           | 2.4449       |
| GRU   | federated   | FedProx   | temporal_shift | 30 min  | 4.862     | 9.6955     | 12.73    | 8.6649         | 7.4854           | 2.5257       |
| GRU   | federated   | FedProx   | temporal_shift | 60 min  | 6.5716    | 11.8516    | 17.69    | 12.7034        | 10.2936          | 2.6396       |
| GRU   | federated   | FedProx   | temporal_shift | Overall | 4.9071    | 9.688      | 12.82    | 8.7477         | 7.5075           | 2.4839       |
| GRU   | local       | Adam      | temporal_shift | 15 min  | 3.7588    | 7.8782     | 9.5      | 6.6005         | 5.7553           | 2.5591       |
| GRU   | local       | Adam      | temporal_shift | 30 min  | 4.7665    | 9.7848     | 12.56    | 8.548          | 7.4474           | 2.6938       |
| GRU   | local       | Adam      | temporal_shift | 60 min  | 6.3921    | 11.81      | 17.44    | 12.4503        | 10.197           | 2.8053       |
| GRU   | local       | Adam      | temporal_shift | Overall | 4.8206    | 9.7296     | 12.72    | 8.6166         | 7.4918           | 2.6446       |

### 1.3 Mô hình LSTM

| Model | Mode        | Algorithm | Scenario       | Horizon | MAE (mph) | RMSE (mph) | MAPE (%) | Worst-Node MAE | Worst-Decile MAE | Fairness Gap |
| ----- | ----------- | --------- | -------------- | ------- | --------- | ---------- | -------- | -------------- | ---------------- | ------------ |
| LSTM  | centralized | Adam      | none           | 15 min  | 3.7051    | 7.9934     | 9.09     | 6.495          | 5.6541           | 2.5737       |
| LSTM  | centralized | Adam      | none           | 30 min  | 4.726     | 9.9705     | 12.13    | 8.3853         | 7.2967           | 2.6591       |
| LSTM  | centralized | Adam      | none           | 60 min  | 6.4395    | 11.9521    | 17.32    | 12.2794        | 10.1431          | 2.7238       |
| LSTM  | centralized | Adam      | none           | Overall | 4.8074    | 9.8642     | 12.41    | 8.4254         | 7.3885           | 2.5914       |
| LSTM  | federated   | FedAvg    | spatial_skew   | 15 min  | 5.3896    | 8.2925     | 11.68    | 7.9837         | 6.9071           | 1.7703       |
| LSTM  | federated   | FedAvg    | spatial_skew   | 30 min  | 6.3314    | 10.0913    | 14.44    | 9.8284         | 8.3625           | 1.8397       |
| LSTM  | federated   | FedAvg    | spatial_skew   | 60 min  | 8.1317    | 12.2105    | 19.2     | 13.4175        | 11.1485          | 1.9527       |
| LSTM  | federated   | FedAvg    | spatial_skew   | Overall | 6.519     | 10.1134    | 14.76    | 10.0655        | 8.5338           | 1.824        |
| LSTM  | federated   | FedProx   | spatial_skew   | 15 min  | 4.0139    | 7.896      | 9.96     | 6.6395         | 5.8781           | 2.2176       |
| LSTM  | federated   | FedProx   | spatial_skew   | 30 min  | 5.3914    | 9.9995     | 13.37    | 9.2017         | 7.7679           | 2.1612       |
| LSTM  | federated   | FedProx   | spatial_skew   | 60 min  | 7.4345    | 12.3342    | 18.59    | 13.2603        | 10.7823          | 2.1968       |
| LSTM  | federated   | FedProx   | spatial_skew   | Overall | 5.4115    | 9.9811     | 13.48    | 9.3319         | 7.7998           | 2.1618       |
| LSTM  | local       | Adam      | spatial_skew   | 15 min  | 5.2721    | 9.0151     | 11.64    | 8.6345         | 7.5242           | 2.3677       |
| LSTM  | local       | Adam      | spatial_skew   | 30 min  | 6.6787    | 11.0807    | 15.22    | 10.9711        | 9.5266           | 2.4054       |
| LSTM  | local       | Adam      | spatial_skew   | 60 min  | 8.4363    | 13.1699    | 20.11    | 14.8187        | 12.2291          | 2.4971       |
| LSTM  | local       | Adam      | spatial_skew   | Overall | 6.5683    | 10.9386    | 15.11    | 10.8671        | 9.3605           | 2.3739       |
| LSTM  | federated   | FedAvg    | temporal_shift | 15 min  | 3.7187    | 7.5232     | 9.55     | 6.5623         | 5.7208           | 2.426        |
| LSTM  | federated   | FedAvg    | temporal_shift | 30 min  | 4.7893    | 9.3388     | 12.71    | 8.8681         | 7.4438           | 2.4706       |
| LSTM  | federated   | FedAvg    | temporal_shift | 60 min  | 6.3393    | 11.1607    | 17.29    | 12.5976        | 9.9704           | 2.4786       |
| LSTM  | federated   | FedAvg    | temporal_shift | Overall | 4.8121    | 9.2381     | 12.74    | 8.91           | 7.4191           | 2.4046       |
| LSTM  | federated   | FedProx   | temporal_shift | 15 min  | 3.7556    | 7.7721     | 9.56     | 6.5583         | 5.7432           | 2.4751       |
| LSTM  | federated   | FedProx   | temporal_shift | 30 min  | 4.8413    | 9.7035     | 12.84    | 8.7647         | 7.5571           | 2.6042       |
| LSTM  | federated   | FedProx   | temporal_shift | 60 min  | 6.5359    | 11.8118    | 17.94    | 12.9291        | 10.4554          | 2.7431       |
| LSTM  | federated   | FedProx   | temporal_shift | Overall | 4.8945    | 9.6628     | 12.98    | 8.9061         | 7.5935           | 2.5538       |
| LSTM  | local       | Adam      | temporal_shift | 15 min  | 3.7654    | 7.8798     | 9.62     | 6.6794         | 5.8002           | 2.6152       |
| LSTM  | local       | Adam      | temporal_shift | 30 min  | 4.7873    | 9.8309     | 12.69    | 8.7133         | 7.5104           | 2.7296       |
| LSTM  | local       | Adam      | temporal_shift | 60 min  | 6.3991    | 11.9693    | 17.44    | 12.4511        | 10.2221          | 2.8406       |
| LSTM  | local       | Adam      | temporal_shift | Overall | 4.8417    | 9.8073     | 12.8     | 8.715          | 7.5406           | 2.661        |

*Ghi chú:* Chân trời 15 min (bước 3), 30 min (bước 6), 60 min (bước 12) và Overall (trung bình 12 bước).

## 2. Bảng Tổng Hợp 21 Luồng Huấn Luyện Toàn Mạng (STGCN vs GRU vs LSTM)

| Model | Mode        | Algorithm | Scenario       | MAE (mph) | RMSE (mph) | MAPE (%) | Worst-Node MAE | Worst-Decile MAE | Fairness Gap |
| ----- | ----------- | --------- | -------------- | --------- | ---------- | -------- | -------------- | ---------------- | ------------ |
| GRU   | centralized | Adam      | Global         | 4.8121    | 9.4742     | 13.03    | 8.8579         | 7.5765           | 2.6648       |
| GRU   | federated   | FedAvg    | spatial_skew   | 5.6283    | 9.5262     | 13.67    | 9.7643         | 7.8892           | 2.0754       |
| GRU   | federated   | FedProx   | spatial_skew   | 5.5562    | 9.9401     | 13.62    | 9.4000         | 7.8967           | 2.0972       |
| GRU   | federated   | FedAvg    | temporal_shift | 4.9189    | 9.3617     | 12.98    | 8.9769         | 7.5015           | 2.3222       |
| GRU   | federated   | FedProx   | temporal_shift | 4.9071    | 9.6880     | 12.82    | 8.7477         | 7.5075           | 2.4839       |
| GRU   | local       | Adam      | spatial_skew   | 6.3934    | 10.5861    | 14.88    | 9.9027         | 8.4821           | 1.8283       |
| GRU   | local       | Adam      | temporal_shift | 4.8206    | 9.7296     | 12.72    | 8.5680         | 7.4877           | 2.6401       |
| LSTM  | centralized | Adam      | Global         | 4.8074    | 9.8641     | 12.41    | 8.4254         | 7.3885           | 2.5914       |
| LSTM  | federated   | FedAvg    | spatial_skew   | 6.5191    | 10.1134    | 14.76    | 10.0655        | 8.5338           | 1.8240       |
| LSTM  | federated   | FedProx   | spatial_skew   | 5.4115    | 9.9811     | 13.48    | 9.3319         | 7.7998           | 2.1619       |
| LSTM  | federated   | FedAvg    | temporal_shift | 4.8121    | 9.2381     | 12.74    | 8.9099         | 7.4191           | 2.4045       |
| LSTM  | federated   | FedProx   | temporal_shift | 4.8945    | 9.6628     | 12.98    | 8.9060         | 7.5934           | 2.5538       |
| LSTM  | local       | Adam      | spatial_skew   | 6.5683    | 10.9386    | 15.11    | 10.0774        | 8.6709           | 1.7744       |
| LSTM  | local       | Adam      | temporal_shift | 4.8417    | 9.8073     | 12.80    | 8.6498         | 7.5331           | 2.6484       |
| STGCN | centralized | Adam      | Global         | 4.4322    | 8.8509     | 11.68    | 8.1212         | 6.8673           | 2.6137       |
| STGCN | federated   | FedAvg    | spatial_skew   | 6.0452    | 9.7577     | 14.13    | 10.1286        | 8.5170           | 2.0634       |
| STGCN | federated   | FedProx   | spatial_skew   | 5.8625    | 9.8777     | 14.91    | 11.6415        | 8.8616           | 2.2006       |
| STGCN | federated   | FedAvg    | temporal_shift | 4.4533    | 8.8468     | 11.63    | 7.9538         | 6.8007           | 2.5038       |
| STGCN | federated   | FedProx   | temporal_shift | 4.6150    | 9.2628     | 11.89    | 7.9892         | 6.9737           | 2.4708       |
| STGCN | local       | Adam      | spatial_skew   | 7.5609    | 11.5749    | 18.00    | 13.8181        | 10.5306          | 1.9621       |
| STGCN | local       | Adam      | temporal_shift | 4.6604    | 9.4578     | 12.23    | 8.2674         | 7.1469           | 2.5637       |

- **Worst-Decile MAE**: Sai số trung bình tại 10% nút có lỗi dự báo lớn nhất toàn mạng (21 nút).
- **Fairness Gap**: Tỷ số Worst-Decile MAE / Best-Decile MAE (giá trị càng nhỏ mô hình càng công bằng).

## 3. Các Biểu Đồ Trực Quan Hóa Đi Kèm

1. **Đường cong hội tụ so sánh**: `reports/convergence_comparison.png`
2. **Phân phối sai số & tính công bằng (Boxplot)**: `reports/fairness_error_distribution.png`
3. **Dự báo chuỗi thời gian 24h vs Thực tế**: `reports/prediction_vs_ground_truth.png`
4. **So sánh tương quan giữa các mô hình**: `reports/model_comparison.png`
