# Lưu kết quả training: mỗi run một thư mục

- **Ngày:** 2026-09-30
- **Code:** `mmd_core/tracking.py` (mới), `mmd_core/training/trainer.py`, `mmd_core/pipeline.py`, `mmd_core/utils/checkpoint.py`, script của cả 2 project, notebook 03/04 của FB Ads.

---

## 1. Cấu trúc

```
projects/<dataset>/runs/
├── index.csv                           mỗi run 1 dòng (run mới nhất nằm cuối)
├── comparison.* / ablation_table.*     bảng tổng hợp (compare.py / aggregate_results.py)
├── _dry_run/                           dry run, cùng cấu trúc, không vào index, git-ignored
├── _archive/                           (FB Ads) output cũ, có README giải thích
└── <experiment>/s<seed>_<YYYYmmdd-HHMMSS>/
    ├── config.yaml                     config đã resolve (kể cả pos_rate lấy từ train)
    ├── meta.json                       commit git + cờ dirty, md5 dữ liệu, môi trường, số tham số, thời gian, trạng thái
    ├── history.csv                     mỗi epoch: phase, lr, train loss/AUC/F1@0.5/acc@0.5, val loss/AUC/F1/acc/threshold, is_best
    ├── predictions_val.csv / _test.csv sample_id, label, proba (checkpoint tốt nhất)
    ├── metrics.json                    kết quả cuối (cùng các key mà run_experiment trả về)
    ├── curves.png                      hình xem nhanh từ history.csv
    ├── train.log                       log dạng text, riêng cho run này
    └── checkpoints/best.pt | last.pt   best = chỉ trọng số; last = toàn bộ trạng thái để resume (git-ignored)
```

Trạng thái trong index: `success`, `failed`, `interrupted`, `blocked` (bị leakage gate chặn), `legacy` (run cũ đã di chuyển sang).

## 2. Hành vi mới

| Trước | Bây giờ |
|---|---|
| Lưu checkpoint mỗi epoch, kèm optimizer (Text-CNN 1,3 GB/run; model chính khoảng 75 GB/run) | `best.pt` chỉ trọng số, `last.pt` ghi đè mỗi epoch (Text-CNN khoảng 150 MB) |
| Metric từng epoch của mọi run ghi chung vào `outputs/logs/metrics.jsonl`, không có tên run | `history.csv` riêng cho từng run |
| Không có metric trên tập train, không có val loss | train AUC/F1/acc (lấy từ logit trong lúc train, không chạy thêm pass nào), val loss cùng objective với train |
| Không lưu prediction | `predictions_{val,test}.csv` |
| `--resume` chỉ nạp lại trọng số | `--resume <run dir>` phục hồi đủ optimizer, scheduler, scaler, early stopping, phase 2 và RNG. Test chứng minh run bị ngắt ở epoch 3 rồi resume cho `history.csv` **giống hệt** run chạy liền |
| Kết quả nằm ở `experiments/<run>/` và bản sao ở `outputs/<run>/results.json` | một thư mục duy nhất + `index.csv` |
| Chạy lại thì ghi đè | thư mục có timestamp; index giữ lại mọi lần chạy |

Kiểm chứng: TF-IDF LR/SVM và Text-CNN của GossipCop được chạy lại theo cấu trúc mới và cho **cùng con số** như trước (xem §4). Regression snapshot 13/13 giống hệt.

## 3. Lỗi cũ phát hiện trong lúc làm

| # | Lỗi | Hậu quả | Xử lý |
|---|---|---|---|
| 1 | `get_logger` trả về ngay nếu logger đã có handler | khi chạy nhiều run trong một tiến trình, log của run sau bị ghi vào `training.log` của run đầu | mỗi run gắn file handler riêng và gỡ ra khi xong |
| 2 | Notebook 04 đọc `predictions.npy`, nhưng không code nào tạo ra file này; khi thiếu thì âm thầm dùng `np.random` | **hình phân tích lỗi của FB Ads được vẽ từ dữ liệu ngẫu nhiên** (100 mẫu mock) | hình được chuyển vào `_archive/error_analysis_figures_MOCK_DATA/`; notebook giờ đọc `predictions_test.csv` và báo lỗi nếu thiếu, dùng threshold đã tune trên val thay cho 0.5 |
| 3 | Notebook 03 vẽ training curve từ các key `val_loss` / `val_f1_macro`, nhưng Trainer chưa bao giờ ghi hai key này | biểu đồ training curve luôn rỗng | đọc từ `history.csv` |
| 4 | Hai file kết quả của cùng các run FB Ads 2026-05-24 cho số khác nhau (`full` F1 0.8305 vs 0.7954; `text_only` lệch đúng 0,03) | không biết số nào đúng | ghi lại trong `_archive/README.md`; đằng nào cũng phải chạy lại (runbook §1) |
| 5 | Notebook 03/04 dựa vào output đã lưu từ lần chạy mock/cũ | trông như có kết quả | đã xoá output của 2 notebook |

## 4. Dọn dẹp

**FB Ads**
- 11 run ablation và 1 run `train.py` (2026-05-24) → `runs/<mode>/legacy_20260524/` (metrics.json, meta.json, best.pt chỉ trọng số) với trạng thái `legacy`. `text_metadata` được ghi `failed` (lỗi verify, đã sửa ở 282c9a4).
- `experiments/` (13 GB) và `outputs/<run>/` đã xoá sau khi di chuyển. Các file khác → `runs/_archive/` (xem README trong đó).
- `outputs/` giờ chỉ còn `figures/results/` (hình của notebook) và `logs/` (log chuẩn bị dữ liệu).
- `aggregate_results.py --include-legacy` vẫn tạo được bảng từ các run legacy.

**GossipCop**
- TF-IDF LR/SVM và Text-CNN được chạy lại vào `runs/`; `experiments/` + `outputs/` cũ đã xoá.

## 5. Visualize

- `curves.png` được tạo tự động cuối mỗi run để kiểm tra nhanh (loss, AUC, F1, accuracy của train và val; đánh dấu epoch tốt nhất và điểm bắt đầu phase 2).
- Hình cho luận văn làm trong notebook từ `history.csv` / `predictions_*.csv` qua `mmd_core.tracking.load_*`.

## 6. Git

Được track: `index.csv`, config, meta, history, prediction, metrics, curves. Bị ignore: `**/runs/**/checkpoints/`, `**/runs/_dry_run/`, `*.log` (quy tắc có sẵn).
