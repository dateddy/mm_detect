# Audit — Refactor Phase A: tách `mmd_core`

- **Branch:** `refactor/mmd-core` (tách từ `main` @ `c2687aa`, chưa push, chưa merge)
- **Ngày:** 2026-09-29
- **Phạm vi:** Phase A trong kế hoạch (A0 → A5). Phase B (GossipCop) chưa bắt đầu.

---

## 1. Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Model có bị đổi hành vi không | **Không.** Snapshot 13/13 ablation mode khớp tuyệt đối với reference trước refactor (sau A1 và sau A2). |
| Core còn phụ thuộc FB Ads | Không trong đường dựng model. PhoBERT và `0.609` chỉ còn trong 2 file config legacy không được dùng (mục 5). |
| Train/ablation dùng chung pipeline | Có. `mmd_core.pipeline.run_experiment()`; project chỉ cần cung cấp `build_datasets()`. |
| Gradient accumulation | Có. `training.accumulation_steps`, mặc định 1. |
| Test | `tests/test_pipeline.py`: 8/8 pass. `check_configs.py`: pass. Smoke 13/13 mode trên dữ liệu FB thật chạy thông (mục 4.4). |
| Bug có sẵn được phát hiện và sửa | 6 bug trong `run_ablations.py`, `train.py` và `factory.py` (mục 3.1). **Ablation cũ bị ảnh hưởng, và `text_metadata` chưa từng chạy được**: xem 3.1. |

---

## 2. Các commit

| Commit | Bước | Nội dung |
|---|---|---|
| `8cd4412` | A0 | Harness snapshot (`tests/regression/`) và `reference.pt` chụp trên `src/` gốc. Đã chạy 2 lần để xác nhận tính tất định. |
| `dee09b2` | A1 | `git mv` sang `mmd_core/` và `projects/fb_ads_vn/`; sửa 93 import; `.gitignore`, `setup.py`, notebooks. |
| `a794c8e` | A2 | Bỏ fallback PhoBERT và `0.609`; `text_model_name` và `estimated_pos_rate` thành bắt buộc. |
| `e06a4fc` | A4 | Gradient accumulation trong `Trainer`. |
| `1facff6` | A3 | `mmd_core/pipeline.py`, `data/contract.py`, FB `builder.py`; viết lại `train.py` và `run_ablations.py`; `tests/test_pipeline.py`. |
| *(commit A5)* | A5 | Sửa tokenizer (`local_files_only`) và khoảng tham số `text_metadata`; thêm test cho khoảng tham số; README; file audit này. |

### Cấu trúc sau refactor

```
mmd_core/            core dùng chung: models, losses, training, evaluation, utils, config,
                     data/{collate,contract}.py, pipeline.py
projects/fb_ads_vn/  adapter/{builder,dataset,feature_engineering,preprocessing}.py,
                     configs/, scripts/, notebooks/, data/, experiments/, outputs/
tests/               regression/ (snapshot) + test_pipeline.py
```

⚠️ **Thư mục không được git track cũng đã bị di chuyển** (`mv` trên đĩa): `data/`, `experiments/`, `outputs/` đổi thành `projects/fb_ads_vn/{data,experiments,outputs}/`. Tool hoặc đường dẫn nào bên ngoài repo đang trỏ vào vị trí cũ sẽ không tìm thấy file.

---

## 3. Thay đổi hành vi có chủ đích

### 3.1 Bug có sẵn đã sửa (ảnh hưởng tới kết quả)

| # | Vị trí cũ | Bug | Ảnh hưởng | Sau refactor |
|---|---|---|---|---|
| 1 | `scripts/run_ablations.py:331-346` | `CombinedLoss` được tạo 2 lần; lần 2 **thiếu `aux_lambda`**, nên dùng mặc định 0,1 | Bug có từ `e457296` (2026-05-20). Ablation hiện có (`all_ablations.json`, 2026-05-25) chạy khi config vẫn là `aux_lambda: 0.1`, nên **riêng bug này không làm sai số liệu hiện có**. Nhưng từ FIX_SESSION_08 (`745a008`, 2026-07-02, đặt `aux_lambda: 0.0`), mọi ablation mới sẽ **âm thầm** dùng 0,1, trong khi `train.py` dùng 0,0. | Dùng giá trị trong config |
| 2 | `run_ablations.py` | Import `set_seed` nhưng không bao giờ gọi | Ablation không có seed nên không tái lập được | Được seed (`data.random_seed`, mặc định 42) |
| 3 | `run_ablations.py` | Ngưỡng dùng cho test lấy từ **epoch val cuối cùng**, không phải từ checkpoint tốt nhất | F1 trên test của ablation dùng ngưỡng không khớp với model được đánh giá | Nạp best checkpoint, tune ngưỡng trên val, rồi áp dụng cho test |
| 4 | `run_ablations.py --smoke-test` | Đặt `max_steps` / `train_subset`, hai key mà Trainer không đọc | Smoke test thực tế chạy trọn 1 epoch | 2 batch × 2 epoch |
| 6 | `src/models/factory.py` `expected_param_range` | Khoảng kỳ vọng của `text_metadata` là [135M, 137M], nhưng model thật có 134.920.771 tham số (không đổi so với trước refactor) | **Đây là lý do `text_metadata` bị `failed` trong `all_ablations.json` (2026-05-25)**: mode này chưa bao giờ được train qua `run_ablations.py` | Cận dưới hạ xuống 134,5M; có test đối chiếu với số tham số trong `reference.pt` |
| 5 | `train.py --dry_run` | Ghi `config["max_epochs"]` ở cấp gốc, Trainer không đọc | Dry run chạy đủ 30 epoch (mỗi epoch 2 batch) | Ghi đúng vào `training.max_epochs` / `training.patience` |

**Khuyến nghị:** ablation hiện có (`outputs/ablation_results/all_ablations.json`, 2026-05-25, 12 mode, `text_metadata` bị `failed`) bị ảnh hưởng bởi **bug 2 và 3** (không seed; ngưỡng test lấy từ epoch cuối). Các ablation này cũng được train với `aux_lambda = 0.1`, trong khi config hiện tại là 0,0. Nên **chạy lại toàn bộ ablation FB Ads** bằng code mới, để các mode dùng cùng loss và cùng cách chọn ngưỡng với full model, trước khi so sánh với GossipCop. Nên **chạy lại toàn bộ ablation của FB Ads** bằng code mới trước khi so sánh với full model hoặc với GossipCop.

### 3.2 Thay đổi khác

| Thay đổi | Lý do | Rủi ro |
|---|---|---|
| Đường dẫn trong `config.paths` và `output_dir` resolve theo **thư mục project**, không theo CWD | Chạy script từ đâu cũng cho cùng kết quả | Trước đây `run_ablations` resolve `output_dir` và `checkpoint_dir` theo CWD. Nếu bạn từng chạy từ thư mục gốc repo thì vị trí output vẫn tương đương. |
| `train.py` đánh giá test bằng `trainer.evaluate()` thay vì vòng lặp tự viết | Dùng chung một đường code với ablation | `test_metrics.json` có thêm các key per-class. Các key cũ được giữ, kể cả `threshold`. |
| Mỗi run ghi thêm `results/results.json` | Để so sánh giữa các project | Không có |
| Tokenizer không còn dùng `local_files_only=True` | Cache HF của máy này có `refs/main` trỏ tới snapshot PhoBERT **không có vocab**, khiến `run_ablations` cũ lỗi ở mọi mode có text | Cần mạng hoặc cache đầy đủ. Muốn chạy offline thì đặt `HF_HUB_OFFLINE=1`. |
| Trainer (AMP): `scaler.unscale_` chuyển xuống ngay trước clip | Cần thiết cho accumulation | Về số học tương đương khi `accumulation_steps=1` |
| Thiếu `model.text_model_name` hoặc `data.estimated_pos_rate` thì báo `ValueError` | Tránh âm thầm dùng PhoBERT hoặc prior 0,609 cho dataset tiếng Anh | Script đọc config cũ không có 2 key này sẽ lỗi. `base.yaml` của FB có đủ cả hai. |

---

## 4. Bằng chứng kiểm tra

### 4.1 Tính tương đương của model (A0 / A1 / A2)
`tests/regression/snapshot.py` dựng cả 13 mode với seed cố định, rồi so sánh:
- checksum của từng tensor trong `state_dict`, số lượng tham số;
- logits và các output khác ở chế độ eval **và** train (có dropout, seed cố định);
- toàn bộ thành phần của `CombinedLoss`, gồm contrastive và aux.

| Lần so | Kết quả |
|---|---|
| reference và chạy lại trên `src/` (kiểm tra tính tất định) | 13/13 giống hệt |
| reference và `mmd_core` sau A1 | 13/13 giống hệt |
| reference và `mmd_core` sau A2 | 13/13 giống hệt |

Harness không phủ Trainer, pipeline hay scheduler. Phần đó được kiểm tra ở 4.2 và 4.4.

### 4.2 `tests/test_pipeline.py`: 8 passed
- `load_project_config` resolve đường dẫn theo project và merge đúng `base.yaml`
- `build_loss` truyền đúng `aux_lambda` (test chặn bug 3.1 #1 quay lại)
- `compute_pos_weight`, `validate_sample`
- Accumulation: số bước optimizer bằng `ceil(n_batch / k)` với k = 1 và k = 3; không còn gradient treo sau cửa sổ cuối
- `run_experiment` chạy trọn trên dữ liệu tổng hợp: `results.json` và `test_metrics.json` nhất quán, và ngưỡng dùng cho test bằng ngưỡng tune trên val
- `expected_param_range` bao được số tham số thật của cả 13 mode trong `reference.pt`

### 4.3 `check_configs.py`: pass (13 config cho 13 mode)

### 4.4 Smoke test trên dữ liệu FB thật (CPU, `dry_run`, output chuyển sang scratch)
Driver dùng đúng `load_project_config`, FB `build_datasets` và `run_experiment(verify=True)`. Driver **không** chạy `run_ablations.py`, vì script đó sẽ ghi đè `outputs/*/results.json` thật.

| Mode | Params | Kết quả | Thời gian |
|---|---:|---|---:|
| metadata_only | 150.849 | ✅ | 4s |
| text_only | 134.646.273 | ✅ | 175s |
| image_only | 86.037.249 | ✅ | 162s |
| text_image | 220.807.171 | ✅ | 300s |
| text_metadata | 134.920.771 | ❌ lần đầu (bug 3.1 #6), ✅ sau khi sửa | 168s |
| image_metadata | 86.311.747 | ✅ | 180s |
| full_no_contrastive | 221.974.085 | ✅ | 367s |
| full_no_modality_dropout | 221.974.085 | ✅ | 306s |
| full_no_dropout | 221.974.085 | ✅ | 298s |
| full_no_metadata_in_fusion | 221.974.085 | ✅ | 335s |
| full_no_attention | 221.396.932 | ✅ | 283s |
| full_no_gating | 221.383.493 | ✅ | 299s |
| full | 221.974.085 | ✅ | 294s |

Lần smoke đầu tiên đã lộ ra 2 vấn đề và đều đã được xử lý: tokenizer lỗi ở 10 mode có text (xem 3.2), và val chỉ có một lớp khi batch = 8 (xem 5.1).

Các số F1/AUC ở trên **không mang ý nghĩa** (2 batch × 2 epoch). Mục đích chỉ là xác nhận pipeline chạy thông cho mọi mode.

---

## 5. Vấn đề có sẵn phát hiện được nhưng CHƯA sửa (ngoài phạm vi Phase A)

| # | Vấn đề | Mức độ | Gợi ý |
|---|---|---|---|
| 1 | Nếu val chỉ có một lớp thì AUC = NaN, Trainer không lưu best checkpoint và báo lỗi. Val của FB không được shuffle và 16 mẫu đầu đều là nhãn 0, nên dry-run với batch ≤ 8 sẽ gặp lỗi này (đã xảy ra ở lần smoke đầu). | Thấp (chỉ khi dry-run) | Giữ batch 32 cho dry-run, hoặc shuffle val trong dry-run |
| 2 | `evaluate.py`, `predict.py`, `prepare_data.py`, `extract_embeddings.py`, `aggregate_results.py`, `test_*.py` chưa dùng pipeline; một số đường dẫn vẫn tính theo CWD (ví dụ `outputs/results`, `open("configs/base.yaml")`) | Trung bình | Chạy các script này với CWD là `projects/fb_ads_vn/`. Sẽ chuyển sang pipeline khi cần. |
| 3 | `mmd_core/config/{schema,env_config}.py` vẫn mặc định PhoBERT | Thấp: không tham gia dựng model | Xoá hoặc làm trung tính khi dọn code legacy |
| 4 | Hàm `train()` CLI cuối `trainer.py` là code chết (luôn raise) | Thấp | Xoá |
| 5 | Thông báo lỗi trong `full_model.py` nhắc tới `scripts/diagnose_image_loading.py`, file này không tồn tại | Thấp | Sửa lại thông báo |
| 6 | README có khối config mẫu lỗi thời (`text_encoder:` ở cấp gốc, `early_stopping_patience: 5`…) | Thấp | Đã sửa phần lệnh chạy và cây thư mục; khối config mẫu chưa đụng tới |
| 7 | Môi trường: plugin `pytest_cov` hỏng vì thiếu `coverage` | Môi trường | `pip install coverage`, hoặc chạy test với `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` |

---

## 6. Tự kiểm tra lại

```bash
git checkout refactor/mmd-core
pip install -e .

# 1) Tương đương model (~5-10 phút CPU)
python tests/regression/snapshot.py --pkg mmd_core --out /tmp/cand.pt
python tests/regression/compare.py tests/regression/reference.pt /tmp/cand.pt

# 2) Test nhanh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_pipeline.py -q

# 3) Pipeline trên dữ liệu thật (ghi vào projects/fb_ads_vn/experiments/<name>)
python projects/fb_ads_vn/scripts/train.py --config configs/base.yaml --dry_run --experiment_name dryrun_check
```

---

## 7. Bước tiếp theo

1. Bạn review audit này và các commit trên branch, rồi quyết định merge vào `main` hay chưa.
2. (Khuyến nghị) Chạy lại ablation FB Ads trên GPU vì bug 3.1.
3. Phase B: bắt đầu từ B0 (lấy bản GossipCop multimodal và chạy `check_leakage`).
