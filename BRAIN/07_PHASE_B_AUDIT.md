# Audit — Phase B: project GossipCop

- **Branch:** `main` (Phase A đã merge ở `517db90`). Chưa push.
- **Ngày:** 2026-09-29
- **Phạm vi:** toàn bộ phần CPU của Phase B. Mọi tác vụ GPU đã được đưa vào `BRAIN/06_GPU_RUNBOOK.md` §2.

---

## 1. Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Nguồn dữ liệu multimodal chuẩn (B0) | **Chưa có link công khai.** Các repo CAFE, MIMoE-FND và fnd-bootstrap đều dẫn tới việc xin trực tiếp nhóm tác giả SpotFake+ (Dr. Shivangi Singhal). Email mẫu đã soạn sẵn cho bạn gửi. |
| Bộ dữ liệu bạn đã tải | Đã tích hợp, **chỉ cho text + metadata**. Modality ảnh bị chặn tự động vì fake 0% có ảnh, real 50% (riêng cờ "có ảnh" đạt AUC 0,75). |
| `projects/gossipcop/` | Có adapter (schema, converter, split, feature, leakage gate, dataset, builder), 17 config, 3 baseline, 4 script và README. |
| Model chính | Dùng `mmd_core` như FB Ads. Snapshot regression vẫn 13/13 giống hệt. |
| Test | `test_gossipcop.py`: 14/14. `test_pipeline.py`: 9/9. |
| Smoke trên dữ liệu thật | 4/4 run text/metadata chạy thông; 12 run dùng ảnh bị `blocked` đúng thiết kế |

---

## 2. Phát hiện về dữ liệu (bộ `fakenewsnet_csv`)

| Phát hiện | Số liệu | Xử lý |
|---|---|---|
| Ảnh chỉ có ở bài real | fake 0/5.323, real 8.431/16.817. Riêng cờ has_image đạt **train AUC 0,747** | `leakage.py` chặn mọi mode có ảnh (ngưỡng lệch 10 điểm %). Chúng được ghi `blocked`, không chạy. |
| Title trùng lặp | 927 title chuẩn hoá xuất hiện nhiều lần (2.345 dòng nằm trong nhóm trùng, tính cả URL trùng) | Gom nhóm theo title **hoặc** URL (union-find). Một nhóm không bao giờ nằm ở nhiều split. |
| URL trùng | 1.448 | Như trên |
| Nhãn mâu thuẫn | 122 nhóm, **356 dòng**: cùng title/URL nhưng có cả nhãn fake lẫn real | Loại bỏ, có ghi trong `conversion_report.json` |
| Thứ tự dòng mã hoá nhãn | File gốc tách riêng fake và real | Converter xáo trộn thứ tự (seed 42) |
| Sentiment luôn bằng 0 ở code cũ | Code cũ không import được VADER/TextBlob nên âm thầm trả 0 | Dùng VADER và báo lỗi nếu thiếu; đã thêm vào `requirements.txt` |
| 4 feature social luôn bằng 0 ở code cũ | Không có tweet JSON | Đã bỏ. Chỉ giữ `log1p(tweet_count)` đếm từ danh sách tweet id |
| Ảnh giống hệt nhau ở nhiều split | 68 file (MD5), khả năng là logo/placeholder | Chỉ cảnh báo; chỉ liên quan khi có nguồn ảnh hợp lệ |

**Sau khi xử lý:** 21.784 dòng; train/val/test = 15.249 / 3.267 / 3.268; tỉ lệ fake 23,65% / 23,69% / 23,65%.

**AUC của từng feature metadata trên train** (không feature nào vượt ngưỡng cảnh báo 0,9): `log_tweet_count` 0,64, `sentiment_compound` 0,57, `quote_count` 0,56, `punct_ratio` 0,54, `sentiment_magnitude` 0,54; các feature còn lại khoảng 0,50–0,51.

---

## 3. Những gì đã xây

```
projects/gossipcop/
├── adapter/
│   ├── schema.py            bảng chuẩn hoá + validate()
│   ├── converters/fakenewsnet_csv.py
│   ├── splits.py            gom trùng (title|URL), loại nhóm mâu thuẫn, StratifiedGroupKFold
│   ├── features.py          8 feature từ title + log_tweet_count
│   ├── leakage.py           chốt chặn: fail cứng / chặn ảnh / cảnh báo
│   ├── dataset.py           GossipCopDataset (theo mmd_core contract)
│   └── builder.py           kiểm tra leakage report + scaler khớp config trước khi dựng dataset
├── baselines/models.py      TextOnlyBaseline, MDVT, CBFake theo interface Trainer
├── configs/                 base + 4 model + 9 ablation + 3 baseline (tên và override giống FB)
└── scripts/                 prepare_data, train (--seed), run_experiments (--all --seeds), compare
```

### Thay đổi trong `mmd_core` và FB Ads do Phase B phát hiện

| Thay đổi | Lý do |
|---|---|
| `run_experiment(model_builder=...)` | Để baseline đi qua cùng pipeline với model chính |
| Kiểm tra kiến trúc chuyển sang **số tham số của head** (`expected_head_param_range`) | Bảng tổng cũ tính theo PhoBERT (134,6M) nên RoBERTa (124,3M) bị báo sai kiến trúc. Số tham số head không phụ thuộc encoder. Có test đối chiếu với `reference.pt`. |
| Dry-run xáo trộn val/test (có seed) | Val sắp theo nhãn/page khiến 2 batch chỉ có một lớp, AUC = NaN (vấn đề #1 trong audit Phase A) |
| Dry-run / smoke ghi vào `outputs/dry_run/` (GossipCop) và `outputs/smoke_test/` (FB) | `run_ablations --smoke-test` cũ ghi đè `results.json` và `all_ablations.json` thật |
| `requirements.txt`: `panda` → `numpy`, `panpy` → `scipy`, dòng `black` lặp → `isort`, thêm `vaderSentiment` | `pip install -r` trên VM sẽ cài nhầm gói hoặc lỗi |

### So với bản port cũ (`fake_news_clean`) — các lỗi đã khắc phục
Các lỗi code #3–#11 trong audit trước đều được khắc phục nhờ dùng `mmd_core` thay vì port lại: `MainModel` import hỏng, modality dropout cho text, `aux_lambda`, scheduler không warmup, ngưỡng 0,5 cố định, `estimated_pos_rate` sai, ... Hai vấn đề dữ liệu: #2 (5 feature luôn bằng 0) đã sửa ở `features.py`; #1 (rò nhãn qua ảnh) được **chặn** chứ không phải sửa, vì muốn sửa cần nguồn ảnh cho cả hai lớp.

---

## 4. Quyết định thiết kế cần bạn biết

1. **Baseline dùng BERT (`bert-base-uncased`) như paper gốc**, trong khi model chính dùng RoBERTa. So sánh vì vậy là "hệ thống với hệ thống". Nếu muốn so sánh cùng encoder, chỉ cần đổi `model.text_model_name` trong `configs/baselines/*.yaml`.
2. **Baseline train theo lịch 2 phase của core** (đóng băng encoder 3 epoch, sau đó mở top-4 block, lr encoder 2e-6). Paper gốc fine-tune toàn bộ BERT ở lr 2e-5 trong 6 epoch. Mình chọn cách này để công bằng về quy trình (bạn đã chốt ở bước kế hoạch). Nhược điểm: baseline có thể thấp hơn số trong paper gốc.
3. **`max_text_len: 64`** vì chỉ có title (p99 = 35 token, dài nhất 65; chỉ 1 title bị cắt). Khi có body thì cần tăng lên (ví dụ 256 hoặc 512).
4. **Split 70/15/15 tự tạo** (bộ CSV không có split chính thức), theo nhóm và stratified. Kết quả vì vậy **không so trực tiếp được** với các paper dùng split 10.010/2.830.

---

## 5. Kiểm tra

| Kiểm tra | Kết quả |
|---|---|
| Snapshot regression model chính (sau các thay đổi core ở Phase B) | 13/13 giống hệt reference |
| `tests/test_pipeline.py` | 9 passed |
| `tests/test_gossipcop.py`: gom trùng, loại nhóm mâu thuẫn, split theo nhóm, leakage gate (chặn ảnh / cho phép / fail khi title vượt split), feature, interface baseline, **3 baseline train end-to-end qua Trainer thật** (dữ liệu tổng hợp có ảnh) | 14 passed |
| `prepare_data.py` trên dữ liệu thật | PASSED, ảnh BLOCKED |
| Smoke `run_experiments --dry-run` trên dữ liệu thật (CPU) | `text_only`, `metadata_only`, `text_metadata`, `baseline_text_only`: success; `full`: blocked; `compare.py` tạo bảng đúng. Lần smoke đầu lộ ra 3 lỗi và đều đã sửa: kiểm tra tham số theo PhoBERT, val chỉ có một lớp, thiếu `count_parameters` ở baseline. |

---

## 6. Việc còn lại

1. **Bạn:** gửi email xin bộ SpotFake+ (mẫu trong chat). Khi có dữ liệu: viết converter, đổi `data.source`, chạy lại `prepare_data.py`.
2. **GPU (cuối cùng):** `BRAIN/06_GPU_RUNBOOK.md` §1 (FB ablation) và §2 (GossipCop).
3. Nếu không xin được dữ liệu: nhánh text + metadata trên bộ hiện tại vẫn cho kết quả hợp lệ, với 4 thí nghiệm × 3 seed.
