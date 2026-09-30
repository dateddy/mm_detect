# GPU Runbook — tác vụ dồn lại để chạy trên VM thuê

Mọi tác vụ cần GPU được dồn về đây và chạy **một lần** sau khi Phase B hoàn thành.
Các phần việc không cần GPU (code, data prep, smoke test CPU) được làm trước trên máy local.

Trạng thái: ⏳ chờ Phase B xong.

---

## 0. Chuẩn bị VM

```bash
git clone https://github.com/dateddy/mm_detect.git && cd mm_detect
pip install -r requirements.txt && pip install -e .
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Dữ liệu **không nằm trong git**. Cần copy lên VM:

| Project | Thư mục cần copy |
|---|---|
| fb_ads_vn | `projects/fb_ads_vn/data/` (`raw/ads_vietnam_clean.csv`, `raw/ad_images/`, `processed/`) |
| gossipcop | *(điền sau Phase B)* |

Kiểm tra nhanh trước khi chạy dài (~1 phút mỗi lệnh trên GPU):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_pipeline.py -q
python projects/fb_ads_vn/scripts/run_ablations.py --modes metadata_only full --smoke-test
```

⚠️ Lệnh smoke ở trên ghi vào `projects/fb_ads_vn/outputs/<mode>/results.json`. Trên VM mới thì không sao, nhưng **đừng** chạy lệnh này trên máy có kết quả thật cần giữ.

---

## 1. FB Ads — chạy lại toàn bộ ablation

**Lý do:** ablation cũ (`outputs/ablation_results/all_ablations.json`, 2026-05-25) không được seed, dùng ngưỡng test lấy từ epoch cuối, `aux_lambda = 0.1` (config hiện tại là 0,0), và `text_metadata` chưa từng chạy được. Chi tiết: `BRAIN/05_REFACTOR_PHASE_A_AUDIT.md` §3.1.

```bash
python projects/fb_ads_vn/scripts/run_ablations.py --all --continue-on-error
(cd projects/fb_ads_vn && python scripts/aggregate_results.py --format all)   # bảng tổng hợp; đường dẫn tính theo CWD
```

- Output: `projects/fb_ads_vn/outputs/ablation_results/all_ablations.json` và `experiments/<mode>/results/`
- Trước khi chạy, backup `projects/fb_ads_vn/outputs/ablation_results/` cũ để so sánh.

---

## 2. GossipCop

Chuẩn bị dữ liệu chạy được trên CPU. Có thể chạy trước trên máy local rồi copy `projects/gossipcop/data/processed/` lên VM, hoặc chạy lại trên VM (khoảng 2–3 phút):

```bash
python projects/gossipcop/scripts/prepare_data.py     # exit 1 nếu leakage check fail
```

### 2a. Nguồn hiện tại `fakenewsnet_csv` (chỉ text + metadata; ảnh bị chặn)

```bash
python projects/gossipcop/scripts/run_experiments.py --all --seeds 42 43 44 --continue-on-error
python projects/gossipcop/scripts/compare.py
```

- Thực tế chỉ 7 thí nghiệm × 3 seed được chạy: `text_only`, `metadata_only`, `text_metadata`, `baseline_text_only`, `baseline_tfidf_lr`, `baseline_tfidf_svm`, `baseline_text_cnn`. 15 thí nghiệm còn lại (mọi mode có ảnh, gồm 5 baseline MDVT / CB-Fake / SpotFake / EANN / MVAE) được ghi `blocked`.
- TF-IDF+LR, TF-IDF+SVM và Text-CNN **đã chạy xong trên CPU local** (2026-09-30); thêm `--skip-existing` để không chạy lại.
- `all_runs.json` giờ được **gộp** theo tên run, nên chạy từng phần không làm mất kết quả cũ.
- Output: `projects/gossipcop/outputs/results/{all_runs.json,comparison.csv,comparison.md,comparison.tex}`

### 2b. Khi có bộ multimodal (SpotFake+)

Viết converter (xem `projects/gossipcop/README.md`), đổi `data.source`, chạy lại `prepare_data.py`, rồi chạy **cùng lệnh 2a** (bỏ `--skip-existing` vì split thay đổi). Lần này toàn bộ 22 thí nghiệm × 3 seed sẽ chạy.

Ước lượng thêm cho 5 baseline có ảnh (A100, 3 seed): SpotFake / EANN / MVAE dùng VGG-19 đóng băng, mỗi run khoảng 20–40 phút; MDVT (BERT + Swin-B) khoảng 1–1,5 giờ; CB-Fake (BERT + CapsNet ảnh xám 28×28) khoảng 30–45 phút. Lần đầu sẽ tải trọng số VGG-19 (548 MB), Swin-B (350 MB) và BERT-base.

Còn chờ dữ liệu có thân bài (không nằm trong runbook này): TLFND, SAFE, SpotFake+ — xem `BRAIN/08_BASELINES_SPEC.md` §4.

Dữ liệu cần copy lên VM: `projects/gossipcop/data/raw/<source>/` (hoặc `data/processed/` + thư mục ảnh).

---

## 3. Sau khi chạy xong

- Copy về local: `projects/*/outputs/`, `projects/*/experiments/*/results/`. Checkpoint `.pt` chỉ copy nếu cần.
- Cập nhật bảng kết quả trong README và paper.
