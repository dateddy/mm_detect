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

*(điền trong Phase B: full model, 9 ablation, 3 baseline × 3 seed)*

---

## 3. Sau khi chạy xong

- Copy về local: `projects/*/outputs/`, `projects/*/experiments/*/results/`. Checkpoint `.pt` chỉ copy nếu cần.
- Cập nhật bảng kết quả trong README và paper.
