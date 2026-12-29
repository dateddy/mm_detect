# FB Ads bản v2: dữ liệu sạch, baseline mới, method đề xuất và cách chạy GPU

- **Ngày:** 2026-12-28
- **Code:** `projects/fb_ads_vn/adapter/{text_v2,splits_v2,table_v2,creative_crop,neural_v2,evaluation_v2,score_store,topics_v2}.py`, `projects/fb_ads_vn/scripts/*_v2.*`, `run_cpu_baselines.py`, `configs/v2/`
- **Thay thế:** `BRAIN/06_GPU_RUNBOOK.md` §1 (ablation FB Ads cũ). Không chạy §1 nữa, vì nó huấn luyện trên text, ảnh và metadata đang lỗi. §2 (GossipCop) không đổi.
- **Quyết định của dat:** paper lấy dữ liệu và cách đánh giá làm đóng góp chính, method là phần cải thiện thêm.

## 1. Lỗi dữ liệu mới tìm thấy

**Mã quảng cáo bị bảng tính làm hỏng.** 1.043 dòng của `ads_vietnam_clean.csv` có `ad_archive_id` đã bị đổi thành số rút gọn kiểu "1,36168E+15" (một dòng thành "0"). Các quảng cáo đó sẽ không khớp với file ảnh nào, và 6 quảng cáo khác nhau bị bỏ vì tưởng là trùng mã. Mã đúng còn nằm trong `ad_snapshot_url`, nên `table_v2.py` lấy lại từ đó. Dữ liệu v2 tạo trước bản sửa này phải tạo lại từ đầu.

**Thông báo của Meta.** 679 quảng cáo có "text" là thông báo xử phạt của Meta (ví dụ "This ad was run by an account or Page we later disabled..."), không phải nội dung quảng cáo. 670 trong số đó mang nhãn 1 (98,7%). Text này gần như viết sẵn đáp án, nên v2 loại toàn bộ. Trong cách chia cũ, chúng nằm ở cả train (361), val (243) và test (74), nên mọi số cũ đều bị ảnh hưởng.

Ảnh chụp màn hình của các quảng cáo này cũng hiện thông báo đó. `creative_crop.py` nhận ra màn hình thông báo, màn hình lỗi, video không phát được, và cắt riêng ảnh quảng cáo.

**Kiểm tra bước cắt ảnh bằng mắt.** Bộ quy tắc được chỉnh trên 110 ảnh thật, rồi kiểm tra trên 42 ảnh khác chưa từng xem: cả 42 đều cắt trúng ảnh quảng cáo (một ảnh dạng nhiều khung còn dính một dòng chữ liên kết). 42 ảnh này được chọn trong các file lớn hơn 40 KB nên gần như không có màn hình lỗi hay thông báo. Vẫn phải xem `image_report.json` sau khi chạy trên toàn bộ ảnh.

## 2. Dữ liệu và cách chia v2

| | |
|---|---|
| Quảng cáo | 15.998 (59,3% nhãn 1) |
| Text khác nhau | 3.350 |
| Page | 2.427 |
| Cách chia chính | 5 fold theo page. Bỏ khỏi train mọi quảng cáo có text gần giống (cosine TF-IDF ký tự ≥ 0,8) val hoặc test |
| Cách chia phụ | Theo thời gian: train cũ nhất, test mới nhất |
| Khi có ảnh | Bỏ thêm quảng cáo train có ảnh gần giống val hoặc test (dHash 256 bit, lệch ≤ 12 bit) |

Giá phải trả là train chỉ còn khoảng 4.900–5.300 quảng cáo mỗi fold, và tỷ lệ nhãn 1 của train (0,68–0,75) cao hơn test (0,593).

Metadata v2 có 33 cột: 15 cột thiết lập phân phối, 13 cột phong cách text tính trên text gốc, 5 cột lịch sử page chỉ nhìn các quảng cáo trước đó của chính page (không dùng nhãn).

## 3. Kết quả CPU

Trung bình 5 fold. "Mỗi text một lần" nghĩa là các quảng cáo trùng text chia nhau một phiếu. Bảng đầy đủ có khoảng tin cậy: `projects/fb_ads_vn/results_v2/`.

| Cách làm | F1-macro | AUC | F1 mỗi text một lần | AUC mỗi text một lần |
|---|---|---|---|---|
| Chỉ chủ đề (đường tắt, báo riêng) | 0,755 | 0,782 | 0,723 | 0,751 |
| TF-IDF từ + LR | 0,729 | 0,823 | 0,725 | 0,814 |
| TF-IDF ký tự + LR | 0,730 | 0,822 | 0,709 | 0,810 |
| GBDT metadata | 0,744 | 0,836 | 0,728 | 0,807 |
| Random forest metadata | 0,753 | 0,857 | 0,747 | 0,819 |
| **Text + metadata, trọng số bằng nhau** | **0,784** | **0,869** | **0,750** | **0,842** |
| Chỉ tên page (đường tắt, báo riêng) | 0,829 | 0,879 | 0,675 | 0,741 |

- So với random forest, bản kết hợp chỉ hơn rõ ở AUC mỗi text một lần: +0,023 [+0,013; +0,038]. AUC thường +0,012 [−0,003; +0,030] và F1 +0,031 [−0,002; +0,068] đều còn chứa 0.
- Chia fold khác đi thì F1 của cùng một model lệch tới khoảng 0,02 (random forest 0,771 ở lần chia trước khi sửa mã, 0,753 ở lần này). Đừng đọc các chênh lệch nhỏ hơn mức đó nếu không có khoảng tin cậy.
- Đã thử hai cách kết hợp khác trước khi chốt (số đo trên bản dữ liệu trước khi sửa mã): trung bình logit (F1 0,796, AUC 0,876) và stacking bằng dự đoán ngoài fold (0,795, 0,874). Chốt cách chuẩn hóa điểm rồi cộng đều vì nó không có tham số và nhận được điểm của mọi model. Không chọn theo điểm test.
- Tên page là đường tắt mạnh ngay cả với page chưa từng thấy. Nó không nằm trong bất kỳ model nào, chỉ báo riêng.

**Theo thời gian:** bản kết hợp có AUC 0,887 nhưng F1 chỉ 0,639, thua random forest (AUC 0,882, F1 0,787). Xếp hạng vẫn tốt, còn ngưỡng thì hỏng: val chỉ có 438 quảng cáo với 68% nhãn 1, trong khi test có 40%. Đây là một điểm cần nói rõ trong paper. Ở cách chia này nên lấy AUC làm chỉ số chính.

### Bao nhiêu điểm đến từ bản sao (T8)

Cùng model, cùng quảng cáo test từ dòng "theo page" trở xuống, chỉ đổi những gì được phép trùng giữa train và test. AUC trung bình trên 3 lần chia fold khác nhau (`split_ladder.py`, bảng `ladder_summary.csv`):

| Cách chia | TF-IDF ký tự | RF metadata | Text + metadata | Chỉ tên page | Test có text y hệt trong train |
|---|---|---|---|---|---|
| Ngẫu nhiên | 0,970 | 0,986 | 0,982 | 0,986 | 84% |
| Theo page | 0,908 | 0,907 | 0,919 | 0,892 | 47% |
| Theo page, bỏ text y hệt | 0,832 | 0,865 | 0,876 | 0,882 | 0% |
| **Theo page, bỏ cả text gần giống (cách chia v2)** | **0,832** | **0,854** | **0,874** | **0,877** | 0% |
| Theo page, cắt ngẫu nhiên train cho nhỏ bằng v2 | 0,906 | 0,902 | 0,916 | 0,887 | 45% |

- Chia ngẫu nhiên cho text + metadata AUC 0,982. Cách chia v2 cho 0,874.
- Điểm mất đi là do hết bản sao, không phải do train nhỏ hơn: so với train cùng cỡ và cùng tỷ lệ nhãn, bỏ bản sao làm AUC giảm 0,047 [0,032; 0,065]. Riêng việc train nhỏ lại chỉ làm giảm 0,003 [0,000; 0,007].
- Theo thời gian cũng vậy: AUC của text + metadata từ 0,924 xuống 0,887 khi bỏ page và bản sao trùng.
- Khoảng tin cậy tính trên lần chia fold đầu tiên, lấy mẫu lại theo page.

### Điểm trong từng chủ đề (T9)

`topics_v2.py` chia quảng cáo vào 7 nhóm bằng từ khóa. Luật được viết trên 230 text và không nhìn nhãn, rồi giữ nguyên. Kiểm tra: Claude tự đọc 120 text khác mà không xem kết quả của luật, 95/120 (79%) trùng. Nhóm "khác" lẫn nhiều chủ đề (3/14 trùng) và nhóm ứng dụng, game còn yếu (7/10). Chưa có người kiểm tra lại.

AUC khi chỉ so các quảng cáo cùng chủ đề (chỉ biết chủ đề thì được 0,5):

| Chủ đề | Quảng cáo | Nhãn 1 | Text + metadata [95%] | RF metadata | TF-IDF ký tự |
|---|---|---|---|---|---|
| Phim, truyện | 7.345 | 33% | 0,806 [0,733; 0,862] | 0,823 | 0,726 |
| Mua sắm | 4.210 | 89% | 0,868 [0,818; 0,911] | 0,820 | 0,840 |
| Khác | 1.907 | 83% | 0,717 [0,616; 0,794] | 0,668 | 0,692 |
| Làm đẹp, sức khỏe | 1.358 | 76% | 0,854 [0,751; 0,915] | 0,806 | 0,825 |
| Ứng dụng, game | 524 | 77% | 0,491 [0,314; 0,734] | 0,473 | 0,495 |
| Tin tức, bất động sản | 480 | 27% | 0,897 [0,621; 0,983] | 0,903 | 0,827 |
| Cờ bạc | 174 | 99% | quá ít nhãn 0 để đo | | |
| **Gộp các so sánh cùng chủ đề** | | | **0,810 [0,750; 0,857]** | **0,816** | **0,740** |

- Chỉ biết chủ đề đã được AUC 0,782. Một phần điểm của mọi model đến từ đó: text + metadata giảm từ 0,869 xuống 0,810 khi chỉ so trong cùng chủ đề.
- Trong cùng chủ đề, thêm text không hơn riêng metadata về AUC (−0,006 [−0,038; +0,023]), nhưng vẫn hơn khi mỗi text tính một lần (+0,032 [+0,015; +0,051]).
- Với ứng dụng và game, chưa model CPU nào hơn đoán mò.

## 4. Method đề xuất

Mỗi nguồn có một chuyên gia riêng, huấn luyện riêng, rồi cộng điểm với trọng số bằng nhau:

    full_v2 = text (BGE-M3 fine-tune) + ảnh (SigLIP2 trên creative đã cắt) + metadata (random forest) + VLM (Qwen3-VL LoRA)

Lý do: kết quả CPU cho thấy text và metadata bổ sung nhau, và trọng số học được không hơn trọng số bằng nhau. Danh sách này được chốt **trước** khi có số GPU.

Bản một mạng duy nhất để so sánh là `experts` trong `neural_v2.py`: mỗi nguồn có logit và loss riêng, trọng số theo từng mẫu, bằng 0 khi thiếu nguồn. Ablation: bỏ loss riêng, bỏ modality dropout, bỏ ảnh. Đối thủ: concat (kiểu SpotFake), max (kiểu MDVT), GMU, concat + đối kháng page (kiểu EANN), cùng encoder và cùng ngân sách. Đây là bản cài lại ý tưởng fusion, không phải tái lập nguyên bản các paper đó.

Chưa có bằng chứng nào rằng phần neural hoặc VLM vượt bản CPU. Bước `pilot` là để trả lời câu đó.

## 5. Chạy trên VM

**Cấu hình:** 1 GPU 48 GB (RTX A6000, L40S hoặc tương đương), RAM 32 GB, đĩa 100 GB, Ubuntu có sẵn CUDA và PyTorch ≥ 2.6. GPU 24 GB có thể đủ nếu đặt `VLM_BATCH=1 VLM_ACCUMULATE=16`, nhưng chưa thử.

**Thời gian (ước lượng, chưa đo trên GPU thật):** check khoảng 30 phút, pilot 4–6 giờ, full 16–24 giờ. Mỗi lần chạy in thời gian và VRAM thật, nên sau pilot sẽ tính lại được.

```bash
# Cách 1: chép mm_detect_v2.zip lên VM
unzip mm_detect_v2.zip && cd mm_detect
# Cách 2, khi nhánh đã có trên GitHub:
#   git clone -b claude/project-thread-ls3tmg https://github.com/dateddy/mm_detect.git && cd mm_detect

pip install -r requirements-v2.txt

# Từ máy local, chép 2 thứ lên VM (khoảng 2 GB):
#   projects/fb_ads_vn/data/raw/ads_vietnam_clean.csv
#   projects/fb_ads_vn/data/raw/ad_images/

bash projects/fb_ads_vn/scripts/run_gpu_v2.sh check    # phải in CHECK PASSED
nohup bash projects/fb_ads_vn/scripts/run_gpu_v2.sh pilot > pilot.log 2>&1 &
```

Sau `check`, xem `data/processed_v2/image_report.json`: tỷ lệ ảnh `ok` và `auc_of_having_a_picture`. Nếu AUC này cao hơn 0,5 nhiều thì việc thiếu ảnh cũng là đường tắt và phải báo riêng.

**Sau pilot, đi tiếp hay dừng:** chỉ chạy `full` nếu `full_v2` hoặc `neural_experts` hơn `cpu_text_meta` về AUC và AUC mỗi text một lần. Bảng do script in ra đã so mọi cách với `cpu_text_meta`, kèm khoảng tin cậy. Nếu không hơn, giữ bản CPU làm method và dồn sức vào nhãn.

Bị ngắt thì chạy lại đúng lệnh cũ, phần đã xong được bỏ qua. Chép về: `projects/fb_ads_vn/results_v2/` và `projects/fb_ads_vn/data/processed_v2/predictions/`. Không commit thư mục `data/`.

## 6. Còn mở

0. **Cách gán nhãn (theo dat, 2026-12-28).** 3 người gán, có nhìn text, ảnh, tương tác, page và follower. Cả nhóm thống nhất một bộ dạng bài rồi gán theo đó; gặp dạng lạ thì bàn lại và bỏ phiếu. Các dạng bị coi là gây hiểu lầm gồm phẫu thuật thẩm mỹ, thuốc, giảm giá ảo, page giả mạo chính chủ và các dạng tương tự. `configs/v2/vlm_prompt.txt` viết theo các ý này.
   - Thông tin page là một phần của cách tạo nhãn, không thuần túy là đường tắt. Điểm cao từ tên page có thể phản ánh cách gán nhãn, và không chứng minh model hiểu nội dung. Vì vậy VLM zero-shot chạy thêm bản có tên page (`vlm_zero_shot_page`), báo riêng.
   - Quảng cáo thẩm mỹ hoặc thuốc chỉ mang nhãn 1 khi lời lẽ sai lệch (dat, 2026-12-28).
   - Gán theo dạng bài cũng giải thích vì sao nhãn đi sát chủ đề: phải báo điểm trong từng chủ đề.
1. **Giới hạn phải ghi trong paper.** Không còn nhãn riêng của từng người nên không tính được độ đồng thuận. Follower và tương tác được soi thủ công, không lưu lại, nên model thiếu thông tin mà người gán đã dùng. dat đã quyết định dùng nhãn hiện có, không gán lại, nên phải ghi rõ là không có số đo độ đồng thuận.
2. 84 text mang cả hai nhãn (đếm ở v1).
3. Chọn ngưỡng khi tỷ lệ nhãn thay đổi theo thời gian.

## 7. Công cụ gán lại (không dùng)

`relabel_v2.py` tạo được 3 file gán lại 300 quảng cáo và tính Krippendorff alpha. dat đã quyết định dùng nhãn hiện có (2026-12-28), nên bước này không nằm trong kế hoạch.
