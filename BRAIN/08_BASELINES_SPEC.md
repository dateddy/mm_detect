# Baseline spec — đối chiếu paper / code gốc với bản cài đặt

- **Ngày:** 2026-09-30
- **Phạm vi:** 8 baseline cho GossipCop, nằm trong `projects/gossipcop/baselines/` (`models.py`, `classical.py`) và `configs/baselines/`.
- **Nguyên tắc:** kiến trúc và hàm mục tiêu theo paper hoặc code gốc. Quy trình train dùng chung cho mọi dòng trong bảng so sánh: cùng split, một logit BCE với `pos_weight`, AdamW, early stopping theo val AUC, threshold tune trên val. Ở cột "Lệch", những chỗ lệch do quy trình chung này được đánh dấu **[P]**. Những chỗ paper không nói và mình phải tự chọn được đánh dấu **[C]**.

---

## 1. Tổng quan

| Model | Nguồn spec | Mode | Trạng thái |
|---|---|---|---|
| TF-IDF + LR | chuẩn sklearn | text_only | ✅ đã chạy (CPU) |
| TF-IDF + SVM | baseline "SVM" của TLFND | text_only | ✅ đã chạy (CPU) |
| Text-CNN | Kim 2014 (CNN-rand) | text_only | ✅ đã chạy (CPU) |
| SpotFake | **code gốc** `shiivangii/SpotFake` | text_image | code + test xong; chờ data ảnh hợp lệ + GPU |
| EANN⁻ | **code gốc** `yaqingwang/EANN-KDD18` | text_image | như trên |
| MVAE | **code gốc** `dhruvkhattar/MVAE` | text_image | như trên |
| MDVT-MS | chỉ có abstract (full text bị chặn 403) | text_image | sửa theo paper; còn nhiều điểm [C] |
| CB-Fake | chỉ có abstract (paywall) | text_image | sửa theo paper; còn nhiều điểm [C] |

Chưa làm vì cần thân bài (dữ liệu hiện chỉ có tiêu đề): **TLFND**, **SAFE**, **SpotFake+** (xem §4).

---

## 2. Từng model

### TF-IDF + LR / SVM (`classical.py`)
- Word 1–2 gram, `sublinear_tf`, `min_df=2`; vocabulary chỉ học trên train (25.807 feature).
- C chọn trên val theo AUC từ lưới {0.01, 0.1, 1, 10}. Kết quả: LR chọn C=1, SVM chọn C=0.1, đều nằm giữa lưới.
- `class_weight="balanced"`, tương đương `pos_weight` của các model neural.
- Điểm của SVM là sigmoid(margin). Hàm này đơn điệu nên AUC không đổi.
- Hai model tất định, nên 3 seed cho cùng một kết quả (std = 0).

### Text-CNN (Kim 2014, CNN-rand)
| Mục | Paper | Bản cài đặt |
|---|---|---|
| Embedding | 300-d, CNN-rand khởi tạo ngẫu nhiên | 300-d, U[−0.25, 0.25] như code gốc; padding = 0 |
| Filter | cửa sổ 3/4/5 × 100 map, ReLU, max-over-time | giống |
| Dropout | 0.5 trên lớp cuối | giống |
| Tokenizer | từ | **[C]** WordPiece của `bert-base-uncased` (chỉ lấy vocab) |
| Ràng buộc max-norm 3 / Adadelta / batch 50 | có | **[P]** AdamW + weight decay 0.01, batch 16×2 |

Test kiểm tra: số tham số khớp công thức; hàng padding bằng 0; dropout 0.5.

### SpotFake (code gốc, `Twitter_SpotFake.ipynb`, `params_final`)
| Mục | Code gốc | Bản cài đặt |
|---|---|---|
| Text | BERT-base-uncased `pooled_output`, `bert_trainable=False` | giống (`PooledBert` giữ pooler, luôn đóng băng) |
| Nhánh text | Dense 768 relu → Dropout 0.4 → Dense 32 relu | giống |
| Ảnh | VGG-19 `include_top=False`, đóng băng, Flatten (25.088) | giống (`VGG19Features("conv")`) |
| Nhánh ảnh | Dense 2742 relu → Dropout 0.4 → Dense 32 relu | giống |
| Fusion | concat → Dropout 0.4 → Dense 35 relu → Dropout 0.4 → Dense 1 sigmoid | giống (logit + BCE) |
| max_seq_length | 23 (Twitter) | **[P]** 64, giới hạn chung của dataset (p99 tiêu đề = 35) |
| Optimizer | Adam, batch 256 | **[P]** |

Test kiểm tra: số tham số từng nhánh khớp đúng công thức Dense; có 4 lớp dropout 0.4; encoder không bị mở băng ở Phase 2.

### EANN⁻ (code gốc, `src/EANN.py`, `CNN_Fusion`)
| Mục | Code gốc | Bản cài đặt |
|---|---|---|
| Text | Embedding 32-d nhân mask → Conv2d cửa sổ 1/2/3/4 × 20 filter, leaky ReLU, max-pool → Dense 80→32 leaky ReLU | giống |
| Ảnh | `vgg19(image)` = output 1000-d ImageNet, đóng băng → Dense 1000→32 leaky ReLU | giống (`VGG19Features("logits")`) |
| Classifier | Linear(64, 2) + softmax | Linear(64, 1) + sigmoid (tương đương) |
| Dropout | có khai báo nhưng **không dùng** trong `forward` | không dùng (giống) |
| Nhánh event (GRL) | cần nhãn event | **Tắt**: GossipCop không có nhãn event. Đây chính là biến thể EANN⁻ mà paper tự báo cáo |
| Embedding | word2vec huấn luyện trước trên corpus | **[C]** khởi tạo ngẫu nhiên trên vocab WordPiece |
| VGG dropout lúc train | bật (VGG là submodule của model) | **[C]** tắt: VGG luôn ở chế độ eval |

Test kiểm tra: kernel size và số filter; token bị mask không ảnh hưởng output.

### MVAE (code gốc, `mvae.py`, Keras)
| Mục | Code gốc | Bản cài đặt |
|---|---|---|
| Encoder text | Embedding 32 → BiLSTM 32 (seq) → BiLSTM 32 → Dense 32 tanh | giống |
| Encoder ảnh | VGG-19 fc7 4096 → Dense 1024 tanh → Dense 32 tanh | giống (`VGG19Features("fc7")`) |
| Latent | concat → Dense 64 tanh → z_mean, z_log_var (64); ε ~ N(0, 0.01²) | giống; lúc eval dùng z_mean **[C]** (Keras vẫn lấy mẫu, nhưng nhiễu 0.01 không đáng kể) |
| Decoder | Dense 32 → lặp L → LSTM 32 → LSTM 32 → softmax vocab; Dense 32 → 1024 → 4096 sigmoid | giống |
| Detector | Dense 64 tanh → Dense 32 tanh → 1 sigmoid | giống |
| Loss | BCE + sparse CE (text) + (MSE + KL) (ảnh), trọng số 1; L2 0.05 cho kernel encoder/decoder, 0.3 cho detector | giống, đi qua `model_loss`; weight decay của AdamW = 0 để không regularize hai lần |
| Embedding | word2vec đóng băng | **[C]** ngẫu nhiên, được train |
| Adam 1e-5, batch 128, 300 epoch | | **[P]** |

Test kiểm tra: kích thước từng lớp; L2 đúng bằng λ·ΣW²; eval tất định; gradient chảy về cả hai decoder; `CombinedLoss` cộng `model_loss`.

### MDVT-MS (chỉ có abstract)
Những gì abstract xác nhận: vision Transformer thay cho CNN; bản tốt nhất MDVT-MS = MacBERT + **Swin Transformer** + gộp bằng **max**; paper so sánh nhiều cách gộp; đánh giá trên Weibo.
| Mục | Bản cài đặt |
|---|---|
| Text | **[C]** `bert-base-uncased` [CLS]. MacBERT chỉ có bản tiếng Trung; kiến trúc giống BERT |
| Ảnh | **[C]** `swin_base_patch4_window7_224` (paper không nói bản Swin nào), pooled |
| Fusion | max (mặc định); `concat` / `avg` có sẵn để so sánh |
| Projection trước khi max | **[C]** Linear → 768 cho cả hai nhánh (bắt buộc để max từng phần tử khi hai chiều khác nhau) |
| Classifier | **[C]** 768 → 256 ReLU → Dropout 0.3 → 1 |
| Metadata | không có (paper không có) |
Phase 2 mở băng top-k block của cả BERT và Swin **[P]**.

### CB-Fake (chỉ có abstract)
Những gì abstract và các tóm tắt xác nhận: BERT cho text; CapsNet với routing-by-agreement cho ảnh, thay cho CNN; ghép hai vector rồi đưa qua dense layer; báo cáo GossipCop acc 92%.
| Mục | Bản cài đặt |
|---|---|
| CapsNet | Sabour 2017 nguyên bản: Conv 256@9×9 → PrimaryCaps 32×8D @9×9 stride 2 → routing 3 vòng → capsule đầu ra, train từ đầu |
| Kích thước ảnh vào CapsNet | **[C]** 32×32 (CapsNet gốc dùng 28×28; nếu dùng 224 sẽ có 346k capsule, không chạy nổi) |
| Capsule đầu ra | **[C]** 10 × 16D (giống DigitCaps gốc), flatten thành 160-d |
| Text | `bert-base-uncased` [CLS] |
| Classifier | **[C]** concat → 256 ReLU → Dropout 0.3 → 1 |
| Nhánh LSTM | Một snippet trên ResearchGate có nhắc "LSTM networks", nhưng **chưa xác minh được**, nên chưa đưa vào |
| Metadata | không có |
Test kiểm tra: `squash` và routing khớp từng bước với Procedure 1 của Sabour (viết lại tay); lưới 8×8×32 capsule.

**Cần bạn gửi PDF của MDVT và CB-Fake** để thay các điểm [C] ở hai model này bằng thông số thật.

---

## 2b. Kết quả đã chạy (CPU, test split, 3 seed 42/43/44)

| Model | F1-macro | F1 (fake) | AUC-ROC | AUC-PR | Accuracy |
|---|---|---|---|---|---|
| TF-IDF + LR | 0.7806 | 0.6599 | 0.8828 | 0.7429 | 0.8470 |
| TF-IDF + SVM | 0.7797 | 0.6585 | 0.8825 | 0.7420 | 0.8464 |
| Text-CNN | 0.7784 ± 0.0045 | 0.6555 ± 0.0065 | 0.8754 ± 0.0011 | 0.7412 ± 0.0026 | 0.8465 ± 0.0043 |

Text-CNN đạt val AUC tốt nhất ở epoch 3 và early stop ở epoch 12 cả 3 seed. Chỉ dùng tiêu đề, các model văn bản đơn giản đã đạt AUC khoảng 0.88. Model chính cần vượt mức này mới chứng minh được giá trị. 5 baseline có ảnh được ghi `blocked` (lệch ảnh theo nhãn: real 50%, fake 0%).

---

## 3. Verify — đã làm gì và còn thiếu gì

| Mức | Cách làm | Áp dụng |
|---|---|---|
| 1. Spec | Bảng trên: mỗi siêu tham số gắn với dòng code hoặc paper | tất cả |
| 2. Unit test | Kích thước, số tham số, công thức (squash/routing, L2, fusion, mask) | `tests/test_gossipcop.py` (41 test pass) |
| 3. End-to-end | Dry run qua Trainer chung trên dữ liệu tổng hợp | cả 7 model neural |
| 4. Chạy lại code gốc | So output bản port với repo gốc trên cùng trọng số | **chưa**: code gốc viết bằng Keras/TF1 và Python 2, cần dựng môi trường riêng. Hiện chỉ đối chiếu bằng đọc code và đếm tham số |
| 5. Tái tạo số liệu paper | Chạy trên dataset và split của họ | **không làm được**: không có dữ liệu Weibo/Twitter của họ |

Lưu ý khi so với số liệu các paper báo cáo: TLFND báo SVM đạt 0.498 và CNN 0.796 accuracy trên GossipCop. TF-IDF+SVM của mình đạt **0.846**. Điều này cho thấy baseline trong các paper thường được tune kém, nên bảng của mình không so trực tiếp được với bảng của họ (khác cả split lẫn cách chọn threshold).

---

## 4. Chờ dữ liệu đầy đủ (thân bài + ảnh của cả hai lớp)

| Model | Cần gì | Ghi chú |
|---|---|---|
| TLFND | tiêu đề + thân bài (510 token) + nhiều ảnh mỗi bài | Không có code. Paper thiếu Algorithm 1, không nói luật dự đoán cuối, không cho kích thước BiLSTM |
| SAFE | tiêu đề + thân bài + caption ảnh | Có code gốc (TF2). Cần GloVe 840B và một model tạo caption (Show-and-Tell) |
| SpotFake+ | thân bài tách câu → XLNet (50 câu × 768) + VGG-19 fc 4096 | Có code gốc (`shiivangii/SpotFakePlus`). Là baseline mà TLFND và CB-Fake cùng so trên GossipCop |

README của SpotFake+ xác nhận bản dữ liệu đã làm sạch **chỉ được cấp qua email** shivangis@iiitd.ac.in, đúng với bước bạn đang làm.
