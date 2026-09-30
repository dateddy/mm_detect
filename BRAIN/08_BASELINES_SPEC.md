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
| MDVT-MS | **full text** (PDF do bạn cung cấp, 2026-09-30) | text_image | theo paper; còn 2 điểm [C] (p, độ rộng lớp ẩn) |
| CB-Fake | **full text** (PDF do bạn cung cấp, 2026-09-30) | text_image | theo paper (Table 9 đầy đủ); còn vài điểm [C] nhỏ |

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

### MDVT-MS (full text, MLNLP 2023, tr. 121–125)
| Mục | Paper | Bản cài đặt |
|---|---|---|
| Text | MacBERT-base, vector [CLS] = r_TE; r_t = W_tf · r_TE (§3.2, **tuyến tính, không activation**) | `bert-base-uncased` [CLS] → Linear. MacBERT chỉ có bản tiếng Trung; Table 3 cho thấy BERT kém MacBERT khoảng 1 điểm |
| Ảnh | Swin-B, ảnh 3×224×224, bài nhiều ảnh thì lấy ảnh đầu; r_v = ReLU(W_vf · r_IE) (§3.3) | `swin_base_patch4_window7_224` pooled → Linear → ReLU |
| Fusion | concatenate / maximum / add / average (§3.4) | cả 4; mặc định **average** |
| MDVT-MS dùng cách gộp nào | **Paper mâu thuẫn**: abstract ghi *maximum*; mục đóng góp, §4.5.1 và Table 2 ghi *average* (0.9449). Table 3 ghi "maximum" nhưng cặp MacBERT+Swin-B lại ra đúng 0.9449 | chọn **average** vì phần lớn chỗ trong paper ghi như vậy; `fusion_method: max` vẫn chạy được |
| Detector | 2 lớp FC + softmax, cross-entropy (§3.5) | 2 Linear (ReLU ở giữa) + BCE một logit (tương đương) |
| p và độ rộng lớp ẩn | chỉ có trong Figure 2 dạng ảnh ("Value in (·)"), không đọc được từ text | **[C]** p = 768, lớp ẩn 256 |
| Dropout | không nhắc | 0 |
| Fine-tune | "finetune all the parameters" (§4.2) | **[P]** Phase 2 chỉ mở top-k block |
| Max length | 50 | **[P]** 64 (dùng chung cho dataset) |
| Đánh giá | Weibo, chia **train/val 8:2, không có test riêng** | split 70/15/15 của mình |

### CB-Fake (full text, MTAP 81:5587–5620)
| Mục | Paper | Bản cài đặt |
|---|---|---|
| Text | BERT-base-uncased, 768 → Dropout 0.2 → FC 768 → FC 32 = F_textual (§4.3.1, §5.3) | giống; activation của 2 lớp FC **[C]** ReLU |
| CapsNet COL | in 1 kênh, 256 filter, kernel 9 (Table 9) | giống: ảnh RGB được un-normalize, đổi sang ảnh xám (luminance) rồi resize |
| CapsNet PCL | 8 capsule, 256 → 32 kênh, kernel 9 | giống (Conv 256→32×8, stride 2) |
| CapsNet CCL | 2 capsule (bằng số lớp), num_routes 32×6×6, 8 → 16 | giống → 2×16 = F_visual 32-d. 32×6×6 ⇒ ảnh vào **28×28** |
| Routing | routing-by-agreement, t vòng (Algorithm 1) | **[C]** t = 3 (paper không cho số) |
| Loss của CapsNet | margin loss m⁺=0.9, m⁻=0.1, λ=0.5 (eq. 8–10) | giống, cộng vào loss qua `model_loss` với trọng số **[C]** 1.0 |
| Fusion | "concatenation" nhưng mô tả là **trung bình từng phần tử 50-50** → 32-d (§4.4) | 0.5·text + 0.5·visual |
| Classifier | FFN + softmax; Fig. 3 có một hidden layer | **[C]** Linear 32 → 32 ReLU → 1 |
| Cách train | BERT (10 epoch, AdamW 2e-5, batch 32, max_len 128) và CapsNet (batch 100, 30 epoch) train **riêng**, sau đó ghép | **[P]** train chung end-to-end qua Trainer; max_len 64 |
| Tiền xử lý | bỏ stopword bằng NLTK | **[C]** không bỏ (BERT cần câu nguyên vẹn; bảng so sánh dùng chung dữ liệu) |
| Nhánh LSTM | **không có** trong paper (snippet ResearchGate lúc trước là sai) | không có |
| Đánh giá | GossipCop 20,007 mẫu, chia **train/test 70:30, không có val** | split 70/15/15 của mình |

Test kiểm tra: kích thước từng lớp đúng Table 9 (1152 route, 2×16); margin loss khớp eq. 8 với giá trị tính tay; fusion đúng bằng 0.5/0.5; `squash` và routing khớp từng bước với Procedure 1.

**Ghi chú về số liệu CB-Fake:** Table 10 báo CB-Fake trên GossipCop có F1 0.84, **thấp hơn BERT text-only (0.94)**, dù accuracy cao hơn 1 điểm. Theo Table 12, SVM đạt 0.497 accuracy trên GossipCop; TLFND sau đó báo SVM đạt 0.498 và SpotFake+ đạt 0.856 (trùng với 0.856 ở đây). Nhiều khả năng các paper sau chép lại số baseline từ paper trước chứ không tự chạy lại.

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
| 5. Tái tạo số liệu paper | Chạy trên dataset và split của họ | MDVT, SpotFake, EANN, MVAE: **không làm được** (không có dữ liệu Weibo/Twitter). CB-Fake: **có thể** khi có dữ liệu FakeNewsNet đầy đủ (chia 70:30 như paper), để đối chiếu với con số 0.92 |

Lưu ý khi so với số liệu các paper báo cáo: TLFND báo SVM đạt 0.498 và CNN 0.796 accuracy trên GossipCop. TF-IDF+SVM của mình đạt **0.846**. Điều này cho thấy baseline trong các paper thường được tune kém, nên bảng của mình không so trực tiếp được với bảng của họ (khác cả split lẫn cách chọn threshold).

---

## 4. Chờ dữ liệu đầy đủ (thân bài + ảnh của cả hai lớp)

| Model | Cần gì | Ghi chú |
|---|---|---|
| TLFND | tiêu đề + thân bài (510 token) + nhiều ảnh mỗi bài | Không có code. Paper thiếu Algorithm 1, không nói luật dự đoán cuối, không cho kích thước BiLSTM |
| SAFE | tiêu đề + thân bài + caption ảnh | Có code gốc (TF2). Cần GloVe 840B và một model tạo caption (Show-and-Tell) |
| SpotFake+ | thân bài tách câu → XLNet (50 câu × 768) + VGG-19 fc 4096 | Có code gốc (`shiivangii/SpotFakePlus`). Là baseline mà TLFND và CB-Fake cùng so trên GossipCop |

README của SpotFake+ xác nhận bản dữ liệu đã làm sạch **chỉ được cấp qua email** shivangis@iiitd.ac.in, đúng với bước bạn đang làm.
