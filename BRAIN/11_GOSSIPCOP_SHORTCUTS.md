# GossipCop: điểm số có đến từ bản sao và đường tắt không

- **Ngày:** 2026-12-28
- **Code:** `projects/gossipcop/scripts/shortcut_study.py`, bảng ở `projects/gossipcop/results_shortcuts/`
- **Vai trò trong paper:** phần phụ, chỉ dùng chữ, để đối chiếu với FB Ads (`BRAIN/10_FB_ADS_V2.md`, mục T8)

## Dữ liệu

`gossipcop_fake.csv` và `gossipcop_real.csv` của FakeNewsNet: 22.140 bài, chỉ có **tiêu đề**. Bỏ 356 bài thuộc nhóm trùng tiêu đề hoặc URL nhưng mang cả hai nhãn, còn 21.784 bài (23,7% tin giả). Metadata: 8 đặc trưng tiêu đề và số tweet.

## Kết quả

AUC, trung bình 5 fold và 3 lần chia. "Text + metadata" là TF-IDF ký tự và random forest, trọng số bằng nhau, giống hệt bên FB Ads.

| Cách chia | TF-IDF ký tự | RF metadata | Text + metadata | Chỉ tên miền | Chỉ số tweet |
|---|---|---|---|---|---|
| Ngẫu nhiên | 0,879 | 0,836 | 0,926 | 0,809 | 0,811 |
| Không trùng tiêu đề và URL (cách chia đang dùng trong repo) | 0,873 | 0,829 | 0,923 | 0,803 | 0,812 |
| Bỏ thêm tiêu đề gần giống | 0,872 | 0,829 | 0,923 | 0,803 | 0,812 |
| Bỏ thêm tên miền trùng | 0,864 | 0,819 | 0,916 | 0,524 | 0,812 |

Đặt cạnh FB Ads, cùng bộ model (text + metadata):

| | FB Ads | GossipCop |
|---|---|---|
| Quảng cáo hoặc bài test có chữ y hệt trong train, khi chia ngẫu nhiên | 84% | 7% |
| AUC khi chia ngẫu nhiên | 0,982 | 0,926 |
| AUC khi không trùng nguồn (page hoặc tên miền) và không trùng nội dung | 0,874 | 0,916 |
| Mức giảm | 0,108 | 0,011 |
| AUC khi chỉ biết nguồn, nguồn đã có trong train (chia ngẫu nhiên) | 0,986 | 0,809 |

- **Hiện tượng của FB Ads gần như không lặp lại ở GossipCop.** Bản sao ít nên bỏ đi gần như không đổi điểm. Bỏ tên miền trùng chỉ làm AUC giảm 0,007 [0,002; 0,014].
- Tên miền tự nó cho AUC 0,803, nhưng model chữ không dựa nhiều vào đó: khi chỉ so các bài cùng tên miền, text + metadata vẫn được 0,879 [0,854; 0,917].
- **Số tweet một mình được AUC 0,811 và không giảm ở cách chia nào.** Chia dữ liệu không phát hiện được loại tín hiệu này. Nó có thể là khác biệt thật về lan truyền, hoặc do cách thu thập hai lớp khác nhau. Phải báo riêng bản chỉ có chữ.
- **Không bao giờ đưa URL vào model.** Tin thật được ghi URL có `http(s)://`, tin giả thì không. Chỉ nhìn chi tiết đó đã được AUC 0,9996.
- Theo thời gian (lấy ngày từ mã tweet sớm nhất), text + metadata được 0,928, và 0,916 khi bỏ tên miền trùng, dù train lúc đó chỉ còn 2.022 bài.

Khoảng tin cậy 95% lấy mẫu lại theo tên miền, tính trên lần chia đầu tiên.

## Giới hạn

- Chỉ có tiêu đề, nên AUC của phần chữ không so trực tiếp được với các paper dùng cả thân bài.
- Chưa chạy model neural trên các cách chia này.
- Một số tiêu đề là lỗi thu thập ("Contact Support", tên trang web), chưa lọc.
