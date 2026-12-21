# Ứng dụng Web minh họa DA-14: Tâm trung bình hay Medoid?

Ứng dụng web phục vụ đồ án cuối kỳ học phần **Học máy** (tiêu chí **B5 — 20% điểm**), xây dựng bằng **FastAPI + HTML/CSS/JavaScript thuần + HTML5 Canvas**, **chạy 100% offline** (không phụ thuộc CDN nào). Giao diện gồm **4 tab**, gói đủ **6 chức năng màn hình** theo chuẩn môn học (xem bảng ánh xạ ở mục 3).

---

## 1. Mở web sau khi clone, không huấn luyện lại

Trên Windows, cài Python rồi bấm đúp **`CHAY_WEB.bat`** ở thư mục gốc. File tự chuẩn bị thư viện nếu thiếu và mở trình duyệt. Không cần chạy thực nghiệm 10 seed.

Hoặc chạy thủ công tại thư mục gốc:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app/main.py
```

Ứng dụng dùng 6 tệp mô hình đã lưu trong `app/models/` và các bảng trong `results/bang/`. Lần đầu cần Internet để cài thư viện và tải dữ liệu UCI nếu thiếu. Sau đó ứng dụng không cần Internet để hiển thị giao diện hay suy luận.

Mở trình duyệt tại:
- **Ứng dụng (4 tab):** `http://127.0.0.1:8000`
- **Tài liệu API tự sinh (Swagger UI):** `http://127.0.0.1:8000/docs`

Muốn tái tạo toàn bộ số liệu nghiên cứu thì dùng `CHAY_TAT_CA.bat` hoặc ba lệnh trong README chính. Đây là luồng riêng, không bắt buộc trước khi mở web.

---

## 2. Kiến trúc và nguyên tắc đã tuân thủ

1. **Huấn luyện ngoại tuyến, ứng dụng chỉ suy luận:** `app/state.py` nạp 6 tệp mô hình đã lưu trong `app/models/` (`scaler.joblib`, `pca_svd.joblib`, `pam_k7.joblib` gồm `d = 4, 7, 16`, `kmeans_k7.joblib`, `kmeans_raw_k7.joblib`, `rf_moc_tren.joblib`), không huấn luyện lúc khởi động.
2. **Gọi thẳng mã gốc, không nhân bản thuật toán:** mọi router trong `app/api/` và endpoint `POST /api/screen6/cluster` của tab Playground đều gọi trực tiếp mã trong `data/` và `models/`; trình duyệt chỉ vẽ, không tính lại thuật toán.
3. **100% offline, không CDN:** mọi biểu đồ vẽ bằng HTML5 Canvas trong `app/static/js/charts.js`; dùng font hệ thống và một file CSS duy nhất (`app/static/css/style.css`).
4. **Trạng thái kết nối luôn nhìn thấy được, không dùng `alert()`:** góc trên có nhãn trạng thái máy chủ (*Đang kết nối… / Sẵn sàng · 13.611 hạt / Mất kết nối máy chủ*). Mọi lỗi gọi API hiện thông báo nhỏ (toast) tự ẩn, trang không bị treo.
5. **Tương phản WCAG AA (≥ 4,5:1), hiển thị được từ 1920px xuống 768px:**
   - Chữ chính `#0F172A` trên nền `#FFFFFF`: **17,85:1** (AAA).
   - Chữ phụ `#475569` trên nền `#FFFFFF`: **7,58:1** (AAA).
   - Chữ mờ `#64748B` trên nền `#FFFFFF`: **4,76:1** (AA).
   - Nút chính / PAM: chữ `#FFFFFF` trên `#0F766E`: **5,47:1** (AA).
   - K-Means: chữ `#FFFFFF` trên `#1D4ED8`: **6,70:1** (AA).
   - Cảnh báo: chữ `#FFFFFF` trên `#DC2626`: **4,83:1** (AA).
   - Không chỉ dùng màu để phân biệt: luôn kèm ký hiệu (`+` cho tâm K-Means, `◉` cho medoid PAM) và nhãn chữ.

---

## 3. Bốn tab giao diện và 6 chức năng màn hình theo chuẩn môn học

### 3.1. Bảng ánh xạ 6 màn hình chuẩn → 4 tab

| # | Màn hình theo chuẩn môn học | Nằm ở tab / khu vực | API phục vụ |
|---|---|---|---|
| 1 | **Tổng quan & Dữ liệu** | Tab **Dữ liệu** | `GET /api/thong_ke`, `GET /api/mau` |
| 2 | **Thử mô hình trực tiếp** | Tab **Thử nghiệm & Huấn luyện** → mục con *Thử 1 hạt mẫu* | `POST /api/du_doan` |
| 3 | **Huấn luyện & Đánh giá** | Tab **Thử nghiệm & Huấn luyện** → mục con *Huấn luyện trực tiếp* | `POST /api/train`, `GET /api/train/status`, `POST /api/train/stop` |
| 4 | **Giảm chiều PCA (CLO1)** | Tab **Playground tương tác** → khối PCA bên dưới hai bản đồ (dùng chung thanh trượt `d`) | `GET /api/phuong_sai`, `GET /api/pca?k=…` |
| 5 | **So sánh & Kết quả** | Tab **Báo cáo thực nghiệm** | `GET /api/results`, `GET /api/results/csv` |
| 6 | **Tâm (+) hay Medoid (◉)** — màn đặc thù DA-14 | Tab **Playground tương tác** (tab mở mặc định) → hai bản đồ | `GET /api/screen6_data`, `POST /api/screen6/cluster` |

Màn 4 và màn 6 được gộp vào cùng tab Playground vì cả hai cùng điều khiển bằng thanh trượt số chiều PCA `d`. Kéo `d` một lần thì hai bản đồ gom cụm, phổ phương sai và đường ARI theo `d` cùng cập nhật, nên dễ thấy ngay ảnh hưởng của việc giảm chiều.

### 3.2. Nội dung từng tab

| Tab | Chức năng chính |
|---|---|
| **Playground tương tác** | Thanh trượt `k` (2–12) và `d` (2–16, mặc định 16); công tắc *Chuẩn hóa Z-score*; công tắc *Tiêm ngoại lai 1%*; nút *Đặt lại*. Hai bản đồ PC1–PC2 đồng bộ zoom/pan: trái là K-Means (tâm `+`), phải là PAM (medoid `◉`), mỗi bên có nhãn ARI. Chỉ số **Lệch tâm (+)** (đơn vị σ) cho biết tâm K-Means bị ngoại lai kéo lệch bao xa. Bấm một `◉` để mở ngăn kéo xem đủ 16 số đo của hạt medoid thật. Chú giải lọc riêng từng giống. Khối PCA: phổ phương sai tích lũy, ARI theo `d` (sạch so với 1% ngoại lai), KPI phương sai giữ lại / MSE dựng ngược trên Test / mốc 80–90–95–99%, bảng loadings 16 đặc trưng. Đồ thị 3 đường theo `k` (ARI PAM, ARI K-Means, Silhouette), bật/tắt dải `± SD`. |
| **Dữ liệu** | KPI kiểm kê (13.611 hạt, ô khuyết và trùng lặp, số cặp `\|r\| > 0,9`), biểu đồ phân bố 7 giống, bảng thang đo min–max của 16 đặc trưng, bảng 7 mẫu đại diện từ tập Train (xem đủ 16 cột, tải lại mẫu). |
| **Thử nghiệm & Huấn luyện** | *Thử 1 hạt mẫu:* nạp hạt từ tập Test theo chỉ số hoặc ngẫu nhiên, sửa 16 số đo, chọn mô hình rồi so sánh cạnh nhau 6 mô hình (K-Means chưa chuẩn hóa, PAM 16D, K-Means 16D, PCA d=7 + PAM, PCA d=4 + PAM, Random Forest); có cảnh báo ngoại lai và hạt medoid thật. *Huấn luyện trực tiếp:* chạy nền PAM/K-Means trên mẫu con 200–5.000 hạt, có thanh tiến độ, nút Dừng, nhật ký, KPI ARI/NMI/Silhouette, bảng chéo cụm × giống, bảng Precision/Recall/F1 (ghép Hungarian 1-1 khi `k = 7`). |
| **Báo cáo thực nghiệm** | Đọc `results/bang/*.csv` đã chạy sẵn. *Biểu đồ tổng quan:* biểu đồ cột có thanh sai số `± SD` và đường cong theo `k` (chọn không gian `d`). *Bảng chi tiết theo k:* sắp xếp được. *Wilcoxon & Ward:* kiểm định ghép cặp và hướng mở rộng B (`k = 2..15`). Nút *Tải CSV gốc*. |

---

## 4. Ảnh chụp giao diện *(chụp và đặt vào `app/screenshots/` trước khi nén nộp)*

- `screenshots/tab_1_playground.png`: Playground, hai bản đồ K-Means (`+`) / PAM (`◉`) khi bật *Tiêm ngoại lai 1%* (màn chuẩn 6), kèm khối PCA (màn chuẩn 4)
- `screenshots/tab_2_du_lieu.png`: tab Dữ liệu (màn chuẩn 1)
- `screenshots/tab_3a_thu_1_hat.png`: Thử nghiệm & Huấn luyện → *Thử 1 hạt mẫu* (màn chuẩn 2)
- `screenshots/tab_3b_huan_luyen.png`: Thử nghiệm & Huấn luyện → *Huấn luyện trực tiếp* (màn chuẩn 3)
- `screenshots/tab_4_bao_cao.png`: Báo cáo thực nghiệm, `Mean ± SD` và Wilcoxon (màn chuẩn 5)

---

## 5. Kịch bản demo 3 phút khi bảo vệ

1. **0:00 – 0:30 (tab Dữ liệu và `/docs`):** mở `http://127.0.0.1:8000`, chuyển sang tab *Dữ liệu*, chỉ số liệu kiểm kê (13.611 × 16, 21 cặp `|r| > 0,9`, 7 mẫu hạt thật); mở thêm `/docs` tự sinh.
2. **0:30 – 1:15 (tab Playground, điểm nhấn chính):** bật công tắc **Tiêm ngoại lai 1%** → dấu `+` (K-Means) bị kéo lệch rõ (*Lệch tâm (+)* đo được ~6,8 σ ở `k = 7, d = 16`), trong khi 7 medoid `◉` (PAM) giữ nguyên đúng 7 hạt cũ trước và sau khi tiêm; mức tụt ARI trung bình 10 seed thì xem ở tab *Báo cáo* (K-Means 16D, `k = 7`: −0,068 so với PAM −0,006); bấm vào một `◉` để xem đủ 16 số đo hạt thật; tắt *Chuẩn hóa Z-score* để thấy cụm bị chi phối bởi `Area`.
3. **1:15 – 1:55 (tab Playground, khối PCA, trọng tâm CLO1):** kéo thanh `d` từ `16 → 7 → 4 → 2`, giải thích ngưỡng 95% (`d = 4`) so với đỉnh ARI của PAM (`d = 7`, 99,6%), và vì sao K-Means bị ngoại lai đánh sập từ `d ≥ 5`.
4. **1:55 – 2:30 (tab Thử nghiệm & Huấn luyện → Thử 1 hạt mẫu, rồi tab Báo cáo):** suy luận một hạt (K-Means chưa chuẩn hóa đoán sai, PAM khớp giống thật và chỉ ra hạt medoid thật); sang tab *Báo cáo thực nghiệm* chỉ biểu đồ có thanh sai số `± SD`, bảng Wilcoxon (`p = 0,00195`) và tải CSV.
5. **2:30 – 3:00 (Huấn luyện trực tiếp và kiểm tra lỗi):** chạy nhanh với `n = 600`, xem thanh tiến độ cập nhật thật; nếu giảng viên yêu cầu, tắt server để thấy nhãn trạng thái chuyển sang *Mất kết nối máy chủ* và thông báo lỗi hiện rõ, trang không bị treo.
