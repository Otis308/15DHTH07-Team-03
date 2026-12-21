# DA-14: BẢY GIỐNG ĐẬU KHÔ NHÌN TỪ BÓNG CỦA CHÚNG — TÂM TRUNG BÌNH HAY MEDOID?

> **Câu hỏi nghiên cứu trọng tâm:** Trên 16 đặc trưng hình thái hạt đậu khô (**UCI Dry Bean Dataset, ID 602**, `13.611` mẫu × `7` giống), dùng **tâm thật có ngoài đời (Medoid — thuật toán K-Medoids/PAM)** hay **tâm trung bình ảo (Centroid — K-Means++)** gom nhóm chính xác hơn, chống chịu ngoại lai 1% tốt hơn, khi PCA giữ `d = 2..16` chiều phản ứng ra sao, và **gom cụm phân cấp Ward + biểu đồ cây Dendrogram (Hướng B)** có chỉ ra đúng những cặp giống hay bị nhầm lẫn nhất không?

---

## Bước đầu sau khi đã clone dự án

Trên Windows, cài Python rồi **bấm đúp `CHAY_WEB.bat`** trong thư mục dự án. File tự chuẩn bị thư viện nếu thiếu và mở trình duyệt. Ứng dụng nạp mô hình đã huấn luyện từ `app/models/`, đọc kết quả từ `results/`; **không chạy lại 10 seed**.

Lần đầu cần Internet để cài thư viện và tải dữ liệu UCI nếu máy chưa có. Các tệp mô hình và bảng kết quả đã được Git theo dõi, cần giữ chúng trong bản nộp. Không cần chạy `CHAY_TAT_CA.bat` để xem web; file đó chỉ dùng khi muốn tái tạo toàn bộ thực nghiệm.

## 1. Tái tạo toàn bộ kết quả & 12 biểu đồ bằng đúng 3 lệnh

Trên Windows, bấm đúp **`CHAY_TAT_CA.bat`** để chuẩn bị `.venv`, cài thư viện, chạy kiểm thử, thực nghiệm đầy đủ 10 seed, sinh hình rồi mở web. File dừng tại bước bị lỗi; thực nghiệm chạy lần lượt để giảm mức dùng RAM. Kết quả và mô hình cùng tên sẽ được cập nhật. Lần đầu cần Internet để cài thư viện hoặc tải dữ liệu; xem hướng dẫn bằng `CHAY_TAT_CA.bat --help`.

```bash
# Lệnh 1: Cài thư viện đúng phiên bản đã ghim
pip install -r requirements.txt

# Lệnh 2: Tải dữ liệu (nếu thiếu) và chạy thực nghiệm 10 seeds + Hướng B Ward + kiểm định + lưu mô hình
python experiments/chay.py --tat-ca

# Lệnh 3: Sinh đủ 12 hình (6 EDA + 6 kết quả thực nghiệm) tại results/hinh/
python analysis/ve_hinh.py
```

- Lệnh 2 tự động tải bộ **UCI Dry Bean (ID 602)** nếu máy chưa có, chạy toàn bộ 10 hạt giống (`20262027..20262036`), đo bộ nhớ ma trận, tiêm 1% ngoại lai công bằng trên cột `Area`, kiểm định Wilcoxon, khảo sát nhóm đặc trưng, gom cụm phân cấp **Hướng B Ward (`k = 2..15`, cây 7 tâm giống, Cophenetic)** và mốc trên Random Forest rồi lưu vào `results/bang/` cùng `app/models/`. *(Có thể thêm `--nhanh` nếu chỉ muốn chạy kiểm tra nhanh 2 seeds trong ~1–2 phút).*
- **Chạy kiểm thử tự động (`pytest`):**
  ```bash
  python -m pytest -v
  ```
- **Mở ứng dụng Web 6 màn hình (chạy 100% offline, không cần Internet/CDN):**
  ```bash
  # Cách dễ nhất trên Windows (tự tạo .venv riêng & cài thư viện nếu máy chưa có): double-click CHAY_WEB.bat
  # Hoặc chọn Python đã cài requirements.txt rồi bấm Run app/main.py / chạy lệnh:
  python app/main.py
  # Tự động mở trình duyệt tại: http://127.0.0.1:8000 (hoặc dùng: uvicorn app.main:app --reload)
  ```

  *(Lưu ý Windows nếu `pip install` ngoài PATH trỏ nhầm vào Python của Laragon/LMNM: dùng `.venv\Scripts\python.exe -m pip install -r requirements.txt` hoặc bấm đúp `CHAY_WEB.bat` để cài tách biệt hoàn toàn vào `.venv`.)*

---

## 2. Cấu trúc thư mục

```text
HocMay_DoAn_Nhom3_15DHTH07/
├── README.md                  # Tài liệu bao gồm (3 lệnh tái tạo + hướng dẫn chạy)
├── requirements.txt           # Các phiên bản thư viện
├── data/
│   ├── nap.py                 # Tải & kiểm kê đối chiếu thông số đề tài (13.611 × 17)
│   ├── tien_xu_ly.py          # Chia 80/20 phân tầng, StandardScaler chống rò rỉ, tiêm ngoại lai
│   └── raw/DryBeanDataset/    # Thư mục chứa Dry_Bean_Dataset.arff (tự tải nếu thiếu)
├── models/                    # pam.py, kmeans.py, giam_chieu.py, khoang_cach.py, phan_cap.py, doi_chieu.py
├── experiments/
│   ├── cau_hinh.py            # Hạt giống gốc HAT_GIONG = 20262027 & lưới tham số chung
│   └── chay.py                # Chạy 10 seeds, Wilcoxon, Random Forest, nhóm đặc trưng & Ward Hướng B
├── analysis/
│   ├── kham_pha.py            # Kiểm tra tương quan & sinh 6 hình EDA
│   └── ve_hinh.py             # Đọc kết quả và sinh 6 hình kết quả (Hình 07 -> 12)
├── results/
│   ├── bang/                  # Toàn bộ bảng CSV/JSON thực nghiệm (10 seeds & Ward Hướng B)
│   └── hinh/                  # 12 biểu đồ PNG 300 DPI phục vụ báo cáo
├── tests/
│   ├── test_thuat_toan.py     # Kiểm chứng bản tự viết khớp sklearn/scipy/kmedoids & không rò rỉ
│   └── test_app_api.py        # Kiểm thử API 6 màn hình FastAPI, mô hình lưu & đủ 12 hình
├── app/                       # Ứng dụng Web minh họa 6 màn hình
└── bao_cao/
    └── Bao_Cao_Cuoi_Ky_DA14_Nhom03.md
```

---

## 3. Tóm tắt kết quả chính (10 seeds, `Mean ± SD`)

| Phương pháp / Điều kiện                                           | ARI (Sạch)                        | ARI (1% Ngoại lai `Area ×8–12`) | Mức tụt `ΔARI`  | Nhận xét chính                                                                                                  |
| ----------------------------------------------------------------------- | ---------------------------------- | ------------------------------------ | -------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **Baseline sàn (1 cụm)**                                        | `0,000`                          | `0,000`                            | `0,000`            | Điểm mốc sàn không phân biệt giống                                                                         |
| **K-Means THÔ (chưa chuẩn hóa, `k=7`)**                     | `0,379 ± 0,011`                 | `0,378 ± 0,048`                   | `-0,001`           | Cột `Area` lấn át 15 cột còn lại                                                                           |
| **K-Means++ (`16D` chuẩn hóa, `k=7`)**                      | `0,665 ± 0,007`                 | `0,598 ± 0,063`                   | **`-0,068`** | Bị 1% ngoại lai kéo lệch tâm nặng                                                                            |
| **K-Medoids PAM (`16D` chuẩn hóa, `k=7`)**                  | **`0,695 ± 0,015`**       | **`0,689 ± 0,016`**         | **`-0,006`** | Thắng K-Means có ý nghĩa (`p = 0,00195`), bền gấp 11×                                                     |
| **K-Medoids PAM (`PCA d=4`, `k=7`)**                          | `0,626 ± 0,029`                 | `0,616 ± 0,026`                   | `-0,010`           | Ngưỡng 95% làm rơi thông tin vỏ hạt (`PC5–PC7`)                                                          |
| **K-Medoids PAM (`PCA d=7`, `k=7`)**                          | **`0,695 ± 0,011`**       | `0,683 ± 0,027`                   | `-0,012`           | Mốc PCA tối ưu (`99,61%` phương sai)                                                                        |
| **Mở rộng B: Ward (`k=7` / đỉnh `k=9`, `10.888` hạt)** | `0,571` (`0,642` tại `k=9`) | —                                   | —                   | Cây 7 giống (`Cophenetic = 0,864`): `DERMASON+SIRA` & `BARBUNYA+CALI` gộp đầu khớp top 2 nhầm lẫn RF |
| **Mốc trên: Random Forest (`16D` / `PCA d=7`)**             | `0,810` / `0,828`              | —                                   | —                   | Test Accuracy `92,03%` / `92,88%`, Macro-F1 `93,07%` / `93,88%`                                            |
