# Mã nguồn Bài tập nhóm — Nhóm 03 (Lớp 15DHTH07)
**Đề tài N02:** Nhận dạng 26 chữ cái in hoa từ đặc trưng thống kê của ảnh (UCI Letter Recognition — `letter`, version=1)

## 1. Cấu trúc thư mục `ma_nguon/`
- `Nhom03_N02_Letter_Recognition.ipynb`: Notebook chạy trọn vẹn từ đầu tới cuối (tải dữ liệu, EDA, trực quan hóa, tiền xử lý, phân lớp 5-fold CV, đường cong kiểm chứng, phân tích nhầm lẫn theo câu hỏi nghiên cứu N02, và 4 thuật toán gom cụm).
- `run_experiments.py`: Script Python tái lập toàn bộ thực nghiệm định lượng và xuất bảng kết quả vào `outputs/`.
- `generate_figures.py`: Script Python tái tạo toàn bộ 13 biểu đồ độ phân giải cao trong `figures/`.
- `requirements.txt`: Danh sách thư viện Python cần thiết.
- `outputs/`: Kết quả định lượng dạng `.csv`, `.json`, `.npy` đã xuất sẵn để đối chiếu.
- `figures/`: Toàn bộ 13 hình ảnh biểu đồ sử dụng trong `baocao.pdf`.

## 2. Hướng dẫn cài đặt và chạy lại từ đầu
```bash
pip install -r requirements.txt
python run_experiments.py
python generate_figures.py
```
Hoặc mở `Nhom03_N02_Letter_Recognition.ipynb` bằng Jupyter Notebook / VS Code và chọn **Run All**.
Mọi thuật toán ngẫu nhiên đều cố định hạt giống `RANDOM_STATE = 42` để đảm bảo kết quả tái lập trên mọi máy.
