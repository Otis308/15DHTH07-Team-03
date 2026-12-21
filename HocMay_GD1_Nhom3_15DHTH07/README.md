# 15DHTH07-Team-03 — HR-07 Humanoid-Gym (Giai đoạn 1, Học máy)

Kiểm chứng bài báo *Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer* (arXiv:2404.05695) trên mô phỏng Isaac Gym → MuJoCo.
**Thành viên:** Đào Trọng Nguyên Vũ (nhóm trưởng), Nguyễn Thị Hạnh, Phạm Hoàng Minh, Nguyễn Thành Nam.

## Nội dung repo
| Thư mục / file | Nội dung |
|---|---|
| `Bao_cao_GD1.pdf` | Báo cáo Giai đoạn 1 |
| `HR07_HumanoidGym_Nhom3.pptx` | Slide đã dùng tại buổi báo cáo |
| `Nhat_ky_ghi_log.pdf` | Nhật ký cài đặt và sự cố |
| `Bang_phan_cong_tu_thuat.pdf` | Bảng phân công và tự thuật |
| `Ket_qua_nghiem_thu/` | Bằng chứng chạy: V3 (mô hình mẫu), V4 (tự huấn luyện 3 seed), V5 (thử nhiễu), V6 (tổng hợp); gồm CSV, video MP4, biểu đồ |
| `Ma_nguon/` | Notebook Kaggle, scripts, `requirements.txt`, `README.md` hướng dẫn chạy lại |
| `Tai_nguyen/` | `meshes.zip`, `mjcf.zip`, `terrain.zip`, `policy.pt` (bản sao tài nguyên của repo gốc) |

## Kết luận ngắn
Chính sách mẫu chuyển từ Isaac Gym sang MuJoCo mà không huấn luyện lại, đi hết 8 giây không ngã trên mặt phẳng và địa hình gồ ghề. Ba chính sách nhóm tự huấn luyện (100 vòng, mặt phẳng) đi vững trên mặt phẳng nhưng ngã sau 1,33–2,35 giây trên địa hình gồ ghề. Kết luận: **tái lập một phần**. Chi tiết trong báo cáo.

## Chạy lại
Xem `Ma_nguon/README.md`. Cần Kaggle Notebooks, GPU T4 x2, Internet bật. File Isaac Gym Preview 4 (192 MB) **không kèm trong repo**, tải từ NVIDIA hoặc từ thư mục Drive được gọi ở ô đầu notebook.
Repo gốc được kiểm chứng: https://github.com/roboterax/humanoid-gym (commit `ae46e20`).
