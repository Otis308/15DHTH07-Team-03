# HR-07 — Humanoid-Gym (Nhóm 3, lớp 15DHTH07)

Kiểm chứng bài báo *Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real Transfer* (arXiv:2404.05695) hoàn toàn trên mô phỏng (Isaac Gym → MuJoCo).

## 1. Nguồn và giấy phép
- Repo gốc: https://github.com/roboterax/humanoid-gym, **commit `ae46e20`** (lệnh `git rev-parse --short HEAD`).
- Repo **không có file LICENSE ở thư mục gốc**. Giấy phép duy nhất đi kèm là `humanoid/envs/base/LICENSE` (BSD-3-Clause, bản quyền NVIDIA và ETH Zurich, cho phần mã kế thừa từ legged_gym); các tệp mã mang tiêu đề SPDX tương ứng.
- Isaac Gym Preview 4 là phần mềm của NVIDIA, theo điều khoản riêng của NVIDIA, **không kèm trong repo** (192 MB, vượt giới hạn của GitHub và thuộc quyền NVIDIA). Tải tại https://developer.nvidia.com/isaac-gym hoặc từ thư mục Drive được gọi ở ô đầu của notebook.

## 2. Cấu trúc gói nộp
```
HocMay_GD1_Nhom3_15DHTH07/
├── Bao_cao_GD1.pdf, HR07_HumanoidGym_Nhom3.pptx
├── Nhat_ky_ghi_log.pdf, Bang_phan_cong_tu_thuat.pdf
├── Ma_nguon/
│   ├── Nhom3_HR07_SourceCode.ipynb   # notebook chạy toàn bộ V3 → V6 trên Kaggle
│   ├── scripts/                      # sim2sim_eval.py, play_eval.py, run_v4.py, sweep.py, plot_curves.py, phase_period.py
│   ├── config_overrides.json         # chỉ để mô tả, KHÔNG script nào đọc file này
│   ├── requirements.txt
│   └── README.md
├── Ket_qua_nghiem_thu/               # V3 (csv, video), V4 (3 seed), V5 (sweep), V6 (tổng hợp)
└── Tai_nguyen/                       # meshes.zip, mjcf.zip, terrain.zip, policy.pt
```

## 3. Các script (chạy qua notebook, không chạy độc lập)
Các script được notebook ghi ra `/kaggle/working/scripts/` (ô `%%writefile`) và chạy trong virtualenv Python 3.8; đường dẫn `/kaggle/working/humanoid-gym` được viết cứng. Muốn chạy ngoài Kaggle phải sửa đường dẫn này.

| Script | Việc làm | Tham số / biến môi trường |
|---|---|---|
| `sim2sim_eval.py` | Đánh giá MuJoCo (phẳng, `--terrain` cho địa hình), xuất video và CSV | `--load_model --terrain --label --out_video --out_csv` |
| `play_eval.py` | Đánh giá Isaac Gym, xuất video và CSV | biến môi trường `HR07_COND` (flat/terrain), `HR07_POLICY`, `HR07_LABEL`, `HR07_OUT_VIDEO`, `HR07_OUT_CSV` |
| `run_v4.py` | Huấn luyện PPO (mặt phẳng, 4096 env, 100 vòng) | `HR07_LOG_ROOT` và các cờ `--task=humanoid_ppo --headless --num_envs 4096 --max_iterations 100 --seed N --run_name ...` |
| `sweep.py` | Quét nhiễu khối lượng, ma sát, độ trễ trên MuJoCo (26 cấu hình) | `--load_model --out_csv --out_plot` |
| `plot_curves.py` | Vẽ đường cong học 3 seed và trung bình ± độ lệch chuẩn | `--v4_dir --out_plots --out_csv` |
| `phase_period.py` | Đo chu kỳ dáng đi và vẽ phase portrait khớp cổ chân từ CSV của V3 | `--csv_dir --out_png` |

Các hàm `run_seed()`, `run_sim2sim_for_seed()` và các ô tổng hợp V6 chỉ có trong notebook.

## 4. Cách chạy lại
Yêu cầu: Kaggle Notebooks, GPU **T4 x2**, Internet **On**. Notebook tự tải tài nguyên bằng `gdown` từ thư mục Drive chia sẻ (ô đầu tiên). Nếu link không còn truy cập được, đặt các file trong `Tai_nguyen/` và `IsaacGym_Preview_4_Package.tar` (tải từ NVIDIA) vào `/kaggle/working/drive_files/`.

### Chế độ 1 — Kiểm chứng nhanh (~5–10 phút)
1. Mở `Nhom3_HR07_SourceCode.ipynb` trên Kaggle, bật GPU T4 x2 và Internet.
2. Chạy **Mục 1 → 2.1** (cài Python 3.8, Isaac Gym, MuJoCo; kết quả cuối là `Smoke OK`).
3. Chạy **Mục V3** (chạy `policy_example.pt` và `policy.pt` trên MuJoCo và Isaac Gym).
4. Chạy **Mục 4.0 → 4.1** (smoke test 5 vòng, ~0,5 phút).
5. Ba ô huấn luyện Seed 1, 2, 3 mỗi ô có hai dòng `seed_N = run_seed(N)` và `run_sim2sim_for_seed(N)`: **xóa dòng đầu `seed_N = run_seed(N)`** (huấn luyện ~15 phút/seed), chỉ giữ dòng `run_sim2sim_for_seed(N)`. Trước đó chép 3 thư mục `Seed_1..3` từ `Ket_qua_nghiem_thu/V4/` vào `/kaggle/working/HR07_results/V4/`, rồi chạy `run_sim2sim_for_seed(1..3)`, mục **4.5**, **4.6**, **V5**, **V6**.

### Chế độ 2 — Tái lập toàn phần (~60 phút)
**Save Version → Save & Run All (Commit)**: chạy liền từ Mục 1 đến V6 và xuất `HR07_results.zip`.

## 5. Lưu ý về số liệu (đọc trước khi đối chiếu)
- **Số liệu chính thức** của báo cáo là số trong `Ket_qua_nghiem_thu/` (CSV, video, biểu đồ). Isaac Gym không hoàn toàn tất định nên mỗi lần chạy lại có thể lệch nhẹ (ví dụ Isaac Gym địa hình: 0,0712 trong CSV nộp, 0,0698 ở lần chạy cũ in trong notebook).
- **Seed 2:** thư mục `Seed_2_104747` và hai file sim2sim ngày 20/12 (`…seed2…_20261220_…`) là lần chạy cuối dùng trong báo cáo (reward 84,97; sai số mặt phẳng 0,1005; ngã địa hình lúc 1,66 s). Một số ô notebook còn in số của lần chạy trước (82,08; 0,1570; 1,22 s).
- **Hai định nghĩa sai số** trong cột `sai_so_vx` của `V6/v6_tong_hop_du_an.csv`: V3 và V4 là sai số tuyệt đối trung bình **cả 8 s**; V5 là sai số **sau giây thứ nhất**. Không so trực tiếp hai nhóm này.
- **Tên file:** các file sim2sim của V4 mang tiền tố `v3_` do script dùng chung; `v3_mujoco_flat_team_policy_*` trùng byte với `v3_mujoco_flat_policy_example_*` vì `Tai_nguyen/policy.pt` có cùng md5 (`11364c74…`) với `policy_example.pt` của repo.
- **Tên cột CSV:** `knee_q`, `knee_dq` thực ra là khớp **cổ chân trái** (chỉ số 4 của XBot-L; khớp gối là chỉ số 3).
- **`config_overrides.json`:** chỉ mô tả cấu hình. Giá trị thực tế nằm trong `run_v4.py` (`plane`, `curriculum=False`, `buffer_size_multiplier=2.0`) và `sim2sim_eval.py`.
- Thư mục `V4/`, `V5/` đã được sắp xếp lại so với thư mục tạo bởi notebook (`V5/csv`, `V5/plots` → để phẳng trong `V5/`).
- `Tai_nguyen/` chỉ chứa bản sao nguyên vẹn các file của repo gốc (meshes, mjcf, terrain, policy_example); mjcf khác repo duy nhất ở ký tự xuống dòng.
