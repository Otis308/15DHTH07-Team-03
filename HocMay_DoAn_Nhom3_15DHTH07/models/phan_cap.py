"""Hướng mở rộng B: gom cụm phân cấp Ward, cắt cây, hệ số cophenetic và vẽ dendrogram."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score

# Thêm thư mục đồ án để vẫn chạy được từng file Python trực tiếp.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.khoang_cach import silhouette_theo_khoi


def _tim_cum_gan_nhat(cum, cum_truoc, cac_cum, tam, so_diem):
    """Cụm gần `cum` nhất theo khoảng cách Ward: sqrt(2·na·nb/(na+nb)) · ||tâm a - tâm b||."""
    cum_khac = cac_cum.copy()
    cum_khac.remove(cum)
    lech_tam = tam[cum_khac] - tam[cum]
    binh_phuong = np.sum(lech_tam ** 2, axis=1)
    n_a = float(so_diem[cum])
    n_b = so_diem[cum_khac].astype(float)
    he_so = 2 * n_a * n_b / (n_a + n_b)
    khoang_cach = np.sqrt(he_so * binh_phuong)
    vi_tri = int(np.argmin(khoang_cach))
    # Hòa thì ưu tiên cụm vừa đi qua, để chuỗi láng giềng dừng lại thay vì lặp vòng.
    if cum_truoc in cum_khac:
        vi_tri_cu = cum_khac.index(cum_truoc)
        if khoang_cach[vi_tri_cu] <= khoang_cach[vi_tri] + 1e-12:
            vi_tri = vi_tri_cu
    return cum_khac[vi_tri], float(khoang_cach[vi_tri])


def ward(X):
    """Ward theo chuỗi láng giềng gần nhất: đi theo cụm gần nhất, gộp khi hai cụm chọn nhau.
    Không cần lưu cả ma trận n x n nên chạy được trên toàn bộ tập Train. Trả về Z kiểu SciPy."""
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n < 2:
        return np.empty((0, 4))
    tam = np.zeros((2 * n - 1, p))
    tam[:n] = X
    so_diem = np.zeros(2 * n - 1, dtype=int)
    so_diem[:n] = 1
    cac_cum = list(range(n))
    duong_di = []
    cac_lan_gop = []

    for buoc in range(n - 1):
        cum_moi = n + buoc
        while True:
            if len(duong_di) == 0:
                duong_di.append(cac_cum[0])
            cum = duong_di[-1]
            cum_truoc = -1
            if len(duong_di) >= 2:
                cum_truoc = duong_di[-2]
            gan_nhat, do_cao = _tim_cum_gan_nhat(cum, cum_truoc, cac_cum, tam, so_diem)
            if gan_nhat != cum_truoc:
                duong_di.append(gan_nhat)
                continue

            a = min(cum, gan_nhat)
            b = max(cum, gan_nhat)
            tong_diem = int(so_diem[a] + so_diem[b])
            tong_toa_do = so_diem[a] * tam[a] + so_diem[b] * tam[b]
            tam[cum_moi] = tong_toa_do / tong_diem
            so_diem[cum_moi] = tong_diem
            cac_cum.remove(a)
            cac_cum.remove(b)
            cac_cum.append(cum_moi)
            cac_lan_gop.append((a, b, do_cao, tong_diem))
            duong_di.pop()
            duong_di.pop()
            break

    # Chuỗi láng giềng gộp không theo thứ tự chiều cao: sắp lại tăng dần và đổi lại ID nút cha
    # cho đúng định dạng Z của SciPy.
    thu_tu_chieu_cao = []
    for i in range(n - 1):
        do_cao = round(cac_lan_gop[i][2], 12)
        thu_tu_chieu_cao.append((do_cao, i))
    thu_tu_chieu_cao.sort()
    thu_tu = []
    for do_cao, i in thu_tu_chieu_cao:
        thu_tu.append(i)
    ma_nut_moi = {i: i for i in range(n)}
    for moi, cu in enumerate(thu_tu):
        ma_nut_moi[n + cu] = n + moi

    Z = np.empty((n - 1, 4), dtype=np.float64)
    for moi, cu in enumerate(thu_tu):
        c1, c2, h, sz = cac_lan_gop[cu]
        mc1, mc2 = ma_nut_moi[c1], ma_nut_moi[c2]
        Z[moi] = [min(mc1, mc2), max(mc1, mc2), h, sz]
    return Z


def cat_cay(Z, k):
    """Cắt cây `Z` thành đúng k cụm (nhãn 0..k-1) bằng cách chỉ thực hiện n-k lần gộp đầu."""
    n = len(Z) + 1
    if k < 1 or k > n:
        raise ValueError(f"k={k} phải nằm trong [1, {n}].")

    cum = {i: [i] for i in range(n)}
    for step in range(n - int(k)):
        c1, c2 = int(Z[step, 0]), int(Z[step, 1])
        thanh_vien_1 = cum.pop(c1)
        thanh_vien_2 = cum.pop(c2)
        cum[n + step] = thanh_vien_1 + thanh_vien_2

    nhan = np.empty(n, dtype=np.int64)
    for id_cum, thanh_vien in enumerate(cum.values()):
        nhan[thanh_vien] = id_cum
    return nhan


def cophenetic(X, Z):
    """Tương quan giữa khoảng cách gốc từng cặp và chiều cao gộp của cặp đó trên cây (n <= ~3000)."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    if n < 3:
        return 1.0

    d_goc = []
    d_cay = []

    D_coph = np.zeros((n, n), dtype=np.float64)
    cum = {i: np.array([i], dtype=np.int64) for i in range(n)}
    for step, row in enumerate(Z):
        m1 = cum.pop(int(row[0]))
        m2 = cum.pop(int(row[1]))
        h = float(row[2])
        for diem in m1:
            D_coph[diem, m2] = h
            D_coph[m2, diem] = h
        cum[n + step] = np.concatenate([m1, m2])

    for i in range(n - 1):
        diff = X_arr[i + 1:] - X_arr[i]
        d_goc.append(np.sqrt(np.sum(diff * diff, axis=1)))
        d_cay.append(D_coph[i, i + 1:])

    v_goc = np.concatenate(d_goc)
    v_cay = np.concatenate(d_cay)
    if np.std(v_goc) < 1e-12 or np.std(v_cay) < 1e-12:
        return 0.0
    return float(np.corrcoef(v_goc, v_cay)[0, 1])


def _thu_tu_la(Z, nut, n):
    """Thứ tự lá từ trái sang phải để các nhánh không cắt chéo nhau."""
    if nut < n:
        return [nut]
    dong = Z[nut - n]
    la_trai = _thu_tu_la(Z, int(dong[0]), n)
    la_phai = _thu_tu_la(Z, int(dong[1]), n)
    return la_trai + la_phai


def ve_cay_ward(Z, nhan_la=None, nguong_cat=None, ax=None, tieu_de="Cây phân cấp Ward (Dendrogram)"):
    """Vẽ dendrogram từ `Z`, có thể kẻ thêm vạch cắt ở chiều cao `nguong_cat`."""
    n = len(Z) + 1
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 4.8))

    thu_tu = _thu_tu_la(Z, 2 * n - 2, n)
    pos_x = {la: float(i) for i, la in enumerate(thu_tu)}
    pos_y = {la: 0.0 for la in range(n)}

    for step, row in enumerate(Z):
        c1, c2, h = int(row[0]), int(row[1]), float(row[2])
        x1, x2 = pos_x[c1], pos_x[c2]
        y1, y2 = pos_y[c1], pos_y[c2]
        mau = "#1E3A8A"
        if nguong_cat is not None and h <= nguong_cat:
            mau = "#0F766E"
        ax.plot([x1, x1, x2, x2], [y1, h, h, y2], color=mau, lw=2.0)
        new_id = n + step
        pos_x[new_id] = 0.5 * (x1 + x2)
        pos_y[new_id] = h
        ax.text(pos_x[new_id], h + float(Z[-1, 2]) * 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, color="#334155")

    if nguong_cat is not None:
        ax.axhline(nguong_cat, color="#DC2626", ls="--", lw=1.6, label=f"Mức cắt chiều cao = {nguong_cat:.2f}")
        ax.legend(loc="upper right", fontsize=8.5)

    nhan_hien = [nhan_la[i] if nhan_la else str(i) for i in thu_tu]
    ax.set_xticks(range(n))
    ax.set_xticklabels(nhan_hien, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Chiều cao hợp nhất Ward (khoảng cách)", fontsize=9.5)
    ax.set_xlabel("Giống đậu (tâm giống)", fontsize=9.5)
    ax.set_title(tieu_de, fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, float(Z[-1, 2]) * 1.28)
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    return ax


def quet_ward(X, y_true, Z=None, k_list=tuple(range(2, 16)), ham_ari=None):
    """Cắt cây Ward ở từng k trong `k_list`, trả về ARI, Silhouette và chiều cao cắt."""

    X_arr = np.asarray(X, dtype=np.float64)
    if Z is None:
        Z_use = ward(X_arr)
    else:
        Z_use = Z
    kq = []
    for k in k_list:
        nhan = cat_cay(Z_use, int(k))
        ham = ham_ari if ham_ari is not None else adjusted_rand_score
        ari_val = float(ham(y_true, nhan))
        _, sil_val = silhouette_theo_khoi(X_arr, nhan)
        chieu_cao = 0.0
        if int(k) < len(Z_use) + 1:
            chieu_cao = float(Z_use[len(Z_use) - int(k), 2])
        kq.append({
            "k": int(k),
            "ari": ari_val,
            "silhouette": sil_val,
            "chieu_cao_cat": chieu_cao,
        })
    return kq


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_mau = np.vstack([rng.normal(0.0, 0.3, (12, 3)), rng.normal(4.0, 0.3, (12, 3)), rng.normal(8.0, 0.3, (12, 3))])
    y_mau = np.array([0] * 12 + [1] * 12 + [2] * 12)
    Z_mau = ward(X_mau)
    coph = cophenetic(X_mau, Z_mau)
    bang = quet_ward(X_mau, y_mau, Z=Z_mau, k_list=[2, 3, 4])
    print(f"[OK] models/phan_cap.py: Z={Z_mau.shape}, cophenetic={coph:.4f}, ARI(k=3)={bang[1]['ari']:.4f}")
