"""
Tối ưu hóa tuyến đường giao hàng bằng Moth-Flame Optimization (MFO)
- Đầu vào : danh sách địa điểm (tên, x, y). Điểm đầu tiên là kho (depot).
- MFO     : tìm tuyến đường có tổng quãng đường ngắn nhất (đi qua mọi điểm, quay về kho).
- So sánh : với tuyến đường ngẫu nhiên.
"""
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# 1. DỮ LIỆU ĐẦU VÀO (sửa tại đây). Điểm đầu tiên = kho.
# ----------------------------------------------------------------------
LOCATIONS = [
    ("Kho",        50, 50),
    ("KH 1",       10, 80),
    ("KH 2",       25, 15),
    ("KH 3",       80, 90),
    ("KH 4",       90, 20),
    ("KH 5",       65, 60),
    ("KH 6",       30, 55),
    ("KH 7",       45, 85),
    ("KH 8",       75, 35),
    ("KH 9",       15, 40),
    ("KH 10",      60, 10),
    ("KH 11",      95, 65),
    ("KH 12",      40, 30),
    ("KH 13",      20, 95),
    ("KH 14",      85, 50),
    ("KH 15",      55, 75),
]


# ----------------------------------------------------------------------
# 2. HÀM TIỆN ÍCH
# ----------------------------------------------------------------------
def distance_matrix(locations):
    pts = np.array([[x, y] for _, x, y in locations], dtype=float)
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def route_length(route, dist):
    """Tổng quãng đường: kho -> các điểm theo thứ tự -> kho."""
    path = [0] + list(route) + [0]
    return sum(dist[path[i], path[i + 1]] for i in range(len(path) - 1))


def decode(position):
    """Random-key: sắp xếp vị trí liên tục -> hoán vị các điểm giao (1..n-1)."""
    return (np.argsort(position) + 1).tolist()


# ----------------------------------------------------------------------
# 3. THUẬT TOÁN MOTH-FLAME OPTIMIZATION
# ----------------------------------------------------------------------
def mfo_tsp(dist, n_moths=60, max_iter=500, b=1.0, seed=None):
    rng = np.random.default_rng(seed)
    dim = len(dist) - 1                     # số điểm giao (không tính kho)
    lb, ub = 0.0, 1.0

    # Khởi tạo đàn bướm đêm
    moths = rng.uniform(lb, ub, (n_moths, dim))
    fitness = np.array([route_length(decode(m), dist) for m in moths])

    # Flames ban đầu: sắp xếp bướm theo fitness
    idx = np.argsort(fitness)
    flames = moths[idx].copy()
    flames_fit = fitness[idx].copy()

    best_pos = flames[0].copy()
    best_fit = flames_fit[0]
    history = [best_fit]

    for it in range(1, max_iter + 1):
        # Số flame giảm dần -> tăng khai thác (exploitation)
        n_flames = round(n_moths - it * (n_moths - 1) / max_iter)
        # r giảm tuyến tính từ -1 về -2
        r = -1 + it * (-1) / max_iter

        for i in range(n_moths):
            # Bướm i bay quanh flame tương ứng; bướm dư bay quanh flame cuối
            j = i if i < n_flames else n_flames - 1
            for d in range(dim):
                t = (r - 1) * rng.random() + 1          # t in [r, 1]
                dist_to_flame = abs(flames[j, d] - moths[i, d])
                moths[i, d] = (dist_to_flame * math.exp(b * t)
                               * math.cos(2 * math.pi * t) + flames[j, d])
        moths = np.clip(moths, lb, ub)

        fitness = np.array([route_length(decode(m), dist) for m in moths])

        # Gộp bướm hiện tại + flame cũ, giữ n_moths cá thể tốt nhất làm flame mới
        all_pos = np.vstack([flames, moths])
        all_fit = np.concatenate([flames_fit, fitness])
        order = np.argsort(all_fit)[:n_moths]
        flames = all_pos[order].copy()
        flames_fit = all_fit[order].copy()

        if flames_fit[0] < best_fit:
            best_fit = flames_fit[0]
            best_pos = flames[0].copy()
        history.append(best_fit)

    return decode(best_pos), best_fit, history


# ----------------------------------------------------------------------
# 4. TUYẾN ĐƯỜNG NGẪU NHIÊN (để so sánh)
# ----------------------------------------------------------------------
def random_routes(dist, n_samples=1000, seed=None):
    rnd = random.Random(seed)
    nodes = list(range(1, len(dist)))
    lengths, best_route, best_len = [], None, float("inf")
    for _ in range(n_samples):
        rnd.shuffle(nodes)
        L = route_length(nodes, dist)
        lengths.append(L)
        if L < best_len:
            best_len, best_route = L, nodes.copy()
    return best_route, best_len, float(np.mean(lengths)), lengths


# ----------------------------------------------------------------------
# 5. VẼ KẾT QUẢ
# ----------------------------------------------------------------------
def plot_results(locations, rand_route, mfo_route, history, rand_avg, rand_best, mfo_best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = np.array([[x, y] for _, x, y in locations])
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))

    def draw(a, route, title, color):
        path = [0] + list(route) + [0]
        a.plot(pts[path, 0], pts[path, 1], "-o", color=color, lw=1.5, ms=5)
        a.scatter(*pts[0], c="red", s=140, marker="s", zorder=5, label="Kho")
        for i, (n, x, y) in enumerate(locations):
            a.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        a.set_title(title)
        a.legend()
        a.grid(alpha=0.3)

    draw(ax[0], rand_route, f"Ngẫu nhiên (tốt nhất): {rand_best:.1f}", "gray")
    draw(ax[1], mfo_route, f"MFO: {mfo_best:.1f}", "tab:blue")

    ax[2].plot(history, color="tab:blue", label="MFO (best-so-far)")
    ax[2].axhline(rand_avg, color="orange", ls="--", label=f"Ngẫu nhiên TB: {rand_avg:.1f}")
    ax[2].axhline(rand_best, color="gray", ls="--", label=f"Ngẫu nhiên tốt nhất: {rand_best:.1f}")
    ax[2].set_xlabel("Vòng lặp")
    ax[2].set_ylabel("Tổng quãng đường")
    ax[2].set_title("Hội tụ")
    ax[2].legend()
    ax[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("mfo_result.png", dpi=130)
    print("Đã lưu biểu đồ: mfo_result.png")


# ----------------------------------------------------------------------
# 6. CHẠY CHƯƠNG TRÌNH
# ----------------------------------------------------------------------
def fmt(route, locations):
    return " -> ".join(["Kho"] + [locations[i][0] for i in route] + ["Kho"])


if __name__ == "__main__":
    dist = distance_matrix(LOCATIONS)

    # Ngẫu nhiên
    r_route, r_best, r_avg, _ = random_routes(dist, n_samples=1000, seed=1)

    # MFO
    m_route, m_best, hist = mfo_tsp(dist, n_moths=60, max_iter=500, seed=1)

    print("=" * 70)
    print(f"Số địa điểm giao hàng: {len(LOCATIONS) - 1}")
    print("-" * 70)
    print(f"[Ngẫu nhiên] Trung bình 1000 tuyến : {r_avg:.2f}")
    print(f"[Ngẫu nhiên] Tuyến tốt nhất        : {r_best:.2f}")
    print(f"   {fmt(r_route, LOCATIONS)}")
    print(f"[MFO]        Tuyến tối ưu          : {m_best:.2f}")
    print(f"   {fmt(m_route, LOCATIONS)}")
    print("-" * 70)
    print(f"MFO ngắn hơn ngẫu nhiên trung bình : {(1 - m_best / r_avg) * 100:.1f}%")
    print(f"MFO ngắn hơn ngẫu nhiên tốt nhất   : {(1 - m_best / r_best) * 100:.1f}%")
    print("=" * 70)

    try:
        plot_results(LOCATIONS, r_route, m_route, hist, r_avg, r_best, m_best)
    except ImportError:
        print("Chưa cài matplotlib nên bỏ qua phần vẽ (pip install matplotlib).")
