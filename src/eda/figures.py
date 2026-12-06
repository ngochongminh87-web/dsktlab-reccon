"""Bước 8 — Vẽ hình PDF cho Chương 3 của báo cáo.

Chạy:  python -m src.eda.figures

Nguyên tắc: hình được vẽ TỪ CÁC FILE CSV trong results/tables, không tự tính
lại số. Nhờ vậy hình và bảng trong báo cáo luôn khớp nhau. Nếu sau này ta sửa
một hàm thống kê, chạy lại script đó rồi chạy lại file này là cả hai cập nhật.

Ngoại lệ duy nhất: phân phối khoảng cách. stats.py chỉ in ra màn hình chứ chưa
lưu CSV, nên file này tự tính và lưu distance.csv luôn.

Xuất ra 7 file PDF trong results/figures/
"""

import csv
from collections import Counter

import matplotlib

# "Agg" là backend không cần màn hình. Bắt buộc nếu sau này chạy trên Kaggle,
# nếu không matplotlib sẽ báo lỗi không tìm được display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (phải đặt sau matplotlib.use)
import pandas as pd  # noqa: E402

from src.data.load_annotation import iter_utterances, load_all_annotations  # noqa: E402
from src.data.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

# Màu dùng xuyên suốt, để các hình trông như một bộ.
MAU_DD = "#2E5E8C"
MAU_IE = "#C2703D"
TEN = {"dailydialog": "RECCON-DD", "iemocap": "RECCON-IE"}


def luu(fig, ten_file: str) -> None:
    """Lưu hình ra PDF. PDF là ảnh vector nên không bị rỗ khi in báo cáo."""
    duong_dan = FIGURES_DIR / ten_file
    fig.tight_layout()
    fig.savefig(duong_dan, bbox_inches="tight")
    plt.close(fig)
    print(f"  {duong_dan.name}")


def doc_csv(ten_file: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / ten_file, encoding="utf-8")


# --------------------------------------------------------------------------
# Hình 1 và 2: hai bộ dữ liệu có tập nhãn khác nhau, nên vẽ hai ô cạnh nhau
# thay vì gộp thành một biểu đồ nhóm (gộp sẽ có nhiều cột trống).
# --------------------------------------------------------------------------
def hinh_hai_o(df: pd.DataFrame, cot_khoa: str, tieu_de: str, ten_file: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, (dataset, mau) in zip(axes, [("dailydialog", MAU_DD), ("iemocap", MAU_IE)]):
        phan = df[df["dataset"] == dataset].sort_values("count", ascending=True)
        ax.barh(phan[cot_khoa], phan["ratio"] * 100, color=mau)
        ax.set_title(TEN[dataset])
        ax.set_xlabel("Tỷ lệ (%)")
        # Nới trục x thêm 12% để chữ số ghi ở đầu thanh không bị cắt mất.
        ax.set_xlim(0, phan["ratio"].max() * 100 * 1.12)
        # Ghi số lên đầu mỗi thanh cho dễ đọc.
        for y, (ratio, count) in enumerate(zip(phan["ratio"], phan["count"])):
            ax.text(ratio * 100 + 0.5, y, f"{count}", va="center", fontsize=8)

    fig.suptitle(tieu_de)
    luu(fig, ten_file)


# --------------------------------------------------------------------------
# Hình dạng cột nhóm: hai bộ dữ liệu dùng CÙNG tập hạng mục.
# --------------------------------------------------------------------------
def hinh_cot_nhom(
    du_lieu: dict[str, list[float]],
    nhan_truc: list[str],
    tieu_de: str,
    nhan_y: str,
    ten_file: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(nhan_truc))
    rong = 0.38

    for i, (dataset, gia_tri) in enumerate(du_lieu.items()):
        vi_tri = [v + (i - 0.5) * rong for v in x]
        mau = MAU_DD if dataset == "dailydialog" else MAU_IE
        thanh = ax.bar(vi_tri, gia_tri, rong, label=TEN[dataset], color=mau)
        ax.bar_label(thanh, fmt="%.1f", fontsize=8, padding=2)

    ax.set_xticks(list(x))
    ax.set_xticklabels(nhan_truc)
    ax.set_ylabel(nhan_y)
    ax.set_title(tieu_de)
    # Chừa 18% khoảng trống phía trên để nhãn số và chú giải không đè lên cột.
    cao_nhat = max(max(v) for v in du_lieu.values())
    ax.set_ylim(0, cao_nhat * 1.18)
    ax.legend()
    luu(fig, ten_file)


def nhom_theo_moc(counter: Counter, moc_cuoi: int) -> list[float]:
    """Gộp các giá trị lớn vào một nhóm cuối, trả về TỶ LỆ PHẦN TRĂM.

    Ví dụ moc_cuoi=4 thì trả về tỷ lệ của 0, 1, 2, 3, và '4 trở lên'.
    """
    tong = sum(counter.values())

    ket_qua = []
    for k in range(moc_cuoi):
        ket_qua.append(counter.get(k, 0) / tong * 100)
    con_lai = sum(v for k, v in counter.items() if k >= moc_cuoi)
    ket_qua.append(con_lai / tong * 100)
    return ket_qua


def tinh_va_luu_khoang_cach() -> dict[str, Counter]:
    """Tính phân phối khoảng cách và lưu ra distance.csv."""
    dialogues = load_all_annotations()
    dem = {"dailydialog": Counter(), "iemocap": Counter()}
    for dialogue, u in iter_utterances(dialogues):
        for cause_turn in u["cause_turns"]:
            dem[dialogue["dataset"]][u["turn"] - cause_turn] += 1

    duong_dan = TABLES_DIR / "distance.csv"
    with duong_dan.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "distance", "count", "ratio"])
        for dataset, counter in dem.items():
            tong = sum(counter.values())
            for d in sorted(counter):
                w.writerow([dataset, d, counter[d], round(counter[d] / tong, 4)])
    print(f"  (đã lưu bảng {duong_dan.name})")
    return dem


def main() -> None:
    ensure_dirs()
    print("Đang vẽ hình...")

    # Hình 1 — phân phối nhãn cảm xúc
    hinh_hai_o(
        doc_csv("labels.csv"),
        "emotion",
        "Phân phối nhãn cảm xúc (số trên thanh là số câu)",
        "fig_emotion_dist.pdf",
    )

    # Hình 2 — phân phối loại nguyên nhân
    hinh_hai_o(
        doc_csv("cause_types.csv"),
        "cause_type",
        "Phân phối loại nguyên nhân (một câu có thể mang nhiều loại)",
        "fig_cause_types.pdf",
    )

    # Hình 3 — khoảng cách từ câu đích tới câu nguyên nhân
    dem_kc = tinh_va_luu_khoang_cach()
    hinh_cot_nhom(
        {ds: nhom_theo_moc(c, 4) for ds, c in dem_kc.items()},
        ["0\n(chính nó)", "1 câu", "2 câu", "3 câu", "≥4 câu"],
        "Khoảng cách từ câu đích tới câu nguyên nhân",
        "Tỷ lệ liên kết nhân quả (%)",
        "fig_distance.pdf",
    )

    # Hình 4 — số nguyên nhân trên mỗi câu
    df_nc = doc_csv("n_causes.csv")
    du_lieu_nc = {}
    for dataset in ("dailydialog", "iemocap"):
        phan = df_nc[df_nc["dataset"] == dataset]
        counter = Counter(dict(zip(phan["n_causes"], phan["count"])))
        # moc_cuoi=4 nhưng bỏ nhóm 0 vì không có câu nào 0 nguyên nhân ở đây
        ty_le = nhom_theo_moc(counter, 4)[1:]
        du_lieu_nc[dataset] = ty_le
    hinh_cot_nhom(
        du_lieu_nc,
        ["1", "2", "3", "≥4"],
        "Số nguyên nhân trên mỗi câu có cảm xúc",
        "Tỷ lệ câu (%)",
        "fig_n_causes.pdf",
    )

    # Hình 5 — quan hệ người nói
    df_sr = doc_csv("speaker_relation.csv")
    thu_tu = [
        "chinh no (self-loop)",
        "cung nguoi noi (intra)",
        "khac nguoi noi (inter)",
    ]
    du_lieu_sr = {}
    for dataset in ("dailydialog", "iemocap"):
        phan = df_sr[df_sr["dataset"] == dataset].set_index("relation")
        du_lieu_sr[dataset] = [phan.loc[k, "ratio"] * 100 for k in thu_tu]
    hinh_cot_nhom(
        du_lieu_sr,
        ["chính nó\n(self-loop)", "cùng người nói\n(intra)", "khác người nói\n(inter)"],
        "Quan hệ người nói của liên kết nhân quả",
        "Tỷ lệ liên kết (%)",
        "fig_speaker_relation.pdf",
    )

    # Hình 6 — mất cân bằng dương/âm
    df_q = doc_csv("quality.csv")
    nhan = [f"{r.dataset.replace('dailydialog', 'DD')}\n{r.split}" for r in df_q.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 4))
    mau = [MAU_DD if r.dataset == "dailydialog" else MAU_IE for r in df_q.itertuples()]
    thanh = ax.bar(nhan, df_q["pos_weight"], color=mau)
    ax.bar_label(thanh, fmt="%.1f", padding=2)
    ax.set_ylabel("Số mẫu âm trên mỗi mẫu dương")
    ax.set_title("Mức mất cân bằng dương/âm theo từng tập (fold 1)")
    luu(fig, "fig_imbalance.pdf")

    # Hình 7 — độ dài câu theo mốc phần trăm
    df_l = doc_csv("length.csv")
    phan = df_l[df_l["metric"] == "words_per_utt"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for dataset, m in (("dailydialog", MAU_DD), ("iemocap", MAU_IE)):
        p = phan[phan["dataset"] == dataset]
        ax.plot(p["percentile"], p["value"], marker="o", color=m, label=TEN[dataset])
    ax.set_ylabel("Số từ")
    ax.set_xlabel("Mốc phần trăm")
    ax.set_title("Độ dài câu — dùng để chọn max_length")
    ax.legend()
    ax.grid(alpha=0.3)
    luu(fig, "fig_length.pdf")

    print(f"\nXong. Hình nằm ở {FIGURES_DIR}")


if __name__ == "__main__":
    main()
