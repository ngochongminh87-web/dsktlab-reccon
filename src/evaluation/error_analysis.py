"""M44 — Cắt lỗi theo nhóm từ predictions_test.csv.

Trả lời câu hỏi "mô hình sai ở ĐÂU", không chỉ "sai bao nhiêu". Bốn cách cắt,
mỗi cách nối thẳng với một mục của Chương 3:

    khoảng cách t - j   -> mục 3.6
    quan hệ người nói   -> mục 3.8
    cảm xúc câu đích    -> mục 3.4
    số nguyên nhân/câu  -> mục 3.7

Nhờ vậy Chương 6 không phải bình luận chung chung mà đối chiếu được trực tiếp:
nhóm nào EDA báo là khó thì có đúng là nhóm mô hình sai nhiều nhất.

Chạy từ gốc repo::

    python -m src.evaluation.error_analysis experiments/runs/graph_seed42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.paths import TABLES_DIR
from src.evaluation.metrics import tinh_metric

#: Gộp khoảng cách thành nhóm, khớp đúng cách trình bày ở mục 3.6.
NHOM_KHOANG_CACH = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 3, "3"),
                    (4, 10**9, ">=4")]


def nhan_khoang_cach(d: int) -> str:
    for thap, cao, ten in NHOM_KHOANG_CACH:
        if thap <= d <= cao:
            return ten
    return "?"


def doc(duong_dan: Path) -> pd.DataFrame:
    f = duong_dan / "predictions_test.csv" if duong_dan.is_dir() else duong_dan
    if not f.is_file():
        raise SystemExit(f"không có {f}")
    df = pd.read_csv(f, encoding="utf-8")

    thieu = {"label", "pred", "distance", "relation", "emotion",
             "conv_id", "target_turn"} - set(df.columns)
    if thieu:
        raise SystemExit(
            f"{f} thiếu cột {sorted(thieu)}. File cũ do train.py bản trước "
            "sinh ra chỉ có label,pred,logit -- chạy lại train.py."
        )

    df["nhom_kc"] = df["distance"].map(nhan_khoang_cach)
    # So nguyen nhan THAT cua tung cau dich, de cat theo muc 3.7.
    so_nn = (df[df["label"] == 1]
             .groupby(["conv_id", "target_turn"]).size()
             .rename("so_nguyen_nhan"))
    df = df.merge(so_nn, on=["conv_id", "target_turn"], how="left")
    df["so_nguyen_nhan"] = df["so_nguyen_nhan"].fillna(0).astype(int)
    df["nhom_so_nn"] = df["so_nguyen_nhan"].clip(upper=4).map(
        {0: "0", 1: "1", 2: "2", 3: "3", 4: ">=4"})
    return df


def cat_theo(df: pd.DataFrame, cot: str) -> pd.DataFrame:
    dong = []
    for gia_tri, con in df.groupby(cot, sort=True):
        sl = tinh_metric(con["label"], con["pred"])
        dong.append({
            cot: gia_tri,
            "so_cap": sl["so_mau"],
            "duong_that": sl["so_duong_that"],
            "duong_du_doan": sl["so_duong_du_doan"],
            "pos_f1": sl["pos_f1"] * 100,
            "neg_f1": sl["neg_f1"] * 100,
            "macro_f1": sl["macro_f1"] * 100,
            "recall_duong": sl["pos_r"] * 100,
        })
    return pd.DataFrame(dong)


def in_bang(bang: pd.DataFrame, cot: str, tieu_de: str) -> None:
    print(f"\n===== {tieu_de} =====")
    print(f"{cot:<12}{'cặp':>8}{'dương':>8}{'Pos.F1':>9}"
          f"{'Neg.F1':>9}{'macro':>9}{'recall+':>9}")
    print("-" * 64)
    for _, r in bang.iterrows():
        print(f"{str(r[cot]):<12}{r['so_cap']:>8,}{r['duong_that']:>8,}"
              f"{r['pos_f1']:>9.2f}{r['neg_f1']:>9.2f}"
              f"{r['macro_f1']:>9.2f}{r['recall_duong']:>9.2f}")


def ca_sai_dinh_tinh(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """Ca sai tự tin nhất, để M45 phân loại bằng tay.

    Nếu có cột logit thì xếp theo độ tự tin; không có thì lấy ca sai xa nhất,
    vì nguyên nhân xa là nhóm khó nhất theo EDA.
    """
    sai = df[df["label"] != df["pred"]].copy()
    if sai.empty:
        return sai
    if "logit" in sai.columns:
        sai["tu_tin"] = sai["logit"].abs()
        sai = sai.sort_values("tu_tin", ascending=False)
    else:
        sai = sai.sort_values("distance", ascending=False)

    cot = [c for c in ("conv_id", "target_turn", "cand_turn", "distance",
                       "relation", "emotion", "label", "pred", "logit")
           if c in sai.columns]
    return sai[cot].head(n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", help="thư mục run hoặc đường dẫn predictions_test.csv")
    p.add_argument("--ten", default=None, help="tiền tố file xuất")
    p.add_argument("--so-ca-sai", type=int, default=15)
    a = p.parse_args()

    duong_dan = Path(a.run)
    df = doc(duong_dan)
    ten = a.ten or (duong_dan.name if duong_dan.is_dir() else "error")

    tong = tinh_metric(df["label"], df["pred"])
    print(f"toàn tập: {tong['so_mau']:,} cặp, {tong['so_duong_that']:,} dương | "
          f"Pos.F1 {tong['pos_f1'] * 100:.2f} | "
          f"macro F1 {tong['macro_f1'] * 100:.2f}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for cot, tieu_de in (
        ("nhom_kc", "Theo khoảng cách t - j (mục 3.6)"),
        ("relation", "Theo quan hệ người nói (mục 3.8)"),
        ("emotion", "Theo cảm xúc câu đích (mục 3.4)"),
        ("nhom_so_nn", "Theo số nguyên nhân mỗi câu đích (mục 3.7)"),
    ):
        bang = cat_theo(df, cot)
        in_bang(bang, cot, tieu_de)
        bang.to_csv(TABLES_DIR / f"{ten}_{cot}.csv", index=False,
                    encoding="utf-8")

    ca_sai = ca_sai_dinh_tinh(df, a.so_ca_sai)
    ca_sai.to_csv(TABLES_DIR / f"{ten}_ca_sai.csv", index=False,
                  encoding="utf-8")
    print(f"\n{len(ca_sai)} ca sai để M45 phân loại bằng tay -> "
          f"{TABLES_DIR / f'{ten}_ca_sai.csv'}")
    print(f"đã ghi 5 file CSV vào {TABLES_DIR}")


if __name__ == "__main__":
    main()
