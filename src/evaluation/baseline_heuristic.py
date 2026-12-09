"""M28 — Baseline heuristic cho Subtask 2, không cần huấn luyện.

Quy tắc duy nhất: một ứng viên được coi là nguyên nhân khi nó là CHÍNH câu đích
hoặc là câu LIỀN TRƯỚC câu đích.

    du_doan = 1  <=>  cand_turn in {target_turn, target_turn - 1}

Vai trò: mốc so sánh thấp nhất. Mọi mô hình học được phải vượt con số này, nếu
không thì công sức huấn luyện không mang lại gì. Căn cứ chọn quy tắc: phân phối
khoảng cách trong EDA cho thấy 0 câu chiếm 36,9% và 1 câu chiếm 31,0% trên
DailyDialog, tức hai mức này gộp lại đã phủ khoảng 68% nguyên nhân.

Chạy từ gốc repo::

    python -m src.evaluation.baseline_heuristic
"""

from __future__ import annotations

import json

import pandas as pd

from src.data.paths import PROCESSED_DIR, RUNS_DIR
from src.evaluation.metrics import bao_cao_sklearn, dong_mot_hang, tinh_metric

#: Khoảng cách được dự đoán là nguyên nhân: 0 là chính nó, 1 là câu liền trước.
KHOANG_CACH_DUONG = (0, 1)

#: Các tập được đánh giá, theo thứ tự in ra.
CAC_TAP = (
    ("dailydialog", "valid"),
    ("dailydialog", "test"),
    ("iemocap", "test"),
)


def du_doan_heuristic(df: pd.DataFrame) -> pd.Series:
    """Trả về nhãn dự đoán 0/1 cho từng dòng của bảng cặp."""
    khoang_cach = df["target_turn"] - df["cand_turn"]
    return khoang_cach.isin(KHOANG_CACH_DUONG).astype("int64")


def loai_trung(df: pd.DataFrame) -> pd.DataFrame:
    """Loại cặp trùng theo khoá (conv_id, target_turn, cand_turn).

    Giữ đúng quy ước đã chốt: loại trùng TRƯỚC khi đánh giá, để con số không bị
    nhân lên bởi trùng lặp mức đoạn.
    """
    return df.drop_duplicates(subset=["conv_id", "target_turn", "cand_turn"])


def danh_gia_mot_tap(df: pd.DataFrame, dataset: str, split: str) -> dict:
    con = loai_trung(df[(df["dataset"] == dataset) & (df["split"] == split)])
    if con.empty:
        raise ValueError(f"không có cặp nào cho {dataset}/{split}")

    du_doan = du_doan_heuristic(con)
    so_lieu = tinh_metric(con["label"], du_doan)
    so_lieu["dataset"] = dataset
    so_lieu["split"] = split
    return so_lieu, con.assign(pred=du_doan)


def main() -> None:
    duong_dan = PROCESSED_DIR / "pairs.csv"
    df = pd.read_csv(duong_dan, encoding="utf-8")

    thu_muc = RUNS_DIR / "heuristic"
    thu_muc.mkdir(parents=True, exist_ok=True)

    tat_ca = []
    for dataset, split in CAC_TAP:
        so_lieu, con = danh_gia_mot_tap(df, dataset, split)
        tat_ca.append(so_lieu)

        print(f"\n===== {dataset} / {split} =====")
        print(bao_cao_sklearn(con["label"], con["pred"]))
        print(dong_mot_hang(so_lieu, f"{dataset[:2]} {split}"))

        cot = ["conv_id", "target_turn", "cand_turn", "label", "pred",
               "distance", "relation", "emotion"]
        con[cot].to_csv(
            thu_muc / f"predictions_{dataset}_{split}.csv",
            index=False, encoding="utf-8",
        )

    with open(thu_muc / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(tat_ca, f, ensure_ascii=False, indent=2)

    print("\n----- tổng hợp -----")
    for so_lieu in tat_ca:
        print(dong_mot_hang(so_lieu, f"{so_lieu['dataset'][:2]} {so_lieu['split']}"))
    print(f"\nĐã ghi {thu_muc}")


if __name__ == "__main__":
    main()
