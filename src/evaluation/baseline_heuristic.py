# Một ứng viên được coi là nguyên nhân khi nó là chính câu đích hoặc là câu liền trước câu đích.

from __future__ import annotations
import json
import pandas as pd
from src.data.paths import PROCESSED_DIR, RUNS_DIR
from src.evaluation.metrics import bao_cao_sklearn, dong_mot_hang, tinh_metric

# Khoảng cách được dự đoán là nguyên nhân: 0 là chính nó, 1 là câu liền trước.
KHOANG_CACH_DUONG = (0, 1)

CAC_TAP = (
    ("dailydialog", "valid"),
    ("dailydialog", "test"),
    ("iemocap", "test"),
)

def du_doan_heuristic(df: pd.DataFrame) -> pd.Series:
    khoang_cach = df["target_turn"] - df["cand_turn"]
    return khoang_cach.isin(KHOANG_CACH_DUONG).astype("int64")

# Loại cặp trùng theo khoá (conv_id, target_turn, cand_turn)
def loai_trung(df: pd.DataFrame) -> pd.DataFrame:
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
