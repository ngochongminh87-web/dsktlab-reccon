"""M24 -- Đối chiếu cặp tự dựng với cặp trong CSV của tác giả (fold 1).

Mục đích: không chỉ đếm xem lệch bao nhiêu, mà chỉ ra TỪNG cặp lệch
thuộc loại nào. Mốc M24 chỉ được coi là qua khi mọi cặp lệch đều rơi
vào một nhóm có lý do rõ ràng.

Chạy từ gốc repo:
    python -m src.data.check_pairs
"""

from __future__ import annotations

import pandas as pd

from src.data.load_annotation import load_annotation
from src.data.load_subtask2 import load_subtask2, to_pair_level
from src.data.paths import DATASETS, DD_SPLITS, IEMOCAP_SPLITS, PROCESSED_DIR

FOLD = 1
KHOA = ["conv_id", "target_turn", "cand_turn"]


def tra_cuu_annotation(dataset: str, split: str) -> dict:
    """conv_id -> {turn -> bản ghi phát ngôn}, để tra ngược lý do."""
    bang = {}
    for d in load_annotation(dataset, split):
        bang[d["conv_id"]] = {u["turn"]: u for u in d["utterances"]}
    return bang


def ly_do_chi_co_trong_csv(row, tra: dict) -> str:
    conv = tra.get(row["conv_id"])
    if conv is None:
        return "hội thoại không có trong annotation"
    target = conv.get(row["target_turn"])
    if target is None:
        return "câu đích không có trong annotation"
    if target["latent_only"]:
        return "câu đích là latent_only (ta cố ý loại)"
    if target["emotion"] == "neutral":
        return "câu đích mang nhãn neutral"
    if row["cand_turn"] > row["target_turn"]:
        return "ứng viên nằm SAU câu đích"
    if row["cand_turn"] not in conv:
        return "ứng viên không có trong annotation"
    return "CHƯA GIẢI THÍCH ĐƯỢC"


def ly_do_chi_co_trong_ta(row, co_trong_csv_conv: set,
                          co_trong_csv_target: set, tra: dict) -> str:
    if row["conv_id"] not in co_trong_csv_conv:
        return "hội thoại không xuất hiện trong CSV"

    conv = tra.get(row["conv_id"], {})
    target = conv.get(row["target_turn"])

    if (row["conv_id"], row["target_turn"]) not in co_trong_csv_target:
        # Câu đích này hoàn toàn vắng mặt trong CSV. Vì sao?
        if target is not None and not target["cause_turns"] and not target["has_latent"]:
            return "câu đích KHÔNG có trường nguyên nhân nào trong annotation"
        if target is not None and target["has_latent"]:
            return "câu đích có nguyên nhân tiềm ẩn"
        return "câu đích vắng mặt trong CSV, chưa rõ vì sao"

    if row["cand_turn"] > row["target_turn"]:
        return "ứng viên nằm sau câu đích"
    return "CHƯA GIẢI THÍCH ĐƯỢC"


def in_nhom(ten: str, df: pd.DataFrame, cot_ly_do: str) -> None:
    if df.empty:
        print(f"  {ten}: 0")
        return
    print(f"  {ten}: {len(df):,}")
    for ly_do, phan in df.groupby(cot_ly_do):
        print(f"      - {ly_do}: {len(phan):,}")
        if ly_do == "CHƯA GIẢI THÍCH ĐƯỢC":
            for _, r in phan.head(5).iterrows():
                print(f"          vd: {r['conv_id']} "
                      f"target={r['target_turn']} cand={r['cand_turn']}")


def doi_chieu(dataset: str, split: str, ta_tat_ca: pd.DataFrame) -> bool:
    print(f"\n=== {dataset}/{split} (fold {FOLD}) ===")

    csv = to_pair_level(load_subtask2(dataset, split, FOLD, context=True))
    ta = ta_tat_ca[(ta_tat_ca["dataset"] == dataset)
                   & (ta_tat_ca["split"] == split)]

    print(f"  CSV tác giả : {len(csv):,} cặp, {int(csv['label'].sum()):,} dương")
    print(f"  Ta tự dựng  : {len(ta):,} cặp, {int(ta['label'].sum()):,} dương")

    tra = tra_cuu_annotation(dataset, split)

    bo_csv = set(map(tuple, csv[KHOA].values))
    bo_ta = set(map(tuple, ta[KHOA].values))

    chi_csv = csv[~csv[KHOA].apply(tuple, axis=1).isin(bo_ta)].copy()
    chi_ta = ta[~ta[KHOA].apply(tuple, axis=1).isin(bo_csv)].copy()

    conv_csv = set(csv["conv_id"])

    if not chi_csv.empty:
        chi_csv["ly_do"] = chi_csv.apply(
            lambda r: ly_do_chi_co_trong_csv(r, tra), axis=1)
    target_csv = set(map(tuple, csv[["conv_id", "target_turn"]].values))
    if not chi_ta.empty:
        chi_ta["ly_do"] = chi_ta.apply(
            lambda r: ly_do_chi_co_trong_ta(r, conv_csv, target_csv, tra), axis=1)
        n_target = chi_ta.groupby(["conv_id", "target_turn"]).ngroups
        print(f"  (các cặp chỉ có bên ta thuộc {n_target:,} câu đích phân biệt)")

    in_nhom("Chỉ có trong CSV", chi_csv, "ly_do")
    in_nhom("Chỉ có bên ta", chi_ta, "ly_do")

    # Nhãn có khớp nhau trên những cặp CHUNG không?
    chung = csv.merge(ta, on=KHOA, suffixes=("_csv", "_ta"))
    lech_nhan = chung[chung["label_csv"] != chung["label_ta"]]
    print(f"  Cặp chung   : {len(chung):,}, lệch nhãn: {len(lech_nhan):,}")
    if not lech_nhan.empty:
        for _, r in lech_nhan.head(5).iterrows():
            print(f"      vd: {r['conv_id']} target={r['target_turn']} "
                  f"cand={r['cand_turn']} csv={r['label_csv']} ta={r['label_ta']}")

    chua_rd = 0
    if not chi_csv.empty:
        chua_rd += int((chi_csv["ly_do"] == "CHƯA GIẢI THÍCH ĐƯỢC").sum())
    if not chi_ta.empty:
        chua_rd += int((chi_ta["ly_do"] == "CHƯA GIẢI THÍCH ĐƯỢC").sum())

    dat = chua_rd == 0 and lech_nhan.empty
    print(f"  => {'ĐẠT' if dat else 'CHƯA ĐẠT'}")
    return dat


def main() -> None:
    duong_dan = PROCESSED_DIR / "pairs.csv"
    if not duong_dan.is_file():
        raise SystemExit("Chưa có pairs.csv -- chạy 'python -m src.data.build_pairs' trước.")
    ta = pd.read_csv(duong_dan, encoding="utf-8")

    ket_qua = []
    for dataset in DATASETS:
        splits = DD_SPLITS if dataset == "dailydialog" else IEMOCAP_SPLITS
        for split in splits:
            ket_qua.append(doi_chieu(dataset, split, ta))

    print("\n" + "=" * 60)
    if all(ket_qua):
        print("MỐC M24: ĐẠT -- mọi cặp lệch đều có lý do rõ ràng.")
    else:
        print("MỐC M24: CHƯA ĐẠT -- còn cặp chưa giải thích được. "
              "Không sang M25 trước khi xử lý xong.")


if __name__ == "__main__":
    main()
