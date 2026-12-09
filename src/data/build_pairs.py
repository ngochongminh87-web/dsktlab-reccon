# Dựng danh sách cặp (target utterance, candicate utterance) từ bản gán nhãn gốc.

from __future__ import annotations

import pandas as pd

from src.data.load_annotation import load_annotation
from src.data.paths import DATASETS, DD_SPLITS, IEMOCAP_SPLITS, PROCESSED_DIR

NEUTRAL = "neutral"

# 3 loại quan hệ người nói
# ứng viên chính là câu đích
REL_SELF = "self"
# cùng người nói
REL_INTRA = "intra"
# khác người nói
REL_INTER = "inter"

PAIR_COLUMNS = [
    "dataset", "split", "conv_id",
    "target_turn", "cand_turn", "label",
    "emotion", "distance", "relation",
    "target_speaker", "cand_speaker",
    "target_text", "cand_text",
]


def relation(target: dict, cand: dict) -> str:
    if cand["turn"] == target["turn"]:
        return REL_SELF
    if cand["speaker"] == target["speaker"]:
        return REL_INTRA
    return REL_INTER


def target_utt(utt: dict) -> bool:
    return utt["emotion"] != NEUTRAL and bool(utt["cause_turns"])


def pairs_of_utt(dialogue: dict) -> tuple[list[dict], int]:
    """Trả về (danh sách cặp, số nguyên nhân bị bỏ vì nằm sau câu đích)."""
    utterances = dialogue["utterances"]
    theo_turn = {u["turn"]: u for u in utterances}

    rows: list[dict] = []
    n_bo_qua = 0

    for target in utterances:
        if not target_utt(target):
            continue

        cause = set(target["cause_turns"])

        # Ứng viên: mọi câu có turn <= turn của câu đích (kể cả chính nó).
        candidate = [u for u in utterances if u["turn"] <= target["turn"]]
        turn_candidate = {u["turn"] for u in candidate}

        # Nguyên nhân được gán ở câu sau câu đích.
        # Không thể dựng cặp cho chúng. Ta đếm số lượng bị bỏ qua
        n_bo_qua += len(cause - turn_candidate)

        for cand in candidate:
            rows.append({
                "dataset": dialogue["dataset"],
                "split": dialogue["split"],
                "conv_id": dialogue["conv_id"],
                "target_turn": target["turn"],
                "cand_turn": cand["turn"],
                "label": 1 if cand["turn"] in cause else 0,
                "emotion": target["emotion"],
                "distance": target["turn"] - cand["turn"],
                "relation": relation(target, cand),
                "target_speaker": target["speaker"],
                "cand_speaker": cand["speaker"],
                "target_text": target["utterance"],
                "cand_text": cand["utterance"],
            })

    # chắc chắn turn là duy nhất trong một hội thoại.
    if len(theo_turn) != len(utterances):
        raise ValueError(
            f"{dialogue['conv_id']}: có turn bị trùng trong cùng một hội thoại."
        )

    return rows, n_bo_qua


def build_pairs(dataset: str, split: str) -> tuple[pd.DataFrame, int]:
    dialogues = load_annotation(dataset, split)
    rows: list[dict] = []
    tong_bo_qua = 0
    for dialogue in dialogues:
        r, b = pairs_of_utt(dialogue)
        rows.extend(r)
        tong_bo_qua += b
    return pd.DataFrame.from_records(rows, columns=PAIR_COLUMNS), tong_bo_qua


def build_all() -> pd.DataFrame:
    khung: list[pd.DataFrame] = []
    print(f"{'Tập':<24}{'Số cặp':>10}{'Dương':>10}{'Âm':>10}{'Tỷ lệ':>8}  Ghi chú")
    print("-" * 78)

    for dataset in DATASETS:
        splits = DD_SPLITS if dataset == "dailydialog" else IEMOCAP_SPLITS
        for split in splits:
            df, bo_qua = build_pairs(dataset, split)
            n_pos = int(df["label"].sum())
            n_neg = len(df) - n_pos
            ratio = n_neg / n_pos if n_pos else float("nan")
            notes = f"{bo_qua} nguyên nhân nằm sau câu đích" if bo_qua else ""
            print(f"{dataset + '/' + split:<24}{len(df):>10,}{n_pos:>10,}"
                  f"{n_neg:>10,}{ratio:>8.2f}  {notes}")
            khung.append(df)

    return pd.concat(khung, ignore_index=True)


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = build_all()

    duong_dan = PROCESSED_DIR / "pairs.csv"
    df.to_csv(duong_dan, index=False, encoding="utf-8")

    print("-" * 78)
    print(f"Tổng: {len(df):,} cặp, {int(df['label'].sum()):,} dương")
    print(f"Đã lưu: {duong_dan}")

    print("\nPhân bố quan hệ trên các cặp dương:")
    duong = df[df["label"] == 1]
    for dataset, phan in duong.groupby("dataset"):
        dem = phan["relation"].value_counts()
        tong = len(phan)
        chuoi = "  ".join(
            f"{r}={dem.get(r, 0):,} ({dem.get(r, 0) / tong * 100:.1f}%)"
            for r in (REL_SELF, REL_INTRA, REL_INTER)
        )
        print(f"  {dataset:<14}{chuoi}")


if __name__ == "__main__":
    main()
