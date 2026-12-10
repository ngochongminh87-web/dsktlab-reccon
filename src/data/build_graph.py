# Dựng đồ thị hội thoại từ pairs.csv và bản gán nhãn gốc.
# Tạo graphs.pkl
"""
MỖI HỘI THOẠI LÀ MỘT ĐỒ THỊ.
+ Đỉnh: một phát ngôn.
+ Cạnh: nối từ phát ngôn trước tới phát ngôn sau
  - Loại cạnh: self, intra, inter.
"""

from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pandas as pd

from src.data.build_pairs import REL_INTER, REL_INTRA, REL_SELF
from src.data.load_annotation import load_annotation
from src.data.paths import DATASETS, DD_SPLITS, IEMOCAP_SPLITS, PROCESSED_DIR

REL_TO_ID = {REL_SELF: 0, REL_INTRA: 1, REL_INTER: 2}
ID_TO_REL = {v: k for k, v in REL_TO_ID.items()}

TEN_FILE = "graphs.pkl"

def quan_he_id(speaker_j: str, speaker_i: str, general_vertex: bool) -> int:
    if general_vertex:
        return REL_TO_ID[REL_SELF]
    if speaker_j == speaker_i:
        return REL_TO_ID[REL_INTRA]
    return REL_TO_ID[REL_INTER]


def dung_canh(utterances: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(utterances)
    source: list[int] = []
    target: list[int] = []
    type: list[int] = []
    distance: list[int] = []

    for i in range(n):
        for j in range(i + 1):
            source.append(j)
            target.append(i)
            type.append(quan_he_id(utterances[j]["speaker"], utterances[i]["speaker"], j == i))
            distance.append(
                utterances[i]["turn"] - utterances[j]["turn"])

    return (
        np.array([source, target], dtype=np.int64),
        np.array(type, dtype=np.int64),
        np.array(distance, dtype=np.int64),
    )


def build_a_graph(dialogue: dict, pairs: pd.DataFrame) -> dict:
    utterances = dialogue["utterances"]
    turn_to_idx = {u["turn"]: k for k, u in enumerate(utterances)}

    edge_index, edge_type, edge_dist = dung_canh(utterances)

    target_idx: list[int] = []
    cand_idx: list[int] = []
    labels: list[int] = []

    for _, r in pairs.iterrows():
        t, c = int(r["target_turn"]), int(r["cand_turn"])
        if t not in turn_to_idx or c not in turn_to_idx:
            raise ValueError(
                f"{dialogue['conv_id']}: cặp ({t}, {c}) trỏ tới phát ngôn "
                "không có trong bản gán nhãn."
            )
        target_idx.append(turn_to_idx[t])
        cand_idx.append(turn_to_idx[c])
        labels.append(int(r["label"]))

    return {
        "conv_id": dialogue["conv_id"],
        "dataset": dialogue["dataset"],
        "split": dialogue["split"],
        "n_nodes": len(utterances),
        "texts": [u["utterance"] for u in utterances],
        "speakers": [u["speaker"] for u in utterances],
        "emotions": [u["emotion"] for u in utterances],
        "turns": np.array([u["turn"] for u in utterances], dtype=np.int64),
        "edge_index": edge_index,
        "edge_type": edge_type,
        "edge_dist": edge_dist,
        "target_idx": np.array(target_idx, dtype=np.int64),
        "cand_idx": np.array(cand_idx, dtype=np.int64),
        "labels": np.array(labels, dtype=np.int64),
    }


def kiem_tra(g: dict) -> None:
    n = g["n_nodes"]
    src, dst = g["edge_index"]

    expected_edge = n * (n + 1) // 2
    if len(src) != expected_edge:
        raise ValueError(
            f"{g['conv_id']}: có {len(src)} cạnh, mong đợi {expected_edge}")

    if (src > dst).any():
        raise ValueError(f"{g['conv_id']}: có cạnh đi từ tương lai về quá khứ")

    n_self = int((g["edge_type"] == REL_TO_ID[REL_SELF]).sum())
    if n_self != n:
        raise ValueError(
            f"{g['conv_id']}: có {n_self} cạnh tự vòng, mong đợi {n}")

    if (g["edge_dist"] < 0).any():
        raise ValueError(f"{g['conv_id']}: có cạnh mang khoảng cách âm")

    if (g["cand_idx"] > g["target_idx"]).any():
        raise ValueError(f"{g['conv_id']}: có cặp mà ứng viên nằm sau câu đích")


def build_all(pairs: pd.DataFrame) -> list[dict]:
    graphs: list[dict] = []
    print(f"{'Tập':<24}{'Đ.thị':>8}{'Đỉnh':>9}{'Cạnh':>11}"
          f"{'Cặp':>9}{'Đỉnh/đt':>10}")
    print("-" * 71)

    for dataset in DATASETS:
        splits = DD_SPLITS if dataset == "dailydialog" else IEMOCAP_SPLITS
        for split in splits:
            phan = pairs[(pairs["dataset"] == dataset) & (pairs["split"] == split)]
            theo_conv = dict(tuple(phan.groupby("conv_id", sort=False)))

            cua_tap: list[dict] = []
            for dialogue in load_annotation(dataset, split):
                p = theo_conv.get(dialogue["conv_id"])
                if p is None:
                    continue
                g = build_a_graph(dialogue, p)
                kiem_tra(g)
                cua_tap.append(g)

            n_dinh = sum(g["n_nodes"] for g in cua_tap)
            n_canh = sum(len(g["edge_type"]) for g in cua_tap)
            n_cap = sum(len(g["labels"]) for g in cua_tap)
            print(f"{dataset + '/' + split:<24}{len(cua_tap):>8,}{n_dinh:>9,}"
                  f"{n_canh:>11,}{n_cap:>9,}{n_dinh / len(cua_tap):>10.1f}")
            graphs.extend(cua_tap)

    return graphs


def main() -> None:
    duong_dan_pairs = PROCESSED_DIR / "pairs.csv"
    if not duong_dan_pairs.is_file():
        raise SystemExit("Chưa có pairs.csv -- chạy 'python -m src.data.build_pairs' trước.")
    pairs = pd.read_csv(duong_dan_pairs, encoding="utf-8")

    graphs = build_all(pairs)

    dem_loai: Counter = Counter()
    for g in graphs:
        for t in g["edge_type"]:
            dem_loai[int(t)] += 1
    tong_canh = sum(dem_loai.values())

    print("-" * 71)
    print(f"Tổng: {len(graphs):,} đồ thị, {tong_canh:,} cạnh, "
          f"{sum(len(g['labels']) for g in graphs):,} cặp")

    print("\nPhân bố loại cạnh trên toàn bộ đồ thị")
    for ma in sorted(dem_loai):
        n = dem_loai[ma]
        print(f"  {ID_TO_REL[ma]:<7}{n:>10,}  ({n / tong_canh * 100:5.1f}%)")

    lon_nhat = max(graphs, key=lambda g: g["n_nodes"])
    print(f"\nĐồ thị lớn nhất: {lon_nhat['conv_id']} -- "
          f"{lon_nhat['n_nodes']} đỉnh, {len(lon_nhat['edge_type']):,} cạnh")

    duong_dan = PROCESSED_DIR / TEN_FILE
    with duong_dan.open("wb") as f:
        pickle.dump(graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    mb = duong_dan.stat().st_size / 1024 / 1024
    print(f"Đã lưu: {duong_dan}  ({mb:.1f} MB)")
    print("\nMọi đồ thị đã qua kiểm tra bất biến trong hàm kiem_tra().")


if __name__ == "__main__":
    main()
