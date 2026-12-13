# Chất lượng dữ liệu: mất cân bằng, trùng lặp, rò rỉ.
#
# Mục 1 và 2 tính trên TẬP CẶP DÙNG ĐỂ MÔ HÌNH HOÁ, đọc từ
# data/processed/pairs.csv. Đây là tập mà train.py thực sự nhìn thấy, nên
# pos_weight in ra ở đây đúng bằng pos_weight dùng khi huấn luyện.
#
# Mục 3 đọc tệp gốc của subtask 2, vì chủ đề của nó là trùng lặp ở mức đoạn,
# chỉ quan sát được ở tệp gốc. Mục 1b đối chiếu hai tập và chỉ ra chênh lệch
# đến từ đâu.

import csv

import pandas as pd

from src.data.paths import PROCESSED_DIR, TABLES_DIR, ensure_dirs

FOLD = 1

TARGETS = [
    ("dailydialog", "train"),
    ("dailydialog", "valid"),
    ("dailydialog", "test"),
    ("iemocap", "test"),
]


def nap_tap_cap_mo_hinh() -> pd.DataFrame:
    """Nạp tập cặp dùng để mô hình hoá."""
    duong_dan = PROCESSED_DIR / "pairs.csv"
    if not duong_dan.exists():
        raise SystemExit(
            f"Không thấy {duong_dan}. Chạy `python -m src.data.build_pairs` trước."
        )
    print(f"Nạp {duong_dan} ...")
    return pd.read_csv(duong_dan, usecols=["dataset", "split", "conv_id", "label"])


def report_balance(df: pd.DataFrame) -> list[dict]:
    # Mất cân bằng dương/âm trên tập cặp dùng để mô hình hoá.
    print()
    print("=" * 78)
    print("1. MẤT CÂN BẰNG DƯƠNG / ÂM (tập cặp dùng để mô hình hoá, fold 1)")
    print("=" * 78)
    print(f"{'tập':<22}{'cặp':>8}{'dương':>8}{'âm':>8}{'âm/dương':>11}{'pos_weight':>12}")
    print("-" * 78)

    rows = []
    for dataset, split in TARGETS:
        phan = df[(df["dataset"] == dataset) & (df["split"] == split)]
        n_pos = int((phan["label"] == 1).sum())
        n_neg = int((phan["label"] == 0).sum())
        # pos_weight của BCEWithLogitsLoss = số âm chia số dương.
        pos_weight = n_neg / n_pos if n_pos else 0
        name = f"{dataset}/{split}"
        print(
            f"{name:<22}{len(phan):>8}{n_pos:>8}{n_neg:>8}"
            f"{n_neg / max(n_pos, 1):>10.1f}x{pos_weight:>12.2f}"
        )
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "n_pairs": len(phan),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "pos_weight": round(pos_weight, 2),
            }
        )

    print()
    train = next(r for r in rows if r["split"] == "train")
    print(f"  >>> pos_weight dùng khi huấn luyện: {train['pos_weight']:.2f}")
    print("(lấy từ tập train của dailydialog, không lấy từ test)")
    return rows


def report_leakage(df: pd.DataFrame) -> None:
    # Rò rỉ hội thoại giữa các tập.
    print()
    print("=" * 78)
    print("2. RÒ RỈ HỘI THOẠI GIỮA CÁC TẬP")
    print("=" * 78)

    conv = {}
    for dataset, split in TARGETS:
        phan = df[(df["dataset"] == dataset) & (df["split"] == split)]
        conv[(dataset, split)] = set(phan["conv_id"].unique())
        print(f"{dataset}/{split:<8} {len(conv[(dataset, split)]):>5} hội thoại")

    print()
    dd = {split: conv[("dailydialog", split)] for split in ("train", "valid", "test")}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        chung = dd[a] & dd[b]
        trang_thai = "SACH" if not chung else f"RO RI {len(chung)} hoi thoai!"
        print(f"dailydialog {a:<6} vs {b:<6}: giao nhau = {len(chung):>3}  -> {trang_thai}")


def nap_tap_cap_tho() -> dict:
    """Nạp tệp gốc subtask 2 ở mức đoạn và ở mức cặp."""
    # Nhập muộn để hai mục đầu chạy được ngay cả khi thiếu tệp gốc.
    from src.data.load_subtask2 import load_subtask2, to_pair_level

    ket_qua = {}
    for dataset, split in TARGETS:
        print(f"  đang nạp {dataset}/{split} ...")
        span = load_subtask2(dataset, split, FOLD, context=False)
        ket_qua[(dataset, split)] = {"span": span, "pair": to_pair_level(span)}
    return ket_qua


def report_doi_chieu(tho: dict, rows: list[dict]) -> None:
    # Vì sao tập thô và tập mô hình hoá khác nhau.
    print()
    print("=" * 78)
    print("1b. ĐỐI CHIẾU TẬP CẶP THÔ VỚI TẬP CẶP DÙNG ĐỂ MÔ HÌNH HOÁ")
    print("=" * 78)
    print(f"{'tập':<22}{'cặp thô':>10}{'cặp dùng':>10}{'chênh':>8}"
          f"{'dương thô':>11}{'dương dùng':>12}")
    print("-" * 78)

    for r in rows:
        key = (r["dataset"], r["split"])
        pair = tho[key]["pair"]
        n_tho = len(pair)
        n_pos_tho = int((pair["label"] == 1).sum())
        print(
            f"{r['dataset'] + '/' + r['split']:<22}{n_tho:>10}{r['n_pairs']:>10}"
            f"{n_tho - r['n_pairs']:>8}{n_pos_tho:>11}{r['n_pos']:>12}"
        )

    print()
    print("Chênh lệch gồm hai phần: các cặp âm thuộc câu đích chỉ có nguyên nhân")
    print("tiềm ẩn (bị loại theo Mục 3.11), và các cặp dương có nguyên nhân nằm sau")
    print("câu đích (không hợp lệ theo phát biểu bài toán ở Mục 2.1).")


def report_duplicates(tho: dict) -> None:
    # Cặp bị trùng vì nhiều causal span.
    print()
    print("=" * 78)
    print("3. TRÙNG LẶP DO NHIỀU CAUSAL SPAN (trên tệp gốc subtask 2)")
    print("=" * 78)
    print(f"{'tập':<22}{'dòng span':>11}{'cặp':>8}{'cặp >1 span':>13}{'span tối đa':>13}")
    print("-" * 78)

    for (dataset, split), d in tho.items():
        span, pair = d["span"], d["pair"]
        nhieu_span = int((pair["n_spans"] > 1).sum())
        print(
            f"{dataset + '/' + split:<22}{len(span):>11}{len(pair):>8}"
            f"{nhieu_span:>13}{int(pair['n_spans'].max()):>13}"
        )


def save_csv(rows: list[dict]) -> None:
    ensure_dirs()
    path = TABLES_DIR / "quality.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nĐã lưu: {path}")


def main() -> None:
    df = nap_tap_cap_mo_hinh()
    rows = report_balance(df)
    report_leakage(df)

    print()
    print("Nạp tệp gốc subtask 2 để đối chiếu (mất khoảng 10-20 giây)...")
    tho = nap_tap_cap_tho()
    report_doi_chieu(tho, rows)
    report_duplicates(tho)

    save_csv(rows)


if __name__ == "__main__":
    main()
