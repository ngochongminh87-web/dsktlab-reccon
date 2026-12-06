#Chất lượng dữ liệu: mất cân bằng, trùng lặp, rò rỉ.

import csv

from src.data.load_subtask2 import load_subtask2, to_pair_level
from src.data.paths import TABLES_DIR, ensure_dirs

FOLD = 1

# (dataset, split) cần kiểm. IEMOCAP chỉ có test.
TARGETS = [
    ("dailydialog", "train"),
    ("dailydialog", "valid"),
    ("dailydialog", "test"),
    ("iemocap", "test"),
]


def load_all_pairs() -> dict[tuple[str, str], "object"]:
    """Nạp cả 4 file ở mức cặp phát ngôn (đã loại trùng)."""
    result = {}
    for dataset, split in TARGETS:
        print(f"  đang nạp {dataset}/{split} ...")
        span_level = load_subtask2(dataset, split, FOLD, context=False)
        result[(dataset, split)] = {
            "span": span_level,
            "pair": to_pair_level(span_level),
        }
    return result


def report_balance(data: dict) -> list[dict]:
    # Mất cân bằng dương/âm không?
    print()
    print("=" * 78)
    print("1. MẤT CÂN BẰNG DƯƠNG / ÂM (ở mức cặp phát ngôn, fold 1)")
    print("=" * 78)
    print(f"{'tập':<22}{'cặp':>8}{'dương':>8}{'âm':>8}{'âm/dương':>11}{'pos_weight':>12}")
    print("-" * 78)

    rows = []
    for (dataset, split), d in data.items():
        pair = d["pair"]
        n_pos = int((pair["label"] == 1).sum())
        n_neg = int((pair["label"] == 0).sum())
        # pos_weight của BCEWithLogitsLoss = số âm chia số dương. Nó nhân thêm
        # trọng số cho mẫu dương để mô hình không bỏ qua chúng.
        pos_weight = n_neg / n_pos if n_pos else 0
        name = f"{dataset}/{split}"
        print(
            f"{name:<22}{len(pair):>8}{n_pos:>8}{n_neg:>8}"
            f"{n_neg / max(n_pos, 1):>10.1f}x{pos_weight:>12.2f}"
        )
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "n_pairs": len(pair),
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


def report_leakage(data: dict) -> None:
    # Rò rỉ hội thoại giữa các tập
    print()
    print("=" * 78)
    print("2. RÒ RỈ HỘI THOẠI GIỮA CÁC TẬP")
    print("=" * 78)

    conv = {
        key: set(d["pair"]["conv_id"].unique()) for key, d in data.items()
    }
    for key, s in conv.items():
        print(f"{key[0]}/{key[1]:<8} {len(s):>5} hội thoại")

    print()
    dd = {split: conv[("dailydialog", split)] for split in ("train", "valid", "test")}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        chung = dd[a] & dd[b]
        trang_thai = "SACH" if not chung else f"RO RI {len(chung)} hoi thoai!"
        print(f"dailydialog {a:<6} vs {b:<6}: giao nhau = {len(chung):>3}  -> {trang_thai}")


def report_duplicates(data: dict) -> None:
    # Cặp bị trùng vì nhiều causal span
    print()
    print("=" * 78)
    print("3. TRÙNG LẶP DO NHIỀU CAUSAL SPAN")
    print("=" * 78)
    print(f"{'tập':<22}{'dòng span':>11}{'cặp':>8}{'cặp >1 span':>13}{'span tối đa':>13}")
    print("-" * 78)

    for (dataset, split), d in data.items():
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
    print("Nạp 4 file CSV (mất khoảng 10-20 giây)...")
    data = load_all_pairs()

    rows = report_balance(data)
    report_leakage(data)
    report_duplicates(data)
    save_csv(rows)


if __name__ == "__main__":
    main()
