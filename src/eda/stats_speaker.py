"""Bước 6 — Mỗi câu có bao nhiêu nguyên nhân, và nguyên nhân do ai nói.

Chạy:  python -m src.eda.stats_speaker

Trả lời 2 câu hỏi:

  1. Một câu có bao nhiêu nguyên nhân?
     -> Nếu nhiều câu có từ 2 nguyên nhân trở lên thì đây là bài toán ĐA NHÃN,
        tức là mô hình phải trả lời độc lập cho từng cặp, không phải chọn một.

  2. Nguyên nhân do CHÍNH CÂU ĐÓ, do CHÍNH NGƯỜI ĐÓ nói trước, hay do NGƯỜI KHÁC nói?
     -> Đây là luận cứ để đồ thị phân biệt ba loại cạnh:
          self-loop      : chính câu đó
          intra-speaker  : cùng người nói
          inter-speaker  : khác người nói

Lưu ra results/tables/n_causes.csv và speaker_relation.csv
"""

import csv
from collections import Counter

from src.data.load_annotation import load_all_annotations
from src.data.paths import TABLES_DIR, ensure_dirs


def count_n_causes(dialogues: list[dict]) -> dict[str, Counter]:
    """Đếm xem mỗi câu có bao nhiêu nguyên nhân tường minh.

    Chỉ xét câu CÓ nguyên nhân. Câu neutral không tính vào đây.
    """
    result = {"dailydialog": Counter(), "iemocap": Counter()}
    for d in dialogues:
        for u in d["utterances"]:
            n = len(u["cause_turns"])
            if n > 0:
                result[d["dataset"]][n] += 1
    return result


def count_speaker_relation(dialogues: list[dict]) -> dict[str, Counter]:
    """Phân loại từng liên kết nhân quả theo quan hệ người nói.

    Phải lặp qua từng hội thoại (không dùng iter_utterances) vì ta cần biết
    người nói của CÂU KHÁC trong cùng hội thoại.
    """
    result = {"dailydialog": Counter(), "iemocap": Counter()}

    for d in dialogues:
        # Bảng tra: số thứ tự câu -> người nói. Nhớ turn là 1-based.
        speaker_of = {u["turn"]: u["speaker"] for u in d["utterances"]}

        for u in d["utterances"]:
            for cause_turn in u["cause_turns"]:
                if cause_turn == u["turn"]:
                    loai = "chinh no (self-loop)"
                elif speaker_of.get(cause_turn) == u["speaker"]:
                    loai = "cung nguoi noi (intra)"
                else:
                    loai = "khac nguoi noi (inter)"
                result[d["dataset"]][loai] += 1

    return result


def print_table(result: dict[str, Counter], title: str, key_label: str) -> None:
    for dataset, counter in result.items():
        total = sum(counter.values())
        if total == 0:
            continue
        print()
        print("=" * 56)
        print(f"{title} — {dataset} (tổng {total})")
        print("=" * 56)
        # sorted() để số nguyên nhân hiện theo thứ tự 1, 2, 3...
        keys = sorted(counter) if isinstance(next(iter(counter)), int) else counter
        for key in keys:
            n = counter[key]
            print(f"  {str(key):<26} {n:>6}  {n / total:>6.1%}")
        print(f"\n  {key_label}")


def save_csv(result: dict[str, Counter], filename: str, key_name: str) -> None:
    ensure_dirs()
    path = TABLES_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", key_name, "count", "ratio"])
        for dataset, counter in result.items():
            total = sum(counter.values())
            if total == 0:
                continue
            for key in sorted(counter, key=str):
                n = counter[key]
                w.writerow([dataset, key, n, round(n / total, 4)])
    print(f"Đã lưu: {path}")


def main() -> None:
    dialogues = load_all_annotations()

    n_causes = count_n_causes(dialogues)
    print_table(
        n_causes,
        "SỐ NGUYÊN NHÂN TRÊN MỖI CÂU",
        "Nếu tỷ lệ 'từ 2 trở lên' đáng kể thì đây là bài toán đa nhãn.",
    )
    save_csv(n_causes, "n_causes.csv", "n_causes")

    relation = count_speaker_relation(dialogues)
    print_table(
        relation,
        "QUAN HỆ NGƯỜI NÓI CỦA LIÊN KẾT NHÂN QUẢ",
        "Ba nhóm này ứng với ba loại cạnh của đồ thị.",
    )
    save_csv(relation, "speaker_relation.csv", "relation")

    # Trung bình số nguyên nhân mỗi câu, tiện dẫn trong báo cáo.
    print()
    for dataset, counter in n_causes.items():
        tong_cau = sum(counter.values())
        tong_nguyen_nhan = sum(k * v for k, v in counter.items())
        if tong_cau:
            print(
                f"  {dataset}: trung bình {tong_nguyen_nhan / tong_cau:.2f} "
                f"nguyên nhân mỗi câu"
            )


if __name__ == "__main__":
    main()
