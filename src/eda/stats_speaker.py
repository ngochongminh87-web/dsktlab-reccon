# Mỗi câu có bao nhiêu nguyên nhân, và nguyên nhân do ai nói.

import csv
from collections import Counter

from src.data.load_annotation import load_all_annotations
from src.data.paths import TABLES_DIR, ensure_dirs

# Đếm có bao nhiêu nguyên nhân tường minh
def count_n_causes(dialogues: list[dict]) -> dict[str, Counter]:
    result = {"dailydialog": Counter(), "iemocap": Counter()}
    for d in dialogues:
        for u in d["utterances"]:
            n = len(u["cause_turns"])
            if n > 0:
                result[d["dataset"]][n] += 1
    return result

# Phân loại mỗi liên kết nguyên nhân theo người nói
def count_speaker_relation(dialogues: list[dict]) -> dict[str, Counter]:
    result = {"dailydialog": Counter(), "iemocap": Counter()}

    for d in dialogues:
        # số thứ tự câu -> người nói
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
        keys = sorted(counter) if isinstance(next(iter(counter)), int) else counter
        for key in keys:
            n = counter[key]
            print(f"{str(key):<26} {n:>6} {n / total:>6.1%}")
        print(f"\n {key_label}")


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
                f"{dataset}: trung bình {tong_nguyen_nhan / tong_cau:.2f} "
                f"nguyên nhân mỗi câu"
            )


if __name__ == "__main__":
    main()
