# Phân phối nhãn cảm xúc và loại nguyên nhân.
# So sánh với Table 2 trong bài báo

import csv
from collections import Counter

from src.data.load_annotation import iter_utterances, load_all_annotations
from src.data.paths import TABLES_DIR, ensure_dirs


def count_emotions(dialogues: list[dict]) -> dict[str, Counter]:
    result = {
        "dailydialog": Counter(),
        "iemocap": Counter()
    }
    for dialogue, u in iter_utterances(dialogues):
        result[dialogue["dataset"]][u["emotion"]] += 1
    return result


def count_cause_types(dialogues: list[dict]) -> dict[str, Counter]:
    result = {
        "dailydialog": Counter(), 
        "iemocap": Counter()
    }
    for dialogue, u in iter_utterances(dialogues):
        for t in u["cause_types"]:
            result[dialogue["dataset"]][t] += 1
    return result


def print_table(result: dict[str, Counter], title: str) -> None:
    for dataset, counter in result.items():
        total = sum(counter.values())
        if total == 0:
            continue
        print()
        print("=" * 52)
        print(f"{title} — {dataset} (tổng {total})")
        print("=" * 52)
        for key, n in counter.most_common():
            print(f"  {key:<16} {n:>6}  {n / total:>6.1%}")


def save_csv(result: dict[str, Counter], filename: str, key_name: str) -> None:
    ensure_dirs()
    path = TABLES_DIR / filename
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", key_name, "count", "ratio"])
        for dataset, counter in result.items():
            total = sum(counter.values())
            for key, n in counter.most_common():
                w.writerow([dataset, key, n, round(n / total, 4)])
    print(f"\nĐã lưu: {path}")


def main() -> None:
    dialogues = load_all_annotations()

    emotions = count_emotions(dialogues)
    print_table(emotions, "PHÂN PHỐI NHÃN CẢM XÚC")
    save_csv(emotions, "labels.csv", "emotion")

    types = count_cause_types(dialogues)
    print_table(types, "PHÂN PHỐI LOẠI NGUYÊN NHÂN")
    save_csv(types, "cause_types.csv", "cause_type")


if __name__ == "__main__":
    main()
