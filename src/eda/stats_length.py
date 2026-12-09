# Xét độ dài câu và độ dài hội thoại

import csv
from src.data.load_annotation import iter_utterances, load_all_annotations
from src.data.paths import TABLES_DIR, ensure_dirs

PERCENTILES = (50, 75, 90, 95, 99, 100)

def percentile(sorted_values: list[int], p: int) -> int:
    if p == 100:
        return sorted_values[-1]
    index = int(len(sorted_values) * p / 100)
    return sorted_values[index]


def collect(dialogues: list[dict]) -> dict[str, dict[str, list[int]]]:
    # Lấý số từ của mỗi câu và số câu của mỗi hội thoại
    result = {
        "dailydialog": {"words_per_utt": [], "turns_per_dialogue": []},
        "iemocap": {"words_per_utt": [], "turns_per_dialogue": []},
    }

    for dialogue, u in iter_utterances(dialogues):
        # số từ
        n_words = len(u["utterance"].split())
        result[dialogue["dataset"]]["words_per_utt"].append(n_words)

    for d in dialogues:
        result[d["dataset"]]["turns_per_dialogue"].append(len(d["utterances"]))

    return result


def print_table(result: dict) -> None:
    for dataset, data in result.items():
        print()
        print("=" * 60)
        print(f"ĐỘ DÀI — {dataset}")
        print("=" * 60)

        for name, values in data.items():
            values = sorted(values)
            label = "Số từ mỗi câu" if name == "words_per_utt" else "Số câu mỗi hội thoại"
            print(f"\n  {label}  (n={len(values)})")
            for p in PERCENTILES:
                print(f"p{p:<3} = {percentile(values, p):>5}")

        words = sorted(data["words_per_utt"])
        p99 = percentile(words, 99)
        goi_y = -(-int(p99 * 1.3) // 16) * 16
        print(f"\n -> Gợi ý max_length cho MỘT CÂU: {goi_y}")
        print(f"(p99 = {p99} từ, nhân 1.3 cho token BPE, làm tròn lên bội số 16)")

def save_csv(result: dict) -> None:
    ensure_dirs()
    path = TABLES_DIR / "length.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "metric", "percentile", "value"])
        for dataset, data in result.items():
            for name, values in data.items():
                values = sorted(values)
                for p in PERCENTILES:
                    w.writerow([dataset, name, f"p{p}", percentile(values, p)])
    print(f"\nĐã lưu: {path}")


def main() -> None:
    dialogues = load_all_annotations()
    result = collect(dialogues)
    print_table(result)
    save_csv(result)


if __name__ == "__main__":
    main()
