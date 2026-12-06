# Các hàm thống kê cho Task 1 (EDA).
from collections import Counter
from src.data.load_annotation import iter_utterances, load_all_annotations

def length_of_cause(dialogues: list[dict]) -> dict[str, Counter]:
    result = {
        "dailydialog": Counter(), 
        "iemocap": Counter()
    }

    for dialogue, u in iter_utterances(dialogues):
        for cause_turn in u["cause_turns"]:
            d = u["turn"] - cause_turn
            result[dialogue["dataset"]][d] += 1

    return result


def print_length(result: dict[str, Counter]) -> None:
    # In bảng khoảng cách
    for dataset, dem in result.items():
        total = sum(dem.values())
        name = "RECCON-DD (DailyDialog)" if dataset == "dailydialog" else "RECCON-IE (IEMOCAP)"

        print("_" * 58)
        print(f"{name} — total {total} causal links")
        print("_" * 58)
        print(f"{'Distance':>12} | {'Count':>9} | {'Percent':>7} |")
        print("-" * 58)

        group = {
            "0 (itself)": 0,
            "1 utterance": 0,
            "2 utterance": 0,
            "3 utterance": 0,
            "4+ utterances": 0
        }
        for d, n in dem.items():
            if d == 0:
                group["0 (itself)"] += n
            elif d == 1:
                group["1 utterance"] += n
            elif d == 2:
                group["2 utterance"] += n
            elif d == 3:
                group["3 utterance"] += n
            else:
                group["4+ utterances"] += n

        for group_name, n in group.items():
            print(f"{group_name:>12} | {n:>9} | {n / total:>6.1%} |")

        # Khoảng cách xa nhất
        longest = max(dem)
        print("-" * 58)
        print(f"The longest distance: {longest} utterance\n")

def main() -> None:
    print("Loading the data...")
    dialogues = load_all_annotations()
    print(f"Finish loading {len(dialogues)} dialogues.\n")

    print_length(length_of_cause(dialogues))


if __name__ == "__main__":
    main()
