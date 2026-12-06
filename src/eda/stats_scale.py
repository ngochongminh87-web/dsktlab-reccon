# Đếm quy mô dữ liệu: số hội thoại, số câu, cặp

import csv
from src.data.load_annotation import load_all_annotations
from src.data.paths import TABLES_DIR, ensure_dirs

# Tên cột
COLUMNS = [
    "dataset",
    "number_of_dialogues",
    "utterances",
    "neutral_utterances",
    "target_utterances",
    "causal_utterances",
    "latent_utterances",
]


def dem_mot_tap(dialogues: list[dict]) -> dict:
    utterance = 0
    neutral = 0
    causal = 0
    latent = 0

    for d in dialogues:
        for u in d["utterances"]:
            utterance += 1
            if u["emotion"] == "neutral":
                neutral += 1
            if u["cause_turns"]:
                causal += 1
            if u["latent_only"]:
                latent += 1
    
    return {
        "number_of_dialogues": len(dialogues),
        "utterances": utterance,
        "neutral_utterances": neutral,
        "target_utterances": utterance - neutral,
        "causal_utterances": causal,
        "latent_utterances": latent,
    }


def main() -> None:
    tat_ca = load_all_annotations()

    # Gom hội thoại theo từng tập: dailydialog/train, dailydialog/valid, ...
    nhom: dict[str, list[dict]] = {}
    for d in tat_ca:
        ten = f"{d['dataset']}/{d['split']}"
        nhom.setdefault(ten, []).append(d)

    rows = []
    for ten, ds in nhom.items():
        rows.append({"dataset": ten, **dem_mot_tap(ds)})

    # Thêm dòng tổng cho RECCON-DD (3 tập của dailydialog gộp lại).
    dd = [d for d in tat_ca if d["dataset"] == "dailydialog"]
    rows.append({"dataset": "TONG dailydialog", **dem_mot_tap(dd)})

    print(f"{'dataset':22} {'number_of_dialogues':>12} {'utterances':>8} {'neutral_utterances':>12}"
          f" {'target_utterances':>12} {'causal_utterances':>12} {'latent_utterances':>12}")
    print("-" * 86)
    for r in rows:
        print(f"{r['dataset']:22} {r['number_of_dialogues']:>12} {r['utterances']:>8}"
              f" {r['neutral_utterances']:>12} {r['target_utterances']:>12}"
              f" {r['causal_utterances']:>12} {r['latent_utterances']:>12}")

    # Lưu ra file
    ensure_dirs()
    out = TABLES_DIR / "scale.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()
