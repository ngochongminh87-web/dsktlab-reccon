# Xem cuộc hội thoại dailydialogue dataset
from src.data.load_annotation import load_annotation

def show(dialogue: dict) -> None:
    # Hội thoại
    print(f"DIALOGUES: {dialogue['conv_id']}  ({len(dialogue['utterances'])} utterances):")
    print("-"*70)

    for u in dialogue["utterances"]:
        print(f"\nSentences {u['turn']}  [{u['speaker']}]  emotion: {u['emotion']}")
        print(f"{u['utterance']}")

    # Nguyên nhân của những câu có cảm xúc.
    print("\nCAUSAL SPAN")
    print("-"*70)
    for u in dialogue["utterances"]:
        if not u["cause_turns"] and not u["has_latent"]:
            continue

        print(f"\nSentence {u['turn']} has emotion '{u['emotion']}'")
        print(f"Type: {u['cause_types']}")

        # cause_turns: danh sách STT câu gây ra cảm xúc này.
        for turn, span in zip(u["cause_turns"], u["cause_spans"]):
            tu_tro = " (itself)" if turn == u["turn"] else ""
            print(f"-> Because sentence {turn}{tu_tro}: \"{span}\"")

        if u["has_latent"]:
            print("-> has latent cause (cannot show any sentences)")


def main() -> None:
    # Dùng tập valid 
    dialogues = load_annotation("dailydialog", "valid")

    # Tìm hội thoại đầu tiên dài vừa phải và có nguyên nhân để xem cho rõ.
    for d in dialogues:
        n_sentences = len(d["utterances"])
        has_cause = any(u["cause_turns"] for u in d["utterances"])
        if 5 <= n_sentences <= 9 and has_cause:
            show(d)
            break
    print("-"*70)
    print("Change condition in main() to see other dialogues.")

if __name__ == "__main__":
    main()
