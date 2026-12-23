"""Count stored ORM labels that disagree with the GSM8K gold answer.

Only rows whose final answer is a bare number are compared, so no answer parsing is guessed.
Run from the repository root: python scripts/check_orm_labels.py
"""
import json
import re

BARE_NUMBER = re.compile(r"\$?-?[\d,]+(\.\d+)?")


def to_float(text):
    return float(text.replace("$", "").replace(",", "").strip())


for split in ("train", "val", "test"):
    with open(f"data/processed/orm_{split}.jsonl", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    compared = marked_wrong = marked_right = 0
    for row in rows:
        final = str(row["meta"]["final_answer"]).strip()
        if not BARE_NUMBER.fullmatch(final):
            continue
        correct = to_float(final) == to_float(str(row["meta"]["gold_answer"]).split("####")[-1])
        compared += 1
        marked_wrong += correct and row["label"] == 0
        marked_right += (not correct) and row["label"] == 1
    total = marked_wrong + marked_right
    print(f"{split}: rows={len(rows)} compared={compared} disagree={total} ({total / compared:.1%}) "
          f"[correct labeled 0: {marked_wrong}, wrong labeled 1: {marked_right}]")
