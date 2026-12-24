import json


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(row if isinstance(row, str) else json.dumps(row) + "\n" for row in rows)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def fake_detect(text):
    """Stand-in for lingua: 'en' unless the text starts with 'FR:'."""
    if not text or not text.strip():
        return None
    return "fr" if text.startswith("FR:") else "en"
