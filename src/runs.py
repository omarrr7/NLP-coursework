#finished reader runs on disk. C's runner writes answers.csv, prompt_reader writes raw.jsonl.
#both -> {question id: {"answer", "gold", "em"}}, em as "1"/"0" like answers.csv
import csv
import json

from .config import ROOT


#results/<name>, or outputs/<name> if it isn't copied to results/ yet. None if neither has it
def find_run(name, root=ROOT):
    for d in ("results", "outputs"):
        path = root / d / name
        if (path / "answers.csv").exists() or (path / "raw.jsonl").exists():
            return path
    return None


def load_answers(path):
    if (path / "answers.csv").exists():
        with open(path / "answers.csv") as f:
            return {r["_id"]: r for r in csv.DictReader(f)}
    out = {}
    with open(path / "raw.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["_id"]] = {**r, "em": str(int(float(r["em"])))}
    return out
