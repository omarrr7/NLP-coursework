import re

ABSTAIN = "insufficient evidence"

INSTRUCTIONS = {
    "evidence": (
        "Use the following context to answer the question. Some of the paragraphs are not relevant. "
        "First list the ids of the sentences that support the answer, then give a short answer "
        "(a name, date, number, short phrase, or yes/no). "
        f"If the answer is not found in the context, write \"Evidence: none\" and \"Answer: {ABSTAIN}\".\n"
        "Format:\nEvidence: P1:S0, P2:S1\nAnswer: <short answer>"
    ),
    "answer": (
        "Use the following context to answer the question. Some of the paragraphs are not relevant. "
        "Give a short answer (a name, date, number, short phrase, or yes/no). "
        f"If the answer is not found in the context, write \"Answer: {ABSTAIN}\".\n"
        "Format:\nAnswer: <short answer>"
    ),
}


# paragraphs = list of (title, [sentences])
def format_context(paragraphs):
    lines = []
    for i, (title, sents) in enumerate(paragraphs, start=1):
        lines.append(f"[P{i}] {title}")
        for j, s in enumerate(sents):
            if s.strip():
                lines.append(f"[P{i}:S{j}] {s.strip()}")
        lines.append("")
    return "\n".join(lines).rstrip()


def build_user_message(question, paragraphs, target="evidence"):
    return f"{INSTRUCTIONS[target]}\n\nContext:\n{format_context(paragraphs)}\n\nQuestion: {question}"


def build_target(answer, refs, target="evidence"):
    if target == "answer":
        return f"Answer: {answer}"
    ev = ", ".join(f"P{p}:S{s}" for p, s in refs) if refs else "none"
    return f"Evidence: {ev}\nAnswer: {answer}"


REF_RE = re.compile(r"P\s*(\d+)\s*[:\-]\s*S\s*(\d+)", re.I)
ANS_RE = re.compile(r"answer\s*:\s*(.*)", re.I)


def parse_output(text, paragraphs):
    text = (text or "").strip()

    answer, format_ok = None, False
    for line in reversed(text.splitlines()):
        m = ANS_RE.search(line)
        if m:
            answer, format_ok = m.group(1).strip(), True
            break
    if answer is None:
        answer = next((l.strip() for l in text.splitlines() if l.strip()), "")

    # remove quotes, ** and a full stop at the end (but not in things like D.C.)
    prev = None
    while prev != answer:
        prev = answer
        answer = answer.strip().strip('"\'*`').strip()
        if answer.endswith(".") and not re.search(r"\b[A-Z]\.$", answer):
            answer = answer[:-1]

    ev_part = text.split("Answer:")[0] if "Answer:" in text else text
    sp, seen = [], set()
    for p, s in REF_RE.findall(ev_part):
        p, s = int(p), int(s)
        if 1 <= p <= len(paragraphs) and 0 <= s < len(paragraphs[p - 1][1]) and (p, s) not in seen:
            seen.add((p, s))
            sp.append([paragraphs[p - 1][0], s])

    return {"answer": answer, "sp": sp, "abstained": answer.lower() == ABSTAIN, "format_ok": format_ok}
