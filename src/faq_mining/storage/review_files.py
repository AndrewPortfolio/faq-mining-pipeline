# The Stage 1 review files (<shard>.spans.csv, its untouched .spans.orig.csv copy and <shard>.view.txt), plus the
# shard reader their offsets index into

import csv
import glob
import io
import os
from collections import Counter
from collections.abc import Iterator
from typing import Any

from faq_mining.storage.shards import read_shard, shard_paths
from shared.signatures import SIGNATURE_ENTITY  # old home; Chunk 10 moves it

# Configuration

# Free text only: the headers get hashed in apply_redactions, so running NER on them is wasted work
FIELDS = ("subject", "body")

DECISIONS = {"redact", "keep"}
CONTEXT_CHARS = 40  # enough either side to judge a hit without opening view.txt

COLUMNS = [
    "email_id",
    "thrid",
    "field",
    "entity_type",
    "start",
    "end",
    "text",
    "context",
    "score",
    "recognizer",
    "decision",
    "rule",
    "note",
]

# Zero-width and direction marks (U+FEFF, U+200B-U+200F, soft hyphen, ...). Inside a word they split it, so neither
# Presidio nor the Stage 2 tripwire sees the name or address it spells. Code points, deleted by str.translate
_INVISIBLE = dict.fromkeys(
    [0x00AD, 0x180E, *range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2065), 0xFEFF]
)


# Reading shards


def strip_invisible(text: str) -> str:
    return text.translate(_INVISIBLE)


def read_rows(path: str) -> list[dict[str, Any]]:
    rows = read_shard(path)
    for row in rows:
        for field in FIELDS:
            if row[field]:
                row[field] = strip_invisible(row[field])

    return rows


def analyzed_rows(indir: str, reviewdir: str) -> Iterator[dict[str, Any]]:
    # only shards with a review file: an unanalyzed email would read as "nothing was caught"
    for path in shard_paths(indir):
        base = os.path.splitext(os.path.basename(path))[0]
        if os.path.exists(os.path.join(reviewdir, f"{base}.spans.csv")):
            yield from read_rows(path)  # the same text the review offsets point into


# Reading review files


def review_spans(reviewdir: str) -> list[dict[str, str]]:
    # every shard's current review file; the .orig copies don't match the pattern
    spans = []
    for path in sorted(glob.glob(os.path.join(reviewdir, "emails-*.spans.csv"))):
        with open(path, encoding="utf-8", newline="") as fh:
            spans.extend(csv.DictReader(fh))
    return spans


def read_spans(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8", newline="") as fh:
        spans = list(csv.DictReader(fh))
    for line, span in enumerate(spans, start=2):  # +2: header row, then 1-based
        span["_line"] = line
    return spans


def analyzed_ids(view_path: str) -> set[str]:
    # view.txt is the record of which emails were analyzed. A shard row missing from it was never
    # reviewed, so it would otherwise pass straight through with nothing redacted
    ids = set()
    with open(view_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("=== "):
                ids.add(line[4:].split(" | ", 1)[0].strip())
    return ids


# Writing review files


def context_snippet(text: str, start: int, end: int) -> str:
    # [[ ]] marks the span itself; newlines collapse so the cell stays one spreadsheet line
    snippet = f"{text[max(0, start - CONTEXT_CHARS) : start]}[[{text[start:end]}]]{text[end : end + CONTEXT_CHARS]}"
    return " ".join(snippet.split())


def review_row(
    row: dict[str, Any],
    field: str,
    text: str,
    start: int,
    end: int,
    *,
    entity_type: str,
    score: float,
    recognizer: str,
    decision: str,
    rule: str,
) -> dict[str, Any]:
    # every review-file row is built here, new columns apply to all fields
    return {
        "email_id": row.get("id") or "",
        "thrid": row.get("thrid") or "",
        "field": field,
        "entity_type": entity_type,
        "start": start,
        "end": end,
        "text": text[start:end],
        "context": context_snippet(text, start, end),
        "score": round(score, 2),
        "recognizer": recognizer,
        "decision": decision,
        "rule": rule,
        "note": "",
    }


def render_csv(spans: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(spans)
    return buf.getvalue()


def render_view(row: dict[str, Any], spans: list[dict[str, Any]]) -> str:
    # markers are inserted right to left so the earlier offsets don't shift
    lines = [
        f"=== {row.get('id')} | {row.get('date')} | {row.get('direction')} | "
        f"thrid {row.get('thrid')} | {len(spans)} spans"
    ]
    for field in FIELDS:
        text = row.get(field) or ""
        mine = [s for s in spans if s["field"] == field]
        # a signature shows as one block otherwise the spans inside it would garble its offsets
        blocks = [(s["start"], s["end"]) for s in mine if s["entity_type"] == SIGNATURE_ENTITY]
        shown = [
            s
            for s in mine
            if s["entity_type"] == SIGNATURE_ENTITY or not any(a <= s["start"] and s["end"] <= b for a, b in blocks)
        ]
        for span in sorted(shown, key=lambda s: -s["start"]):
            marked = f"[[{span['entity_type']}:{text[span['start'] : span['end']]}]]"
            text = f"{text[: span['start']]}{marked}{text[span['end'] :]}"
        lines.append(f"{field}: {text}")
    return "\n".join(lines) + "\n"


# Gates before redacting


def edited(base: str) -> bool:
    file_path = base + ".spans.csv"
    file_path_og = base + ".spans.orig.csv"

    if not os.path.exists(file_path_og):
        return True

    with open(file_path, encoding="utf-8") as review:
        review_contents = review.read()
    with open(file_path_og, encoding="utf-8") as og:
        og_contents = og.read()

    return review_contents != og_contents


def span_key(span: dict[str, Any]) -> tuple[str, str, str, str]:
    # returning the values at these columns in /data/review/emails.XXXXX.csv
    return (span["email_id"], span["field"], span["start"], span["end"])


def check_decisions(spans: list[dict[str, Any]], review: str) -> list[str]:
    errors = []

    for span in spans:
        decision = span["decision"].strip().lower() if span["decision"] else ""
        if decision not in DECISIONS:
            decision = decision if decision != "" else "(empty)"
            errors.append(f"{review}:{span['_line']}: decision '{decision!r}' is not redact or keep")
        span["decision"] = decision

    return errors


def check_nothing_deleted(spans: list[dict[str, Any]], original: list[dict[str, Any]], review: str) -> list[str]:
    missing = Counter(span_key(span) for span in original) - Counter(span_key(span) for span in spans)
    if not missing:
        return []

    return [
        f"{review}: {sum(missing.values())} row(s) from the original are gone; "
        f"set decision to keep instead of deleting. First: {list(missing)[:3]}"
    ]
