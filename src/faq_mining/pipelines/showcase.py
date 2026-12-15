# Showcase: the public results page (docs/index.html, served by GitHub Pages), built from Stages 3-4 and
# hand-written cluster labels
# Reads, none of it message text:
#   data/clusters/clusters.html  the 2-D map Stage 3 drew: its embedded points, one per distinct chunk
#   data/clusters/clusters.csv   each cluster's size
#   data/clusters/run.json       Stage 3's settings and totals
#   data/faqs/triage.csv         each cluster's triage decision
#   data/redacted/               counted for the email total
#   docs/cluster_labels.csv      a hand-written label and theme per cluster, plus its FAQ once those are settled
#   docs/faqs.csv                each FAQ's short topic (its label on the map) and its question; while it's empty the
#                                page leaves its FAQ section out
# Writes docs/index.html: labels, themes and counts only, so no client's words and no top terms reach the public page
# Every Stage 3 run renumbers the clusters, so labels written for another run are refused and nothing is written
# Usage:
#     PYTHONPATH=src .venv/bin/python -m faq_mining.pipelines.showcase

import argparse
import collections
import csv
import html
import json
import os
import re
import sys

from embed import pii_hits
from faq_mining import config
from faq_mining.storage.shards import count_rows, write_atomic

# Configuration

DOCS_DIR = "docs"
LABELS_FILE = f"{DOCS_DIR}/cluster_labels.csv"
FAQS_FILE = f"{DOCS_DIR}/faqs.csv"
PAGE_FILE = f"{DOCS_DIR}/index.html"
PAGE_TEMPLATE = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, "templates", "showcase.html")
)

LABEL_COLUMNS = ["cluster", "n_chunks", "label", "theme", "faq"]
FAQ_COLUMNS = ["faq", "topic", "question"]
MAX_LABEL = 32  # characters; a longer label covers too much of the map

# (name, kind, what it covers) in the order the page lists them
# Noise is greyed out on the map and listed under "What we filtered out" instead of in the theme bars
THEMES = [
    ("Booking & availability", "topic", "Open dates, booking, follow-ups"),
    ("Pricing & payments", "topic", "Quotes, fees, deposits, ways to pay"),
    ("Contracts & paperwork", "topic", "Contracts, insurance, vendor forms"),
    ("The performance", "topic", "Length, lions, music, space needed"),
    ("Event-day logistics", "topic", "Timing, parking, venues, weather"),
    ("Event types", "topic", "Weddings, Lunar New Year, schools"),
    ("Scrolls & merchandise", "topic", "Calligraphy scrolls, lion heads"),
    ("Email boilerplate", "noise", "Footers, signatures, HTML, form templates"),
    ("Not a question", "noise", "Greetings, thanks, confirmations"),
    ("Spam & sales pitches", "noise", "SEO, design and recruiting pitches"),
    ("Non-English", "noise", "Read by hand instead"),
]

# Triage's skip reasons, as the page words them
RULES = {
    "non_english": "mostly Vietnamese",
    "template": "website form template",
    "footer": "confidentiality-notice footer",
}

_DATA_RE = re.compile(r'<script id="data" type="application/json">(.*?)</script>', re.S)


# Loading


def read_csv(path: str, columns: list[str]) -> tuple[list[str], list[dict]]:
    # -> (its header, its rows with every expected column present and stripped); a short row reads as blanks
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [{col: (row.get(col) or "").strip() for col in columns} for row in reader]
        return list(reader.fieldnames or []), rows


def read_points(path: str) -> list[float]:
    # the flat [x, y, cluster, ...] list Stage 3 embedded in its own page, read back the way the browser reads it
    with open(path, encoding="utf-8") as fh:
        match = _DATA_RE.search(fh.read())
    if not match:
        raise ValueError(f"{path} holds no map data; rerun cluster.py")
    return json.loads(match.group(1))["points"]


def by_cluster(path: str) -> dict[int, dict]:
    # a Stage 3/4 CSV keyed by cluster number
    with open(path, encoding="utf-8", newline="") as fh:
        return {int(row["cluster"]): row for row in csv.DictReader(fh)}


# Checks: each returns every problem at once, so the CSVs can be fixed in one pass


def input_problems(clusters: dict[int, dict], triage: dict[int, dict], stage3: dict, points: list) -> list[str]:
    # Stage 3's files and Stage 4's must all come from the same run
    sizes = {k: int(row["n_chunks"]) for k, row in clusters.items()}
    problems = []
    if len(clusters) != stage3.get("clusters"):
        problems.append("clusters.csv and run.json disagree on the cluster count; rerun cluster.py")
    if len(points) // 3 != stage3.get("distinct_texts"):
        problems.append("clusters.html isn't from the run in run.json; rerun cluster.py")
    if {k: int(row["n_chunks"]) for k, row in triage.items()} != sizes:
        problems.append("triage.csv isn't from the current clusters; rerun triage.py")
    return problems


def faq_problems(header: list[str], rows: list[dict]) -> list[str]:
    if header != FAQ_COLUMNS:
        return [f"faqs: columns are {header}, expected {FAQ_COLUMNS}"]
    problems, seen = [], set()
    for line, row in enumerate(rows, 2):  # line 1 is the header
        if not row["faq"]:
            problems.append(f"faqs line {line}: no faq id")
        elif row["faq"] in seen:
            problems.append(f"faqs line {line}: faq {row['faq']!r} listed twice")
        seen.add(row["faq"])
        if len(row["topic"]) > MAX_LABEL:
            problems.append(f"faqs line {line}: the topic is {len(row['topic'])} characters, over {MAX_LABEL}")
        for col in ("topic", "question"):
            if not row[col]:
                problems.append(f"faqs line {line}: no {col}")
            if pii_hits({"body": row[col]}):
                problems.append(f"faqs line {line}: the {col} looks like it holds contact details")
    return problems


def label_problems(header: list[str], rows: list[dict], sizes: dict[int, int], faq_ids: set[str]) -> list[str]:
    if header != LABEL_COLUMNS:
        return [f"labels: columns are {header}, expected {LABEL_COLUMNS}"]
    kinds = {name: kind for name, kind, _ in THEMES}
    problems, seen = [], set()
    for line, row in enumerate(rows, 2):
        if not row["cluster"].isdigit():
            problems.append(f"labels line {line}: cluster {row['cluster']!r} isn't a number")
            continue
        k = int(row["cluster"])
        where = f"labels line {line} (cluster {k})"
        if k in seen:
            problems.append(f"{where}: labeled twice")
        seen.add(k)
        # sizes are what tie a label to its cluster: a rerun renumbers them, biggest first
        if k in sizes and row["n_chunks"] != str(sizes[k]):
            problems.append(f"{where}: n_chunks {row['n_chunks']}, but cluster {k} has {sizes[k]} in this run")
        if not row["label"]:
            problems.append(f"{where}: no label")
        elif len(row["label"]) > MAX_LABEL:
            problems.append(f"{where}: the label is {len(row['label'])} characters, over {MAX_LABEL}")
        if row["theme"] not in kinds:
            problems.append(f"{where}: unknown theme {row['theme']!r}")
        if row["faq"] and row["faq"] not in faq_ids:
            problems.append(f"{where}: faq {row['faq']!r} isn't in the FAQ list")
        # the map files every cluster under one of FAQs, business ops or noise, never two
        if row["faq"] and kinds.get(row["theme"]) == "noise":
            problems.append(f"{where}: an FAQ can't have a noise theme ({row['theme']!r})")
        if pii_hits({"body": row["label"]}):
            problems.append(f"{where}: the label looks like it holds contact details")
    problems += [f"cluster {k}: no label" for k in sorted(set(sizes) - seen)]
    problems += [f"cluster {k}: not in this run" for k in sorted(seen - set(sizes))]
    return problems


# Building the page


def caught_by(decision: str, noise: bool) -> str:
    # who set a noise cluster aside: triage's rules skipped it, flagged it and a person agreed, or only a person
    if not noise:
        return ""
    return {"skip": "rule", "review": "flagged"}.get(decision, "hand")


def page_data(
    labels: list[dict],
    faqs: list[dict],
    clusters: dict[int, dict],
    triage: dict[int, dict],
    stage3: dict,
    emails: int,
    points: list,
) -> dict:
    # Everything the page shows. Only ids, hand-written labels, themes, counts and map points: never top terms or text
    theme_index = {name: i for i, (name, _, _) in enumerate(THEMES)}
    kinds = {name: kind for name, kind, _ in THEMES}
    rows = []
    for label in sorted(labels, key=lambda row: int(row["cluster"])):
        k = int(label["cluster"])
        decision, reason = triage[k]["decision"], triage[k]["reason"]
        caught = caught_by(decision, kinds[label["theme"]] == "noise")
        rows.append(
            {
                "id": k,
                "label": label["label"],
                "theme": theme_index[label["theme"]],
                "faq": label["faq"],
                "n_chunks": int(clusters[k]["n_chunks"]),
                "n_emails": int(clusters[k]["n_emails"]),
                "n_threads": int(clusters[k]["n_threads"]),
                "caught": caught,
                "rule": RULES.get(reason, reason) if caught == "rule" else "",
            }
        )

    def totals(members: list[dict]) -> dict:
        return {"n_clusters": len(members), "n_chunks": sum(row["n_chunks"] for row in members)}

    themes = [
        {"name": name, "kind": kind, "note": note, **totals([row for row in rows if row["theme"] == i])}
        for i, (name, kind, note) in enumerate(THEMES)
    ]
    faq_list = [
        {
            "id": faq["faq"],
            "topic": faq["topic"],
            "question": faq["question"],
            **totals([row for row in rows if row["faq"] == faq["faq"]]),
        }
        for faq in faqs
    ]
    caught = collections.Counter(row["caught"] for row in rows)
    decisions = collections.Counter(row["decision"] for row in triage.values())
    funnel = {
        "emails": emails,
        "chunks": stage3["inbound_chunks"],
        "noise_chunks": stage3["noise_chunks"],
        "noise_pct": stage3["noise_pct"],
        "clusters": len(rows),
        "skipped": decisions["skip"],
        "flagged": decisions["review"],
        "topics": caught[""],
        "hand_noise": caught["flagged"] + caught["hand"],
        # a skipped cluster labeled as a real topic after all
        "restored": decisions["skip"] - caught["rule"],
        "faqs": len(faq_list),
    }
    settings = (
        f"min_cluster_size {stage3.get('min_cluster_size')}, min_samples {stage3.get('min_samples')}, "
        f"method {stage3.get('method')}, seed {stage3.get('seed')} · {stage3.get('model')}"
    )
    return {
        "funnel": funnel,
        "settings": settings,
        "themes": themes,
        "faqs": faq_list,
        "clusters": rows,
        "points": points,
    }


def headline(funnel: dict) -> tuple[str, str]:
    # -> (title, description) for the page's <title>, its h1 and the link preview, which crawlers read without JS
    emails = funnel["emails"]
    rounded = emails // 1000 * 1000 if emails >= 1000 else emails  # rounded down, so it never overstates
    title = f"What {rounded:,} emails were really about"
    steps = f"{emails:,} emails → {funnel['chunks']:,} client messages → {funnel['clusters']:,} clusters"
    faqs = funnel.get("faqs", 0)
    steps += f" → {faqs:,} FAQ{'' if faqs == 1 else 's'}" if faqs else f" → {funnel['topics']:,} real topics"
    description = f"{steps}. PII-redacted, embedded locally, clustered with UMAP + HDBSCAN and labeled by hand."
    return title, description


def render_page(data: dict, template: str) -> str:
    # "</" is escaped so nothing in the data can close the script tag it sits in. The data goes in last, so a
    # label can never be mistaken for one of the placeholders
    title, description = headline(data["funnel"])
    return (
        template.replace("__TITLE__", html.escape(title))
        .replace("__DESCRIPTION__", html.escape(description))
        .replace("/*DATA*/", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    )


def render_summary(data: dict) -> str:
    funnel = data["funnel"]
    lines = [
        f"  {funnel['clusters']:,} clusters: {funnel['topics']:,} real topics, "
        f"{funnel['clusters'] - funnel['topics']:,} noise ({funnel['skipped'] - funnel['restored']:,} skipped by "
        f"triage, {funnel['hand_noise']:,} set aside by hand); {funnel['faqs']:,} FAQs"
    ]
    width = max(len(theme["name"]) for theme in data["themes"])
    lines += [
        f"  {theme['kind']:<5}  {theme['name']:<{width}}  {theme['n_clusters']:>3} clusters  "
        f"{theme['n_chunks']:>6,} messages"
        for theme in data["themes"]
    ]
    return "\n".join(lines)


# CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build the public results page from Stages 3-4 and hand-written labels")
    ap.add_argument("--clusters", default=config.CLUSTERS_DIR, help="Stage 3's output")
    ap.add_argument("--triage", default=config.FAQS_DIR, help="Stage 4's output")
    ap.add_argument("--redacted", default=config.REDACTED_DIR, help="Stage 1's output, counted for the email total")
    ap.add_argument("--labels", default=LABELS_FILE)
    ap.add_argument("--faqs", default=FAQS_FILE)
    ap.add_argument("--out", default=PAGE_FILE)
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    try:
        clusters = by_cluster(os.path.join(args.clusters, "clusters.csv"))
        triage = by_cluster(os.path.join(args.triage, "triage.csv"))
        with open(os.path.join(args.clusters, "run.json"), encoding="utf-8") as fh:
            stage3 = json.load(fh)
        points = read_points(os.path.join(args.clusters, "clusters.html"))
        label_header, labels = read_csv(args.labels, LABEL_COLUMNS)
        faq_header, faqs = read_csv(args.faqs, FAQ_COLUMNS)
        with open(PAGE_TEMPLATE, encoding="utf-8") as fh:
            template = fh.read()
    except (OSError, ValueError, KeyError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    emails = count_rows(args.redacted)
    if not emails:
        print(f"error: no shards in {args.redacted}", file=sys.stderr)
        return 1

    sizes = {k: int(row["n_chunks"]) for k, row in clusters.items()}
    problems = input_problems(clusters, triage, stage3, points) or (
        faq_problems(faq_header, faqs) + label_problems(label_header, labels, sizes, {faq["faq"] for faq in faqs})
    )
    if problems:
        print(f"error: {len(problems)} problem(s), nothing written:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    data = page_data(labels, faqs, clusters, triage, stage3, emails, points)
    write_atomic(args.out, render_page(data, template))
    print(f"-> {args.out}")
    print(render_summary(data))
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
