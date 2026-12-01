# Tests for the public results page (pipelines/showcase.py): what reaches the page, and which labels it refuses

# Fixtures are a tiny synthetic run written to tmp_path --> no real data, nothing in git

import csv
import json
import re

import pytest

from faq_mining.pipelines.showcase import LABEL_COLUMNS, headline, main

SECRET_TERM = "zzclientword"  # a top term: it must never reach the public page

# cluster -> (n_chunks, triage decision, triage reason)
RUN = {0: (5, "faq", ""), 1: (4, "skip", "template"), 2: (3, "review", "few_questions"), 3: (2, "faq", "")}
LABELS = {
    0: ("Travel fees", "Pricing & payments", ""),
    1: ("Website contact-form template", "Email boilerplate", ""),
    2: ("'Sounds good' replies", "Not a question", ""),
    3: ("'Sent from my iPhone' signatures", "Email boilerplate", ""),
}
POINTS = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, -1]  # x, y, cluster: one dot per cluster plus a one-off


def _write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _inputs(tmp_path, labels=None, faqs=(), triage_sizes=None):
    # -> the CLI arguments for a run over a fresh synthetic Stage 3/4 output
    clusters_dir, triage_dir, redacted_dir = tmp_path / "clusters", tmp_path / "faqs", tmp_path / "redacted"
    for folder in (clusters_dir, triage_dir, redacted_dir):
        folder.mkdir(exist_ok=True)
    _write_csv(
        clusters_dir / "clusters.csv",
        ["cluster", "n_chunks", "n_emails", "n_threads", "top_terms", "representatives"],
        [[k, n, n, n, f"{SECRET_TERM}; lion", "c1 c2"] for k, (n, _, _) in RUN.items()],
    )
    (clusters_dir / "clusters.html").write_text(
        f'<script id="data" type="application/json">{json.dumps({"points": POINTS})}</script>', encoding="utf-8"
    )
    (clusters_dir / "run.json").write_text(
        json.dumps(
            {
                "clusters": len(RUN),
                "distinct_texts": len(POINTS) // 3,
                "inbound_chunks": 20,
                "noise_chunks": 6,
                "noise_pct": 30.0,
                "min_cluster_size": 15,
                "min_samples": 5,
                "method": "eom",
                "seed": 42,
                "model": "nomic-embed-text@test",
            }
        ),
        encoding="utf-8",
    )
    sizes = triage_sizes or {k: n for k, (n, _, _) in RUN.items()}
    _write_csv(
        triage_dir / "triage.csv",
        ["cluster", "decision", "reason", "n_chunks"],
        [[k, decision, reason, sizes[k]] for k, (_, decision, reason) in RUN.items()],
    )
    (redacted_dir / "emails-00000.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c"}\n', encoding="utf-8")
    rows = labels if labels is not None else [[k, RUN[k][0], *LABELS[k]] for k in RUN]
    _write_csv(tmp_path / "labels.csv", LABEL_COLUMNS, rows)
    _write_csv(tmp_path / "faqs.csv", ["faq", "topic", "question"], faqs)
    return [
        f"--clusters={clusters_dir}",
        f"--triage={triage_dir}",
        f"--redacted={redacted_dir}",
        f"--labels={tmp_path / 'labels.csv'}",
        f"--faqs={tmp_path / 'faqs.csv'}",
        f"--out={tmp_path / 'index.html'}",
    ]


def _page_data(page):
    # the JSON the page embeds, read back the way the browser reads it
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S).group(1))


# What reaches the page


def test_the_page_holds_labels_and_counts_never_top_terms(tmp_path):
    assert main(_inputs(tmp_path)) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    data = _page_data(page)
    assert SECRET_TERM not in page
    assert "__TITLE__" not in page and "/*DATA*/" not in page
    assert set(data) == {"funnel", "settings", "themes", "faqs", "clusters", "points"}
    for cluster in data["clusters"]:
        assert set(cluster) == {"id", "label", "theme", "faq", "n_chunks", "n_emails", "n_threads", "caught", "rule"}
    assert [c["label"] for c in data["clusters"]] == [LABELS[k][0] for k in RUN]
    assert data["points"] == POINTS


def test_who_caught_each_noise_cluster(tmp_path):
    # triage skipped it, flagged it and a person agreed, or a person caught what triage passed
    assert main(_inputs(tmp_path)) == 0
    data = _page_data((tmp_path / "index.html").read_text(encoding="utf-8"))
    assert [c["caught"] for c in data["clusters"]] == ["", "rule", "flagged", "hand"]
    assert data["clusters"][1]["rule"] == "website form template"
    funnel = data["funnel"]
    assert (funnel["emails"], funnel["topics"], funnel["skipped"], funnel["flagged"]) == (3, 1, 1, 1)
    assert (funnel["hand_noise"], funnel["restored"], funnel["faqs"]) == (2, 0, 0)


def test_faqs_reach_the_page_only_once_listed(tmp_path):
    assert main(_inputs(tmp_path)) == 0
    assert _page_data((tmp_path / "index.html").read_text(encoding="utf-8"))["faqs"] == []

    labels = [[k, RUN[k][0], LABELS[k][0], LABELS[k][1], "1" if k == 0 else ""] for k in RUN]
    assert main(_inputs(tmp_path, labels=labels, faqs=[["1", "Travel fees", "How much is the travel fee?"]])) == 0
    data = _page_data((tmp_path / "index.html").read_text(encoding="utf-8"))
    assert data["faqs"] == [
        {"id": "1", "topic": "Travel fees", "question": "How much is the travel fee?", "n_clusters": 1, "n_chunks": 5}
    ]
    assert data["funnel"]["faqs"] == 1


def test_labels_cannot_close_the_script_tag(tmp_path):
    labels = [[k, RUN[k][0], "a </script> b" if k == 0 else LABELS[k][0], LABELS[k][1], ""] for k in RUN]
    assert main(_inputs(tmp_path, labels=labels)) == 0
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "a </script> b" not in page
    assert _page_data(page)["clusters"][0]["label"] == "a </script> b"


@pytest.mark.parametrize("emails, title", [(29063, "What 29,000 emails were really about"), (950, "What 950 emails")])
def test_the_title_rounds_down(emails, title):
    # a public headline shouldn't overstate the count
    funnel = {"emails": emails, "chunks": 1, "clusters": 1, "topics": 1}
    assert headline(funnel)[0].startswith(title)


# What it refuses


def test_labels_from_another_run_are_refused(tmp_path, capsys):
    # every Stage 3 run renumbers the clusters biggest-first, so sizes are what tie a label to its cluster
    labels = [[k, RUN[k][0] + (1 if k == 2 else 0), *LABELS[k]] for k in RUN]
    assert main(_inputs(tmp_path, labels=labels)) == 1
    assert not (tmp_path / "index.html").exists()
    assert "cluster 2 has 3 in this run" in capsys.readouterr().err


def test_every_label_problem_is_reported_at_once(tmp_path, capsys):
    labels = [
        [0, 5, "x" * 40, "Pricing & payments", ""],
        [1, 4, "Form template", "Not a theme", ""],
        [2, 3, "Replies", "Not a question", "9"],
        [7, 1, "Extra", "Not a question", ""],
    ]
    assert main(_inputs(tmp_path, labels=labels)) == 1
    err = capsys.readouterr().err
    assert "over 32" in err
    assert "unknown theme 'Not a theme'" in err
    assert "faq '9' isn't in the FAQ list" in err
    assert "an FAQ can't have a noise theme ('Not a question')" in err
    assert "cluster 3: no label" in err
    assert "cluster 7: not in this run" in err


def test_every_faq_problem_is_reported_at_once(tmp_path, capsys):
    # a topic is a map label, so it has the label's length cap
    faqs = [["1", "", "Is there a travel fee?"], ["1", "x" * 40, "Call 626-555-0100"]]
    assert main(_inputs(tmp_path, faqs=faqs)) == 1
    assert not (tmp_path / "index.html").exists()
    err = capsys.readouterr().err
    assert "faqs line 2: no topic" in err
    assert "faq '1' listed twice" in err
    assert "the topic is 40 characters, over 32" in err
    assert "the question looks like it holds contact details" in err


@pytest.mark.parametrize("label", ["Call 626-555-0100", "Ask jo@example.com", "See www.example.com"])
def test_a_label_with_contact_details_is_refused(tmp_path, capsys, label):
    labels = [[k, RUN[k][0], label if k == 0 else LABELS[k][0], LABELS[k][1], ""] for k in RUN]
    assert main(_inputs(tmp_path, labels=labels)) == 1
    assert "contact details" in capsys.readouterr().err


def test_triage_from_another_run_is_refused(tmp_path, capsys):
    sizes = {k: n for k, (n, _, _) in RUN.items()} | {0: 6}
    assert main(_inputs(tmp_path, triage_sizes=sizes)) == 1
    assert "rerun triage.py" in capsys.readouterr().err
