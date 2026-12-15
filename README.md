# faq-mining-pipeline

![CI](https://github.com/AndrewPortfolio/faq-mining-pipeline/actions/workflows/ci.yml/badge.svg?branch=main)

Finds a small business's FAQs in its email archive, redacting PII before anything is embedded.

**25 GB mailbox → 29K emails → 166 clusters → 13 FAQs**

Python · Presidio · spaCy · Ollama (nomic-embed-text) · UMAP · HDBSCAN

[![Cluster map](docs/clusters.png)](https://andrewportfolio.github.io/faq-mining-pipeline/clusters.html)

## Key decisions
- **Fail-closed PII gate:** any email with a leftover phone number, email address, URL or @handle is quarantined
- **Review before redaction:** detections go to a CSV I can check and override before text changes
- **HDBSCAN over K-means:** the FAQ count was unknown, and one-offs can stay unclustered
- **No RAG:** 13 FAQs fit in a prompt

## Limits
- The gate can't catch names
- 31.5% of chunks went unclustered

## Status
Refactor in progress.

Stage-by-stage details: [docs/pipeline.md](docs/pipeline.md)
