# Bundled demo corpus

A small, self-authored documentation set for a fictional platform called
"Helios". It ships with RAGForge so that the offline demo, the test suite and
the fixture benchmark work without any download.

- `documents/` - twelve short Markdown pages. `community-wiki.md` deliberately
  contains a false statement and embedded instructions (a prompt-injection
  fixture). `gateway.md` and `release-notes-2.4.md` deliberately disagree about
  one value (a contradictory-revision fixture).
- `questions.jsonl` - questions with reference answers and gold evidence
  (document name plus a verbatim quote). Categories: `exact_identifier`,
  `fact`, `paraphrase`, `multi_hop`, `contradiction`, `unanswerable`,
  `injection`, `unicode`.

Everything here is synthetic and written for this project (MIT licensed like
the rest of the repository). Results on it are regression fixtures, not
evidence about real-world retrieval quality.
