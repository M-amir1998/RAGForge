# Licences of datasets and models used in benchmarks

RAGForge itself is MIT licensed. It bundles no third-party dataset and no
model weights. The items below are downloaded by the user with an explicit
command and stay on the user's machine. Sources were checked on 2027-01-01.

## Datasets

| Dataset | What is downloaded | Licence (as stated by the source) | Committed to this repository |
|---|---|---|---|
| SciFact (BEIR packaging) | `scifact.zip`, 2.8 MB, from the BEIR file server; MD5 `5f7d1de60b170fc8027bb7898e2efca1` as published in the BEIR README | Claims and annotations: CC BY 4.0. Abstracts (from S2ORC): ODC-By 1.0. Both per `LICENSE.md` of `allenai/scifact`. BEIR states that it does not own the datasets it packages. | Query ids, document ids, relevance grades and metrics only. No abstract or claim text. |
| HotpotQA, distractor development set | `distractor/validation-00000-of-00001.parquet`, 27.5 MB, from the authors' Hugging Face repository `hotpotqa/hotpot_qa` at revision `1908d6afbbead072334abe2965f91bd2709910ab`; SHA-256 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` | CC BY-SA 4.0 (project page and dataset card) | Question ids, reference answers of the sampled questions, model answers and metrics. No Wikipedia paragraphs. |
| Demo fixture | bundled | MIT, written for this project | yes |

Notes:

- The BEIR paper and the Hugging Face card for `BeIR/scifact` list other
  licence tags (CC BY-NC 2.0 and CC BY-SA 4.0 respectively). The table above
  follows the licence file of the original dataset repository. Check the
  terms yourself before any use beyond research evaluation.
- The download host named on the HotpotQA project page
  (`curtis.ml.cmu.edu`) did not resolve on 2027-01-01, which is why the
  Hugging Face copy is pinned instead.
- Reference answers from HotpotQA that appear in committed result files are
  redistributed under CC BY-SA 4.0 with attribution to Yang et al. (2018).

## Model checkpoints

| Checkpoint | Revision used | Licence | Role |
|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0 | 384-dimensional sentence embeddings; input truncated at 256 word pieces |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 | cross-encoder reranker, trained on MS MARCO passage ranking |

Language models used for answer generation are never downloaded by RAGForge.
Which model produced a set of answers is recorded in each run's manifest.
