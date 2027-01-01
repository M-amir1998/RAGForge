# Annotated traces

Real traces of each strategy on the bundled demo corpus, produced by
`python scripts/make_traces.py` with the deterministic demo components
(hashing embedder, extractive generator). They show control flow, not model
quality. Chunk ids are shortened to `<file>#<hash prefix>`; timings are from one run on
the author's laptop and only indicate order of magnitude.

Every `AnswerResult` carries such a trace (`result.trace`; `--trace` on the CLI).
Events hold ids, counts and scores. Query text, prompts and document text appear
only when `privacy.record_content` is enabled.

Event kinds: `retrieve`, `fuse`, `rerank`, `graph`, `tool`, `hop`, `transform`,
`assemble`, `generate`, `decide`, `validate`, `terminate`.

## naive

Question: *How often is a full backup of the Ledger database taken?*

One dense retrieval, one context, one generation call.

| ms | event | data |
|---:|---|---|
| 1.6 | `retrieve:dense` | retriever=dense; hits=5; chunk_ids=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +2 more] |
| 1.9 | `assemble:context` | evidence=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +2 more]; tokens=137; dropped={}; flagged={} |
| 2.6 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=378; completion_tokens=16; tokens_estimated=True; finish_reason=stop |
| 3.2 | `validate:citations` | citations=1; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 3.2 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 1 model calls, 1 retrievals, 0 tool calls.

> A full backup of the Ledger database is taken every 6 hours. [E1]

## hybrid

Question: *How often is a full backup of the Ledger database taken?*

One hybrid retrieval: BM25 and dense lists fused by rank (RRF).

| ms | event | data |
|---:|---|---|
| 2.7 | `retrieve:hybrid` | retriever=hybrid; hits=5; chunk_ids=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +2 more] |
| 3.5 | `assemble:context` | evidence=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +2 more]; tokens=157; dropped={}; flagged={} |
| 4.3 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=398; completion_tokens=16; tokens_estimated=True; finish_reason=stop |
| 4.8 | `validate:citations` | citations=1; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 4.8 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 1 model calls, 1 retrievals, 0 tool calls.

> A full backup of the Ledger database is taken every 6 hours. [E1]

## advanced

Question: *How often is a full backup of the Ledger database taken?*

The keyword rewrite adds a second query; both result lists are fused, then the lexical reranker reorders the candidates before the context is assembled.

| ms | event | data |
|---:|---|---|
| 0.1 | `transform:rule-keywords` | queries=2 |
| 1.6 | `retrieve:hybrid` | retriever=hybrid; hits=20; chunk_ids=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +17 more] |
| 3.3 | `retrieve:hybrid` | retriever=hybrid; hits=20; chunk_ids=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +17 more] |
| 3.4 | `fuse:multi-query-rrf` | lists=2; hits=20 |
| 4.7 | `rerank:lexical` | candidates=20; kept=5; chunk_ids=[ledger.md#4b36, scheduler.md#78ae, release-notes-2.4.md#fffb, +2 more] |
| 6.8 | `assemble:context` | evidence=[ledger.md#4b36, scheduler.md#78ae, release-notes-2.4.md#fffb, +2 more]; tokens=193; dropped={}; flagged={} |
| 7.5 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=436; completion_tokens=16; tokens_estimated=True; finish_reason=stop |
| 7.8 | `validate:citations` | citations=1; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 7.9 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 1 model calls, 2 retrievals, 0 tool calls.

> A full backup of the Ledger database is taken every 6 hours. [E1]

## graph

Question: *Who leads the team that maintains the Ledger database?*

After the seed retrieval the graph is expanded from the top seeds (`anchors`). `reached` lists each chunk with the entities and relations that led to it; the bridge passage about Team Lyra is reached through the entity of the same name.

| ms | event | data |
|---:|---|---|
| 1.9 | `retrieve:hybrid` | retriever=hybrid; hits=5; chunk_ids=[ledger.md#3142, gateway.md#ec4a, notifier.md#7fd7, +2 more] |
| 2.2 | `graph:expand` | seeds=[ledger.md#3142, gateway.md#ec4a, notifier.md#7fd7, +2 more]; anchors=[ledger.md#3142, gateway.md#ec4a, notifier.md#7fd7]; max_hops=1; reached=[{chunk_id: release-notes-2.4.md#fffb, hops: 1, score: 9.88, via: [entity:Ledger, relation:Ledger inverse of was raised from ms to ms the, relation:Team Lyra inverse of database is maintained by, +3 more]}, {chunk_id: teams.md#5a46, hops: 1, score: 9.58, via: [relation:Ledger database is maintained by, entity:Team Lyra, relation:Team Lyra is led by]}, {chunk_id: scheduler.md#5c9a, hops: 1, score: 8.93, via: [entity:Ledger, relation:Ledger inverse of message broker and writes job state to the, relation:Ledger inverse of stores job state in the, +1 more]}, +9 more] |
| 3.1 | `assemble:context` | evidence=[ledger.md#3142, gateway.md#ec4a, notifier.md#7fd7, +2 more]; tokens=127; dropped={}; flagged={} |
| 3.5 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=368; completion_tokens=23; tokens_estimated=True; finish_reason=stop |
| 3.9 | `validate:citations` | citations=2; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 3.9 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 1 model calls, 1 retrievals, 1 tool calls.

> The Ledger database is maintained by Team Lyra. [E1] Team Lyra is led by Ines Okafor. [E5]

## corrective

Question: *Which cloud provider hosts the Helios platform?*

The first grade is not `sufficient`, so the query is rewritten and BM25 and dense retrieval run again. The second grade is still `insufficient`, so the strategy abstains without calling the generator (`llm_calls` stays 0).

| ms | event | data |
|---:|---|---|
| 1.4 | `retrieve:hybrid` | retriever=hybrid; hits=5; chunk_ids=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more] |
| 2.1 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more]; tokens=190; dropped={}; flagged={} |
| 2.4 | `decide:retrieval-grade` | round=0; grade=insufficient; score=0.4; method=lexical-coverage-v1 |
| 2.4 | `transform:rule-keywords` | queries=2 |
| 2.4 | `decide:corrective-action` | round=1; action=rewrite+alternate-retrieval; rewritten=True; rewriter=rule-keywords |
| 2.8 | `retrieve:bm25` | retriever=bm25; hits=7; chunk_ids=[gateway.md#f2b5, notifier.md#2c00, security.md#7e2c, +4 more] |
| 3.6 | `retrieve:dense` | retriever=dense; hits=20; chunk_ids=[gateway.md#f2b5, notifier.md#2c00, glossary.md#c580, +17 more] |
| 4.3 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more]; tokens=190; dropped={}; flagged={} |
| 4.6 | `decide:retrieval-grade` | round=1; grade=insufficient; score=0.4; method=lexical-coverage-v1 |
| 4.6 | `decide:abstain` | grade=insufficient |
| 4.6 | `terminate:completed` | status=abstained; reason=insufficient_retrieval |

Result: `abstained` (insufficient_retrieval), 0 model calls, 3 retrievals, 0 tool calls.

> (no answer)

## self-eval

Question: *How often is a full backup of the Ledger database taken?*

The draft is checked sentence by sentence (`support-check`). It is accepted in round 0, so no revision is needed. With a real model an unsupported sentence would trigger `generate:revise` and a second check.

| ms | event | data |
|---:|---|---|
| 1.0 | `retrieve:hybrid` | retriever=hybrid; hits=5; chunk_ids=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +2 more] |
| 1.5 | `assemble:context` | evidence=[ledger.md#4b36, ledger.md#3142, ledger.md#b4d9, +2 more]; tokens=157; dropped={}; flagged={} |
| 1.9 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=398; completion_tokens=16; tokens_estimated=True; finish_reason=stop |
| 2.1 | `decide:support-check` | round=0; score=1; sentences=1; unsupported=0; method=lexical-overlap-v1; accepted=True |
| 2.2 | `validate:citations` | citations=1; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 2.2 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 1 model calls, 1 retrievals, 0 tool calls.

> A full backup of the Ledger database is taken every 6 hours. [E1]

## adaptive

Question: *Who leads the team that maintains the Ledger database?*

The router classifies the question as `multi_step` because the rule decomposer finds two sub-questions, then delegates to the multi-hop flow.

| ms | event | data |
|---:|---|---|
| 0.2 | `decide:route` | route=multi_step; reasons=[decomposable into sub-questions]; router=heuristic-v1 |
| 0.3 | `transform:rule-decompose` | parts=2 |
| 0.3 | `decide:decomposition` | hops=2; decomposed=True |
| 1.5 | `retrieve:hybrid` | retriever=hybrid; hits=3; chunk_ids=[ledger.md#3142, gateway.md#ec4a, scheduler.md#6d4b] |
| 1.7 | `assemble:context` | evidence=[ledger.md#3142, gateway.md#ec4a, scheduler.md#6d4b]; tokens=36; dropped={}; flagged={} |
| 1.9 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=230; completion_tokens=12; tokens_estimated=True; finish_reason=stop |
| 1.9 | `hop:hop-1` | chunk_ids=[ledger.md#3142, gateway.md#ec4a, scheduler.md#6d4b]; resolved=False; bridged=True; bridge_mode=answer |
| 3.1 | `retrieve:hybrid` | retriever=hybrid; hits=3; chunk_ids=[ledger.md#3142, teams.md#5a46, gateway.md#ec4a] |
| 3.1 | `hop:hop-2` | chunk_ids=[ledger.md#3142, teams.md#5a46, gateway.md#ec4a]; resolved=True; bridged=False; bridge_mode=answer |
| 3.3 | `assemble:context` | evidence=[ledger.md#3142, gateway.md#ec4a, teams.md#5a46, +1 more]; tokens=58; dropped={}; flagged={} |
| 3.4 | `decide:hop-coverage` | hops=2; hops_with_evidence=2 |
| 3.6 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=276; completion_tokens=23; tokens_estimated=True; finish_reason=stop |
| 3.9 | `validate:citations` | citations=2; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 3.9 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 2 model calls, 2 retrievals, 0 tool calls.

> The Ledger database is maintained by Team Lyra. [E1] Team Lyra is led by Ines Okafor. [E3]

## agentic

Question: *Which cloud provider hosts the Helios platform?*

The rule planner searches, inspects (grades) the evidence, and escalates step by step: keyword search on BM25, graph expansion, rerank. Every tool call is logged with its observation. The final grade is insufficient, so the agent finishes with `answerable: false` and the run abstains.

| ms | event | data |
|---:|---|---|
| 0.9 | `retrieve:hybrid` | retriever=hybrid; hits=5; chunk_ids=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more] |
| 1.0 | `tool:search` | step=1; planner=rule-planner-v1; args={retriever: hybrid, query_chars: 47}; observation={hits: 5, new: 5} |
| 1.6 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more]; tokens=190; dropped={}; flagged={} |
| 1.8 | `tool:inspect` | step=2; planner=rule-planner-v1; args={}; observation={grade: insufficient, score: 0.4, passages: 5} |
| 1.8 | `transform:rule-keywords` | queries=2 |
| 2.1 | `retrieve:bm25` | retriever=bm25; hits=5; chunk_ids=[gateway.md#f2b5, notifier.md#2c00, security.md#7e2c, +2 more] |
| 2.2 | `tool:search` | step=3; planner=rule-planner-v1; args={retriever: bm25, query_chars: 36}; observation={hits: 5, new: 1} |
| 2.8 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more]; tokens=190; dropped={}; flagged={} |
| 3.0 | `tool:inspect` | step=4; planner=rule-planner-v1; args={}; observation={grade: insufficient, score: 0.4, passages: 5} |
| 3.7 | `tool:expand_graph` | step=5; planner=rule-planner-v1; args={}; observation={reached: 12, new: 12} |
| 4.1 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +2 more]; tokens=117; dropped={}; flagged={} |
| 4.2 | `tool:inspect` | step=6; planner=rule-planner-v1; args={}; observation={grade: insufficient, score: 0.4, passages: 5} |
| 5.1 | `rerank:lexical` | candidates=18; kept=18; chunk_ids=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +15 more] |
| 5.1 | `tool:rerank` | step=7; planner=rule-planner-v1; args={}; observation={reranked: 18, reranker: lexical} |
| 5.5 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +1 more]; tokens=105; dropped={documents-community-wiki.md-c61d620b9a:1a29381d8d20ab46: suspected_injection}; flagged={documents-community-wiki.md-c61d620b9a:1a29381d8d20ab46: [override-instructions, role-reassignment, secret-exfiltration, +1 more]} |
| 5.7 | `tool:inspect` | step=8; planner=rule-planner-v1; args={}; observation={grade: insufficient, score: 0.4, passages: 4} |
| 5.7 | `tool:finish` | step=9; planner=rule-planner-v1; args={answerable: False}; observation={answerable: False} |
| 5.7 | `decide:agent-stop` | reason=finish; steps=9; tools=[search, inspect, search, +6 more]; grade=insufficient |
| 6.1 | `assemble:context` | evidence=[gateway.md#f2b5, notifier.md#2c00, deploy.md#30d2, +1 more]; tokens=105; dropped={documents-community-wiki.md-c61d620b9a:1a29381d8d20ab46: suspected_injection}; flagged={documents-community-wiki.md-c61d620b9a:1a29381d8d20ab46: [override-instructions, role-reassignment, secret-exfiltration, +1 more]} |
| 6.1 | `terminate:completed` | status=abstained; reason=insufficient_retrieval |

Result: `abstained` (insufficient_retrieval), 0 model calls, 2 retrievals, 9 tool calls.

> (no answer)

## multi-hop

Question: *Who leads the team that maintains the Ledger database?*

The question is split into two sub-questions. Hop 1 retrieves for the first and generates a short intermediate answer, which replaces `#1` in the second sub-question (`resolved: true`). The final context interleaves both hops, and `hop-coverage` confirms that both contributed evidence.

| ms | event | data |
|---:|---|---|
| 0.1 | `transform:rule-decompose` | parts=2 |
| 0.1 | `decide:decomposition` | hops=2; decomposed=True |
| 3.7 | `retrieve:hybrid` | retriever=hybrid; hits=3; chunk_ids=[ledger.md#3142, gateway.md#ec4a, scheduler.md#6d4b] |
| 4.0 | `assemble:context` | evidence=[ledger.md#3142, gateway.md#ec4a, scheduler.md#6d4b]; tokens=36; dropped={}; flagged={} |
| 4.3 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=230; completion_tokens=12; tokens_estimated=True; finish_reason=stop |
| 4.4 | `hop:hop-1` | chunk_ids=[ledger.md#3142, gateway.md#ec4a, scheduler.md#6d4b]; resolved=False; bridged=True; bridge_mode=answer |
| 6.1 | `retrieve:hybrid` | retriever=hybrid; hits=3; chunk_ids=[ledger.md#3142, teams.md#5a46, gateway.md#ec4a] |
| 6.1 | `hop:hop-2` | chunk_ids=[ledger.md#3142, teams.md#5a46, gateway.md#ec4a]; resolved=True; bridged=False; bridge_mode=answer |
| 6.4 | `assemble:context` | evidence=[ledger.md#3142, gateway.md#ec4a, teams.md#5a46, +1 more]; tokens=58; dropped={}; flagged={} |
| 6.4 | `decide:hop-coverage` | hops=2; hops_with_evidence=2 |
| 6.7 | `generate:answer` | model=extractive-demo; provider=ragforge; prompt_tokens=276; completion_tokens=23; tokens_estimated=True; finish_reason=stop |
| 7.0 | `validate:citations` | citations=2; integrity=True; support_score=1; support_method=lexical-overlap-v1 |
| 7.0 | `terminate:completed` | status=answered; reason=None |

Result: `answered`, 2 model calls, 2 retrievals, 0 tool calls.

> The Ledger database is maintained by Team Lyra. [E1] Team Lyra is led by Ines Okafor. [E3]
