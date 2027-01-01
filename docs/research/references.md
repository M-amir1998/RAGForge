# Research references and implementation gaps

RAGForge implements engineering versions of published ideas. None of the
strategies is a reproduction of a paper's full system, and no result in this
repository should be read as a reproduction of a paper's numbers. This page
lists the primary sources and says, for each, what the implementation does
differently. Bibliographic data was checked against OpenAlex on 2027-01-01.

## Retrieval building blocks

| Topic | Source | In RAGForge |
|---|---|---|
| BM25 | Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", Foundations and Trends in Information Retrieval, 2009. doi:10.1561/1500000019 | `BM25Index`: Okapi BM25 with the non-negative IDF variant used by Lucene, `k1 = 1.2`, `b = 0.75`. Own tokenizer with light suffix stripping, so absolute scores differ from other BM25 implementations. |
| Dense sentence embeddings | Reimers and Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", EMNLP 2019. doi:10.18653/v1/d19-1410 | `SentenceTransformerEmbedder` wraps the library; exact cosine search in NumPy. |
| MiniLM | Wang et al., "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers", NeurIPS 2020. arXiv:2002.10957 | The benchmark checkpoints (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L6-v2`) are MiniLM models fine-tuned by others; they are used unchanged. |
| Reciprocal Rank Fusion | Cormack, Clarke and Buettcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods", SIGIR 2009. doi:10.1145/1571941.1572114 | `rrf_scores`: the formula from the paper with `k = 60`, plus optional per-list weights (weights of 1 reproduce the paper). |
| Maximal Marginal Relevance | Carbonell and Goldstein, "The use of MMR, diversity-based reranking for reordering documents and producing summaries", SIGIR 1998. doi:10.1145/290941.291025 | `MMRReranker`: relevance is the first-stage rank (`1/rank`) and similarity is Jaccard overlap of term sets, instead of the cosine similarities of the paper. No model needed. |
| Query rewriting | Ma et al., "Query Rewriting in Retrieval-Augmented Large Language Models", EMNLP 2023. doi:10.18653/v1/2023.emnlp-main.322 | `LLMQueryExpander` asks the configured generator for rewrites; there is no trained rewriter. `KeywordRewriter` is plain string processing. |

## Strategies

| Strategy | Source | What differs here |
|---|---|---|
| naive, hybrid | Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020. arXiv:2005.11401 | Retrieve-then-generate with a frozen retriever and a prompted generator. The paper trains retriever and generator jointly; nothing is trained here. |
| graph | Edge et al., "From Local to Global: A Graph RAG Approach to Query-Focused Summarization", 2024. arXiv:2404.16130 | **Not an implementation of GraphRAG.** RAGForge builds an entity graph with rule-based extraction and traverses it locally from retrieved seed chunks. There are no LLM-extracted claims, no community detection and no community summaries. See ADR 0005. |
| corrective | Yan et al., "Corrective Retrieval Augmented Generation", 2024. arXiv:2401.15884 | The retrieval evaluator is a lexical coverage signal or the generator itself, not a fine-tuned T5 model. The corrective action is a rewrite plus alternate retrieval over the same corpus, not a web search. "Knowledge refinement" is approximated by keeping the sentences that overlap the question. |
| self-eval | Asai et al., "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", ICLR 2024. arXiv:2310.11511 | **Orchestration inspired by Self-RAG, not Self-RAG.** The paper trains a model to emit reflection tokens that control retrieval and critique. Here an ordinary generator drafts, a separate check (lexical or an extra model call) judges each sentence, and the pipeline revises, prunes or abstains. No reflection-token model is trained or loaded. |
| adaptive | Jeong et al., "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity", NAACL 2024. doi:10.18653/v1/2024.naacl-long.389 | The paper trains a classifier on automatically labelled complexity. Here the router is a small rule set (or a one-word verdict from the generator); its decisions are logged with their reasons. |
| agentic | Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023. arXiv:2210.03629 | The plan-act-observe loop is kept. Actions are validated JSON objects from a closed tool list rather than free text, there is no free-form "thought" channel, and a deterministic rule planner is available as a no-model baseline. |
| multi-hop | Press et al., "Measuring and Narrowing the Compositionality Gap in Language Models" (Self-Ask), Findings of EMNLP 2023. doi:10.18653/v1/2023.findings-emnlp.378; Trivedi et al., "Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions" (IRCoT), ACL 2023. doi:10.18653/v1/2023.acl-long.557 | The question is decomposed up front into a bounded list of sub-questions with `#n` references; each hop retrieves and produces a bridge. Self-Ask and IRCoT interleave free-form reasoning with retrieval step by step, which this plan-first design does not do. |

## Datasets and evaluation

| Item | Source | Use |
|---|---|---|
| BEIR | Thakur et al., "BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models", 2021. arXiv:2104.08663 | File layout and the nDCG@10 convention. |
| SciFact | Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020. doi:10.18653/v1/2020.emnlp-main.609 | Retrieval benchmark (BEIR version: 5,183 abstracts, 300 test claims). |
| HotpotQA | Yang et al., "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering", EMNLP 2018. doi:10.18653/v1/d18-1259 | Multi-hop answer benchmark on a sample of the distractor development set. |
| Answer normalization, EM, F1 | Rajpurkar et al., "SQuAD: 100,000+ Questions for Machine Comprehension of Text", EMNLP 2016. doi:10.18653/v1/d16-1264 | `normalize_answer`, `exact_match`, `token_f1` follow the SQuAD/HotpotQA evaluation scripts. |

Licences of the datasets and model checkpoints are listed in
[licenses.md](licenses.md).
