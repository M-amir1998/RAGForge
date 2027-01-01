# Benchmark comparison

| Run | Dataset | System | Queries | contains | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| hotpotqa-strategies-20270101 | hotpotqa-distractor | naive | 20 | 0.350 | 21.9 | 33.1 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | hybrid | 20 | 0.400 | 24.4 | 40.0 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | advanced | 20 | 0.450 | 64.0 | 82.2 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | graph | 20 | 0.500 | 26.8 | 42.9 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | corrective | 20 | 0.350 | 43.1 | 64.7 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | self-eval | 20 | 0.400 | 28.6 | 45.2 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | adaptive | 20 | 0.600 | 36.3 | 68.3 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | agentic | 20 | 0.500 | 23.3 | 31.8 |
| hotpotqa-strategies-20270101 | hotpotqa-distractor | multi-hop | 20 | 0.700 | 36.7 | 61.5 |
| hotpotqa-hybrid-sonnet-20270101 | hotpotqa-distractor | hybrid | 20 | 0.450 | 19.8 | 26.1 |

## Paired difference on contains: `hotpotqa-hybrid-sonnet-20270101` minus `hotpotqa-strategies-20270101`

| System | Paired queries | Mean difference | 95% bootstrap interval |
|---|---|---|---|
| hybrid | 20 | 0.050 | [0.000, 0.150] |
