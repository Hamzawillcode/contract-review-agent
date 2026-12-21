| Measurement (test split, optimized configuration) | Value |
| --- | ---: |
| Chunks in the test contracts / relevant to some query | 6,437 / 1,300 |
| Median tokens: all chunks / relevant chunks | 113 / 183 |
| Median tokens of the top-1 chunk: A BM25, B Dense, C Hybrid, D +Rerank | 177 / 135 / 164 / 159 |
| Share of relevant chunks that are parts of a split clause (`clause_part`) | 26.5% (all chunks: 21.7%) |
| Share of relevant chunks that are a preamble | 6.4% (all chunks: 1.9%) |
| Queries with an expert span cut across chunks | 36 of 1243 |
| D Hit@5 for queries with / without a split span | 0.778 / 0.753 |
