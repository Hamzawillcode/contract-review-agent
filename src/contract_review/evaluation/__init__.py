"""Phase 1.2: retrieval evaluation on CUAD.

    cuad_labels  parse CUAD's SQuAD-style annotations (questions, answer spans, offsets)
    splits       contract-level train / dev / test split (official CUAD test set + seeded dev)
    relevance    the chunk relevance rule: which chunks overlap an expert answer span
    dataset      build the evaluation dataset: queries (retriever input) and ground truth (scorer input)
    metrics      Recall@K, Hit@K, MRR, nDCG@K, Precision@K and cluster-bootstrap confidence intervals
    runner       run the four retrieval configurations over the queries (never sees ground truth)
    scoring      score a run against ground truth and summarise it
    experiment   experiment config files, run directories and reproducibility metadata

Ground-truth isolation is structural: the runner only ever receives EvalQuery objects,
which have no answer fields, and the ground truth is stored in a separate file that only
the scorer reads.
"""
