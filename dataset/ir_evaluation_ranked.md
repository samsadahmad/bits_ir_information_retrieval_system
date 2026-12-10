# Evaluating ranked retrieval

Ranked results are evaluated at cut-offs. **Precision at k** is the fraction of relevant documents among the top k results, which matches how users look only at the first page. A precision-recall curve plots precision at each recall level, and interpolated precision takes the maximum precision at any higher recall.

**Mean average precision (MAP)** averages, over queries, the precision measured each time a relevant document is retrieved. **Mean reciprocal rank (MRR)** uses only the rank of the first relevant result and suits question answering. **NDCG** supports graded relevance: it discounts the gain of each result by the logarithm of its rank and normalizes by the best possible ordering.
