# Evaluating unranked retrieval

Evaluation needs a test collection: a set of documents, a set of information needs expressed as queries, and relevance judgments that say which documents are relevant to each need. TREC, CLEF and the Cranfield collection are standard examples.

For a set of retrieved documents, **precision** is the fraction of retrieved documents that are relevant and **recall** is the fraction of relevant documents that were retrieved. The two trade off: retrieving every document gives perfect recall and very low precision. The **F measure** is the weighted harmonic mean of precision and recall; F1 weights them equally. Accuracy is not useful because almost every document is non-relevant to a given query.

Judges disagree about relevance, so agreement is measured with the kappa statistic.
