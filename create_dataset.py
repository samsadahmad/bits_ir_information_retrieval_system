"""Build the document collection in dataset/.

Run with: python create_dataset.py

The collection mixes file formats (PDF, DOCX, XLSX, CSV, TXT, MD and JSON):

* source_documents/DRL - Lecture Notes - final.pdf is split into one PDF per lecture.
* source_documents/DNN_HANDOUT.docx is split into three Word documents by section.
* Information-retrieval notes defined below are written as DOCX, TXT, MD, XLSX,
  CSV and JSON documents.

Every existing file in dataset/ is replaced.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).parent
SOURCE = ROOT / "source_documents"
DATASET = ROOT / "dataset"

# (first page, last page, file name), 1-based and inclusive. Page 1 is the cover.
DRL_LECTURES = [
    (2, 9, "drl_lecture_01_introduction_to_reinforcement_learning.pdf"),
    (10, 15, "drl_lecture_02_multi_armed_bandits_part1.pdf"),
    (16, 25, "drl_lecture_03_multi_armed_bandits_part2.pdf"),
    (26, 39, "drl_lecture_04_finite_markov_decision_processes.pdf"),
    (40, 53, "drl_lecture_05_dynamic_programming.pdf"),
    (54, 65, "drl_lecture_07_monte_carlo_on_policy.pdf"),
    (66, 78, "drl_lecture_08_monte_carlo_off_policy.pdf"),
    (79, 91, "drl_lecture_09_temporal_difference_learning.pdf"),
    (92, 106, "drl_lecture_10_prediction_with_approximation.pdf"),
    (107, 125, "drl_lecture_11_deep_q_networks.pdf"),
    (126, 141, "drl_lecture_12_policy_gradient_methods.pdf"),
    (142, 153, "drl_lecture_13_ppo_rlhf_dpo.pdf"),
    (154, 166, "drl_lecture_14_model_based_planning_mcts.pdf"),
    (167, 179, "drl_lecture_15_selected_topics_applications.pdf"),
    (180, 190, "drl_lecture_16_course_review.pdf"),
]

WORD_NOTES = {
    "ir_inverted_index_construction.docx": (
        "Inverted Index Construction",
        [
            "Inverted index construction turns a document collection into a dictionary of terms, "
            "each pointing to a postings list of document identifiers. The indexer first parses every "
            "document into a stream of (term, docID) pairs, sorts the pairs by term and then by docID, "
            "and finally merges duplicate entries so that each term appears once with its document "
            "frequency.",
            "When the collection does not fit in memory, blocked sort-based indexing (BSBI) splits the "
            "pairs into blocks, sorts each block in memory, writes it to disk, and merges all blocks at "
            "the end. Single-pass in-memory indexing (SPIMI) avoids a global term-to-termID map by "
            "building a separate dictionary for every block. Distributed indexing applies the same idea "
            "with MapReduce: parsers emit term partitions and inverters build the postings for each "
            "partition.",
            "Dynamic collections need an auxiliary index for new documents and an invalidation bit "
            "vector for deleted documents; the auxiliary index is periodically merged into the main one.",
        ],
    ),
    "ir_tokenization_and_normalization.docx": (
        "Tokenization and Normalization",
        [
            "Tokenization splits a character sequence into tokens, the units that become index terms. "
            "Simple whitespace splitting fails on punctuation, apostrophes (O'Neill, aren't), hyphenated "
            "compounds (state-of-the-art, co-education), numbers, dates, e-mail addresses and URLs. Each "
            "of these needs an explicit policy that is applied identically to documents and queries.",
            "Normalization maps tokens that should match onto one equivalence class. Case folding turns "
            "Retrieval and retrieval into the same term, but it can merge proper nouns with ordinary words "
            "(Windows and windows). Removing accents and diacritics helps users who type without them. "
            "Hyphen handling can split a compound into separate words, join it into one word, or keep "
            "both forms; the choice affects recall for phrase and keyword queries.",
            "Languages without spaces between words, such as Chinese and Japanese, require word "
            "segmentation, while languages such as German create long compounds that benefit from "
            "compound splitting.",
        ],
    ),
    "ir_stemming_algorithms.docx": (
        "Stemming Algorithms",
        [
            "Stemming reduces inflected and derived words to a common stem by chopping suffixes with "
            "heuristic rules. A stemmer maps connected, connecting, connection and connections to the "
            "stem connect, so a query for one form retrieves documents that use the others.",
            "The Porter stemmer applies five phases of suffix rules in sequence. Each rule has a condition "
            "on the measure of the remaining stem, which stops it from removing suffixes from very short "
            "words. Typical rules rewrite sses to ss, ies to i, and remove ational, ement and ing when the "
            "stem is long enough. The Lovins stemmer uses a single pass with a much longer list of "
            "endings, while the Snowball framework provides stemmers for many languages.",
            "Stemmers make two kinds of errors. Overstemming merges unrelated words, for example "
            "university and universe, which lowers precision. Understemming fails to merge related words, "
            "such as absorb and absorption, which lowers recall. Stemming is fast and needs no dictionary, "
            "but the stems are often not real words.",
        ],
    ),
    "ir_lemmatization.docx": (
        "Lemmatization",
        [
            "Lemmatization returns the dictionary form, or lemma, of a word by using a vocabulary and "
            "morphological analysis instead of blind suffix removal. It maps studies and studying to "
            "study, ran and running to run, and the comparative better to good.",
            "A lemmatizer needs to know the part of speech of each word. The token meeting is a noun in "
            "'the meeting was long' but a verb form in 'we are meeting today', and the two have different "
            "lemmas. Systems such as the WordNet lemmatizer therefore depend on a part-of-speech tagger, "
            "and tagging mistakes produce wrong lemmas.",
            "Because every output is a real word, lemmatization is easier to inspect than stemming. It is "
            "slower and depends on the coverage of its dictionary; unknown words, product names and "
            "technical terms are usually returned unchanged. For English retrieval, experiments often show "
            "only small differences between lemmatization and stemming, so the choice should be tested on "
            "the actual collection.",
        ],
    ),
    "ir_boolean_retrieval.docx": (
        "Boolean Retrieval",
        [
            "The Boolean retrieval model treats a query as a logical expression of terms joined by AND, "
            "OR and NOT. A document either matches the expression or it does not, so results are an "
            "unordered set.",
            "AND queries are answered by intersecting postings lists. Because postings are sorted by "
            "document identifier, two lists of lengths x and y can be merged in O(x + y) time by walking "
            "both lists with two pointers. Query optimization processes terms in order of increasing "
            "document frequency so that intermediate results stay small. Skip pointers let the merge jump "
            "over parts of a long list that cannot contain a match.",
            "Professional searchers in law and patents still use Boolean queries because they give precise "
            "control. Ordinary users find them hard to write: AND queries often return too few documents "
            "and OR queries return too many, which motivates ranked retrieval.",
        ],
    ),
    "ir_vector_space_model.docx": (
        "Vector Space Model",
        [
            "In the vector space model each document and query is a vector with one dimension per "
            "vocabulary term. The weight of a term in a document is commonly tf-idf: the term frequency in "
            "the document multiplied by the inverse document frequency, log(N / df), so that terms that "
            "are frequent in a document but rare in the collection receive high weight.",
            "Documents are ranked by the cosine similarity between the query vector and each document "
            "vector. Normalizing by vector length prevents long documents from winning just because they "
            "contain more words. Sublinear term frequency scaling, 1 + log(tf), reduces the effect of "
            "repeated terms.",
            "Efficient scoring uses the inverted index to accumulate scores only for documents that "
            "contain at least one query term, and keeps the top k documents in a heap. Heuristics such as "
            "champion lists and index elimination skip documents that are unlikely to reach the top k.",
        ],
    ),
    "ir_bm25_ranking.docx": (
        "BM25 Ranking Function",
        [
            "BM25, also called Okapi BM25, is a probabilistic ranking function derived from the binary "
            "independence model. For each query term it multiplies an inverse document frequency weight "
            "by a saturating function of term frequency.",
            "The parameter k1 controls term-frequency saturation: after a few occurrences, additional "
            "repetitions add little to the score. The parameter b controls document-length normalization; "
            "b = 1 fully normalizes by length relative to the average document length and b = 0 ignores "
            "length. Typical values are k1 between 1.2 and 2.0 and b = 0.75.",
            "BM25 is the default ranking function in Lucene, Elasticsearch and Solr and remains a strong "
            "baseline for ranking documents. Variants such as BM25F score fields such as title and body "
            "separately and combine them with field weights.",
        ],
    ),
    "ir_phrase_queries_positional_index.docx": (
        "Phrase Queries and Positional Indexes",
        [
            "Phrase queries such as \"stanford university\" require the words to appear next to each other "
            "in the given order. A plain inverted index cannot answer them because it only records which "
            "documents contain each term.",
            "A biword index treats every pair of consecutive terms as a dictionary entry. A two-word phrase "
            "becomes one lookup. Longer phrases are broken into overlapping biwords that are intersected, "
            "which can return false positives: a document may contain every biword of the phrase at "
            "different places without containing the whole phrase.",
            "A positional index stores, for every term and document, the list of token positions. Phrase "
            "search intersects the documents and then checks that the positions line up, so the second term "
            "occurs at position p + 1, the third at p + 2, and so on. The same structure answers proximity "
            "queries such as 'employment /3 place'. Positional postings are two to four times larger than "
            "plain postings, so search engines often combine both approaches.",
        ],
    ),
    "ir_web_crawling.docx": (
        "Web Crawling",
        [
            "A web crawler discovers and downloads pages for a search engine. Starting from a set of seed "
            "URLs, it fetches each page, parses it, extracts the links and adds new URLs to the URL "
            "frontier.",
            "A crawler must be polite: it obeys robots.txt, limits how often it contacts each host, and "
            "identifies itself. The frontier therefore keeps one queue per host and prioritizes URLs by "
            "importance and expected change frequency. Duplicate and near-duplicate pages are detected with "
            "fingerprints or shingling so that they are not indexed repeatedly.",
            "Large crawlers are distributed across many machines, with URLs assigned to machines by host. "
            "Freshness requires recrawling pages that change often, such as news sites, more frequently than "
            "static pages.",
        ],
    ),
    "ir_query_expansion_feedback.docx": (
        "Query Expansion and Relevance Feedback",
        [
            "Query expansion adds related terms to a query to improve recall when users and authors use "
            "different words for the same concept. Global methods use a thesaurus such as WordNet or term "
            "co-occurrence statistics from the whole collection.",
            "Relevance feedback is a local method. The user marks some results as relevant or non-relevant, "
            "and the Rocchio algorithm moves the query vector toward the centroid of the relevant documents "
            "and away from the non-relevant ones. Pseudo-relevance feedback assumes that the top-ranked "
            "documents are relevant and expands the query automatically, which helps on average but can "
            "cause query drift when the top results are wrong.",
            "Users rarely give explicit feedback, so systems also use implicit signals such as clicks and "
            "dwell time.",
        ],
    ),
}

TEXT_NOTES = {
    "ir_spelling_correction.txt": (
        "Spelling Correction",
        "Spelling correction helps users whose queries contain typing errors. Isolated-term correction "
        "replaces each query word with the closest vocabulary term, usually measured by Levenshtein edit "
        "distance: the minimum number of insertions, deletions and substitutions needed to turn one string "
        "into another. Damerau-Levenshtein distance also counts a transposition of adjacent characters as a "
        "single edit.\n\nComparing a misspelled word with every vocabulary term is slow, so systems first "
        "collect candidates that share character k-grams with the query word, filter them with the Jaccard "
        "coefficient, and compute edit distance only for the remaining candidates. Context-sensitive "
        "correction also considers neighbouring words, so that 'flew form heathrow' becomes 'flew from "
        "heathrow' even though form is a valid word. Search engines often show the correction as a 'Did "
        "you mean' suggestion rather than replacing the query.",
    ),
    "ir_wildcard_queries.txt": (
        "Wildcard Queries",
        "A wildcard query such as mon* or *tion matches every vocabulary term that fits the pattern. A "
        "trailing wildcard is answered with a B-tree or sorted dictionary by finding the range of terms "
        "between mon and moo. A leading wildcard uses a second tree built on reversed terms.\n\nGeneral "
        "patterns such as m*nse need other structures. The permuterm index adds a $ end marker to each term "
        "and stores every rotation, so the query is rotated until the wildcard is at the end. The k-gram "
        "index maps each character k-gram, for example the bigrams $m, mo and on, to the terms that contain "
        "it; the query's k-grams are intersected and a final filter removes terms that do not match the "
        "full pattern.",
    ),
    "ir_phonetic_matching.txt": (
        "Phonetic Matching with Soundex",
        "Phonetic correction finds terms that sound like the query even when they are spelled very "
        "differently, which is useful for names of people and places. The Soundex algorithm keeps the first "
        "letter of a word, maps the remaining consonants to digits so that similar sounds share a digit "
        "(for example b, f, p and v become 1), removes vowels and repeated digits, and pads or truncates the "
        "code to four characters. Robert and Rupert both become R163.\n\nSoundex is simple and fast but "
        "designed for English surnames; it produces many false matches and misses names whose first letters "
        "differ. Metaphone and Double Metaphone use more detailed pronunciation rules.",
    ),
    "ir_dictionary_data_structures.txt": (
        "Dictionary Data Structures",
        "The dictionary of an inverted index stores every vocabulary term together with its document "
        "frequency and a pointer to its postings list. Two structures are common: hash tables and search "
        "trees.\n\nA hash table gives expected constant-time lookup but cannot find terms by prefix, and it "
        "must be rebuilt as the vocabulary grows. A binary search tree keeps terms in sorted order, so it "
        "supports prefix and range queries, but its height depends on insertion order and it becomes "
        "unbalanced unless it is self-balancing. A B-tree stores many keys in each node, so its height is "
        "small; one node can match one disk block, which minimizes disk reads when the dictionary does not "
        "fit in memory. Search engines frequently use B-tree variants for this reason.",
    ),
    "ir_index_compression.txt": (
        "Index Compression",
        "Compression reduces the disk space of an index and lets more of it stay in memory. Heaps' law "
        "estimates vocabulary size as M = k * T^b, and Zipf's law says the i-th most frequent term has "
        "frequency proportional to 1/i, so a few terms have very long postings lists.\n\nPostings lists are "
        "compressed by storing gaps between successive document identifiers instead of the identifiers "
        "themselves; frequent terms have small gaps. Variable byte encoding stores each gap in as few bytes "
        "as possible, using one bit per byte as a continuation flag. Gamma codes are bit-level codes that "
        "store the length of a number in unary followed by its offset in binary. The dictionary can be "
        "compressed by storing all terms as one long string with pointers, and by blocking and front coding "
        "terms that share prefixes.",
    ),
    "ir_stop_words.txt": (
        "Stop Words",
        "Stop words are extremely common words such as the, a, of and to that carry little meaning on their "
        "own. Early systems removed them with a stop list to save space and speed up query processing.\n\n"
        "Removing stop words can harm phrase queries and some information needs: 'to be or not to be', "
        "'the who' and 'flights to London' all lose meaning without them. Negation words such as not must "
        "not be removed blindly. Modern search engines usually keep stop words in the index, rely on "
        "compression to make their long postings lists cheap, and use term weighting such as idf so that "
        "common words contribute little to the ranking score.",
    ),
    "ir_evaluation_unranked.md": (
        "Evaluating Unranked Retrieval",
        "# Evaluating unranked retrieval\n\nEvaluation needs a test collection: a set of documents, a set "
        "of information needs expressed as queries, and relevance judgments that say which documents are "
        "relevant to each need. TREC, CLEF and the Cranfield collection are standard examples.\n\n"
        "For a set of retrieved documents, **precision** is the fraction of retrieved documents that are "
        "relevant and **recall** is the fraction of relevant documents that were retrieved. The two trade "
        "off: retrieving every document gives perfect recall and very low precision. The **F measure** is "
        "the weighted harmonic mean of precision and recall; F1 weights them equally. Accuracy is not "
        "useful because almost every document is non-relevant to a given query.\n\nJudges disagree about "
        "relevance, so agreement is measured with the kappa statistic.",
    ),
    "ir_evaluation_ranked.md": (
        "Evaluating Ranked Retrieval",
        "# Evaluating ranked retrieval\n\nRanked results are evaluated at cut-offs. **Precision at k** is "
        "the fraction of relevant documents among the top k results, which matches how users look only at "
        "the first page. A precision-recall curve plots precision at each recall level, and interpolated "
        "precision takes the maximum precision at any higher recall.\n\n**Mean average precision (MAP)** "
        "averages, over queries, the precision measured each time a relevant document is retrieved. **Mean "
        "reciprocal rank (MRR)** uses only the rank of the first relevant result and suits question "
        "answering. **NDCG** supports graded relevance: it discounts the gain of each result by the "
        "logarithm of its rank and normalizes by the best possible ordering.",
    ),
}

GLOSSARY = [
    ("Posting list", "The sorted list of document identifiers, optionally with positions and term "
     "frequencies, recorded for one term in an inverted index.", "Indexing"),
    ("Document frequency", "The number of documents in the collection that contain a term at least once.",
     "Term weighting"),
    ("Term frequency", "The number of times a term occurs in one document.", "Term weighting"),
    ("Inverse document frequency", "A weight log(N / df) that is high for rare terms and low for terms "
     "found in most documents.", "Term weighting"),
    ("Collection frequency", "The total number of occurrences of a term across all documents in the "
     "collection.", "Collection statistics"),
    ("Zipf's law", "An empirical law stating that the frequency of the i-th most common term is roughly "
     "proportional to 1/i.", "Collection statistics"),
    ("Heaps' law", "An empirical law estimating vocabulary size M as k times the number of tokens T raised "
     "to a power b, with b around 0.5.", "Collection statistics"),
    ("Skip pointer", "A shortcut stored in a postings list that lets an intersection jump over entries that "
     "cannot match.", "Query processing"),
    ("Champion list", "A precomputed list of the documents with the highest weights for a term, used to "
     "speed up top-k retrieval.", "Query processing"),
    ("Tiered index", "An index split into tiers of decreasing importance, where lower tiers are searched "
     "only if the top tiers return too few results.", "Query processing"),
]

TOOLKITS = [
    ("Apache Lucene", "A Java library that provides inverted indexing, analyzers for tokenization and "
     "stemming, and BM25 scoring. Most open-source search servers are built on it."),
    ("Elasticsearch", "A distributed search and analytics engine built on Lucene, accessed through a REST "
     "API with JSON documents, shards and replicas."),
    ("Apache Solr", "A Lucene-based search server with faceting, highlighting, schema configuration and "
     "replication, widely used for enterprise search."),
    ("Terrier", "An academic retrieval platform from the University of Glasgow for running experiments "
     "with many weighting models on TREC-style test collections."),
    ("Pyserini", "A Python toolkit for reproducible retrieval research that wraps Lucene for sparse BM25 "
     "search and Faiss for dense retrieval."),
]

JSON_NOTES = [
    ("J01", "Index Construction Workflow",
     "An inverted index is built from postings. A separate step of index construction sorts the postings "
     "by term before they are merged and written to disk. Monitoring the size of each block helps choose "
     "a block size that fits in memory."),
    ("J02", "Information Needs and Queries",
     "An information need is the topic the user wants to learn about, while the query is what the user "
     "actually types. A document is relevant if it satisfies the information need, not merely because it "
     "contains the query words. Short, ambiguous queries such as 'python' can express several needs."),
    ("J03", "Parsing Documents in Different Formats",
     "Before indexing, documents must be converted to plain text. PDF files need text extraction and may "
     "require OCR when they contain scanned images. Word documents store text in XML inside a zip archive. "
     "Spreadsheets can be indexed row by row, treating each row as a small document."),
    ("J04", "Fields and Zone Indexes",
     "Documents often have fields such as title, author and date, and zones such as abstract and body. A "
     "zone index records which zone each posting comes from, so a query can be restricted to titles. "
     "Weighted zone scoring gives a match in the title more weight than a match in the body."),
    ("J05", "Result Snippets",
     "A search results page shows a short snippet for each document. Static snippets always show the "
     "start of the document, while dynamic snippets select sentences that contain the query terms. Good "
     "snippets let users judge relevance without opening every document."),
    ("J06", "Caching Search Results",
     "Query logs show that a small number of popular queries account for a large share of traffic. "
     "Caching their results and frequently used postings lists reduces response time. The cache must be "
     "invalidated or refreshed when the underlying index is updated."),
    ("J07", "Learning to Rank",
     "Learning to rank uses machine learning to combine many features, such as BM25 scores, PageRank, "
     "click rates and document freshness, into a model for ranking documents. Pointwise methods predict "
     "a relevance score for each document, pairwise methods learn which of two documents should rank "
     "higher, and listwise methods optimize a measure of the whole ranking such as NDCG."),
    ("J08", "Dense Retrieval with Embeddings",
     "Dense retrieval encodes queries and documents as vectors with a neural network and retrieves the "
     "documents whose vectors are closest to the query vector. It can match synonyms that share no words "
     "with the query. Approximate nearest neighbour indexes such as HNSW make the search fast, and hybrid "
     "systems combine dense scores with BM25."),
    ("J09", "Ambiguous Place Names",
     "A user in New York searched for hotel reviews. The engine also returned York City Council pages "
     "from England because both place names share the word York. Geographic disambiguation uses the "
     "user's location and the rest of the query to choose the intended place."),
    ("J10", "Local Search",
     "Local search answers queries such as 'pizza near me' or 'museums in New York City' by combining "
     "text relevance with distance from the user, opening hours and ratings. Business listings are "
     "indexed with their coordinates so that results can be filtered by region."),
]


def text_of_paragraphs(document: Document) -> list[str]:
    return [p.text.strip() for p in document.paragraphs if p.text.strip()]


def table_lines(table) -> list[str]:
    lines = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            value = re.sub(r"\s+", " ", cell.text).strip()
            if value and value not in cells:
                cells.append(value)
        if cells:
            lines.append(" | ".join(cells))
    return lines


def write_docx(path: Path, title: str, paragraphs: list[str]) -> None:
    document = Document()
    document.add_heading(title, level=1)
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    document.save(path)


def split_drl_pdf() -> None:
    reader = PdfReader(SOURCE / "DRL - Lecture Notes - final.pdf")
    for first, last, name in DRL_LECTURES:
        writer = PdfWriter()
        for page_number in range(first - 1, last):
            writer.add_page(reader.pages[page_number])
        writer.compress_identical_objects()
        with open(DATASET / name, "wb") as handle:
            writer.write(handle)


def split_dnn_handout() -> None:
    source = Document(SOURCE / "DNN_HANDOUT.docx")
    paragraphs = text_of_paragraphs(source)
    tables = [table_lines(table) for table in source.tables]
    start_modules = paragraphs.index("Modular Content Structure")
    start_plan = paragraphs.index("Part B: Learning Plan")

    overview = paragraphs[:start_modules] + tables[0] + tables[1] + tables[2] + tables[3] + tables[4]
    write_docx(DATASET / "dnn_handout_part1_course_overview.docx",
               "Deep Neural Networks - Course Overview", overview)

    modules = paragraphs[start_modules:start_plan] + tables[5]
    write_docx(DATASET / "dnn_handout_part2_content_and_sessions.docx",
               "Deep Neural Networks - Modular Content and Session Plan", modules)

    plan = paragraphs[start_plan:] + tables[6] + tables[7]
    write_docx(DATASET / "dnn_handout_part3_labs_and_evaluation.docx",
               "Deep Neural Networks - Labs and Evaluation", plan)


def write_ir_notes() -> None:
    for name, (title, paragraphs) in WORD_NOTES.items():
        write_docx(DATASET / name, title, paragraphs)
    for name, (title, body) in TEXT_NOTES.items():
        text = body if name.endswith(".md") else f"{title}\n\n{body}"
        (DATASET / name).write_text(text + "\n", encoding="utf-8")
    pd.DataFrame(GLOSSARY, columns=["Term", "Definition", "Topic"]).to_excel(
        DATASET / "ir_glossary.xlsx", index=False)
    pd.DataFrame(TOOLKITS, columns=["Toolkit", "Description"]).to_csv(
        DATASET / "ir_search_toolkits.csv", index=False)
    corpus = [{"id": doc_id, "title": title, "text": text} for doc_id, title, text in JSON_NOTES]
    (DATASET / "corpus.json").write_text(json.dumps(corpus, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    missing = [name for name in ("DRL - Lecture Notes - final.pdf", "DNN_HANDOUT.docx")
               if not (SOURCE / name).exists()]
    if missing:
        raise SystemExit(f"Place {', '.join(missing)} in {SOURCE} first; dataset/ was left unchanged.")
    DATASET.mkdir(exist_ok=True)
    for old in DATASET.iterdir():
        if old.is_file():
            old.unlink()
    split_drl_pdf()
    split_dnn_handout()
    write_ir_notes()
    print(f"Wrote {len(list(DATASET.iterdir()))} files to {DATASET}")


if __name__ == "__main__":
    main()
