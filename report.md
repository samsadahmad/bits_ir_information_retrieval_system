# Information Retrieval — Assignment 1 Report

**Programme:** Work Integrated Learning Programmes Division, BITS Pilani  
**Course:** Information Retrieval (AIMLCZG537/DSECLZG537), S1-26  
**Application:** `app.py` (Streamlit), run with `streamlit run app.py`

## 1. Objective and dataset

This submission implements an end-to-end information retrieval system in Streamlit. All steps (loading and viewing documents, choosing preprocessing and retrieval options, searching, and running every experiment in this report) are performed from the Streamlit front end.

The default collection in `dataset/` contains **61 documents in seven formats**:

| Format | Documents | Content |
|---|---:|---|
| PDF | 15 | Deep Reinforcement Learning lecture notes, one PDF per lecture |
| DOCX | 13 | Deep Neural Networks course handout (3 parts) and 10 information-retrieval notes |
| XLSX | 10 | `ir_glossary.xlsx` — one glossary term per row |
| CSV | 5 | `ir_search_toolkits.csv` — one search toolkit per row |
| TXT | 6 | Notes on spelling correction, wildcards, Soundex, dictionaries, compression, stop words |
| MD | 2 | Notes on evaluating unranked and ranked retrieval |
| JSON | 10 | `corpus.json` — short notes on search topics |

Each PDF, DOCX, TXT and MD file is one document; each spreadsheet row and JSON entry is a separate document. Every document has different text. With the default settings (stop-word removal on, hyphens split, stemming) the collection has **53,450 indexed tokens, 4,210 unique terms and 32,756 distinct biwords**. Document lengths range from 65 to about 38,500 characters, so the collection mixes long lecture notes with short notes and spreadsheet rows. `create_dataset.py` rebuilds the folder from the course lecture-notes PDF and DNN handout (not included in the submission because of the 10 MB limit; the lecture PDFs in `dataset/` were compressed with their text unchanged).

Users can also upload one or more PDF, DOCX, XLSX, CSV, TXT, MD or JSON files at once from the sidebar; the uploaded files replace the default collection for the session (Figure 25).

## 2. Streamlit workflow

| Tab / area | What it shows |
|---|---|
| Sidebar | Upload, stop-word removal, hyphen handling, stemming or lemmatization, retrieval method (ranked AND or phrase query) and phrase index |
| Search box | Query results with score, document type, normalized query and active settings |
| Overview | Document count, number of documents per format, vocabulary size, biword count and the document table |
| Browse Documents | Extracted text of any document |
| Preprocessing & Index | Every preprocessing stage for a selected document, the inverted index, the stemming vs lemmatization evaluation and the preprocessing-settings comparison |
| Phrase Queries | Biword and positional results side by side, false positives, index samples |
| Tolerant Retrieval | Wildcard, spelling and phonetic correction, k-gram and Soundex details, correction experiment |
| BST vs B-tree | Dictionary lookup and retrieval benchmark |
| Inferences | Summary of conclusions |

Loading and indexing are cached, so changing a widget does not re-read the PDFs.

## 3. Text preprocessing

The pipeline, applied identically to documents and queries, is:

1. **Tokenization** — alphanumeric tokens, keeping internal hyphens and apostrophes (`state-of-the-art`, `o'neill`).
2. **Lowercasing** — case folding of every token.
3. **Hyphen handling** — split (`state of the art`) or join (`stateoftheart`), selected in the sidebar.
4. **Stop-word removal** — a 53-word English stop list, which can be switched off.
5. **Stemming or lemmatization** — a suffix-rule stemmer or POS-aware WordNet lemmatization, selected one at a time.
6. **Indexing** — an inverted index (`term → set of document IDs`), a biword index and a positional index (`document → term → positions`).

The **Preprocessing & Index** tab shows the output of each stage for a chosen document and a sample of the inverted index.

### 3.1 Effect of each preprocessing setting

To measure which preprocessing improves retrieval quality, 15 queries were judged against the whole collection (`evaluation_queries.json`). For each query, the documents whose main topic matches the stated intent are relevant; all others are non-relevant. Retrieval uses ranked-AND matching (a document must contain every query term). Precision = relevant retrieved / retrieved, recall = relevant retrieved / relevant, and F1 is their harmonic mean; macro scores average over queries. The table is produced by **Compare preprocessing settings**.

| Stop words | Hyphens | Normalization | Vocabulary | Macro P | Macro R | Macro F1 |
|---|---|---|---:|---:|---:|---:|
| kept | split | none | 5,108 | 0.599 | 0.878 | 0.632 |
| kept | split | stemming | 4,260 | 0.595 | 0.967 | 0.662 |
| kept | split | lemmatization | 4,260 | 0.546 | 0.933 | 0.634 |
| kept | join | none | 5,517 | 0.603 | 0.878 | 0.637 |
| kept | join | stemming | 4,675 | 0.606 | 0.967 | **0.673** |
| kept | join | lemmatization | 4,673 | 0.550 | 0.933 | 0.640 |
| removed | split | none | 5,056 | 0.599 | 0.878 | 0.632 |
| removed | split | stemming | 4,210 | 0.595 | 0.967 | 0.662 |
| removed | split | lemmatization | 4,224 | 0.584 | 0.967 | 0.651 |
| removed | join | none | 5,465 | 0.603 | 0.878 | 0.637 |
| removed | join | stemming | 4,625 | 0.606 | 0.967 | **0.673** |
| removed | join | lemmatization | 4,639 | 0.594 | 0.967 | 0.662 |

**Inferences:**

- **Word normalization helped most.** Stemming raised macro recall from 0.878 to 0.967 in every configuration, because queries such as `phrase queries`, `wildcard queries` and `crawling web pages` then match documents that use `query`, `crawler` or `page`. It also reduced the vocabulary by about 16%.
- **Stop-word removal** reduced the vocabulary by about 50 terms. It did not change stemming results, because none of the 15 queries contains a stop word. It did improve lemmatization (F1 0.634 → 0.651), because the part-of-speech tagger sees cleaner input and fewer words are tagged wrongly.
- **Joining hyphens** was slightly better than splitting (0.673 vs 0.662 with stemming). For example, with split hyphens `top-ranked` in the query-expansion note becomes `top` + `rank`, so that note is wrongly retrieved for `ranking documents`.
- **Lowercasing** is applied in every setting, because without it `Retrieval` and `retrieval` would not match. Precision stays around 0.6 in all settings, because long lecture PDFs contain most common words.

## 4. Stemming vs lemmatization

**Compare normalization methods** gives the per-query results for stemming and lemmatization with the default settings (stop words removed, hyphens split):

| Query | Relevant | Stemming P / R / F1 | Lemmatization P / R / F1 |
|---|---:|---|---|
| ranking documents | 3 | 0.50 / 1.00 / 0.67 | 0.50 / 1.00 / 0.67 |
| phrase queries | 1 | 0.33 / 1.00 / 0.50 | 0.33 / 1.00 / 0.50 |
| spelling correction | 2 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| evaluating retrieval | 2 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| index compression | 1 | 0.50 / 1.00 / 0.67 | 0.50 / 1.00 / 0.67 |
| stemming | 1 | 0.33 / 1.00 / 0.50 | 0.33 / 1.00 / 0.50 |
| lemmatization | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| building indexes | 2 | 1.00 / 0.50 / 0.67 | 1.00 / 0.50 / 0.67 |
| wildcard queries | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| query expansion | 1 | 0.50 / 1.00 / 0.67 | 0.33 / 1.00 / 0.50 |
| crawling web pages | 1 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| monte carlo methods | 2 | 0.22 / 1.00 / 0.36 | 0.22 / 1.00 / 0.36 |
| policy gradient | 2 | 0.22 / 1.00 / 0.36 | 0.22 / 1.00 / 0.36 |
| q learning | 2 | 0.17 / 1.00 / 0.29 | 0.17 / 1.00 / 0.29 |
| deep neural networks course evaluation | 1 | 0.14 / 1.00 / 0.25 | 0.14 / 1.00 / 0.25 |
| **Macro average** | | **0.595 / 0.967 / 0.662** | **0.584 / 0.967 / 0.651** |

**Observations:**

- The stemmer maps `stemming` to `stemm` and `crawling` to `crawl`. The lemmatizer gives real words (`stem`, `crawl`, `page`), which are easier to read.
- The only difference in scores is `query expansion`. There the lemmatizer also retrieved the model-based planning lecture, because of how it lemmatized a word from that PDF.
- Both methods miss J01 for `building indexes`. The query word `building` is tagged as a noun and kept unchanged, while the document uses `built`; the stemmer does not map `built` to `build` either.
- The DRL queries have low precision with both methods, because the course-review and neighbouring lectures mention the same algorithms.

**Conclusion:** stemming is slightly better for this dataset (macro F1 0.662 vs 0.651, and 0.673 vs 0.662 with joined hyphens), and indexing the collection takes about 0.05 s with stemming against about 2.2 s with lemmatization, which needs POS tagging. The collection is mainly technical text where inflectional variants (`query/queries`, `index/indexes/indexing`) matter more than exact dictionary forms. Lemmatization's advantages (real words, `better → good`) rarely affect these queries, while its tagging errors sometimes do. The difference is one query out of 15, so it is small and specific to this collection.

## 5. Phrase queries: biword vs positional index

The **biword index** maps each pair of consecutive normalized terms to the documents containing it. A phrase of n terms is split into n − 1 biwords whose postings are intersected. The **positional index** stores each term's token positions in each document. A phrase matches only if the terms occur at positions p, p + 1, p + 2, … in one document. The Phrase Queries tab shows both representations and the results side by side, and lists documents returned only by the biword index.

| Phrase query | Normalized phrase | Biword result | Positional result | False positives |
|---|---|---|---|---|
| new york city | new york city | J09, J10 | J10 | **J09** |
| inverted index construction | invert index construction | J01, ir_inverted_index_construction.docx | ir_inverted_index_construction.docx | **J01** |
| positional index | positional index | ir_phrase_queries_positional_index.docx | same | none |

**Why the false positives happen:**

- J09 says "A user in **New York** searched … returned **York City** Council pages". It contains both biwords `new york` and `york city`, but at different positions, so the biword index returns it even though "New York City" never appears. J10 ("museums in New York City") contains the real phrase.
- J01 contains `inverted index` in one sentence and `index construction` in another, so the biword index also matches it.

**Inferences:**

- For two-word phrases both indexes give the same result.
- For phrases of three or more words, the biword index can return false positives, because it checks each pair separately.
- The positional index is more accurate: it requires all terms to line up from one start position, so it never returned a false positive.
- The cost is size. The positional index stores every occurrence of every term (53,450 positions), and checking positions is slower than one lookup.
- Both methods work on normalized tokens, so stop-word removal can make words adjacent that were not adjacent in the original text. Turning off stop-word removal avoids this.

## 6. Dictionary search: BST vs B-tree

The term dictionary (4,210 terms with their postings) is stored in two in-memory structures:

- A **binary search tree**, filled in median-first order so it starts balanced. Height: **13**.
- A **B-tree** with minimum degree 8 (up to 15 keys per node), filled in the same order. Height: **4**.

**Lookup** finds the term and its postings. **Retrieval** is lookup plus collecting the matching documents by ID. The benchmark was run from the **BST vs B-tree** tab in the BITS Virtual Lab. Each value is the mean of 1,000 repetitions in milliseconds; tree construction and preprocessing are excluded. The last query tests a missing term.

| Query | Term | Matching docs | BST lookup | B-tree lookup | BST retrieval | B-tree retrieval |
|---|---|---:|---:|---:|---:|---:|
| retrieval | retrieval | 9 | 0.000741 | **0.000508** | 0.001114 | **0.000869** |
| index | index | 20 | 0.000787 | **0.000541** | 0.001328 | **0.001135** |
| policy | policy | 15 | 0.000712 | **0.000519** | 0.001273 | **0.001024** |
| phrase | phrase | 3 | 0.000767 | **0.000425** | 0.000947 | **0.000623** |
| ranking | rank | 9 | 0.000665 | **0.000515** | 0.000965 | **0.000888** |
| nonexistentterm | nonexistentterm | 0 | 0.000736 | **0.000525** | 0.000786 | **0.000645** |
| **Mean** | | | 0.000735 | **0.000506** | 0.001069 | **0.000864** |

**Inferences:**

- The **B-tree was faster for every query**: about 31% faster on average for lookup (0.000506 vs 0.000735 ms) and about 19% faster for retrieval.
- The B-tree visits only 4 nodes instead of up to 13. Inside each node it uses binary search over a sorted list, which runs in C in Python's `bisect` module, so fewer and cheaper steps are needed per lookup.
- Retrieval time grows with the number of matching documents (`index`, 20 documents, is the slowest), so for frequent terms collecting postings matters more than the tree lookup. A missing term (`nonexistentterm`) costs a full lookup but no document fetching.
- The differences are fractions of a microsecond and vary between runs and machines, because both trees fit in memory and the BST was built balanced. The main advantage of a B-tree is fewer disk reads when each node is a disk block, which this in-memory experiment does not measure. A BST built from sorted input would degrade to a list of height 4,210, while a B-tree stays balanced automatically.

The README has the command for a 10,000-repetition run outside the app.

## 7. Tolerant retrieval

The Tolerant Retrieval tab resolves each query word with the first technique that applies:

1. **Wildcard queries** (`lemmat*`, `*ization`, `re*al`). A character bigram index (k = 2, with `$` boundary markers) intersects the k-gram postings of the pattern pieces, then a regular-expression check removes false matches.
2. **Exact match.** A word already in the vocabulary is kept.
3. **No correction for stop words, words of one or two letters, and numbers.** This avoids changing `the` into `them` or `a` into `0`.
4. **Spelling correction (k-gram + edit distance).** The k-gram index proposes candidates with Jaccard coefficient ≥ 0.2, and the closest by Levenshtein edit distance is chosen. The distance limit is 1 edit for words up to 4 letters, 2 up to 8 letters, and 3 for longer words. Ties go to the more frequent word.
5. **Phonetic correction (Soundex)** if no candidate is close enough.

Correction uses the 5,108 surface word forms (before stemming), so `indx` becomes `index` rather than a stem. The corrected words are then preprocessed and searched with ranked AND.

**Example queries:**

| Query | Corrected query | Documents |
|---|---|---:|
| reinforcment lerning polcy | reinforcement learning policy | 14 |
| fonetic matchng | phonetic matching | 1 |
| lemmat* | (lemmatization OR lemmatizer) | 1 |
| re*al compresion | (real OR retrieval OR reveal OR reciprocal OR removal) compression | 0 |
| the indx of a book | the index of a book (stop words left unchanged) | 0 |

**Wildcard matches:** `lemmat*` → 2 terms, `comput*` → 9, `*ization` → 18, `re*al` → 5, `st*m` → 2.

**Correction experiment** (**Run tolerant retrieval experiment**). 32 misspelled words, whose intended words all occur in the collection, were corrected by three methods:

| Method | Correct | Accuracy | Mean words compared | Mean time per word (ms) |
|---|---:|---:|---:|---:|
| Brute-force edit distance | 31/32 | 0.969 | 5,108 | 41.03 |
| K-gram + edit distance | 31/32 | 0.969 | **73** | **1.87** |
| Soundex only | 29/32 | 0.906 | 6 | 0.17 |

Failures: all three methods turned `kwery` into `every` (the intended `query` is 2 edits away, the same as `every`, and Soundex needs the same first letter). Soundex alone also turned `stemmng` into `stems` and `fonetic` into `finds`.

**Inferences:**

- The system tolerates typical typing errors well: 97% of the test misspellings were corrected, including transpositions (`retreival`, `ranknig`), missing letters (`polcy`, `rewrd`) and British spellings (`lemmatisation`).
- The k-gram filter gives the **same accuracy as comparing against the whole vocabulary while checking 70 times fewer words and running about 22 times faster.**
- Soundex is very fast but less accurate on its own, because it ignores vowels and needs the first letter to be right. It is most useful as a fallback for names.
- Wildcard expansion works but can be broad (`re*al` matches unrelated words).
- Correction treats each word on its own, so it cannot use context: `kwery` fails, and a correctly spelled but wrong word is never changed.

## 8. Inference and discussion

- **Which preprocessing technique improved retrieval quality?** Word normalization. Stemming raised macro recall from 0.878 to 0.967 and macro F1 from 0.632 to 0.662, and joined hyphens raised F1 further to 0.673. Lowercasing is required for basic matching. Stop-word removal shrank the index and helped lemmatization, but did not change results for these queries.
- **Was stemming or lemmatization better for this dataset?** Stemming, slightly: macro F1 0.662 vs 0.651 with the same recall, and about 40 times faster indexing. The difference comes from one query.
- **Which phrase query index was more accurate?** The positional index. The biword index returned false positives for three-word phrases (J09 for `new york city`, J01 for `inverted index construction`); the positional index returned only true phrase matches.
- **Which tree structure was faster?** The B-tree: it was faster for all six queries, with about 31% lower mean lookup time (0.000506 vs 0.000735 ms) and about 19% lower retrieval time, and its height is 4 against 13 for the BST.
- **How tolerant was the retrieval model?** It corrected 31 of 32 misspellings, supports wildcard patterns, and does not over-correct stop words or short words. The k-gram filter makes correction about 22 times faster than a full scan without losing accuracy.
- **What are the limitations?**
  - Retrieval is Boolean AND with term-frequency scores, not a full ranking model, so precision on long lecture PDFs is low.
  - Each PDF is one large document.
  - The 15 relevance judgments were made by one person and cover few queries.
  - The suffix stemmer is simpler than Porter.
  - The trees are in memory, so disk effects are not measured.
  - Spelling correction does not use context.
  - Processing is English-only.
- **How can the system be improved?**
  - BM25 or tf-idf cosine ranking.
  - Splitting long PDFs into passages.
  - The Porter or Snowball stemmer.
  - More queries with independent relevance judgments, and ranked measures such as MAP and NDCG.
  - Context-sensitive spelling correction using query logs or bigram probabilities.
  - A disk-backed B-tree.
  - Query expansion or dense embeddings for synonyms.
  - Multilingual tokenization.

## 9. Virtual lab evidence

The application was run in the BITS Virtual Lab (JupyterLab) with `streamlit run app.py`. All screenshots are in the `screenshots/` folder.

### How the application was run in the Virtual Lab

1. **Opened the lab.** The BITS Lab Management Portal opens a JupyterLab workspace (`/workspace`) running on a RunPod container.
2. **Uploaded the project.** The project zip was uploaded with JupyterLab's upload button and extracted in a terminal:
   `python -m zipfile -e bits_ir_information_retrieval_system.zip .`
3. **Installed dependencies.** In the project folder:
   `pip install -r requirements.txt` and `python -m nltk.downloader wordnet averaged_perceptron_tagger_eng` (WordNet and the POS tagger are needed for lemmatization).
4. **Started the app.** `streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false`. Streamlit reported "You can now view your Streamlit app in your browser" (Figure 1).
5. **Opened the app in the browser.** The lab proxy only forwards JupyterLab's own port (8888), so port 8501 could not be opened through the `runpod.net` address. A Cloudflare quick tunnel was started in a second lab terminal, `./cloudflared tunnel --url http://localhost:8501`, which printed a temporary `trycloudflare.com` link to the app running in the lab (Figure 2). All app screenshots use that link; the app itself, its data and all computation remained in the Virtual Lab container.
6. **Ran every task from the front end.** Each tab and experiment was executed in the browser, and the screenshots below were captured. The tunnel was stopped afterwards.

Two small front-end fixes were made while working in the lab (document preview refresh and table display of index samples) and the updated `app.py` was uploaded again; Streamlit reloaded it automatically.

### 9.1 Running the application in the BITS Virtual Lab

**Figure 1.** Streamlit started from a JupyterLab terminal in the Virtual Lab (`streamlit run app.py`).

![Figure 1](screenshots/00_virtual_lab_streamlit_running.jpg)

**Figure 2.** A Cloudflare quick tunnel in a second lab terminal forwards the lab's port 8501 to a browser link, because the lab proxy does not expose that port. The app screenshots below use that link.

![Figure 2](screenshots/00c_virtual_lab_tunnel.jpg)

**Figure 3.** Project files in the Virtual Lab workspace.

![Figure 3](screenshots/00b_lab_project_files.jpg)

### 9.2 Collection and workflow

**Figure 4.** Overview: 61 documents, 4,210 unique terms, 32,756 biwords, 53,450 indexed tokens.

![Figure 4](screenshots/01_overview.jpg)

**Figure 5.** Documents by format: CSV 5, DOCX 13, JSON 10, MD 2, PDF 15, TXT 6, XLSX 10.

![Figure 5](screenshots/01b_overview_formats.jpg)

**Figure 6.** Browse Documents: extracted text of a lecture PDF.

![Figure 6](screenshots/02_browse_pdf.jpg)

**Figure 7.** Search box: ranked-AND results for `policy gradient`.

![Figure 7](screenshots/12_search_results.jpg)

### 9.3 Text preprocessing

**Figure 8.** Effect of each preprocessing stage on one document.

![Figure 8](screenshots/03_preprocessing_pipeline.jpg)

**Figure 9.** Words changed by stemming.

![Figure 9](screenshots/03b_words_changed_by_stemming.jpg)

**Figure 10.** Inverted index entries with document frequency and posting lists.

![Figure 10](screenshots/04_inverted_index.jpg)

### 9.4 Stemming vs lemmatization and preprocessing settings

**Figure 11.** Relevance judgments used for evaluation.

![Figure 11](screenshots/05a_judgments.jpg)

**Figure 12.** Per-query precision, recall and F1 (part 1).

![Figure 12](screenshots/05b_stem_vs_lemma_queries_1.jpg)

**Figure 13.** Per-query precision, recall and F1 (part 2).

![Figure 13](screenshots/05c_stem_vs_lemma_queries_2.jpg)

**Figure 14.** Macro averages: stemming F1 0.662, lemmatization F1 0.651.

![Figure 14](screenshots/05d_stem_vs_lemma_macro.jpg)

**Figure 15.** All 12 preprocessing settings compared.

![Figure 15](screenshots/06_preprocessing_settings.jpg)

### 9.5 Phrase queries

**Figure 16.** `new york city`: biword 2 matches, positional 1, false positive J09.

![Figure 16](screenshots/07_phrase_queries.jpg)

**Figure 17.** Biword and positional index entries explaining the J09 false positive.

![Figure 17](screenshots/07b_phrase_representation.jpg)

**Figure 18.** `inverted index construction`: biword 2 matches, positional 1.

![Figure 18](screenshots/07c_phrase_second_example.jpg)

**Figure 19.** Positions show J01 is a biword false positive.

![Figure 19](screenshots/07d_phrase_second_representation.jpg)

### 9.6 Tolerant retrieval

**Figure 20.** Spelling correction of `reinforcment lerning polcy`.

![Figure 20](screenshots/08_tolerant_query.jpg)

**Figure 21.** Documents retrieved for the corrected query.

![Figure 21](screenshots/08b_tolerant_results.jpg)

**Figure 22.** Correction experiment: results per misspelled word.

![Figure 22](screenshots/10_tolerant_experiment_words.jpg)

**Figure 23.** Correction experiment summary: accuracy, words compared and time.

![Figure 23](screenshots/10b_tolerant_experiment_summary.jpg)

### 9.7 Dictionary search

**Figure 24.** BST vs B-tree lookup and retrieval benchmark.

![Figure 24](screenshots/11_bst_btree.jpg)

### 9.8 Uploading a document collection

**Figure 25.** Four files in different formats (PDF, DOCX, XLSX, TXT) uploaded together from the sidebar replace the default collection: 13 documents, because each of the 10 Excel rows is a separate document.

![Figure 25](screenshots/13_multi_file_upload.jpg)
