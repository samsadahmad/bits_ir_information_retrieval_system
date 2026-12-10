# BITS Information Retrieval — Assignment 1

## Deliverables

- `app.py` — Streamlit front end for ingestion, preprocessing, indexing, phrase queries, tolerant retrieval, and the dictionary experiment.
- `dictionary_search.py` — BST and B-tree dictionaries and in-memory benchmark.
- `tolerant_retrieval.py` — k-gram index, wildcard queries, edit-distance and Soundex correction, and the correction experiment.
- `normalization_evaluation.py` and `evaluation_queries.json` — retrieval-quality comparison and its curated relevance judgments.
- `css/styles.css` — BITS color palette and Streamlit layout styling.
- `dataset/` — the 61-document collection in mixed formats (see **Dataset** below).
- `create_dataset.py` — rebuilds `dataset/` from the course lecture-notes PDF and DNN handout (placed in a `source_documents/` folder) plus the IR notes defined in the script. The source files (7.5 MB) are not included to keep the submission under 10 MB; `dataset/` already contains every generated document, and its PDFs were compressed (images downsampled, text unchanged).
- `report.pdf` — the report with all virtual-lab screenshots; `report.md` is its source and `screenshots/` holds the images.
- `assets/bits_logo.png` — BITS branding extracted from the supplied assignment brief.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader wordnet averaged_perceptron_tagger_eng
streamlit run app.py
```

The sidebar lets you select either Stemming or Lemmatization; only one normalization method is applied at a time.

## Dataset

At startup, the app loads every supported file in `dataset/` (61 documents):

| Format | Documents | Content |
|---|---:|---|
| PDF | 15 | Deep Reinforcement Learning lecture notes, one PDF per lecture |
| DOCX | 13 | Deep Neural Networks course handout (3 parts) and 10 information-retrieval notes |
| XLSX | 10 | `ir_glossary.xlsx`, one IR glossary term per row |
| CSV | 5 | `ir_search_toolkits.csv`, one search toolkit per row |
| TXT / MD | 8 | Notes on tolerant retrieval, dictionaries, compression, stop words and evaluation |
| JSON | 10 | `corpus.json`, short notes on search topics |

Each PDF, DOCX, TXT and MD file is one document; each spreadsheet row and JSON entry is a separate document. To regenerate the folder, run `python create_dataset.py` (it replaces the files in `dataset/`).

Each PDF is indexed as one document using its extracted text. Scanned/image-only PDFs need OCR before they can be searched; the app displays a warning when a PDF has no extractable text. JSON, TXT, Markdown, CSV, XLSX, and DOCX files in that folder are also loaded. Document IDs must be unique.

Alternatively, use the sidebar uploader to replace the current collection for the session. All required actions are available from the Streamlit interface; no backend code is needed during a demonstration.

## Demo checklist

1. Enter a query in the centered home-page search box and select a retrieval method in the sidebar.
2. Browse uploaded document contents on **Documents**.
3. Show the document count and collection table on **Overview**.
4. Select a document on **Preprocessing & Index** and show tokenization, lowercasing, hyphen handling, stop-word removal, the selected stemming/lemmatization result, and the inverse index. Run **Compare normalization methods** and **Compare preprocessing settings** to see per-query precision, recall and F1 and macro averages using the supplied judgments for the default collection; choose **Custom judgments** to evaluate an uploaded collection instead.
5. Search a phrase on **Phrase Queries** to compare **Biword** and **Positional** results side by side, inspect their index samples, and see any biword false positives. The default phrase `new york city` and the phrase `inverted index construction` each return one biword false positive. Phrase adjacency is evaluated after preprocessing; turn off stop-word removal to retain stop words.
6. On **Tolerant Retrieval**, try `reinforcment lerning polcy`, `lemmat*` and `fonetic matchng`, inspect the k-gram and Soundex details, and run the tolerant retrieval experiment.
7. Run the **BST vs B-tree** benchmark with one term per line and capture its lookup and retrieval timing table.
8. Use **Inferences** as the discussion slide.

## Reproducibility

The collection combines course lecture notes with short information-retrieval notes. Timings are measured in the Python process, so values vary by machine. The report records an example experiment and its protocol. To rerun that experiment with 10,000 repetitions per measurement:

```bash
python - <<'PY'
import app
from dictionary_search import run_benchmark

queries = ["retrieval", "index", "policy", "phrase", "ranking", "nonexistentterm"]
normalized = [(query, app.process(query)[0]) for query in queries]
print("Documents:", len(app.docs), "Vocabulary:", len(app.inverted))
for row in run_benchmark(app.inverted, app.docs, normalized, repetitions=10000):
    print(row)
PY
```

The command uses the default dataset and preprocessing settings. Standalone import of the Streamlit app may emit bare-mode warnings. Lookup times exclude tree construction; retrieval includes lookup and fetching already-loaded documents, not disk I/O.

For the normalization comparison, keep the default collection, enable stop-word removal, select split hyphens, and run the comparison in **Preprocessing & Index**. The 15 queries, their information needs and relevance judgments are in `evaluation_queries.json`; documents not listed as relevant are treated as non-relevant. For another collection, select **Custom judgments** and provide complete relevance judgments using that collection's document IDs. Lemmatization requires the NLTK resources installed in the setup commands above.

## Running in the BITS Virtual Lab

1. Upload the project zip to JupyterLab (`/workspace`) and open a terminal.
2. Extract and install:

```bash
cd /workspace
python -m zipfile -e bits_ir_information_retrieval_system.zip .
cd bits_ir_information_retrieval_system
pip install -r requirements.txt
python -m nltk.downloader wordnet averaged_perceptron_tagger_eng
```

3. Start the app:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.enableCORS false --server.enableXsrfProtection false
```

4. If the lab does not expose port 8501 (opening `https://<pod-id>-8501.proxy.runpod.net` fails), open a second terminal and create a temporary tunnel:

```bash
cd /workspace
curl -L -o cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
chmod +x cloudflared
./cloudflared tunnel --url http://localhost:8501
```

Open the printed `https://....trycloudflare.com` link. Anyone with the link can open the app while the tunnel runs, so stop it with `Ctrl+C` when finished.

`.streamlit/config.toml` forces the light theme so the app is readable when the browser is in dark mode.

## Uploading a collection

Use the sidebar uploader to select one or more PDF, DOCX, XLSX, CSV, TXT, MD or JSON files. They replace the default collection for the session (remove them to return to it). Each PDF, DOCX, TXT and MD file is one document; each spreadsheet row and JSON entry is a separate document. The supplied relevance judgments apply only to the default collection; use **Custom judgments** for an uploaded one.
