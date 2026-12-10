"""BITS Information Retrieval laboratory application.

Run with: streamlit run app.py
"""
from __future__ import annotations

import io
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import streamlit as st

from dictionary_search import run_benchmark
from normalization_evaluation import evaluate_normalizations, evaluate_preprocessing_settings
from tolerant_retrieval import (
    TolerantIndex, WILDCARD_EXAMPLES, edit_distance, kgrams, run_correction_experiment, soundex,
)

try:
    import pandas as pd
except ImportError:  # pragma: no cover - Streamlit deployments install requirements.txt
    pd = None

ROOT = Path(__file__).parent
DEFAULT_DATASET = ROOT / "dataset"
SUPPORTED_DATASET_SUFFIXES = {".json", ".txt", ".md", ".csv", ".xlsx", ".pdf", ".docx"}
STOP_WORDS = set(
    """a an and are as at be by for from in is it of on or that the this to was were
    with into over under their our your its can may more most than these those we they
    has have had do does did not no which what when where how why""".split()
)

def read_document_file(name: str, raw: bytes) -> list[dict]:
    name = name.lower()
    suffix = Path(name).suffix
    if suffix == ".json":
        data = json.loads(raw.decode("utf-8"))
        if isinstance(data, dict):
            data = list(data.values())
        return [
            {"id": str(x.get("id", i + 1)), "title": x.get("title", f"Document {i + 1}"),
             "text": x.get("text", x.get("content", "")), "type": "JSON"}
            for i, x in enumerate(data)
        ]
    if suffix in (".txt", ".md"):
        return [{"id": name, "title": name, "text": raw.decode("utf-8", "ignore"), "type": suffix[1:].upper()}]
    if suffix == ".csv" and pd is not None:
        frame = pd.read_csv(io.BytesIO(raw))
        return [{"id": f"{name}:{i}", "title": str(row.iloc[0]), "text": " ".join(map(str, row.iloc[1:])),
                 "type": "CSV"} for i, (_, row) in enumerate(frame.iterrows())]
    if suffix == ".xlsx" and pd is not None:
        frame = pd.read_excel(io.BytesIO(raw))
        return [{"id": f"{name}:{i}", "title": str(row.iloc[0]), "text": " ".join(map(str, row.iloc[1:])),
                 "type": "XLSX"} for i, (_, row) in enumerate(frame.iterrows())]
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
            return [{"id": name, "title": name, "text": text, "type": "PDF"}]
        except ImportError as exc:
            raise ValueError("PDF support needs pypdf; install requirements.txt.") from exc
    if suffix == ".docx":
        try:
            from docx import Document
            doc = Document(io.BytesIO(raw))
            text = "\n".join(p.text for p in doc.paragraphs)
            return [{"id": name, "title": name, "text": text, "type": "DOCX"}]
        except ImportError as exc:
            raise ValueError("DOCX support needs python-docx; install requirements.txt.") from exc
    raise ValueError(f"Unsupported file type: {name}")


def read_uploaded(uploaded) -> list[dict]:
    return read_document_file(uploaded.name, uploaded.getvalue())


def load_dataset(path: Path) -> list[dict]:
    if not path.is_dir():
        raise ValueError(f"Dataset folder not found: {path}")
    documents = []
    for file_path in sorted(path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_DATASET_SUFFIXES:
            documents.extend(read_document_file(file_path.name, file_path.read_bytes()))
    if not documents:
        raise ValueError(f"No supported documents found in {path}. Add JSON, TXT, MD, CSV, XLSX, PDF, or DOCX files.")
    document_ids = [document["id"] for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("The dataset contains duplicate document IDs. Make each document ID unique.")
    return documents


def dataset_signature(path: Path) -> tuple:
    """Names, sizes and modification times, so the cache refreshes when files change."""
    if not path.is_dir():
        return ()
    return tuple(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(path.iterdir()) if p.is_file()
    )


@st.cache_data(show_spinner="Loading documents...")
def load_dataset_cached(path_text: str, signature: tuple) -> list[dict]:
    return load_dataset(Path(path_text))


@st.cache_data(show_spinner="Reading uploaded file...")
def read_document_file_cached(name: str, raw: bytes) -> list[dict]:
    return read_document_file(name, raw)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", text)


def lowercase_tokens(tokens: Iterable[str]) -> list[str]:
    return [token.lower() for token in tokens]


def handle_hyphens(tokens: Iterable[str], hyphen_mode: str) -> list[str]:
    out = []
    for token in tokens:
        parts = token.replace("-", " ").split() if hyphen_mode == "split" else [token.replace("-", "")]
        out.extend(parts)
    return out


def remove_stop_words(tokens: Iterable[str], remove_stop: bool) -> list[str]:
    return [token for token in tokens if token and (not remove_stop or token not in STOP_WORDS)]


def normalize(tokens: Iterable[str], remove_stop=True, hyphen_mode="split") -> list[str]:
    lowercased = lowercase_tokens(tokens)
    hyphen_handled = handle_hyphens(lowercased, hyphen_mode)
    return remove_stop_words(hyphen_handled, remove_stop)


def stem(token: str) -> str:
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


class LemmatizationSetupError(RuntimeError):
    pass


def lemmatize(tokens: list[str]) -> list[str]:
    if not tokens:
        return []
    try:
        from nltk import pos_tag
        from nltk.corpus import wordnet
        from nltk.stem import WordNetLemmatizer
    except ImportError as exc:
        raise LemmatizationSetupError(
            "Lemmatization needs NLTK in the Python environment running Streamlit. "
            "Activate that environment, then run `python -m pip install -r requirements.txt`."
        ) from exc

    try:
        tagged_tokens = pos_tag(tokens)
        lemmatizer = WordNetLemmatizer()
        pos_map = {
            "J": wordnet.ADJ,
            "V": wordnet.VERB,
            "N": wordnet.NOUN,
            "R": wordnet.ADV,
        }
        return [
            lemmatizer.lemmatize(token, pos_map.get(tag[0], wordnet.NOUN))
            for token, tag in tagged_tokens
        ]
    except LookupError as exc:
        raise LemmatizationSetupError(
            "Lemmatization data is missing. Run "
            "`python -m nltk.downloader wordnet averaged_perceptron_tagger_eng`."
        ) from exc


def process(text: str, remove_stop=True, hyphen_mode="split", method="Stemming") -> list[str]:
    words = normalize(tokenize(text), remove_stop, hyphen_mode)
    if method == "Stemming":
        return [stem(word) for word in words]
    if method == "Lemmatization":
        return lemmatize(words)
    return words


def build_indexes(docs, remove_stop=True, hyphen_mode="split", method="Stemming"):
    terms, positions = {}, {}
    for doc in docs:
        words = process(doc["text"], remove_stop, hyphen_mode, method)
        terms[doc["id"]] = words
        positions[doc["id"]] = defaultdict(list)
        for i, word in enumerate(words):
            positions[doc["id"]][word].append(i)
    inverted = defaultdict(set)
    for doc_id, words in terms.items():
        for term in set(words):
            inverted[term].add(doc_id)
    biword = defaultdict(set)
    for doc_id, words in terms.items():
        for a, b in zip(words, words[1:]):
            biword[f"{a} {b}"].add(doc_id)
    return terms, positions, inverted, biword


@st.cache_data(show_spinner="Building indexes...")
def build_indexes_cached(docs, remove_stop=True, hyphen_mode="split", method="Stemming"):
    return build_indexes(docs, remove_stop, hyphen_mode, method)


def phrase_match(words: list[str], phrase: list[str]) -> bool:
    return any(words[i:i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))


def search_phrase(query, terms, biword, positions, mode):
    phrase = query.split()
    if not phrase:
        return set()
    if mode == "Biword":
        if len(phrase) == 1:
            return set().union(*(set(d for d in positions if phrase[0] in positions[d]) ,))
        candidates = set.intersection(*(biword.get(" ".join(phrase[i:i + 2]), set()) for i in range(len(phrase) - 1)))
        return candidates
    result = set()
    for doc_id, word_positions in positions.items():
        starts = set(word_positions.get(phrase[0], []))
        for offset, term in enumerate(phrase[1:], 1):
            starts &= {p - offset for p in word_positions.get(term, [])}
        if starts:
            result.add(doc_id)
    return result


def tokenize_tolerant_query(query: str, hyphen_mode: str) -> list[str]:
    """Like tokenize, but keeps * so wildcard patterns survive."""
    tokens = re.findall(r"[A-Za-z0-9*]+(?:['-][A-Za-z0-9*]+)*", query)
    return handle_hyphens(lowercase_tokens(tokens), hyphen_mode)


@st.cache_resource(show_spinner="Building k-gram and Soundex indexes...")
def build_tolerant_index(docs, hyphen_mode="split") -> TolerantIndex:
    """Index the surface word forms (before stop-word removal and stemming)."""
    counts = Counter()
    for doc in docs:
        counts.update(handle_hyphens(lowercase_tokens(tokenize(doc["text"])), hyphen_mode))
    return TolerantIndex(counts)


def load_stylesheet(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def render_table(rows: list[dict]) -> None:
    if not rows:
        st.info("No matching rows.")
        return
    headers = list(rows[0])
    header_html = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
    body_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(header, '')))}</td>" for header in headers) + "</tr>"
        for row in rows
    )
    st.markdown(
        f'<table class="ir-table"><thead><tr>{header_html}</tr></thead><tbody>{body_html}</tbody></table>',
        unsafe_allow_html=True,
    )


def render_document_preview(doc: dict, key: str) -> None:
    st.caption(f'{doc["type"]} · Document ID: {doc["id"]}')
    if doc["text"].strip():
        st.text_area("Extracted document text", doc["text"], height=420, disabled=True, key=f"{key}_{doc['id']}")
    else:
        st.info("No text could be extracted from this document.")


st.set_page_config(page_title="BITS IR Lab", page_icon="BITS", layout="wide")
st.markdown(f"<style>{load_stylesheet(ROOT / 'css/styles.css')}</style>", unsafe_allow_html=True)
logo = ROOT / "assets" / "bits_logo.png"
st.markdown('<div class="search-home-spacer"></div>', unsafe_allow_html=True)
_, brand_column, _ = st.columns([1, 2, 1])
with brand_column:
    if logo.exists():
        st.image(str(logo), width=210)
st.markdown('<div class="search-home-title">Information Retrieval</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="search-home-subtitle">Search the document collection</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Collection and options")
    uploaded = st.file_uploader(
        "Upload a document collection (PDF / DOCX / XLSX / CSV / TXT / MD / JSON)",
        type=["json", "txt", "md", "csv", "xlsx", "pdf", "docx"],
        accept_multiple_files=True,
        help="Select one or more files. The uploaded files replace the default collection for this "
             "session; remove them to return to the default collection.",
    )
    upload_status = st.empty()
    st.subheader("Preprocessing")
    remove_stop = st.checkbox(
        "Remove stop words",
        True,
        help="Exclude common words such as 'the' and 'is' from the index and queries.",
    )
    hyphen_mode = st.selectbox(
        "Hyphen handling",
        ["split", "join"],
        format_func=lambda mode: "Split into separate terms" if mode == "split" else "Keep as one term",
        help="Choose whether a hyphenated word becomes multiple terms or stays joined.",
    )
    method = st.radio(
        "Word normalization",
        ["Stemming", "Lemmatization"],
        help="Choose one method: suffix-rule stemming or POS-aware WordNet lemmatization.",
    )
    st.subheader("Retrieval")
    retrieval = st.selectbox(
        "Retrieval method",
        ["Ranked AND", "Phrase query"],
        help="Ranked AND requires every query term. Phrase query requires the terms to occur next to each other in order.",
    )
    phrase_index = st.selectbox(
        "Phrase index",
        ["Positional", "Biword"],
        disabled=retrieval != "Phrase query",
        help="Select which phrase-search index to use when Phrase query is selected.",
    )
    st.caption("Options apply to the search and analysis tools.")

try:
    if uploaded:
        docs = [doc for file in uploaded for doc in read_document_file_cached(file.name, file.getvalue())]
        duplicate_ids = sorted(doc_id for doc_id, count in Counter(d["id"] for d in docs).items() if count > 1)
        if duplicate_ids:
            raise ValueError("Uploaded files contain duplicate document IDs: " + ", ".join(duplicate_ids[:10]))
        if not docs:
            raise ValueError("The uploaded files contain no documents.")
    else:
        docs = load_dataset_cached(str(DEFAULT_DATASET), dataset_signature(DEFAULT_DATASET))
except (ValueError, json.JSONDecodeError) as exc:
    st.error(str(exc))
    st.stop()
if uploaded:
    upload_status.success(f"Uploaded collection: {len(docs)} documents from {len(uploaded)} file(s).")
else:
    upload_status.info(f"Default collection: {len(docs)} documents from the dataset folder.")
pdfs_without_text = [
    doc for doc in docs
    if doc["type"] == "PDF" and not tokenize(doc["text"])
]
try:
    terms, positions, inverted, biword = build_indexes_cached(docs, remove_stop, hyphen_mode, method)
except LemmatizationSetupError as exc:
    st.error(str(exc))
    st.stop()
vocabulary = sorted(inverted)

_, search_column, _ = st.columns([1, 8, 1])
with search_column:
    with st.form("home_search_form"):
        home_query = st.text_input(
            "Search documents",
            placeholder="Type a query and press Search",
            label_visibility="collapsed",
            key="home_search_input",
        )
        _, button_center, _ = st.columns([1, 1, 1])
        with button_center:
            search_submitted = st.form_submit_button("Search", use_container_width=True)
if search_submitted:
    st.session_state["last_search_query"] = home_query.strip()

last_search_query = st.session_state.get("last_search_query", "")
if last_search_query:
    query_terms = process(last_search_query, remove_stop, hyphen_mode, method)
    unique_terms = set(query_terms)
    if retrieval == "Ranked AND":
        matches = (
            set.intersection(*(inverted.get(term, set()) for term in unique_terms))
            if unique_terms else set()
        )
        scores = {
            doc_id: sum(terms[doc_id].count(term) for term in unique_terms)
            for doc_id in matches
        }
    else:
        matches = search_phrase(" ".join(query_terms), terms, biword, positions, phrase_index)
        scores = {doc_id: 1 for doc_id in matches}
    search_results = sorted(
        (doc for doc in docs if doc["id"] in matches),
        key=lambda doc: (-scores[doc["id"]], doc["title"]),
    )
    st.subheader(f"Results for: {last_search_query}")
    st.caption(f"{len(search_results)} matching documents · {retrieval}"
               + (f" · {phrase_index} index" if retrieval == "Phrase query" else ""))
    with st.expander("Search details"):
        st.write("Normalized query:", " ".join(query_terms))
        st.write(
            "Preprocessing:",
            f"stop-word removal {'on' if remove_stop else 'off'}, "
            f"hyphens {hyphen_mode}, {method.lower()}",
        )
    render_table([
        {
            "ID": doc["id"],
            "Title": doc["title"],
            "Score": scores[doc["id"]],
            "Type": doc["type"],
        }
        for doc in search_results
    ])
if pdfs_without_text:
    st.warning(
        f"{len(pdfs_without_text)} PDF(s) have no extractable text. "
        "They may be scanned or image-only; run OCR on them or use text-searchable PDFs."
    )

overview, documents_tab, preprocess_tab, phrase_tab, tolerant_tab, benchmark_tab, report_tab = st.tabs(
    ["Overview", "Browse Documents", "Preprocessing & Index", "Phrase Queries", "Tolerant Retrieval", "BST vs B-tree", "Inferences"])
with overview:
    a, b, c, d = st.columns(4)
    a.metric("Documents", len(docs))
    b.metric("Unique terms", len(vocabulary))
    c.metric("Biwords", len(biword))
    d.metric("Indexed tokens", sum(map(len, terms.values())))
    st.subheader("Document collection")
    render_table([{"ID": d["id"], "Title": d["title"], "Type": d["type"], "Tokens": len(terms[d["id"]])} for d in docs])
    type_counts = Counter(d["type"] for d in docs)
    st.write("**Documents by format:** " + ", ".join(f"{kind} {count}" for kind, count in sorted(type_counts.items())))
    st.info("The default collection is every supported file in the dataset folder: lecture PDFs, Word documents, an Excel glossary, a CSV file, text and Markdown notes, and a JSON file of short notes. Spreadsheet rows and JSON entries are indexed as separate documents. Uploading one or more files in the sidebar replaces the collection for the current session.")
with documents_tab:
    st.subheader("Browse document contents")
    selected_doc = st.selectbox(
        "Choose a document to view",
        docs,
        format_func=lambda d: f'{d["id"]} — {d["title"]}',
    )
    render_document_preview(selected_doc, "document_preview")
with preprocess_tab:
    st.subheader("Visible preprocessing pipeline")
    sample = st.selectbox("Document", docs, format_func=lambda d: f'{d["id"]} — {d["title"]}')
    raw_tokens = tokenize(sample["text"])
    lowercased_tokens = lowercase_tokens(raw_tokens)
    hyphen_handled_tokens = handle_hyphens(lowercased_tokens, hyphen_mode)
    stop_filtered_tokens = remove_stop_words(hyphen_handled_tokens, remove_stop)
    processed = terms[sample["id"]]
    with st.expander("Raw text", expanded=False):
        st.write(sample["text"])
    shown_tokens = st.slider("Tokens to show per stage", 10, 80, 30, step=5)
    stages = [
        ("1. Tokenization", raw_tokens),
        ("2. Lowercasing", lowercased_tokens),
        (f"3. Hyphen handling ({hyphen_mode})", hyphen_handled_tokens),
        (f"4. Stop-word removal ({'on' if remove_stop else 'off'})", stop_filtered_tokens),
        (f"5. {method}", processed),
    ]
    render_table([
        {"Stage": name, "Tokens": len(tokens), "Unique": len(set(tokens)),
         f"First {shown_tokens} tokens": " · ".join(tokens[:shown_tokens])}
        for name, tokens in stages
    ])
    changed = [
        {"Before": before, "After": after}
        for before, after in sorted({
            (word, normalized) for word, normalized in zip(stop_filtered_tokens, processed)
            if word != normalized
        })
    ][:25]
    if changed:
        st.write(f"**Words changed by {method.lower()}** (first 25):")
        render_table(changed)

    st.subheader("Inverse index representation")
    index_filter = st.text_input("Show index entries for terms starting with", "index",
                                 key="index_filter").strip().lower()
    index_terms = [term for term in vocabulary if term.startswith(index_filter)][:40]
    render_table([
        {"Term": term, "Document frequency": len(inverted[term]),
         "Posting list (document IDs)": ", ".join(sorted(inverted[term])[:12])
                                        + (" ..." if len(inverted[term]) > 12 else "")}
        for term in index_terms
    ])
    st.subheader("Stemming vs lemmatization: retrieval quality")
    st.caption(
        "Both methods use the current stop-word and hyphen settings and ranked-AND "
        "matching. The evaluation treats every document not listed as relevant "
        "for a query as non-relevant. Supply complete judgments for the chosen collection."
    )
    judged_label = f"Default collection with supplied judgments ({len(docs)} documents)"
    evaluation_options = ["Custom judgments"]
    if not uploaded and (ROOT / "evaluation_queries.json").is_file():
        evaluation_options.insert(0, judged_label)
    evaluation_scope = st.selectbox("Evaluation judgments", evaluation_options)
    evaluation_docs = docs
    if evaluation_scope == judged_label:
        initial_judgments = (ROOT / "evaluation_queries.json").read_text(encoding="utf-8")
        st.caption(
            "The supplied judgments cover every document in the default collection: for each "
            "query, the listed documents are those whose main topic matches the stated intent."
        )
    else:
        initial_judgments = "[]"
        st.caption(
            "Enter judgments for the current collection as a JSON list. Example: "
            '[{"query": "example", "relevant_ids": ["document-id"]}]. '
            "Every relevant document ID must be listed."
        )
    with st.form("normalization_evaluation"):
        judgment_text = st.text_area(
            "Query relevance judgments (JSON)", initial_judgments, height=240,
            key=f"judgments_{evaluation_scope}",
        )
        compare_submitted = st.form_submit_button("Compare normalization methods")
    if compare_submitted:
        try:
            judgments = json.loads(judgment_text)
            comparison_rows, comparison_summary = evaluate_normalizations(
                evaluation_docs, judgments,
                lambda text, selected_method: process(text, remove_stop, hyphen_mode, selected_method),
            )
        except (json.JSONDecodeError, ValueError, LemmatizationSetupError) as exc:
            st.error(f"Cannot run comparison: {exc}")
        else:
            def format_metrics(rows):
                return [
                    {key: f"{value:.3f}" if isinstance(value, float) else value for key, value in row.items()}
                    for row in rows
                ]

            render_table(format_metrics(comparison_rows))
            st.write("**Macro averages across queries**")
            render_table(format_metrics(comparison_summary))
            stem_f1, lemma_f1 = (summary["Macro F1"] for summary in comparison_summary)
            if abs(stem_f1 - lemma_f1) < 1e-12:
                conclusion = "The methods tie on macro F1 for these judgments."
            else:
                winner = "Stemming" if stem_f1 > lemma_f1 else "Lemmatization"
                conclusion = f"{winner} has the higher macro F1 for these judgments."
            st.write(
                f"{conclusion} This conclusion applies only to the selected documents, "
                "queries, relevance judgments and preprocessing settings."
            )
    st.subheader("Which preprocessing settings improve retrieval quality?")
    st.caption(
        "Runs the supplied judgments under all 12 combinations of stop-word removal (kept / removed), "
        "hyphen handling (split / join) and normalization (none / stemming / lemmatization), with "
        "ranked-AND matching. Lowercasing is applied in every setting. Lemmatization settings take a "
        "few seconds each."
    )
    if st.button("Compare preprocessing settings", disabled=evaluation_scope != judged_label):
        settings = [
            (f"stop words {'removed' if stop else 'kept'}, hyphens {hyphen}, "
             f"{'no normalization' if norm == 'None' else norm.lower()}",
             {"remove_stop": stop, "hyphen_mode": hyphen, "method": norm})
            for stop in (False, True) for hyphen in ("split", "join")
            for norm in ("None", "Stemming", "Lemmatization")
        ]
        try:
            with st.spinner("Indexing the collection under each setting..."):
                setting_rows = evaluate_preprocessing_settings(
                    docs, json.loads((ROOT / "evaluation_queries.json").read_text(encoding="utf-8")),
                    lambda text, **options: process(text, **options), settings,
                )
        except LemmatizationSetupError as exc:
            st.error(f"Cannot run comparison: {exc}")
        else:
            render_table([
                {key: f"{value:.3f}" if isinstance(value, float) else value for key, value in row.items()}
                for row in setting_rows
            ])
            best = max(setting_rows, key=lambda row: row["Macro F1"])
            st.write(f"Highest macro F1: **{best['Setting']}** ({best['Macro F1']:.3f}).")
with phrase_tab:
    st.subheader("Biword and positional phrase search")
    phrase_query = st.text_input("Enter a phrase", "new york city")
    phrase = " ".join(process(phrase_query, remove_stop, hyphen_mode, method))
    biword_result = search_phrase(phrase, terms, biword, positions, "Biword")
    positional_result = search_phrase(phrase, terms, biword, positions, "Positional")
    false_positives = biword_result - positional_result
    st.write(f"Normalized phrase: `{phrase}`")
    st.caption(
        "Both searches use normalized tokens. Stop-word removal can make words adjacent "
        "that were not adjacent in the original text; turn it off to retain stop words. "
        "Stemming or lemmatization and punctuation handling can also change what matches."
    )
    if not phrase:
        st.info("The phrase contains no searchable terms after preprocessing.")
    biword_column, positional_column = st.columns(2)
    with biword_column:
        st.metric("Matches using Biword index", len(biword_result))
        render_table([d for d in docs if d["id"] in biword_result])
    with positional_column:
        st.metric("Matches using Positional index", len(positional_result))
        render_table([d for d in docs if d["id"] in positional_result])
    st.write("Biword false positives for this query:", ", ".join(sorted(false_positives)) or "None")
    with st.expander("Representation and interpretation"):
        phrase_terms = phrase.split()
        st.write("**Biword index entries for this phrase**")
        render_table([
            {"Biword": pair, "Document frequency": len(biword.get(pair, ())),
             "Posting list": ", ".join(sorted(biword.get(pair, set()))) or "(none)"}
            for pair in (" ".join(phrase_terms[i:i + 2]) for i in range(len(phrase_terms) - 1))
        ])
        st.write("**Positional index entries for these terms** (documents returned by either index)")
        render_table([
            {"Document": doc_id,
             **{term: ", ".join(map(str, positions[doc_id].get(term, [])[:10])) or "-"
                for term in phrase_terms},
             "Full phrase found": "yes" if doc_id in positional_result else "no"}
            for doc_id in sorted(biword_result | positional_result)
        ])
        st.warning("Biword indexes can produce false positives for phrases longer than two words because adjacent bigrams may be present in different positions. Positional indexes enforce one consistent start position and are therefore more accurate.")
        st.write(
            'Example from this collection: for the query "new york city", document J09 ("A user in '
            'New York searched ... York City Council pages") contains both biwords "new york" and '
            '"york city" at different positions but not the complete phrase, so the biword index '
            "returns it and the positional index does not. J10 contains the real phrase and is "
            'returned by both. The query "inverted index construction" behaves the same way for J01.'
        )
with tolerant_tab:
    st.subheader("Tolerant retrieval: wildcards, spelling and phonetic correction")
    tolerant_index = build_tolerant_index(docs, hyphen_mode)
    st.caption(
        "Each query word is resolved by the first technique that applies: a wildcard pattern is "
        "expanded with a character bigram (k = 2) index; a known word is kept; stop words, words of "
        "one or two letters and numbers are never corrected; otherwise the k-gram index proposes "
        "candidates (Jaccard ≥ 0.2) and the closest by Levenshtein distance is chosen (at most 1 edit "
        "for words up to 4 letters, 2 up to 8, 3 for longer words; ties go to the more frequent word). "
        "If no candidate is close enough, Soundex is tried. Corrected words are then preprocessed "
        "with the sidebar settings and documents must match every query word."
    )
    st.write("Examples: `retrievel algorihm`, `reinforcment lerning polcy`, `lemmat*`, `re*al`, `fonetic matchng`")
    tolerant_query = st.text_input("Try an imperfect query", "reinforcment lerning polcy")
    resolved = [tolerant_index.correct_token(word, STOP_WORDS)
                for word in tokenize_tolerant_query(tolerant_query, hyphen_mode)]
    render_table([
        {
            **{key: value for key, value in row.items() if key != "Terms"},
            "Resolved to": ", ".join(row["Terms"][:12]) + (" ..." if len(row["Terms"]) > 12 else "")
                           or "(nothing)",
        }
        for row in resolved
    ])
    word_doc_sets = []
    for row in resolved:
        index_terms = {term for word in row["Terms"]
                       for term in process(word, remove_stop, hyphen_mode, method)}
        if index_terms:  # words removed by preprocessing (for example stop words) do not filter
            word_doc_sets.append(set().union(*(inverted.get(term, set()) for term in index_terms)))
    corrected_ids = set.intersection(*word_doc_sets) if word_doc_sets else set()
    st.write("**Corrected query:** " + " ".join(
        row["Terms"][0] if len(row["Terms"]) == 1 else "(" + " OR ".join(row["Terms"][:5])
        + (" ..." if len(row["Terms"]) > 5 else "") + ")"
        for row in resolved if row["Terms"]) + f" · {len(corrected_ids)} matching documents")
    render_table([{"ID": d["id"], "Title": d["title"], "Type": d["type"]}
                  for d in docs if d["id"] in corrected_ids])

    with st.expander("K-gram index and Soundex details"):
        detail_word = st.text_input("Inspect a word", "retrievel", key="kgram_word")
        if detail_word.strip():
            word = detail_word.strip().lower()
            grams = sorted(kgrams(word, tolerant_index.k))
            st.write(f"**Bigrams of `{word}` in the k-gram index**")
            render_table([
                {"Bigram": gram, "Terms containing it": len(tolerant_index.kgram_index.get(gram, ())),
                 "Examples": ", ".join(sorted(tolerant_index.kgram_index.get(gram, set()),
                                              key=lambda t: -tolerant_index.counts[t])[:6])}
                for gram in grams
            ])
            candidates = tolerant_index.kgram_candidates(word)
            st.write(
                f"K-gram candidates with Jaccard ≥ 0.2: {len(candidates)} of "
                f"{len(tolerant_index.vocabulary)} vocabulary words need an edit-distance check."
            )
            closest = sorted(candidates, key=lambda t: (edit_distance(word, t), -tolerant_index.counts[t]))[:10]
            render_table([{"Candidate": t, "Edit distance": edit_distance(word, t),
                           "Soundex": soundex(t), "Frequency": tolerant_index.counts[t]} for t in closest])
            st.write(f"Soundex code of `{word}`: {soundex(word)}; words with the same code:",
                     ", ".join(sorted(tolerant_index.soundex_index.get(soundex(word), ()))[:20]) or "none")
        st.write("Wildcard examples:")
        render_table([
            {"Pattern": pattern, "Matches": len(matches),
             "Most frequent matches": ", ".join(matches[:8])}
            for pattern in WILDCARD_EXAMPLES
            for matches in [tolerant_index.wildcard(pattern)]
        ])

    st.subheader("Experiment: correcting known misspellings")
    st.caption(
        "Runs three correction methods on a fixed list of misspelled words whose intended word "
        "occurs in the collection, and reports accuracy, the number of vocabulary words compared "
        "and the mean time per word."
    )
    if st.button("Run tolerant retrieval experiment"):
        experiment_rows, experiment_summary = run_correction_experiment(tolerant_index)
        render_table(experiment_rows)
        render_table([
            {key: f"{value:.3f}" if isinstance(value, float) else value for key, value in row.items()}
            for row in experiment_summary
        ])
with benchmark_tab:
    st.subheader("Dictionary search experiment")
    st.caption(
        "Enter one single-term query per line. Lookup finds the term and its postings; "
        "retrieval includes lookup and fetching the matching documents from memory. "
        "Times are averages of 1,000 repetitions per query, excluding index construction."
    )
    benchmark_queries = st.text_area(
        "Benchmark queries", "retrieval\nindex\npolicy\nphrase\nranking\nnonexistentterm",
        key="benchmark_queries",
    )
    if st.button("Run dictionary benchmark"):
        query_lines = [line.strip() for line in benchmark_queries.splitlines() if line.strip()]
        normalized = [(query, process(query, remove_stop, hyphen_mode, method)) for query in query_lines]
        invalid = [query for query, words in normalized if len(words) != 1]
        if not query_lines:
            st.error("Enter at least one query.")
        elif invalid:
            st.error("Each query must produce exactly one term after preprocessing: " + ", ".join(invalid))
        else:
            rows = run_benchmark(inverted, docs, [(query, words[0]) for query, words in normalized])
            render_table([
                {key: f"{value:.6f}" if isinstance(value, float) else value for key, value in row.items()}
                for row in rows
            ])
            bst_mean = sum(row["BST lookup (ms)"] for row in rows) / len(rows)
            btree_mean = sum(row["B-tree lookup (ms)"] for row in rows) / len(rows)
            st.write(
                f"Mean lookup over these queries: BST {bst_mean:.6f} ms; "
                f"B-tree {btree_mean:.6f} ms. These in-memory results depend on the "
                "queries, collection and machine; they do not measure disk performance."
            )
    st.write(
        "Both trees store the same term-to-document postings. The BST is built in "
        "median-first order; the B-tree has minimum degree 8."
    )
with report_tab:
    st.subheader("Assignment inferences")
    st.markdown("""
    - **Preprocessing:** word normalization helped most. Stemming raised macro recall from 0.878 to 0.967 on the 15 judged queries; joining hyphens gave the best macro F1 (0.673). Stop-word removal shrank the vocabulary and helped lemmatization but did not change stemming results. Lowercasing is applied in every setting.
    - **Stemming vs lemmatization:** stemming was slightly better (macro F1 0.662 vs 0.651) and much faster to index; the difference comes from one query.
    - **Phrase queries:** the positional index is more accurate. The biword index returns false positives for three-word phrases, such as J09 for "new york city" and J01 for "inverted index construction".
    - **Dictionary trees:** the B-tree (height 4) was slightly faster than the balanced BST (height 13) for most lookups; in-memory differences are fractions of a microsecond.
    - **Tolerant retrieval:** k-gram candidates plus edit distance corrected 31 of 32 test misspellings while comparing about 70 times fewer words than a full scan. Soundex alone corrected 29 of 32. Wildcards use the same k-gram index.
    - **Limitations:** Boolean AND matching instead of a full ranking model, whole PDFs as single documents, a small set of single-assessor judgments, a simple suffix stemmer, in-memory trees and context-free spelling correction.
    - **Improvements:** BM25 ranking, passage-level PDF splitting, Porter/Snowball stemming, more independently judged queries with MAP/NDCG, context-sensitive correction, disk-backed B-trees and query expansion.
    """)
