"""Page-level retrieval evaluation and offline candidate-question generation.

Stage 3 responsibilities:
- Create a reproducible page-level tuning/test/guard split with a configurable
  physical-page gap inside each source PDF.
- Propose draft questions offline from slide titles, fixed templates, and
  per-page TF-IDF keywords. No API, LLM, or network calls are made.
- Read a human-authored and verified eval_set.csv whose gold labels are lists
  of (source, page) pairs.
- Compare dense MiniLM/BGE, BM25, and TF-IDF across every chunk variant.
- Deduplicate retrieved chunks into ranked unique source pages and calculate
  accuracy@k, recall@k, and MRR using the definitions in L1/ADD-26.

For slide chunks merged from multiple physical pages, the same retrieved
chunk score is attributed to each page recorded in `merged_from_pages`. This
keeps slide-based evaluation aligned with the original source-page gold labels.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import config
import pandas as pd


EVAL_SET_COLUMNS = [
    "question_id",
    "question",
    "gold_pages",
    "split",
    "verified",
    "notes",
]
PAGE_SPLIT_COLUMNS = ["page_id", "source", "page", "split"]
CANDIDATE_COLUMNS = [
    "candidate_id",
    "source",
    "page",
    "page_id",
    "suggested_split",
    "slide_title",
    "top_keywords",
    "candidate_question",
    "gold_pages",
    "human_review_status",
]


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _read_cleaned_pages() -> pd.DataFrame:
    path = Path(config.CLEANED_PAGES_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned pages not found: {path}. Run Stage 1b-i first."
        )
    pages = pd.read_csv(path, encoding="utf-8-sig")
    required = {"page_id", "source", "page", "text"}
    missing = required.difference(pages.columns)
    if missing:
        raise ValueError(f"cleaned_pages.csv is missing columns: {sorted(missing)}")
    pages = pages.copy()
    pages["page_id"] = pages["page_id"].astype(str)
    pages["source"] = pages["source"].astype(str)
    pages["page"] = pd.to_numeric(pages["page"], errors="raise").astype(int)
    if (pages["page"] < 1).any():
        raise ValueError("Evaluation page numbers must be 1-based positive integers.")
    if pages.duplicated(["source", "page"]).any() or pages["page_id"].duplicated().any():
        raise ValueError("cleaned_pages.csv contains duplicate page identities.")
    # Evaluation content is deliberately read only from the cleaned `text` column.
    pages["text"] = pages["text"].fillna("").astype(str)
    if "title" not in pages.columns:
        pages["title"] = ""
    pages["title"] = pages["title"].fillna("").astype(str)
    return pages.sort_values(["source", "page"], kind="stable").reset_index(drop=True)


def _generate_page_split(pages: pd.DataFrame) -> pd.DataFrame:
    """Assign test pages first, then tuning pages outside the physical-page gap.

    Test pages are selected at a deterministic interval per source. Pages at
    distance <= MIN_TUNING_TEST_GAP_PAGES from any test page become guard pages
    (`gap`) and are not used in either evaluation split.
    """
    import random

    test_fraction = float(config.EVAL_TEST_FRACTION)
    gap = int(config.MIN_TUNING_TEST_GAP_PAGES)
    if not 0.0 < test_fraction < 0.5:
        raise ValueError("EVAL_TEST_FRACTION must be greater than 0 and less than 0.5.")
    if gap < 0:
        raise ValueError("MIN_TUNING_TEST_GAP_PAGES cannot be negative.")

    records: list[dict[str, Any]] = []
    rng = random.Random(int(config.SEED))
    for source, source_pages in pages.groupby("source", sort=True):
        page_numbers = sorted({int(value) for value in source_pages["page"].tolist()})
        if len(page_numbers) < 3:
            raise ValueError(
                f"Cannot create tuning/test split for {source!r}: "
                f"only {len(page_numbers)} retained pages."
            )

        interval = max(gap + 2, int(round(1.0 / test_fraction)))
        offset = rng.randrange(min(interval, len(page_numbers)))
        test_pages = set(page_numbers[offset::interval])
        if not test_pages:
            test_pages = {page_numbers[-1]}

        tuning_pages = {
            page_num
            for page_num in page_numbers
            if page_num not in test_pages
            and all(abs(page_num - test_page) > gap for test_page in test_pages)
        }
        if not tuning_pages:
            raise ValueError(
                f"No tuning pages remain for {source!r} after applying a gap of {gap}."
            )

        for row in source_pages.itertuples(index=False):
            page_num = int(row.page)
            if page_num in test_pages:
                split = "test"
            elif page_num in tuning_pages:
                split = "tuning"
            else:
                split = "gap"
            records.append(
                {
                    "page_id": str(row.page_id),
                    "source": str(source),
                    "page": page_num,
                    "split": split,
                }
            )

    result = pd.DataFrame(records, columns=PAGE_SPLIT_COLUMNS)
    return result.sort_values(["source", "page"], kind="stable").reset_index(drop=True)


def _validate_page_split(
    page_split: pd.DataFrame,
    pages: pd.DataFrame | None = None,
) -> None:
    """Validate complete page coverage, disjoint splits, and the per-file gap."""
    missing = set(PAGE_SPLIT_COLUMNS).difference(page_split.columns)
    if missing:
        raise ValueError(f"page_split.csv is missing columns: {sorted(missing)}")
    split = page_split.copy()
    split["source"] = split["source"].astype(str)
    split["page"] = pd.to_numeric(split["page"], errors="raise").astype(int)
    split["split"] = split["split"].astype(str).str.casefold()
    if split.duplicated(["source", "page"]).any():
        raise ValueError("A source/page appears more than once in page_split.csv.")
    allowed = {"tuning", "test", "gap"}
    unexpected = sorted(set(split["split"]) - allowed)
    if unexpected:
        raise ValueError(f"Unexpected page split values: {unexpected}")

    if pages is not None:
        expected = set(zip(pages["source"].astype(str), pages["page"].astype(int)))
        observed = set(zip(split["source"], split["page"]))
        if expected != observed:
            missing_pages = sorted(expected - observed)[:10]
            extra_pages = sorted(observed - expected)[:10]
            raise ValueError(
                "page_split.csv does not match cleaned_pages.csv. "
                f"Missing={missing_pages}; extra={extra_pages}. "
                "Regenerate with prepare_evaluation_assets(force_page_split=True)."
            )

    gap = int(config.MIN_TUNING_TEST_GAP_PAGES)
    for source, source_rows in split.groupby("source", sort=True):
        tuning = [int(value) for value in source_rows.loc[source_rows["split"] == "tuning", "page"]]
        test = [int(value) for value in source_rows.loc[source_rows["split"] == "test", "page"]]
        if not tuning or not test:
            raise ValueError(
                f"Source {source!r} must have at least one tuning and one test page."
            )
        violations = [
            (tuning_page, test_page)
            for tuning_page in tuning
            for test_page in test
            if abs(tuning_page - test_page) <= gap
        ]
        if violations:
            raise ValueError(
                f"Tuning/test page gap violated in {source!r}; "
                f"examples={violations[:5]}, required distance > {gap}."
            )


def _create_template_if_missing() -> Path:
    """Create a header-only template without overwriting a user's eval set."""
    path = Path(config.EVAL_TEMPLATE_PATH)
    if not path.exists():
        template = pd.DataFrame(columns=EVAL_SET_COLUMNS)
        _write_csv(template, path)
    return path


def _extract_top_keywords(text: str, row_vector: Any, feature_names: Any, limit: int) -> list[str]:
    """Return highest-weight TF-IDF terms for one page."""
    if row_vector is None or row_vector.nnz == 0:
        return []
    pairs = zip(row_vector.indices.tolist(), row_vector.data.tolist())
    ranked = sorted(pairs, key=lambda item: (-float(item[1]), str(feature_names[item[0]])))
    terms: list[str] = []
    for feature_index, _ in ranked:
        term = str(feature_names[int(feature_index)]).strip()
        if term and term not in terms:
            terms.append(term)
        if len(terms) >= limit:
            break
    return terms


def _candidate_questions(title: str, keywords: list[str]) -> list[str]:
    """Create paraphrased draft questions without copying slide-title wording.

    The title contributes to TF-IDF keyword extraction and is retained as
    candidate metadata for human reviewers, but the question templates do not
    quote or reproduce the title verbatim.
    """
    del title  # title has already contributed to keyword extraction
    terms = keywords or ["the main concept"]
    first = terms[0]
    second = terms[1] if len(terms) > 1 else first
    values = {"keyword_1": first, "keyword_2": second}
    templates = list(config.EVAL_CANDIDATE_TEMPLATES)
    return [template.format(**values) for template in templates[: int(config.EVAL_CANDIDATES_PER_PAGE)]]


def _generate_candidates(pages: pd.DataFrame, page_split: pd.DataFrame) -> pd.DataFrame:
    """Generate offline candidate questions using page text, title, and TF-IDF."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    split_lookup = {
        (str(row.source), int(row.page)): str(row.split)
        for row in page_split.itertuples(index=False)
    }
    texts = [
        " ".join(part for part in (str(row.title).strip(), str(row.text).strip()) if part)
        or "empty lecture page"
        for row in pages.itertuples(index=False)
    ]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=config.EVAL_CANDIDATE_STOP_WORDS,
        ngram_range=tuple(config.EVAL_CANDIDATE_NGRAM_RANGE),
        max_features=int(config.EVAL_CANDIDATE_MAX_FEATURES),
        token_pattern=config.EVAL_CANDIDATE_TOKEN_PATTERN,
    )
    try:
        matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
    except ValueError:
        # This fallback is still offline and protects all-empty/symbol-only data.
        matrix = None
        feature_names = []

    output: list[dict[str, Any]] = []
    candidate_counter = 0
    for index, row in enumerate(pages.itertuples(index=False)):
        if matrix is None:
            keywords: list[str] = []
        else:
            keywords = _extract_top_keywords(
                str(row.text), matrix.getrow(index), feature_names,
                int(config.EVAL_TOP_KEYWORDS),
            )
        title = str(row.title).strip()
        questions = _candidate_questions(title, keywords)
        for question in questions:
            candidate_counter += 1
            output.append(
                {
                    "candidate_id": f"cand_{candidate_counter:05d}",
                    "source": str(row.source),
                    "page": int(row.page),
                    "page_id": str(row.page_id),
                    "suggested_split": split_lookup[(str(row.source), int(row.page))],
                    "slide_title": title,
                    "top_keywords": json.dumps(keywords, ensure_ascii=False),
                    "candidate_question": question,
                    "gold_pages": json.dumps([[str(row.source), int(row.page)]], ensure_ascii=False),
                    "human_review_status": "needs_human_review_and_paraphrase_check",
                }
            )
    return pd.DataFrame(output, columns=CANDIDATE_COLUMNS)


def prepare_evaluation_assets(force_page_split: bool = False) -> dict[str, Any]:
    """Create/reuse page split, header-only template, and offline candidates.

    Existing page_split.csv is reused and validated unless force_page_split is
    True. The human-authored eval_set.csv is never overwritten.
    """
    pages = _read_cleaned_pages()
    split_path = Path(config.EVAL_PAGE_SPLIT_PATH)
    split_path.parent.mkdir(parents=True, exist_ok=True)

    if split_path.is_file() and not force_page_split:
        page_split = pd.read_csv(split_path, encoding="utf-8-sig")
        _validate_page_split(page_split, pages)
        print(f"Reusing validated page split: {split_path}")
    else:
        page_split = _generate_page_split(pages)
        _validate_page_split(page_split, pages)
        _write_csv(page_split, split_path)
        print(f"Created page-level tuning/test split: {split_path}")

    template_path = _create_template_if_missing()
    candidates = _generate_candidates(pages, page_split)
    candidates_path = Path(config.EVAL_CANDIDATES_PATH)
    _write_csv(candidates, candidates_path)

    split_counts = (
        page_split.groupby(["source", "split"], sort=True)
        .size()
        .rename("pages")
        .reset_index()
    )
    overall_counts = page_split["split"].value_counts().to_dict()
    print("Page split counts:")
    for split_name in ("tuning", "test", "gap"):
        print(f"  {split_name}: {int(overall_counts.get(split_name, 0))} pages")
    print(
        f"Verified rule: every tuning/test pair within a file is separated by "
        f"more than {config.MIN_TUNING_TEST_GAP_PAGES} page(s)."
    )
    print(
        f"Generated {len(candidates)} offline candidate questions. "
        "They are drafts; manually verify and paraphrase before using them."
    )
    print(f"Template: {template_path}")
    print(f"Candidates: {candidates_path}")

    return {
        "page_split": page_split,
        "split_counts_by_source": split_counts,
        "candidates": candidates,
        "template_path": str(template_path),
        "page_split_path": str(split_path),
        "candidates_path": str(candidates_path),
    }


def _parse_gold_pages(value: Any) -> list[tuple[str, int]]:
    """Parse JSON list of [source, page] pairs (or source/page dictionaries)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("gold_pages is empty.")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "gold_pages must be valid JSON, e.g. "
                "[[\"Lecture.pdf\", 12], [\"Lecture.pdf\", 13]]."
            ) from exc
    else:
        parsed = value
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("gold_pages must be a non-empty JSON list of page pairs.")
    result: list[tuple[str, int]] = []
    for item in parsed:
        if isinstance(item, dict):
            source = str(item.get("source", "")).strip()
            page = item.get("page")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            source, page = str(item[0]).strip(), item[1]
        else:
            raise ValueError(f"Invalid gold page entry: {item!r}")
        if not source:
            raise ValueError(f"Gold page has an empty source: {item!r}")
        try:
            page_num = int(page)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid gold page number: {item!r}") from exc
        if page_num < 1:
            raise ValueError("Gold page numbers must be 1-based positive integers.")
        result.append((source, page_num))
    return list(dict.fromkeys(result))


def _is_verified(value: Any) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def _read_and_validate_eval_set(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Final human-authored evaluation set not found: {path}. "
            "Copy eval_set_template.csv to eval_set.csv, then add questions, "
            "gold_pages, split, and verified=true."
        )
    questions = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required = set(EVAL_SET_COLUMNS)
    missing = required.difference(questions.columns)
    if missing:
        raise ValueError(f"eval_set.csv is missing columns: {sorted(missing)}")
    questions = questions.copy()
    questions["question_id"] = questions["question_id"].astype(str).str.strip()
    questions["question"] = questions["question"].astype(str).str.strip()
    questions["split"] = questions["split"].astype(str).str.strip().str.casefold()
    if questions.empty:
        raise ValueError("eval_set.csv contains no questions.")
    if questions["question_id"].eq("").any() or questions["question_id"].duplicated().any():
        raise ValueError("question_id values must be non-empty and unique.")
    if questions["question"].eq("").any():
        raise ValueError("Every evaluation question must have non-empty question text.")
    invalid_splits = sorted(set(questions["split"]) - {"tuning", "test"})
    if invalid_splits:
        raise ValueError(
            f"Evaluation question split must be 'tuning' or 'test'; found {invalid_splits}."
        )
    unverified = questions[~questions["verified"].map(_is_verified)]
    if not unverified.empty:
        raise ValueError(
            f"{len(unverified)} evaluation questions are not verified. "
            "Set verified=true only after manually checking the question and gold pages."
        )

    page_split_path = Path(config.EVAL_PAGE_SPLIT_PATH)
    if not page_split_path.is_file():
        raise FileNotFoundError(
            f"Page split missing: {page_split_path}. Run prepare_evaluation_assets() first."
        )
    page_split = pd.read_csv(page_split_path, encoding="utf-8-sig")
    _validate_page_split(page_split)
    split_lookup = {
        (str(row.source), int(row.page)): str(row.split).casefold()
        for row in page_split.itertuples(index=False)
    }

    gold_records: list[list[tuple[str, int]]] = []
    for row in questions.itertuples(index=False):
        gold = _parse_gold_pages(row.gold_pages)
        gold_splits = []
        for key in gold:
            if key not in split_lookup:
                raise ValueError(
                    f"Gold page {key!r} is not present in page_split.csv."
                )
            assigned_split = split_lookup[key]
            if assigned_split == "gap":
                raise ValueError(
                    f"Gold page {key!r} is a guard page. Select a tuning or test page."
                )
            gold_splits.append(assigned_split)
        if set(gold_splits) != {str(row.split)}:
            raise ValueError(
                f"Question {row.question_id!r} is assigned to {row.split!r}, but "
                f"its gold pages belong to {sorted(set(gold_splits))}. All gold pages "
                "for a question must belong to its declared split."
            )
        gold_records.append(gold)
    questions["gold_pages_parsed"] = gold_records

    counts = questions["split"].value_counts().to_dict()
    for split_name in ("tuning", "test"):
        count = int(counts.get(split_name, 0))
        if count == 0:
            raise ValueError(f"eval_set.csv contains no verified {split_name} questions.")
    if len(questions) < int(config.EVAL_TARGET_QUESTIONS):
        print(
            f"WARNING: only {len(questions)} verified questions are present; "
            f"the project target is at least {config.EVAL_TARGET_QUESTIONS}."
        )
    if len(questions) > 50:
        print("NOTE: more than 50 verified questions are present.")
    return questions, page_split


def _load_variant_page_expansion(variant: str) -> dict[int, list[int]]:
    """Read slide merge membership so a retrieved block represents all its pages."""
    path = Path(config.DATA_INDEX) / config.META_TEMPLATE.format(chunk_variant=variant)
    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata for {variant!r} not found: {path}. Build indexes first."
        )
    expansion: dict[int, list[int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            chunk_id = int(item["chunk_id"])
            merged = item.get("merged_from_pages")
            pages = [int(page) for page in merged] if merged else [int(item["page"])]
            expansion[chunk_id] = list(dict.fromkeys(pages))
    return expansion


def _rank_unique_pages(
    retrieved_chunks: list[dict[str, Any]],
    page_expansion: dict[int, list[int]],
) -> list[dict[str, Any]]:
    """Deduplicate to unique (source,page), retaining the highest chunk score."""
    best_score: dict[tuple[str, int], float] = {}
    for chunk in retrieved_chunks:
        source = str(chunk["source"])
        chunk_id = int(chunk["chunk_id"])
        score = float(chunk["score"])
        represented_pages = page_expansion.get(chunk_id, [int(chunk["page"])])
        for page in represented_pages:
            key = (source, int(page))
            if key not in best_score or score > best_score[key]:
                best_score[key] = score
    ranked = [
        {"source": source, "page": int(page), "score": float(score)}
        for (source, page), score in best_score.items()
    ]
    ranked.sort(key=lambda row: (-row["score"], row["source"].casefold(), row["page"]))
    return ranked[: int(config.EVAL_RETRIEVAL_K)]


def _compute_page_metrics(
    ranked_pages: list[dict[str, Any]],
    gold_pages: list[tuple[str, int]],
    k: int,
) -> dict[str, float]:
    """Implement L1 exactly; k is the number of ranked unique pages."""
    gold = {(str(source), int(page)) for source, page in gold_pages}
    top_k = ranked_pages[: int(k)]
    retrieved = {(row["source"], int(row["page"])) for row in top_k}
    hit = 1.0 if gold.intersection(retrieved) else 0.0
    recall = float(len(gold.intersection(retrieved)) / len(gold))

    first_gold_rank = None
    for rank, row in enumerate(ranked_pages, start=1):
        if (row["source"], int(row["page"])) in gold:
            first_gold_rank = rank
            break
    mrr = 0.0 if first_gold_rank is None else float(1.0 / first_gold_rank)
    return {
        "accuracy_at_k": float(hit),
        "recall_at_k": float(recall),
        "mrr": float(mrr),
    }


def _retrieval_grid() -> list[dict[str, str]]:
    """Avoid meaningless duplicated model comparisons for sparse methods."""
    combinations: list[dict[str, str]] = []
    methods = list(config.EVAL_METHODS)
    unknown_methods = sorted(set(methods) - {"dense", "bm25", "tfidf"})
    if unknown_methods:
        raise ValueError(f"Unsupported evaluation methods: {unknown_methods}")
    for variant in config.CHUNK_VARIANTS:
        for method in methods:
            if method == "dense":
                for model_key in config.EMBEDDING_KEY_TO_NAME:
                    combinations.append(
                        {
                            "method": "dense",
                            "model_key": str(model_key),
                            "call_model_key": str(model_key),
                            "variant": str(variant),
                        }
                    )
            else:
                combinations.append(
                    {
                        "method": method,
                        "model_key": "not_applicable",
                        "call_model_key": str(config.PRIMARY_MODEL_KEY),
                        "variant": str(variant),
                    }
                )
    return combinations


def _config_snapshot() -> dict[str, Any]:
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": int(config.SEED),
        "chunk_variants": config.CHUNK_VARIANTS,
        "methods": list(config.EVAL_METHODS),
        "dense_model_keys": list(config.EMBEDDING_KEY_TO_NAME.keys()),
        "embedding_models": config.EMBEDDING_KEY_TO_NAME,
        "evaluation_ks_pages": [int(k) for k in config.EVAL_KS],
        "internal_retrieval_k_chunks": int(config.EVAL_RETRIEVAL_K),
        "test_fraction": float(config.EVAL_TEST_FRACTION),
        "minimum_tuning_test_gap_pages": int(config.MIN_TUNING_TEST_GAP_PAGES),
        "target_questions": int(config.EVAL_TARGET_QUESTIONS),
        "page_ranking": "unique (source,page), max score per page; slide merged pages expanded",
        "metrics": {
            "accuracy_at_k": "1 if any gold page is in top-k unique pages, else 0",
            "recall_at_k": "number of gold pages in top-k / total gold pages",
            "mrr": "1 / 1-based rank of first gold page in unique-page ranking, else 0",
        },
        "sparse_model_key": "not_applicable; sparse methods do not use embeddings",
        "note": "No config values are mutated during evaluation.",
    }


def run_retrieval_evaluation(
    eval_set_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate verified questions across variant/method/dense-model/k settings."""
    from retrieval.retriever import retrieve_with

    path = Path(eval_set_path) if eval_set_path is not None else Path(config.EVAL_SET_PATH)
    questions, page_split = _read_and_validate_eval_set(path)
    question_rows: list[dict[str, Any]] = []
    metadata_page_expansions = {
        variant: _load_variant_page_expansion(variant)
        for variant in config.CHUNK_VARIANTS
    }

    combinations = _retrieval_grid()
    total_calls = len(questions) * len(combinations)
    call_count = 0
    print(
        f"Running retrieval evaluation: {len(questions)} questions × "
        f"{len(combinations)} method/model/variant combinations = {total_calls} calls."
    )

    for combination in combinations:
        method = combination["method"]
        model_key = combination["model_key"]
        call_model_key = combination["call_model_key"]
        variant = combination["variant"]
        expansion = metadata_page_expansions[variant]
        print(
            f"Evaluating variant={variant}, method={method}, model={model_key}"
        )

        for _, question in questions.iterrows():
            call_count += 1
            retrieved = retrieve_with(
                query=str(question["question"]),
                k=int(config.EVAL_RETRIEVAL_K),
                topic=None,
                method=method,
                model_key=call_model_key,
                variant=variant,
            )
            ranked_pages = _rank_unique_pages(retrieved, expansion)
            gold_pages = list(question["gold_pages_parsed"])
            ranked_json = json.dumps(
                [
                    [row["source"], int(row["page"]), float(row["score"])]
                    for row in ranked_pages
                ],
                ensure_ascii=False,
            )
            gold_json = json.dumps(
                [[source, int(page)] for source, page in gold_pages],
                ensure_ascii=False,
            )
            for k in config.EVAL_KS:
                metrics = _compute_page_metrics(ranked_pages, gold_pages, int(k))
                question_rows.append(
                    {
                        "question_id": str(question["question_id"]),
                        "split": str(question["split"]),
                        "method": method,
                        "model_key": model_key,
                        "variant": variant,
                        "k_pages": int(k),
                        "accuracy_at_k": float(metrics["accuracy_at_k"]),
                        "recall_at_k": float(metrics["recall_at_k"]),
                        "mrr": float(metrics["mrr"]),
                        "gold_pages": gold_json,
                        "ranked_unique_pages": ranked_json,
                        "retrieved_chunk_count": int(len(retrieved)),
                        "ranked_unique_page_count": int(len(ranked_pages)),
                    }
                )

    question_results = pd.DataFrame(question_rows)
    group_columns = ["split", "method", "model_key", "variant", "k_pages"]
    metrics = (
        question_results.groupby(group_columns, sort=True)
        .agg(
            question_count=("question_id", "nunique"),
            accuracy_at_k=("accuracy_at_k", "mean"),
            recall_at_k=("recall_at_k", "mean"),
            mrr=("mrr", "mean"),
        )
        .reset_index()
    )

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    question_results_path = Path(config.EVAL_DIR) / "retrieval_question_results.csv"
    metrics_path = Path(config.EVAL_DIR) / "retrieval_metrics.csv"
    config_path = Path(config.EVAL_DIR) / "retrieval_eval_config.json"
    config_csv_path = Path(config.EVAL_DIR) / "retrieval_eval_config.csv"
    page_split_path = Path(config.EVAL_PAGE_SPLIT_PATH)

    snapshot = _config_snapshot()
    _write_csv(question_results, question_results_path)
    _write_csv(metrics, metrics_path)
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, ensure_ascii=False, indent=2)
    snapshot_rows = [
        {"setting": key, "value": json.dumps(value, ensure_ascii=False)}
        for key, value in snapshot.items()
    ]
    _write_csv(pd.DataFrame(snapshot_rows), config_csv_path)

    print(f"Completed {call_count} retrieval calls.")
    print(f"Question-level results saved: {question_results_path}")
    print(f"Aggregated metrics saved: {metrics_path}")
    print(f"Config snapshot saved: {config_path}")
    print(f"Config snapshot CSV saved: {config_csv_path}")

    return {
        "question_results": question_results,
        "metrics": metrics,
        "page_split": page_split,
        "outputs": {
            "question_results": str(question_results_path),
            "metrics": str(metrics_path),
            "config_snapshot": str(config_path),
            "config_snapshot_csv": str(config_csv_path),
            "page_split": str(page_split_path),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Role A Stage 3 retrieval evaluation.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--prepare",
        action="store_true",
        help="Create/reuse page split, offline candidates, and eval template.",
    )
    action.add_argument(
        "--run",
        action="store_true",
        help="Evaluate the manually authored and verified eval_set.csv.",
    )
    parser.add_argument(
        "--force-page-split",
        action="store_true",
        help="Regenerate page_split.csv (invalidates existing eval question split assignments).",
    )
    args = parser.parse_args(argv)

    if args.prepare:
        result = prepare_evaluation_assets(force_page_split=args.force_page_split)
        print(result["split_counts_by_source"].to_string(index=False))
        print(result["candidates"].head(10).to_string(index=False))
    elif args.run:
        result = run_retrieval_evaluation()
        print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
