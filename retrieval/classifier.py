"""Train, evaluate, save, and serve the Role A topic classifier.

Stage 2b implementation:
- Labels are read from topic_labels_review.csv: final_topic first, weak_topic fallback.
- Training uses only 180_40 chunks and excludes the Other fallback.
- Classes below MIN_CLASS_CHUNKS or MIN_CLASS_PAGES are excluded.
- StratifiedGroupKFold groups all chunks from a (source, page) together.
- TF-IDF + LogisticRegression: CV_FOLDS x RANDOM_SEEDS.
- DistilBERT: DISTILBERT_FOLDS x DISTILBERT_SEED using Hugging Face Trainer.
- The best model is selected by mean macro-F1 (accuracy breaks ties).
- Only the selected model's OOF predictions are saved and propagated to every
  chunk metadata variant. Other variants inherit the page-level aggregate of
  180_40 OOF probabilities.
- After CV, the selected model is retrained on all surviving labeled chunks.

All disk writes use explicit UTF-8 encodings. PyTorch/Transformers are imported
inside the relevant functions so importing retrieval or this module is light.
"""

from __future__ import annotations

import gc
import json
import random
import tempfile
import inspect
from collections import defaultdict
from pathlib import Path
from typing import Any

import config
import numpy as np
import pandas as pd


FALLBACK_TOPIC = "Other"
TRAINING_VARIANT = config.CLASSIFIER_BASE_VARIANT
_OOF_COLUMNS_BASE = [
    "chunk_id", "chunk_id_variant", "source", "page", "true_topic",
    "predicted_topic", "topic_confidence", "needs_review", "fold_assignments",
    "prediction_status",
]
_LOADED_CLASSIFIER: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Reproducibility and input preparation
# ---------------------------------------------------------------------------


def _set_random_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
            rows.append(row)
    return rows



def _read_label_map() -> dict[tuple[str, int], str]:
    """Read only approved pages and their manually reviewed final topics."""

    path = Path(config.TOPIC_LABELS_REVIEW_PATH)

    if not path.is_file():
        raise FileNotFoundError(
            f"Topic review CSV not found: {path}. Run labeling first."
        )

    labels = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required = {"source", "page", "final_topic", "include_in_kb"}
    missing = required.difference(labels.columns)

    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    labels = labels.copy()
    labels["source"] = labels["source"].astype(str).str.strip()
    labels["page"] = pd.to_numeric(
        labels["page"], errors="raise"
    ).astype(int)

    if labels.duplicated(["source", "page"]).any():
        raise ValueError(
            "Duplicate (source, page) keys in topic_labels_review.csv"
        )

    # Parse inclusion flags strictly.
    flags = labels["include_in_kb"].astype(str).str.strip().str.lower()

    invalid_flags = ~flags.isin({"true", "false", "1", "0", "yes", "no"})

    if invalid_flags.any():
        invalid_values = sorted(
            labels.loc[invalid_flags, "include_in_kb"].unique().tolist()
        )
        raise ValueError(
            f"Invalid include_in_kb values: {invalid_values}"
        )

    labels["include_in_kb_parsed"] = flags.isin(
        {"true", "1", "yes"}
    )

    # Keep only approved knowledge-base pages.
    included = labels[labels["include_in_kb_parsed"]].copy()

    if included.empty:
        raise ValueError("No approved pages found for classifier training.")

    included["final_topic"] = (
        included["final_topic"].astype(str).str.strip()
    )

    empty_final = included["final_topic"].eq("")

    if empty_final.any():
        bad_pages = included.loc[
            empty_final, ["source", "page"]
        ].to_dict("records")

        raise ValueError(
            f"Approved pages have empty final_topic labels: {bad_pages[:10]}"
        )

    # Enforce the canonical project taxonomy.
    allowed_topics = set(config.TOPICS)

    invalid_topics = sorted(
        set(included["final_topic"]) - allowed_topics
    )

    if invalid_topics:
        raise ValueError(
            f"Invalid final_topic labels: {invalid_topics}. "
            f"Allowed topics: {sorted(allowed_topics)}"
        )

    page_labels: dict[tuple[str, int], str] = {
        (str(row.source), int(row.page)): str(row.final_topic).strip()
        for row in included.itertuples(index=False)
    }

    print("Classifier label loading completed.")
    print(f"Included pages: {len(page_labels)}")
    print(f"Excluded pages: {len(labels) - len(included)}")
    print("Final topic distribution:")
    print(
        included["final_topic"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return page_labels



def _page_titles() -> dict[tuple[str, int], str]:
    path = Path(config.CLEANED_PAGES_PATH)
    if not path.is_file():
        return {}
    pages = pd.read_csv(path, encoding="utf-8-sig")
    if not {"source", "page", "title"}.issubset(pages.columns):
        return {}
    return {
        (str(row.source), int(row.page)): (
            "" if pd.isna(row.title) else str(row.title)
        )
        for row in pages[["source", "page", "title"]].itertuples(index=False)
    }


def _remove_page_title(text: str, title: str) -> str:
    """Remove the first line only when it is the detected page title."""
    lines = str(text or "").splitlines()
    title_key = " ".join(str(title or "").split()).casefold()
    if not lines or not title_key:
        return str(text or "")
    first_key = " ".join(lines[0].split()).casefold()
    if first_key == title_key:
        return "\n".join(lines[1:]).strip()
    return str(text or "")


def _prepare_training_data(
    drop_title: bool,
) -> dict[str, Any]:
    """Load 180_40 chunks, resolve labels from review CSV, and drop Other."""
    chunks_path = (
        Path(config.DATA_PROCESSED)
        / config.CHUNKS_TEMPLATE.format(variant=TRAINING_VARIANT)
    )
    chunks = _read_jsonl(chunks_path)
    page_labels = _read_label_map()
    titles = _page_titles()

    rows: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []

    for chunk in chunks:
        source = str(chunk["source"])
        page = int(chunk["page"])
        key = (source, page)
        if key not in page_labels:
            raise ValueError(
                f"No topic label exists for chunk source/page {key!r}."
            )
        label = page_labels[key]
        text = str(chunk.get("text", ""))
        if drop_title:
            # Diagnostic title-drop evaluation explicitly overrides the normal
            # config setting; it removes the detected title from training text.
            text = _remove_page_title(text, titles.get(key, ""))

        record = {
            "chunk_id": int(chunk["chunk_id"]),
            "chunk_id_variant": TRAINING_VARIANT,
            "source": source,
            "page": page,
            "group": "\x1f".join(
                str({"source": source, "page": page}[field])
                for field in config.SPLIT_GROUP_BY
            ),
            "true_topic": str(label),
            "text": text.strip(),
            "is_fallback_topic": label.casefold() == FALLBACK_TOPIC.casefold(),
        }
        if record["is_fallback_topic"]:
            fallback_rows.append(record)
        else:
            if not record["text"]:
                # Empty text after title removal cannot train a text classifier.
                record["text"] = " "
            rows.append(record)

    if not rows:
        raise ValueError("No non-fallback chunks remain for classifier training.")

    return {
        "rows": rows,
        "fallback_rows": fallback_rows,
        "all_chunks": chunks,
        "page_labels": page_labels,
        "titles": titles,
    }


def _filter_classes(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], dict[str, dict[str, int]], list[dict[str, Any]]]:
    """Apply minimum chunk and unique-page thresholds to classifier classes."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["true_topic"]].append(row)

    kept_labels: list[str] = []
    dropped_labels: set[str] = set()
    counts: dict[str, dict[str, int]] = {}
    for label in sorted(grouped, key=str.casefold):
        class_rows = grouped[label]
        chunk_count = len(class_rows)
        page_count = len({(r["source"], r["page"]) for r in class_rows})
        counts[label] = {"chunks": int(chunk_count), "pages": int(page_count)}
        if chunk_count < int(config.MIN_CLASS_CHUNKS) or page_count < int(config.MIN_CLASS_PAGES):
            dropped_labels.add(label)
            chunk_note = (
                f"<{config.MIN_CLASS_CHUNKS}"
                if chunk_count < int(config.MIN_CLASS_CHUNKS)
                else f">={config.MIN_CLASS_CHUNKS}"
            )
            page_note = (
                f"<{config.MIN_CLASS_PAGES}"
                if page_count < int(config.MIN_CLASS_PAGES)
                else f">={config.MIN_CLASS_PAGES}"
            )
            print(
                f"dropped class '{label}' — chunks={chunk_count} ({chunk_note}), "
                f"pages={page_count} ({page_note})"
            )
        else:
            kept_labels.append(label)
            print(f"kept '{label}' — chunks={chunk_count}, pages={page_count}")

    kept_rows = [row for row in rows if row["true_topic"] in set(kept_labels)]
    dropped_rows = [row for row in rows if row["true_topic"] in dropped_labels]
    if len(kept_labels) < 2:
        raise ValueError(
            "At least two classes must survive MIN_CLASS_CHUNKS and "
            "MIN_CLASS_PAGES for supervised classification."
        )

    return kept_rows, kept_labels, counts, dropped_rows


def _validate_grouped_cv(
    rows: list[dict[str, Any]],
    labels: list[str],
    n_splits: int,
) -> None:
    """Check enough distinct source/page groups exist for each class."""
    for label in labels:
        groups = {
            row["group"] for row in rows if row["true_topic"] == label
        }
        if len(groups) < int(n_splits):
            raise ValueError(
                f"Class {label!r} has {len(groups)} page groups, fewer than "
                f"n_splits={n_splits}. Reduce CV_FOLDS or collect more pages."
            )


# ---------------------------------------------------------------------------
# Metrics and grouped split helpers
# ---------------------------------------------------------------------------


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[float, float]:
    from sklearn.metrics import accuracy_score, f1_score
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def _print_oof_report(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> None:
    from sklearn.metrics import classification_report, confusion_matrix
    print(f"\n{name} — combined held-out predictions")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            zero_division=0,
            digits=4,
        )
    )
    matrix = confusion_matrix(
        y_true, y_pred, labels=list(range(len(labels)))
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(pd.DataFrame(matrix, index=labels, columns=labels).to_string())


def _build_splitter(seed: int):
    from sklearn.model_selection import StratifiedGroupKFold
    return StratifiedGroupKFold(
        n_splits=int(config.CV_FOLDS),
        shuffle=True,
        random_state=int(seed),
    )


def _encode_labels(rows: list[dict[str, Any]], labels: list[str]):
    label2id = {label: index for index, label in enumerate(labels)}
    y = np.asarray([label2id[row["true_topic"]] for row in rows], dtype=np.int64)
    groups = np.asarray([row["group"] for row in rows], dtype=object)
    texts = [str(row["text"]) for row in rows]
    return texts, y, groups, label2id


def _align_probabilities(
    model_classes: np.ndarray,
    probabilities: np.ndarray,
    total_classes: int,
) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], total_classes), dtype=np.float64)
    for source_column, class_id in enumerate(model_classes):
        aligned[:, int(class_id)] = probabilities[:, source_column]
    return aligned


# ---------------------------------------------------------------------------
# TF-IDF + Logistic Regression cross-validation
# ---------------------------------------------------------------------------


def _run_tfidf_cv(
    rows: list[dict[str, Any]],
    labels: list[str],
    drop_title: bool = False,
    collect_oof: bool = True,
) -> dict[str, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts, y, groups, _ = _encode_labels(rows, labels)
    metric_rows: list[dict[str, Any]] = []
    probability_sum = np.zeros((len(rows), len(labels)), dtype=np.float64)
    prediction_counts = np.zeros(len(rows), dtype=np.int64)
    fold_assignments: list[list[str]] = [[] for _ in rows]
    oof_runs: list[dict[str, Any]] = []

    for seed in config.RANDOM_SEEDS:
        splitter = _build_splitter(int(seed))
        for fold_number, (train_idx, test_idx) in enumerate(
            splitter.split(np.zeros(len(y)), y, groups), start=1
        ):
            train_groups = set(groups[train_idx])
            test_groups = set(groups[test_idx])
            if train_groups.intersection(test_groups):
                raise RuntimeError("Page-level leakage detected in grouped CV split.")

            vectorizer = TfidfVectorizer(
                max_features=int(config.TFIDF_MAX_FEATURES),
                ngram_range=tuple(config.TFIDF_NGRAM_RANGE),
                lowercase=True,
                sublinear_tf=bool(config.TFIDF_SUBLINEAR_TF),
                dtype=np.float32,
            )
            x_train = vectorizer.fit_transform([texts[i] for i in train_idx])
            x_test = vectorizer.transform([texts[i] for i in test_idx])

            model = LogisticRegression(
                max_iter=int(config.LOGREG_MAX_ITER),
                class_weight=getattr(config, "CLASSIFIER_CLASS_WEIGHT", "balanced"),
                C=float(getattr(config, "CLASSIFIER_C", 1.0)),
                random_state=int(seed),
                solver="lbfgs",
            )
            model.fit(x_train, y[train_idx])
            fold_probabilities = _align_probabilities(
                model.classes_, model.predict_proba(x_test), len(labels)
            )
            fold_predictions = np.argmax(fold_probabilities, axis=1)
            accuracy, macro_f1 = _classification_metrics(
                y[test_idx], fold_predictions
            )
            metric_rows.append(
                {
                    "model": "tfidf_logreg",
                    "seed": int(seed),
                    "fold": int(fold_number),
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "train_chunks": int(len(train_idx)),
                    "test_chunks": int(len(test_idx)),
                    "title_dropped": bool(drop_title),
                }
            )
            if collect_oof:
                probability_sum[test_idx] += fold_probabilities
                prediction_counts[test_idx] += 1
                for local_index, row_index in enumerate(test_idx):
                    fold_assignments[int(row_index)].append(
                        f"{int(seed)}:{fold_number}"
                    )
                    oof_runs.append({
                        "row_index": int(row_index),
                        "seed": int(seed),
                        "fold": int(fold_number),
                        "probabilities": fold_probabilities[local_index].copy(),
                    })
            print(
                f"TF-IDF+LR seed={seed}, fold={fold_number}/{config.CV_FOLDS}: "
                f"accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}"
            )
            del vectorizer, model, x_train, x_test, fold_probabilities
            gc.collect()

    oof_probabilities = None
    if collect_oof:
        if np.any(prediction_counts == 0):
            raise RuntimeError("Some training chunks did not receive OOF predictions.")
        oof_probabilities = probability_sum / prediction_counts[:, None]

    return {
        "metrics": metric_rows,
        "oof_probabilities": oof_probabilities,
        "fold_assignments": fold_assignments if collect_oof else None,
        "oof_runs": oof_runs if collect_oof else None,
    }


# ---------------------------------------------------------------------------
# DistilBERT Hugging Face Trainer cross-validation
# ---------------------------------------------------------------------------


class _TokenizedDataset:
    """Minimal torch Dataset wrapper for tokenized text and integer labels."""

    def __init__(self, encodings: dict[str, Any], labels: np.ndarray):
        import torch
        self.encodings = encodings
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def _make_training_arguments(output_dir: str, seed: int):
    """Create TrainingArguments compatible with old/new Transformers names."""
    from transformers import TrainingArguments

    parameters = inspect.signature(TrainingArguments.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "per_device_train_batch_size": int(config.BATCH_SIZE),
        "per_device_eval_batch_size": int(config.BATCH_SIZE),
        "num_train_epochs": int(config.NUM_EPOCHS),
        "learning_rate": float(config.DISTILBERT_LEARNING_RATE),
        "weight_decay": float(config.DISTILBERT_WEIGHT_DECAY),
        "seed": int(seed),
        "data_seed": int(seed),
        "fp16": bool(config.USE_FP16_IF_CUDA and config.DEVICE == "cuda"),
        "dataloader_num_workers": 0,
        "report_to": [],
    }
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "no"
    elif "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "no"
    if "save_strategy" in parameters:
        kwargs["save_strategy"] = "no"
    if "logging_strategy" in parameters:
        kwargs["logging_strategy"] = "no"
    if "disable_tqdm" in parameters:
        kwargs["disable_tqdm"] = True
    if "dataloader_pin_memory" in parameters:
        kwargs["dataloader_pin_memory"] = bool(config.DEVICE == "cuda")
    return TrainingArguments(**kwargs)


def _new_distilbert_model(num_labels: int, labels: list[str]):
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        config.DISTILBERT_MODEL_NAME,
        num_labels=int(num_labels),
        id2label={i: label for i, label in enumerate(labels)},
        label2id={label: i for i, label in enumerate(labels)},
    )
    return model


def _encode_distilbert_texts(tokenizer, texts: list[str]):
    return tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=int(config.MAX_SEQ_LEN),
        return_tensors="pt",
    )


def _run_distilbert_fold(
    texts: list[str],
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    labels: list[str],
    tokenizer,
    seed: int,
    output_tag: str,
) -> np.ndarray:
    """Train one fold with Hugging Face Trainer and return held-out probs."""
    import torch
    from transformers import Trainer

    _set_random_seeds(seed)
    train_encodings = _encode_distilbert_texts(
        tokenizer, [texts[i] for i in train_idx]
    )
    test_encodings = _encode_distilbert_texts(
        tokenizer, [texts[i] for i in test_idx]
    )
    train_dataset = _TokenizedDataset(train_encodings, y[train_idx])
    test_dataset = _TokenizedDataset(test_encodings, y[test_idx])

    model = _new_distilbert_model(len(labels), labels)
    Path(config.DATA_PROCESSED).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"roleA_{output_tag}_",
        dir=str(config.DATA_PROCESSED),
    ) as temporary_dir:
        arguments = _make_training_arguments(temporary_dir, seed)
        trainer_parameters = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": arguments,
            "train_dataset": train_dataset,
        }
        if "processing_class" in trainer_parameters:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_parameters:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = Trainer(**trainer_kwargs)
        trainer.train()
        prediction_output = trainer.predict(test_dataset)
        logits = prediction_output.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        logits = np.asarray(logits, dtype=np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)

    del trainer, model, train_dataset, test_dataset
    del train_encodings, test_encodings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probabilities


def _run_distilbert_cv(
    rows: list[dict[str, Any]],
    labels: list[str],
    drop_title: bool = False,
    collect_oof: bool = True,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from transformers import AutoTokenizer

    texts, y, groups, _ = _encode_labels(rows, labels)
    n_splits = int(config.DISTILBERT_FOLDS)
    if n_splits != int(config.CV_FOLDS):
        # Requirement: both CV procedures use five folds by default. Keep the
        # setting explicit, but reject a mismatch that would make comparisons
        # use different fold counts without the user noticing.
        print(
            f"NOTE: DistilBERT uses DISTILBERT_FOLDS={n_splits}; "
            f"TF-IDF+LR uses CV_FOLDS={config.CV_FOLDS}."
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=int(config.DISTILBERT_SEED),
    )
    tokenizer = AutoTokenizer.from_pretrained(config.DISTILBERT_MODEL_NAME)
    oof_probabilities = (
        np.zeros((len(rows), len(labels)), dtype=np.float64)
        if collect_oof else None
    )
    fold_assignments: list[list[str]] = [[] for _ in rows] if collect_oof else []
    oof_runs: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    for fold_number, (train_idx, test_idx) in enumerate(
        splitter.split(np.zeros(len(y)), y, groups), start=1
    ):
        if set(groups[train_idx]).intersection(set(groups[test_idx])):
            raise RuntimeError("Page-level leakage detected in DistilBERT CV split.")
        probabilities = _run_distilbert_fold(
            texts=texts,
            y=y,
            train_idx=train_idx,
            test_idx=test_idx,
            labels=labels,
            tokenizer=tokenizer,
            seed=int(config.DISTILBERT_SEED),
            output_tag=f"distilbert_fold_{fold_number}",
        )
        predictions = np.argmax(probabilities, axis=1)
        accuracy = float(accuracy_score(y[test_idx], predictions))
        macro_f1 = float(f1_score(y[test_idx], predictions, average="macro", zero_division=0))
        metric_rows.append(
            {
                "model": "distilbert",
                "seed": int(config.DISTILBERT_SEED),
                "fold": int(fold_number),
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "train_chunks": int(len(train_idx)),
                "test_chunks": int(len(test_idx)),
                "title_dropped": bool(drop_title),
            }
        )
        if collect_oof:
            oof_probabilities[test_idx] = probabilities
            for local_index, row_index in enumerate(test_idx):
                fold_assignments[int(row_index)].append(str(fold_number))
                oof_runs.append({
                    "row_index": int(row_index),
                    "seed": int(config.DISTILBERT_SEED),
                    "fold": int(fold_number),
                    "probabilities": probabilities[local_index].copy(),
                })
        print(
            f"DistilBERT fold={fold_number}/{n_splits}: "
            f"accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}"
        )
        del probabilities, predictions
        gc.collect()

    if collect_oof and np.any(np.sum(oof_probabilities, axis=1) == 0):
        raise RuntimeError("Some training chunks did not receive DistilBERT OOF predictions.")

    return {
        "metrics": metric_rows,
        "oof_probabilities": oof_probabilities,
        "fold_assignments": fold_assignments if collect_oof else None,
        "oof_runs": oof_runs if collect_oof else None,
    }


# ---------------------------------------------------------------------------
# OOF aggregation, persistence, and metadata propagation
# ---------------------------------------------------------------------------


def _summarise_metrics(metric_rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(metric_rows)
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby("model", sort=True)
    summary = grouped.agg(
        folds=("fold", "count"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
    ).reset_index()
    summary[["accuracy_std", "macro_f1_std"]] = summary[
        ["accuracy_std", "macro_f1_std"]
    ].fillna(0.0)
    return summary


def _select_best_model(summary: pd.DataFrame) -> str:
    if summary.empty:
        raise ValueError("No classifier cross-validation results were produced.")
    ranked = summary.sort_values(
        ["macro_f1_mean", "accuracy_mean", "model"],
        ascending=[False, False, True],
        kind="stable",
    )
    best = str(ranked.iloc[0]["model"])
    print(
        f"Selected best classifier: {best} "
        "(highest mean macro-F1; accuracy breaks ties)."
    )
    return best


def _make_oof_frame(
    rows: list[dict[str, Any]],
    fallback_rows: list[dict[str, Any]],
    labels: list[str],
    oof_runs: list[dict[str, Any]],
    dropped_rows: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Create one CSV row per actual held-out prediction, plus fallback audits.

    TF-IDF contributes one OOF row per chunk per seed (five by default).
    DistilBERT contributes one OOF row per chunk. Other and threshold-dropped
    classes receive one explicit non-model audit row per chunk.
    """
    class_prob_columns = [f"prob__{label}" for label in labels]
    output_rows: list[dict[str, Any]] = []

    for run in oof_runs:
        row_index = int(run["row_index"])
        row = rows[row_index]
        probabilities = np.asarray(run["probabilities"], dtype=np.float64)
        predicted_index = int(np.argmax(probabilities))
        predicted_topic = labels[predicted_index]
        confidence_value = float(probabilities[predicted_index])
        true_topic = str(row["true_topic"])
        record = {
            "chunk_id": int(row["chunk_id"]),
            "chunk_id_variant": TRAINING_VARIANT,
            "source": str(row["source"]),
            "page": int(row["page"]),
            "true_topic": true_topic,
            "predicted_topic": str(predicted_topic),
            "topic_confidence": confidence_value,
            "needs_review": bool(
                confidence_value < float(config.CLASSIFIER_CONF_THRESHOLD)
                or predicted_topic != true_topic
            ),
            "fold_assignments": f"{int(run['seed'])}:{int(run['fold'])}",
            "cv_seed": int(run["seed"]),
            "cv_fold": int(run["fold"]),
            "prediction_status": "out_of_fold",
        }
        for class_index, label in enumerate(labels):
            record[f"prob__{label}"] = float(probabilities[class_index])
        output_rows.append(record)

    def add_non_model_row(row: dict[str, Any], predicted_topic: str,
                          confidence_value: float, needs_review: bool,
                          status: str) -> None:
        record = {
            "chunk_id": int(row["chunk_id"]),
            "chunk_id_variant": TRAINING_VARIANT,
            "source": str(row["source"]),
            "page": int(row["page"]),
            "true_topic": str(row["true_topic"]),
            "predicted_topic": str(predicted_topic),
            "topic_confidence": float(confidence_value),
            "needs_review": bool(needs_review),
            "fold_assignments": "",
            "cv_seed": np.nan,
            "cv_fold": np.nan,
            "prediction_status": status,
        }
        for label in labels:
            record[f"prob__{label}"] = np.nan
        output_rows.append(record)

    for row in fallback_rows:
        add_non_model_row(
            row, FALLBACK_TOPIC, 1.0, False,
            "fallback_excluded_from_classifier",
        )

    for row in (dropped_rows or []):
        add_non_model_row(
            row, "UNTRAINED_CLASS", 0.0, True,
            "class_excluded_by_minimums",
        )

    columns = _OOF_COLUMNS_BASE + ["cv_seed", "cv_fold"] + class_prob_columns
    frame = pd.DataFrame(output_rows, columns=columns)
    return frame.sort_values(
        ["source", "page", "chunk_id", "cv_seed", "cv_fold"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)


def _page_probability_map(
    rows: list[dict[str, Any]],
    probabilities: np.ndarray,
    labels: list[str],
    fallback_rows: list[dict[str, Any]],
    dropped_rows: list[dict[str, Any]] | None = None,
) -> dict[tuple[str, int], tuple[str, float]]:
    """Aggregate 180_40 chunk OOF probabilities into one prediction per page."""
    grouped: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for row, probs in zip(rows, probabilities):
        grouped[(str(row["source"]), int(row["page"]))].append(probs)

    result: dict[tuple[str, int], tuple[str, float]] = {}
    for key, page_probabilities in grouped.items():
        mean_probabilities = np.mean(np.vstack(page_probabilities), axis=0)
        predicted_index = int(np.argmax(mean_probabilities))
        result[key] = (
            labels[predicted_index],
            float(mean_probabilities[predicted_index]),
        )

    for row in fallback_rows:
        result[(str(row["source"]), int(row["page"]))] = (FALLBACK_TOPIC, 1.0)
    for row in (dropped_rows or []):
        result[(str(row["source"]), int(row["page"]))] = ("UNTRAINED_CLASS", 0.0)
    return result


def _update_all_metadata(
    oof_frame: pd.DataFrame,
    page_predictions: dict[tuple[str, int], tuple[str, float]],
) -> dict[str, str]:
    """Attach OOF audit fields to each variant's index metadata JSONL."""
    outputs: dict[str, str] = {}
    probability_columns = [column for column in oof_frame.columns if column.startswith("prob__")]
    oof_model_rows = oof_frame[oof_frame["prediction_status"] == "out_of_fold"]
    aggregated_oof: dict[int, dict[str, Any]] = {}
    for chunk_id, group in oof_model_rows.groupby("chunk_id", sort=False):
        mean_probabilities = group[probability_columns].mean(axis=0).to_numpy(dtype=np.float64)
        predicted_index = int(np.argmax(mean_probabilities))
        labels = [column[len("prob__"):] for column in probability_columns]
        predicted_topic = labels[predicted_index]
        confidence_value = float(mean_probabilities[predicted_index])
        true_topic = str(group.iloc[0]["true_topic"])
        aggregated_oof[int(chunk_id)] = {
            "predicted_topic": predicted_topic,
            "topic_confidence": confidence_value,
            "needs_review": bool(
                confidence_value < float(config.CLASSIFIER_CONF_THRESHOLD)
                or predicted_topic != true_topic
            ),
        }
    non_model_oof = {
        int(row.chunk_id): row
        for row in oof_frame[oof_frame["prediction_status"] != "out_of_fold"].itertuples(index=False)
    }

    for variant in config.CHUNK_VARIANTS:
        path = Path(config.DATA_INDEX) / config.META_TEMPLATE.format(
            chunk_variant=variant
        )
        if not path.is_file():
            raise FileNotFoundError(
                f"Metadata missing for {variant}: {path}. Rebuild Stage 2a indexes first."
            )
        metadata: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path.name}, line {line_number}") from exc

                source = str(item["source"])
                page = int(item["page"])
                topic = str(item.get("topic", ""))
                is_other = bool(item.get("is_fallback_topic", False)) or topic.casefold() == "other"

                if is_other:
                    predicted_topic = FALLBACK_TOPIC
                    confidence_value = 1.0
                    needs_review = False
                elif variant == TRAINING_VARIANT:
                    chunk_id = int(item["chunk_id"])
                    if chunk_id in aggregated_oof:
                        prediction = aggregated_oof[chunk_id]
                        predicted_topic = str(prediction["predicted_topic"])
                        confidence_value = float(prediction["topic_confidence"])
                        needs_review = bool(prediction["needs_review"])
                    elif chunk_id in non_model_oof:
                        prediction = non_model_oof[chunk_id]
                        predicted_topic = str(prediction.predicted_topic)
                        confidence_value = float(prediction.topic_confidence)
                        needs_review = bool(prediction.needs_review)
                    else:
                        # A base-variant chunk without an OOF/audit row is not
                        # silently assigned a model prediction. Keep it visible.
                        predicted_topic = "UNTRAINED_CLASS"
                        confidence_value = 0.0
                        needs_review = True
                else:
                    key = (source, page)
                    if key in page_predictions:
                        predicted_topic, confidence_value = page_predictions[key]
                        needs_review = bool(
                            confidence_value < float(config.CLASSIFIER_CONF_THRESHOLD)
                            or predicted_topic != topic
                        )
                    else:
                        # A page can be absent from 180_40 (e.g. an empty page)
                        # but still occur as part of a merged slide chunk.
                        predicted_topic = "UNTRAINED_CLASS"
                        confidence_value = 0.0
                        needs_review = True

                item["predicted_topic"] = str(predicted_topic)
                item["topic_confidence"] = float(confidence_value)
                item["needs_review"] = bool(needs_review)
                metadata.append(item)

        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in metadata:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        temporary_path.replace(path)
        outputs[variant] = str(path)

    return outputs


def _probabilities_from_saved_oof(
    oof_frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    labels: list[str],
) -> np.ndarray:
    """Reconstruct one mean OOF probability vector per eligible base chunk."""
    required = {
        "chunk_id", "source", "page", "true_topic",
        "prediction_status",
    }
    missing = required.difference(oof_frame.columns)
    if missing:
        raise ValueError(
            f"Saved OOF CSV is missing required columns: {sorted(missing)}"
        )

    probability_columns = [f"prob__{label}" for label in labels]
    missing_probabilities = [
        column for column in probability_columns
        if column not in oof_frame.columns
    ]
    if missing_probabilities:
        raise ValueError(
            "Saved OOF CSV does not contain the current class probability "
            f"columns: {missing_probabilities}. Do not rerun CV blindly; inspect "
            "whether the labels changed since the OOF file was created."
        )

    held_out = oof_frame[
        oof_frame["prediction_status"].astype(str) == "out_of_fold"
    ].copy()
    if held_out.empty:
        raise ValueError("Saved OOF CSV contains no out_of_fold prediction rows.")

    held_out["chunk_id"] = pd.to_numeric(
        held_out["chunk_id"], errors="raise"
    ).astype(int)
    held_out["page"] = pd.to_numeric(held_out["page"], errors="raise").astype(int)

    grouped = {
        int(chunk_id): group
        for chunk_id, group in held_out.groupby("chunk_id", sort=False)
    }
    expected_ids = {int(row["chunk_id"]) for row in rows}
    actual_ids = set(grouped)
    missing_ids = sorted(expected_ids - actual_ids)
    extra_ids = sorted(actual_ids - expected_ids)
    if missing_ids or extra_ids:
        raise ValueError(
            "Saved OOF chunk IDs do not match the current eligible 180_40 data. "
            f"Missing={missing_ids[:10]}, extra={extra_ids[:10]}. "
            "Check whether chunks or labels changed after CV."
        )

    probabilities = np.zeros((len(rows), len(labels)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        chunk_id = int(row["chunk_id"])
        group = grouped[chunk_id]
        first = group.iloc[0]
        expected_identity = (
            str(row["source"]), int(row["page"]), str(row["true_topic"])
        )
        saved_identity = (
            str(first["source"]), int(first["page"]), str(first["true_topic"])
        )
        if saved_identity != expected_identity:
            raise ValueError(
                f"Saved OOF identity mismatch for chunk_id={chunk_id}: "
                f"saved={saved_identity!r}, current={expected_identity!r}."
            )

        values = group[probability_columns].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite saved OOF probabilities for chunk_id={chunk_id}."
            )
        probabilities[row_index] = values.mean(axis=0)

    print(
        f"Resumed OOF probabilities for {len(rows)} eligible chunks from "
        f"{len(held_out)} saved held-out rows; CV was not rerun."
    )
    return probabilities


def resume_training_from_oof() -> dict[str, Any]:
    """Skip CV, retrain the selected production model, then refresh metadata."""
    _set_random_seeds(int(config.SEED))

    summary_path = Path(config.EVAL_DIR) / "classifier_cv_summary.csv"
    oof_path = Path(config.DATA_PROCESSED) / "oof_predictions.csv"
    if not summary_path.is_file() or not oof_path.is_file():
        raise FileNotFoundError(
            "Resume requires both eval/classifier_cv_summary.csv and "
            "data/processed/oof_predictions.csv from the completed CV run."
        )

    summary = pd.read_csv(summary_path, encoding="utf-8-sig")
    required_summary = {"model", "accuracy_mean", "macro_f1_mean"}
    if not required_summary.issubset(summary.columns):
        raise ValueError(
            f"Classifier CV summary is missing columns: "
            f"{sorted(required_summary - set(summary.columns))}"
        )
    best_model = _select_best_model(summary)

    prepared = _prepare_training_data(
        drop_title=bool(config.CLASSIFIER_DROP_TITLE)
    )
    rows, fallback_rows = prepared["rows"], prepared["fallback_rows"]
    kept_rows, labels, class_counts, dropped_rows = _filter_classes(rows)

    oof_frame = pd.read_csv(oof_path, encoding="utf-8-sig")
    best_probabilities = _probabilities_from_saved_oof(
        oof_frame=oof_frame, rows=kept_rows, labels=labels
    )
    page_predictions = _page_probability_map(
        rows=kept_rows,
        probabilities=best_probabilities,
        labels=labels,
        fallback_rows=fallback_rows,
        dropped_rows=dropped_rows,
    )
    best_rows = summary[summary["model"].astype(str) == best_model]
    if best_rows.empty:
        raise ValueError(f"Selected model {best_model!r} is absent from CV summary.")
    best_summary = best_rows.iloc[0].to_dict()

    print(
        f"Resume selected model: {best_model}. Production retraining uses "
        f"all {len(kept_rows)} eligible labeled chunks; no CV will run."
    )

    # Persist the production model BEFORE touching retrieval metadata.
    _save_label_maps(labels)
    if best_model == "tfidf_logreg":
        _train_final_tfidf(kept_rows, labels)
    elif best_model == "distilbert":
        _train_final_distilbert(kept_rows, labels)
    else:
        raise ValueError(f"Unsupported saved best model: {best_model!r}")
    _write_classifier_meta(best_model, labels, best_summary)

    global _LOADED_CLASSIFIER
    _LOADED_CLASSIFIER = None
    print(
        f"Final model retrained on {len(kept_rows)} chunks and saved to "
        f"{config.BEST_CLASSIFIER_PATH}"
    )

    # Metadata refresh is deliberately after model persistence. If it fails,
    # the production classifier and its label/config files remain available.
    metadata_paths = _update_all_metadata(oof_frame, page_predictions)

    load_classifier()
    smoke_text = kept_rows[0]["text"]
    smoke_prediction = predict_topic(smoke_text)
    print(f"predict_topic() smoke test: {smoke_prediction!r}")

    return {
        "best_model": best_model,
        "class_labels": labels,
        "class_counts": class_counts,
        "cv_summary": summary,
        "oof_predictions": oof_frame,
        "metadata_outputs": metadata_paths,
        "model_path": str(config.BEST_CLASSIFIER_PATH),
        "smoke_test": smoke_prediction,
    }


def _write_results(
    metric_rows: list[dict[str, Any]],
    summary: pd.DataFrame,
    oof_frame: pd.DataFrame,
    title_drop_frame: pd.DataFrame | None,
) -> dict[str, str]:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "oof_predictions": Path(config.DATA_PROCESSED) / "oof_predictions.csv",
        "cv_results": Path(config.EVAL_DIR) / "classifier_cv_results.csv",
        "cv_summary": Path(config.EVAL_DIR) / "classifier_cv_summary.csv",
    }
    pd.DataFrame(metric_rows).to_csv(
        paths["cv_results"], index=False, encoding="utf-8-sig"
    )
    summary.to_csv(paths["cv_summary"], index=False, encoding="utf-8-sig")
    oof_frame.to_csv(paths["oof_predictions"], index=False, encoding="utf-8-sig")
    if title_drop_frame is not None:
        title_path = Path(config.EVAL_DIR) / "classifier_title_drop_comparison.csv"
        title_drop_frame.to_csv(title_path, index=False, encoding="utf-8-sig")
        paths["title_drop_comparison"] = title_path
    return {key: str(value) for key, value in paths.items()}


# ---------------------------------------------------------------------------
# Final full-data production model
# ---------------------------------------------------------------------------


def _save_label_maps(labels: list[str]) -> dict[str, int]:
    path = Path(config.BEST_CLASSIFIER_PATH)
    path.mkdir(parents=True, exist_ok=True)
    label2id = {label: index for index, label in enumerate(labels)}
    with (path / "label2id.json").open("w", encoding="utf-8") as handle:
        json.dump(label2id, handle, ensure_ascii=False, indent=2)
    return label2id


def _train_final_tfidf(
    rows: list[dict[str, Any]],
    labels: list[str],
) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    import joblib

    texts, y, _, _ = _encode_labels(rows, labels)
    vectorizer = TfidfVectorizer(
        max_features=int(config.TFIDF_MAX_FEATURES),
        ngram_range=tuple(config.TFIDF_NGRAM_RANGE),
        lowercase=True,
        sublinear_tf=bool(config.TFIDF_SUBLINEAR_TF),
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(
        max_iter=int(config.LOGREG_MAX_ITER),
        class_weight=getattr(config, "CLASSIFIER_CLASS_WEIGHT", "balanced"),
        C=float(getattr(config, "CLASSIFIER_C", 1.0)),
        random_state=int(config.SEED),
        solver="lbfgs",
    )
    classifier.fit(matrix, y)
    output_path = Path(config.BEST_CLASSIFIER_PATH)
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"vectorizer": vectorizer, "classifier": classifier, "labels": labels},
        output_path / "tfidf_logreg.joblib",
        compress=3,
    )


def _train_final_distilbert(
    rows: list[dict[str, Any]],
    labels: list[str],
) -> None:
    import torch
    from transformers import AutoTokenizer, Trainer

    texts, y, _, _ = _encode_labels(rows, labels)
    _set_random_seeds(int(config.DISTILBERT_SEED))
    tokenizer = AutoTokenizer.from_pretrained(config.DISTILBERT_MODEL_NAME)
    encodings = _encode_distilbert_texts(tokenizer, texts)
    dataset = _TokenizedDataset(encodings, y)
    model = _new_distilbert_model(len(labels), labels)
    output_path = Path(config.BEST_CLASSIFIER_PATH)
    output_path.mkdir(parents=True, exist_ok=True)

    Path(config.DATA_PROCESSED).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="roleA_final_distilbert_", dir=str(config.DATA_PROCESSED)
    ) as temporary_dir:
        arguments = _make_training_arguments(
            temporary_dir, int(config.DISTILBERT_SEED)
        )
        trainer_parameters = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": arguments,
            "train_dataset": dataset,
        }
        if "processing_class" in trainer_parameters:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_parameters:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = Trainer(**trainer_kwargs)
        trainer.train()
        trainer.save_model(str(output_path))
        tokenizer.save_pretrained(str(output_path))

    del trainer, model, dataset, encodings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Pandas scalar values into standard JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    return value


def _write_classifier_meta(
    model_type: str,
    labels: list[str],
    best_summary: dict[str, Any],
) -> None:
    path = Path(config.BEST_CLASSIFIER_PATH)
    path.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_type": model_type,
        "labels": labels,
        "base_chunk_variant": TRAINING_VARIANT,
        "drop_title": bool(config.CLASSIFIER_DROP_TITLE),
        "confidence_threshold": float(config.CLASSIFIER_CONF_THRESHOLD),
        "cv_folds": int(config.CV_FOLDS),
        "random_seeds": [int(seed) for seed in config.RANDOM_SEEDS],
        "distilbert_folds": int(config.DISTILBERT_FOLDS),
        "distilbert_seed": int(config.DISTILBERT_SEED),
        "split_group_by": list(config.SPLIT_GROUP_BY),
        "selection_metric": "mean_macro_f1",
        "cv_summary": best_summary,
    }
    with (path / "classifier_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(metadata), handle, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Public training API
# ---------------------------------------------------------------------------


def train_topic_classifier() -> dict[str, Any]:
    """Run grouped CV for both required models, save best OOF, and retrain all.

    Production training uses config.CLASSIFIER_DROP_TITLE (False by default).
    If the selected model's mean CV accuracy exceeds 95%, an explicit warning
    is printed and the selected architecture is evaluated again with titles
    removed for an apples-to-apples diagnostic comparison.
    """
    _set_random_seeds(int(config.SEED))
    prepared = _prepare_training_data(drop_title=bool(config.CLASSIFIER_DROP_TITLE))
    rows, fallback_rows = prepared["rows"], prepared["fallback_rows"]
    kept_rows, labels, class_counts, dropped_rows = _filter_classes(rows)
    _validate_grouped_cv(kept_rows, labels, int(config.CV_FOLDS))
    _validate_grouped_cv(kept_rows, labels, int(config.DISTILBERT_FOLDS))

    print(
        f"\nTraining data: {len(kept_rows)} chunks across {len(labels)} classes; "
        f"{len({(row['source'], row['page']) for row in kept_rows})} unique pages."
    )
    print(
        f"Fallback 'Other': {len(fallback_rows)} chunks — excluded from classifier training."
    )
    if dropped_rows:
        print(
            f"Additional chunks excluded because their classes failed minimums: "
            f"{len(dropped_rows)}. Their metadata prediction will be UNTRAINED_CLASS "
            "with needs_review=True."
        )
    print(
        "Leakage prevention: StratifiedGroupKFold grouped by "
        f"{list(config.SPLIT_GROUP_BY)}. Chunks from the same (source, page) "
        "remain in one fold."
    )

    tfidf_result = _run_tfidf_cv(
        kept_rows, labels, drop_title=bool(config.CLASSIFIER_DROP_TITLE), collect_oof=True
    )
    distilbert_result = _run_distilbert_cv(
        kept_rows, labels, drop_title=bool(config.CLASSIFIER_DROP_TITLE), collect_oof=True
    )

    metric_rows = tfidf_result["metrics"] + distilbert_result["metrics"]
    summary = _summarise_metrics(metric_rows)
    print("\nClassifier CV summary (mean ± standard deviation):")
    display_summary = summary.copy()
    for metric in ("accuracy", "macro_f1"):
        display_summary[f"{metric}_mean_std"] = display_summary.apply(
            lambda row: f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}",
            axis=1,
        )
    print(display_summary.to_string(index=False))

    best_model = _select_best_model(summary)
    best_result = tfidf_result if best_model == "tfidf_logreg" else distilbert_result
    best_probabilities = best_result["oof_probabilities"]
    _, y_true, _, _ = _encode_labels(kept_rows, labels)
    _print_oof_report(
        "TF-IDF + Logistic Regression",
        y_true,
        np.argmax(tfidf_result["oof_probabilities"], axis=1),
        labels,
    )
    _print_oof_report(
        "DistilBERT",
        y_true,
        np.argmax(distilbert_result["oof_probabilities"], axis=1),
        labels,
    )

    best_row = summary[summary["model"] == best_model].iloc[0].to_dict()
    title_drop_comparison = None
    highest_accuracy_row = summary.sort_values(
        "accuracy_mean", ascending=False, kind="stable"
    ).iloc[0]
    if float(highest_accuracy_row["accuracy_mean"]) > 0.95:
        diagnostic_model = str(highest_accuracy_row["model"])
        print(
            "\nWARNING: classifier CV accuracy exceeds 95%. This can indicate "
            "adjacent-page similarity or repeated slide structure, not necessarily "
            "strong generalisation to unseen lecture material. Running a title-dropped "
            f"comparison for {diagnostic_model} to test whether slide titles are "
            "driving the result."
        )
        title_dropped_prepared = _prepare_training_data(drop_title=True)
        title_rows = [
            row for row in title_dropped_prepared["rows"]
            if row["true_topic"] in set(labels)
        ]
        if diagnostic_model == "tfidf_logreg":
            title_result = _run_tfidf_cv(
                title_rows, labels, drop_title=True, collect_oof=False
            )
        else:
            title_result = _run_distilbert_cv(
                title_rows, labels, drop_title=True, collect_oof=False
            )
        title_drop_comparison = pd.DataFrame(title_result["metrics"])
        title_drop_comparison["comparison"] = "titles_dropped"
        title_drop_comparison["model"] = diagnostic_model
        original_rows = pd.DataFrame(
            [row for row in metric_rows if row["model"] == diagnostic_model]
        )
        original_rows["comparison"] = "titles_kept"
        title_drop_comparison = pd.concat(
            [original_rows, title_drop_comparison],
            ignore_index=True,
        )
        print("\nTitle-kept versus title-dropped CV results:")
        print(
            title_drop_comparison.groupby("comparison").agg(
                accuracy_mean=("accuracy", "mean"),
                accuracy_std=("accuracy", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_std=("macro_f1", "std"),
            ).to_string()
        )

    oof_frame = _make_oof_frame(
        rows=kept_rows,
        fallback_rows=fallback_rows,
        labels=labels,
        oof_runs=best_result["oof_runs"],
        dropped_rows=dropped_rows,
    )
    page_predictions = _page_probability_map(
        rows=kept_rows,
        probabilities=best_probabilities,
        labels=labels,
        fallback_rows=fallback_rows,
        dropped_rows=dropped_rows,
    )
    output_paths = _write_results(
        metric_rows=metric_rows,
        summary=summary,
        oof_frame=oof_frame,
        title_drop_frame=title_drop_comparison,
    )

    # Retrain and persist the production model BEFORE updating index metadata.
    # A metadata error must never prevent the model from being saved.
    _save_label_maps(labels)
    if best_model == "tfidf_logreg":
        _train_final_tfidf(kept_rows, labels)
    else:
        _train_final_distilbert(kept_rows, labels)

    _write_classifier_meta(best_model, labels, best_row)
    global _LOADED_CLASSIFIER
    _LOADED_CLASSIFIER = None
    print(
        f"Final model retrained on {len(kept_rows)} chunks and saved to "
        f"{config.BEST_CLASSIFIER_PATH}"
    )

    # Only after the production model is safely persisted do we refresh metadata.
    metadata_paths = _update_all_metadata(oof_frame, page_predictions)

    return {
        "best_model": best_model,
        "class_labels": labels,
        "class_counts": class_counts,
        "cv_results": pd.DataFrame(metric_rows),
        "cv_summary": summary,
        "oof_predictions": oof_frame,
        "title_drop_comparison": title_drop_comparison,
        "outputs": output_paths,
        "metadata_outputs": metadata_paths,
        "model_path": str(config.BEST_CLASSIFIER_PATH),
    }


# ---------------------------------------------------------------------------
# Production inference API
# ---------------------------------------------------------------------------


def load_classifier() -> None:
    """Load the final selected classifier and its tokenizer/label mapping."""
    global _LOADED_CLASSIFIER
    model_dir = Path(config.BEST_CLASSIFIER_PATH)
    meta_path = model_dir / "classifier_meta.json"
    label_path = model_dir / "label2id.json"
    if not meta_path.is_file() or not label_path.is_file():
        raise FileNotFoundError(
            f"Classifier artifacts are missing under {model_dir}. "
            "Run train_topic_classifier() first."
        )
    with meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    with label_path.open("r", encoding="utf-8") as handle:
        label2id = json.load(handle)
    model_type = metadata["model_type"]
    labels = [label for label, _ in sorted(label2id.items(), key=lambda item: int(item[1]))]

    if model_type == "tfidf_logreg":
        import joblib
        artifact_path = model_dir / "tfidf_logreg.joblib"
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Missing classifier artifact: {artifact_path}")
        artifacts = joblib.load(artifact_path)
        _LOADED_CLASSIFIER = {
            "model_type": model_type,
            "metadata": metadata,
            "labels": labels,
            "vectorizer": artifacts["vectorizer"],
            "classifier": artifacts["classifier"],
        }
    elif model_type == "distilbert":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        device = config.DEVICE
        model.to(device)
        model.eval()
        _LOADED_CLASSIFIER = {
            "model_type": model_type,
            "metadata": metadata,
            "labels": labels,
            "tokenizer": tokenizer,
            "model": model,
            "torch": torch,
            "device": device,
        }
    else:
        raise ValueError(f"Unknown saved classifier model_type: {model_type!r}")


def predict_topic(text: str) -> tuple[str, float]:
    """Predict one topic and its maximum class probability/confidence."""
    if not isinstance(text, str):
        raise TypeError("text must be a str.")
    if _LOADED_CLASSIFIER is None:
        load_classifier()
    assert _LOADED_CLASSIFIER is not None
    if bool(_LOADED_CLASSIFIER["metadata"].get("drop_title", False)):
        lines = text.splitlines()
        text = "\n".join(lines[1:]).strip() if len(lines) > 1 else text

    labels = _LOADED_CLASSIFIER["labels"]
    if _LOADED_CLASSIFIER["model_type"] == "tfidf_logreg":
        vector = _LOADED_CLASSIFIER["vectorizer"].transform([text])
        probabilities = _LOADED_CLASSIFIER["classifier"].predict_proba(vector)[0]
        classes = _LOADED_CLASSIFIER["classifier"].classes_
        aligned = np.zeros(len(labels), dtype=np.float64)
        for column, class_id in enumerate(classes):
            aligned[int(class_id)] = float(probabilities[column])
        predicted_index = int(np.argmax(aligned))
        return str(labels[predicted_index]), float(aligned[predicted_index])

    torch = _LOADED_CLASSIFIER["torch"]
    tokenizer = _LOADED_CLASSIFIER["tokenizer"]
    model = _LOADED_CLASSIFIER["model"]
    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=int(config.MAX_SEQ_LEN),
        return_tensors="pt",
    )
    inputs = {key: value.to(_LOADED_CLASSIFIER["device"]) for key, value in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
    predicted_index = int(np.argmax(probabilities))
    return str(labels[predicted_index]), float(probabilities[predicted_index])


# ---------------------------------------------------------------------------
# Command-line resume entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Resume Role A classifier finalization from saved OOF results."
    )
    parser.add_argument(
        "--resume-from-oof",
        action="store_true",
        help="Skip cross-validation; retrain production model from saved CV/OOF files and refresh metadata.",
    )
    args = parser.parse_args()
    if not args.resume_from_oof:
        parser.error("Specify --resume-from-oof to run the resume workflow.")
    resume_training_from_oof()
