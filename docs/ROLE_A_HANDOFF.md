# Role A — Final Handoff

**Project:** Personalised Adaptive Learning Assistant  
**Institution:** AASTMT — College of Artificial Intelligence  
**Role:** A — Knowledge Base, Retrieval, and Topic Classification  
**Last verified:** 17 December 2026

This document records the current Role A implementation and the artifacts prepared for integration with Roles B and C. It distinguishes the active configuration from experimental retrieval results. Role B and Role C own downstream API-consumption and application-integration tests.

## 1. Scope and corpus

Role A owns lecture-content preprocessing, approved page labels, chunk generation, retrieval indexes, retrieval evaluation, the topic classifier, and the handoff contract.

The current corpus contains six lecture PDFs and 254 original PDF pages. Preprocessing retained 241 page records and removed 13 non-content pages. Of the retained records, 239 are approved for the knowledge base and two are explicitly excluded by the review decision. Page numbers are 1-based, and the source PDF filename is retained for traceability.

## 2. Approved topic labels

`data/processed/topic_labels_review.csv` is the review source. Only rows explicitly approved through `include_in_kb` enter the knowledge base. Every included page must have a non-empty, valid `final_topic`. `weak_topic` is retained for audit and is not used as a fallback for an approved page.

Approved-page distribution:

| Final topic | Pages |
|---|---:|
| Information extraction (keyphrase, NER) | 1 |
| Introduction to NLP | 49 |
| NLP pipeline | 50 |
| Text classification | 73 |
| Text representation | 64 |
| Transformer anatomy | 2 |
| **Total** | **239** |

The two excluded rows remain in the review file for audit but are not chunked or indexed. The current corpus contains no `Other` fallback chunks.

## 3. Visual-only content: CNN diagram on page 38

Source page 38 of `2 Introduction to NLP (Part 2) - new - updated.pdf` contains a CNN model diagram but no extractable text in either PDF text extractor. The page remains approved under `Text classification`.

A manually reviewed description is stored in `data/processed/page_visual_descriptions.jsonl`. It describes the 7 × 5 sentence matrix, filter region sizes 2, 3, and 4, two filters per region size, six feature maps, activation, 1-max pooling, concatenation into a feature vector, and softmax classification. The chunking loader validates source, page ID, approval, and topic before appending the description to page text.

The description was verified in all three chunk variants. This is a targeted, manually authored visual description, not general OCR or automatic image understanding.

## 4. Chunking and coverage

| Variant | Chunks | Average words per chunk |
|---|---:|---:|
| `180_40` | 240 | 49.75 |
| `45_10` | 423 | 32.48 |
| `slide` | 166 | 71.68 |

Word-based chunks do not cross source-page boundaries. Slide chunks may merge adjacent short pages and record their members in `merged_from_pages`; a merged chunk inherits the topic of its first page. IDs are deterministic and variant-specific.

Final coverage audit:

| Audit | `180_40` | `45_10` | `slide` |
|---|---:|---:|---:|
| Approved pages covered | 239 | 239 | 239 |
| Missing pages | 0 | 0 | 0 |
| Unexpected pages | 0 | 0 | 0 |
| Primary-page topic mismatches | 0 | 0 | 0 |
| CNN page-38 description found | Yes | Yes | Yes |

Never compare or reuse a `chunk_id` across variants. Page references remain 1-based.

## 5. Retrieval indexes

The index build completed for all variants and both dense models. The 15 expected artifacts are three BM25 indexes, three TF-IDF indexes, three metadata JSONL files, three FAISS MiniLM indexes, and three FAISS BGE indexes.

| Variant | Chunks | Topics | Fallback chunks | TF-IDF features |
|---|---:|---:|---:|---:|
| `180_40` | 240 | 6 | 0 | 9,567 |
| `45_10` | 423 | 6 | 0 | 9,567 |
| `slide` | 166 | 6 | 0 | 9,624 |

Each metadata file has the same number of rows as its matching chunk file. Metadata `topic` is sourced from the approved `final_topic` labels.

Dense models:
- MiniLM: `sentence-transformers/all-MiniLM-L6-v2`
- BGE: `BAAI/bge-small-en-v1.5`

The configured BGE query prefix is applied to BGE queries only.

## 6. Retrieval evaluation

The final evaluation contains 30 verified questions: 20 tuning and 10 held-out test questions. It completed 360 retrieval calls across 12 method/model/variant configurations and produced 96 aggregate metric rows for k = 1, 3, 5, and 10. Metrics are calculated over ranked unique `(source, page)` pairs. Chunks from the same page are deduplicated; merged slide-chunk scores are attributed to pages recorded in `merged_from_pages`.

### Selected results at k = 3

| Configuration | Tuning accuracy | Tuning recall | Tuning MRR | Test accuracy | Test recall | Test MRR |
|---|---:|---:|---:|---:|---:|---:|
| Dense BGE, `180_40` | 1.00 | 1.00 | 0.8583 | 1.00 | 1.00 | **0.9333** |
| Dense BGE, `45_10` | 0.95 | 0.95 | **0.8792** | 1.00 | 1.00 | 0.8833 |
| Dense MiniLM, `180_40` | 0.90 | 0.90 | 0.7854 | 1.00 | 1.00 | 0.8833 |
| BM25, `180_40` | 0.95 | 0.95 | 0.8700 | 0.90 | 0.90 | 0.8700 |

Dense BGE + `180_40` achieved the highest observed test MRR at k=3. Dense BGE + `45_10` achieved the highest tuning MRR at k=3. The 10-question test split is small; these are project-comparison results, not guarantees of future performance. The saved CSV files are the authoritative detailed results.

## 7. Production configuration and chunk-ID stability

The inspected configuration is retained without changes:

| Setting | Current value |
|---|---|
| `CHUNK_VARIANT_ACTIVE` | `45_10` |
| `RETRIEVAL_METHOD` | `bm25` |
| `PRIMARY_MODEL_KEY` | `minilm` |
| `DEFAULT_K` | `3` |
| `CLASSIFIER_BASE_VARIANT` | `180_40` |
| `CLASSIFIER_CONF_THRESHOLD` | `0.60` |
| `CLASSIFIER_DROP_TITLE` | `False` |
| `USE_STUB` | `True` |

The experimental winner and active production configuration are different. The active variant remains `45_10` with BM25 to preserve the current Role B chunk-ID contract. Switching `CHUNK_VARIANT_ACTIVE` changes chunk IDs and must be coordinated with Role B. `PRIMARY_MODEL_KEY` is the dense fallback model key; it does not override the active BM25 method.

`USE_STUB=True` remains the current package integration setting. Role C must coordinate `USE_STUB=False` and restart its application process before using real package-level exports.

## 8. Topic classifier

The classifier trains on `180_40` and uses only approved `final_topic` labels. Classes below either minimum (`MIN_CLASS_CHUNKS=15` or `MIN_CLASS_PAGES=5`) remain in the retrieval corpus but are excluded from classifier fitting.

| Topic | Chunks | Unique pages | Training status |
|---|---:|---:|---|
| Introduction to NLP | 49 | 49 | Included |
| NLP pipeline | 50 | 50 | Included |
| Text classification | 74 | 73 | Included |
| Text representation | 64 | 64 | Included |
| Information extraction (keyphrase, NER) | 1 | 1 | Excluded: below minimum |
| Transformer anatomy | 2 | 2 | Excluded: below minimum |
| **Total** | **240** | **239** | **237 chunks trained** |

The four-class training set contains 237 chunks from 236 unique pages. Three chunks from the two undersized classes are excluded from fitting.

Grouped cross-validation uses `StratifiedGroupKFold` grouped by `(source, page)`.

| Model | Fold runs | Accuracy mean | Accuracy std | Macro-F1 mean | Macro-F1 std |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 25 (5 folds × 5 seeds) | **0.9045** | 0.0414 | **0.9032** | 0.0415 |
| DistilBERT | 5 | 0.4133 | 0.0281 | 0.2959 | 0.0475 |

TF-IDF + Logistic Regression was selected by mean macro-F1 and retrained on all eligible chunks. Its combined held-out OOF report showed accuracy 0.9030 and macro-F1 0.9022; grouped CV mean and standard deviation are the primary model-comparison figures.

`oof_predictions.csv` contains 1,188 rows: 1,185 `out_of_fold` rows (237 chunks × five seeds) and three `class_excluded_by_minimums` rows. OOF predictions were propagated to all three metadata variants. The three excluded chunks are marked as untrained and require review rather than receiving fabricated predictions.

## 9. Retrieval contract and integration ownership

The documented public contract is:

```python
retrieve(query: str, k: int = 3, topic: str | None = None) -> list[dict]
list_topics() -> list[str]
```

Each result dictionary contains `chunk_id` (Python `int`, variant-specific), `source` (`str`), `page` (Python `int`, 1-based), `topic` (`str`, canonical approved label), `text` (`str`), and `score` (Python `float`, method-specific relevance score).

The internal experimental interface is:

```python
retrieve_with(query, k=3, topic=None, method=None, model_key=None, variant=None)
```

The agreed contract specifies case-insensitive topic filtering before top-k, an empty result for non-positive k or unknown topics, and exclusion of `Other` from `list_topics()`. Retrieval scores are not calibrated probabilities.

**Separate Role A API contract and edge-case tests were intentionally skipped in this finalisation pass.** Role B and Role C own tests of actual API consumption, preservation of source chunk IDs, and evidence display. This handoff documents the contract; it does not claim downstream integration tests have passed.

### Role B responsibilities
- Consume the active variant's chunk IDs without silently switching variants.
- Pass retrieved text and source information to generation and assessment components.
- Preserve `chunk_id` when storing source references.
- Treat `topic` as the canonical approved label, not `predicted_topic`.

### Role C responsibilities
- Coordinate `USE_STUB=False` before importing real package-level exports, then restart the application process.
- Populate topic selectors from `list_topics()`.
- Display source filename, 1-based page, topic, and supporting text.
- Treat retrieval score as a relevance indicator, not a probability.

## 10. Rebuild instructions

Run from the project root in the `reliable-ai` environment. PyTorch 2.6.0+cu124 is installed separately and must not be replaced through `requirements_roleA.txt`.

```powershell
conda activate reliable-ai
Set-Location "C:\AAST\Lectures\Natural Language\Final-Project"
python -m compileall -q config.py retrieval
python -c "from retrieval.chunking import build_chunks; build_chunks()"
python -m retrieval.build_index
python -c "from retrieval.classifier import train_topic_classifier; result=train_topic_classifier(); print(result['best_model'])"
python -m retrieval.evaluation --run
```

Chunk rebuilding requires the current `cleaned_pages.csv`, reviewed `topic_labels_review.csv`, and `page_visual_descriptions.jsonl`. Full PDF preprocessing requires the original PDFs in `data/raw/`, which are deliberately excluded from the submission bundle. `python -m retrieval.build_index --train` rebuilds indexes before classifier training; use the direct classifier function when current indexes are already valid.

## 11. Known limitations

- Only six final topic values have approved pages; two classes are below classifier training minimums.
- DistilBERT performed substantially worse than TF-IDF + Logistic Regression on the available corpus.
- Retrieval test metrics are based on 10 held-out questions.
- The CNN diagram on page 38 has a reviewed manual description; general OCR is not implemented.
- Supplementary notebook ingestion remains disabled.
- BM25 can work well for exact lecture terminology; dense retrieval may help for semantic paraphrases.
- Some chunk text represents only part of a larger concept; downstream generation should preserve source-page evidence.
- Lecture-derived text in chunks and metadata is for authorised private project use. Do not publish lecture PDFs or extracted content without permission.

## 12. Definition of Done and remaining ownership

- [x] Six source PDFs inventoried and preprocessing outputs generated.
- [x] Page-level extractor comparison and cleaning implemented.
- [x] Approved `final_topic` labels and `include_in_kb` decisions validated.
- [x] CNN visual description added and validated for source page 38.
- [x] Three chunk variants rebuilt and all approved pages covered.
- [x] All 15 retrieval index artifacts rebuilt.
- [x] Retrieval evaluation completed: 30 verified questions, 360 calls, 96 metric rows.
- [x] Grouped classifier CV completed and TF-IDF + Logistic Regression saved.
- [x] OOF predictions propagated to all three metadata variants.
- [x] Handoff contract and downstream responsibilities documented.
- [ ] Run the updated notebook top-to-bottom and save refreshed outputs.
- [ ] Build and inspect the final submission ZIP.
- [ ] Role B and Role C complete downstream API-consumption and application-integration tests.

Separate Role A API contract/edge-case testing is intentionally left to Role B and Role C.
