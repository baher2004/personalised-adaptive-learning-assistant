# Personalised Adaptive Learning Assistant — Role A

Role A provides the lecture knowledge base, preprocessing, reviewed page labels, chunking, retrieval indexes, retrieval evaluation, and topic classification for the AASTMT NLP final project.

## Current verified state

- 6 lecture PDFs / 254 original pages.
- 241 retained page records; 239 approved for the knowledge base.
- Chunk variants: `180_40` (240 chunks), `45_10` (423), `slide` (166).
- 15 retrieval index artifacts across TF-IDF, BM25, FAISS MiniLM, and FAISS BGE.
- Retrieval evaluation: 30 verified questions (20 tuning, 10 test), 360 retrieval calls, 96 aggregate metric rows.
- Production classifier: TF-IDF + Logistic Regression, trained on 237 eligible chunks across four classes.
- Manual CNN diagram description for lecture page 38: `data/processed/page_visual_descriptions.jsonl`.

See `docs/ROLE_A_HANDOFF.md` for detailed methods, results, configuration, limitations, and integration responsibilities.

## Environment

Use Conda environment `reliable-ai` with Python 3.11. PyTorch 2.6.0+cu124 is installed separately; do not replace it through `requirements_roleA.txt`.

```powershell
conda activate reliable-ai
Set-Location "C:\AAST\Lectures\Natural Language\Final-Project"
```

## Notebook

Open `notebooks/roleA.ipynb` in VS Code and select the `reliable-ai` kernel. Existing preprocessing, chunk, index, and classifier artifacts are reused by default. The retrieval evaluation cell loads the saved CSV results unless `FORCE_RERUN_EVALUATION = True`.

Run all notebook cells and save the notebook before submission. The final audit cell checks page coverage, visual-description propagation, chunk/metadata counts, classifier artifacts, OOF statuses, and evaluation files. It does not run Role A API contract tests.

## Useful commands

```powershell
python -m compileall -q config.py retrieval
python -c "from retrieval.chunking import build_chunks; build_chunks()"
python -m retrieval.build_index
python -c "from retrieval.classifier import train_topic_classifier; result=train_topic_classifier(); print(result['best_model'])"
python -m retrieval.evaluation --run
```

Full PDF preprocessing requires the original PDFs in `data/raw/`; they are not included in the submission archive.

## Integration ownership

Role B and Role C must test actual API consumption, preservation of source chunk IDs, and source-evidence display. Role A's finalisation pass documents the agreed contract but does not claim downstream API tests have passed.

## Distribution note

The private archive contains lecture-derived chunk text and retrieval metadata. Share it only with authorised project members/instructors. Do not publicly distribute source PDFs or extracted lecture content without permission.
