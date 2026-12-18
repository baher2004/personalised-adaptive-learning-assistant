"""Command-line entry point for rebuilding Role A artifacts.

Examples from the project root:
    python -m retrieval.build_index
    python -m retrieval.build_index --chunk-variant all
    python -m retrieval.build_index --train

`--train` first rebuilds all retrieval variants, then runs the Stage 2b topic
classifier pipeline. Classifier training updates OOF audit fields in all variant
metadata files, so it requires every variant's metadata to be present.
"""

from __future__ import annotations

import argparse

import config


def main(argv=None):
    """Build retrieval indexes and optionally train the topic classifier."""
    parser = argparse.ArgumentParser(
        description="Rebuild Role A retrieval indexes and optional classifier."
    )
    parser.add_argument(
        "--chunk-variant",
        default="all",
        choices=["all", *config.CHUNK_VARIANTS.keys()],
        help="Chunk variant to rebuild (default: all).",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Also run grouped CV and retrain the production topic classifier.",
    )
    args = parser.parse_args(argv)

    if args.train and args.chunk_variant != "all":
        parser.error(
            "--train requires --chunk-variant all because classifier OOF metadata "
            "is propagated to every chunk variant."
        )

    from retrieval.indexing import build_indexes

    variants = None if args.chunk_variant == "all" else [args.chunk_variant]
    result = build_indexes(variants=variants)

    print("\nRetrieval index rebuild completed.")
    print(result["summary"].to_string(index=False))

    if args.train:
        from retrieval.classifier import train_topic_classifier
        classifier_result = train_topic_classifier()
        print("\nClassifier training completed:", classifier_result["best_model"])

    return result


if __name__ == "__main__":
    main()
