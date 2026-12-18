"""Role A retrieval package with a switchable, lightweight stub.

The package-level import exposes only the shared Role A contract.  The real
retriever itself imports FAISS, SentenceTransformers, and model assets lazily;
importing this package does not load PyTorch.
"""

import config

if config.USE_STUB:
    from .stub import retrieve, list_topics
else:
    from .retriever import retrieve, list_topics

__all__ = ["retrieve", "list_topics"]
