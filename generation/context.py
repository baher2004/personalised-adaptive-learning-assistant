"""Choosing lecture chunks for the LLM, using Part A's retrieve() exactly as delivered.

Part A's package exports a stub by default (config.USE_STUB = True), so Parts B/C import
the REAL retriever module directly. Part A's files are not changed.
"""
import bc_config as C
from retrieval.retriever import retrieve, list_topics  # real BM25 retriever (45_10 chunks)


def useful(chunks):
    """Drop slide-title-only chunks (fewer than MIN_CHUNK_WORDS words)."""
    return [c for c in chunks if len(c["text"].split()) >= C.MIN_CHUNK_WORDS]


def learning_topics():
    """The topics the tutor teaches: Part A's real topics that we kept (decision D5)."""
    available = set(list_topics())
    return [t for t in C.LEARNING_TOPICS if t in available]


def context_for_explanation(topic, query=None, k=None):
    """Chunks for an explanation. The query is the topic name, or what the student got wrong."""
    k = k or C.CONTEXT_K
    results = retrieve(query or topic, k=k * 3, topic=topic)
    return useful(results)[:k]


def topic_pool(topic):
    """All useful chunks of a topic, in retrieval order. We rotate through them for questions."""
    return useful(retrieve(topic, k=C.CANDIDATE_POOL_K, topic=topic))


def context_for_question(topic, used_focus_ids=()):
    """Pick a lecture chunk not used before as the 'focus', then retrieve its neighbours.

    This keeps questions varied (not always the same top-3 chunks) and still uses retrieval.
    Returns (focus_chunk_id, chunks).
    """
    pool = topic_pool(topic)
    fresh = [c for c in pool if c["chunk_id"] not in set(used_focus_ids)] or pool
    focus = fresh[0]
    neighbours = retrieve(focus["text"], k=C.CONTEXT_K * 3, topic=topic)
    chunks = [focus] + [c for c in useful(neighbours) if c["chunk_id"] != focus["chunk_id"]]
    return focus["chunk_id"], chunks[:C.CONTEXT_K]


def format_context(chunks):
    """Number every chunk so the model can cite it as [chunk N]."""
    return "\n\n".join(
        f"[chunk {c['chunk_id']}] ({c['source']}, page {c['page']})\n{c['text']}" for c in chunks
    )
