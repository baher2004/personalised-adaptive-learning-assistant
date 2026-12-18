"""Central configuration for Role A of the Adaptive Learning Assistant.

All paths are rooted at this file's directory.  Importing this module does not
import PyTorch; the device is detected lazily when config.DEVICE is first read.
"""

from pathlib import Path


# ---------------------------------------------------------------------------
# Project paths (must be defined before any path that depends on them; ADD-5/L2)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_INDEX = ROOT / "data" / "index"
EVAL_DIR = ROOT / "eval"
MODELS_DIR = ROOT / "models"


# ---------------------------------------------------------------------------
# Reproducibility and topic definitions
# ---------------------------------------------------------------------------
SEED = 42

TOPICS = [
    "Introduction to NLP",
    "NLP pipeline",
    "Text representation",
    "Text classification",
    "Information extraction (keyphrase, NER)",
    "Chatbots",
    "RAG",
    "Transformer anatomy",
    "Text generation",
]

# Confirmed 1-based, inclusive page ranges from the Stage 1b-i slide-title
# review.  Pages outside these ranges receive the fallback label "Other".
SUBTOPIC_PAGE_RANGES = {
    "1 Introduction to NLP (Part 1) - new.pdf": {
        "NLP introduction, tasks and challenges": (6, 23),
        "Approaches and heuristics for NLP": (24, 24),
    },
    "2 Introduction to NLP (Part 2) - new - updated.pdf": {
        "Approaches and heuristics for NLP": (3, 29),
        "Machine and deep learning for NLP": (30, 45),
    },
    "3 NLP Pipeline.pdf": {
        "NLP pipeline and preprocessing": (3, 31),
        "Modeling, evaluation and case studies": (32, 55),
    },
    "4 Text Representation.pdf": {
        "Bag-of-Words and TF-IDF": (3, 18),
        "Word embeddings (CBOW/SkipGram)": (19, 41),
    },
    "5 Text Classification (Part 1) - updated2.pdf": {
        "Classical text classifiers": (3, 33),
        "Word embeddings (CBOW/SkipGram)": (34, 40),
    },
    "6 Text Classification (Part 2) - updated.pdf": {
        "Word embeddings (CBOW/SkipGram)": (3, 17),
        "Deep learning for text classification": (18, 46),
    },
}


def get_subtopics():
    """Return the sorted, distinct subtopic labels declared in page ranges."""
    return sorted(
        {
            subtopic
            for source_ranges in SUBTOPIC_PAGE_RANGES.values()
            for subtopic in source_ranges
        }
    )


# A file-level prior is used only as weak-label evidence; it is not the final
# source of truth after manual review.  Keys are exact PDF basenames.
FILE_TOPIC_PRIOR = {
    "1 Introduction to NLP (Part 1) - new.pdf": "Introduction to NLP",
    "2 Introduction to NLP (Part 2) - new - updated.pdf": "Introduction to NLP",
    "3 NLP Pipeline.pdf": "NLP pipeline",
    "4 Text Representation.pdf": "Text representation",
    "5 Text Classification (Part 1) - updated2.pdf": "Text classification",
    "6 Text Classification (Part 2) - updated.pdf": "Text classification",
}

# Case-insensitive regular expressions used as weak-label evidence.  The
# labeling module will combine these with FILE_TOPIC_PRIOR and page context.
TOPIC_KEYWORD_RULES = {
    "Introduction to NLP": [
        r"\bnatural language processing\b",
        r"\bwhat is (?:human )?language\b",
        r"\bbuilding blocks of language\b",
        r"\bambiguity\b",
        r"\bnlp tasks?\b",
    ],
    "NLP pipeline": [
        r"\bnlp pipeline\b",
        r"\btokeni[sz]ation\b",
        r"\bnormalization\b",
        r"\bstop ?words?\b",
        r"\bstemming\b",
        r"\blemmati[sz]ation\b",
        r"\bpart[- ]of[- ]speech\b",
        r"\bdependency parsing\b",
    ],
    "Text representation": [
        r"\btext representation\b",
        r"\bbag[- ]of[- ]words\b",
        r"\btf[- ]?idf\b",
        r"\bone[- ]hot encoding\b",
        r"\bword embeddings?\b",
        r"\bword2vec\b",
        r"\bcosine similarity\b",
        r"\bvectori[sz]ation\b",
    ],
    "Text classification": [
        r"\btext classification\b",
        r"\bnaive bayes\b",
        r"\blogistic regression\b",
        r"\bsupport vector machine\b",
        r"\b(?:cnn|convolutional neural network)\b",
        r"\b(?:lstm|long short[- ]term memory)\b",
        r"\bsupervised classification\b",
    ],
    "Information extraction (keyphrase, NER)": [
        r"\binformation extraction\b",
        r"\bnamed entity recognition\b",
        r"\bner\b",
        r"\bkey ?phrases?\b",
        r"\bentity extraction\b",
        r"\brelation extraction\b",
    ],
    "Chatbots": [
        r"\bchatbots?\b",
        r"\bconversational agents?\b",
        r"\bdialog(?:ue)? systems?\b",
        r"\bintents?\b",
        r"\bslot filling\b",
    ],
    "RAG": [
        r"\bretrieval[- ]augmented generation\b",
        r"\brag\b",
        r"\bvector databases?\b",
        r"\bretrievers?\b",
        r"\bgrounded generation\b",
    ],
    "Transformer anatomy": [
        r"\btransformer anatomy\b",
        r"\bself[- ]attention\b",
        r"\bmulti[- ]head attention\b",
        r"\bpositional encoding\b",
        r"\btransformer encoder\b",
        r"\btransformer decoder\b",
    ],
    "Text generation": [
        r"\btext generation\b",
        r"\blanguage generation\b",
        r"\bautoregressive\b",
        r"\bbeam search\b",
        r"\btop[- ][kp] sampling\b",
        r"\bnucleus sampling\b",
        r"\bdecoding strategy\b",
    ],
}


# ---------------------------------------------------------------------------
# Dataset extraction, cleaning, and filtering
# ---------------------------------------------------------------------------
# The three samples are known page locations supplied in the project brief.
# Page numbers in this configuration are 1-based.
PDF_COMPARISON_SAMPLE_PAGES = {
    "plain": ("1 Introduction to NLP (Part 1) - new.pdf", 4),
    "bullets": ("1 Introduction to NLP (Part 1) - new.pdf", 5),
    "formula": ("4 Text Representation.pdf", 12),
}
PDF_SHORT_LINE_WORD_LIMIT = 3
PDF_WEIRD_CHARACTERS = ("\ufffd", "\u25a1")
PDF_SAMPLE_MAX_CHARS = 1200
PAGE_NUMBER_LINE_PATTERN = r"^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$"
BULLET_LINE_PATTERN = r"^\s*(?:[•·●▪◦‣*]|[-–—])\s+"
HEADING_MAX_WORDS = 8
MIN_PAGE_WORDS = 10
MIN_PAGE_CHARS = 20
MIN_TITLE_WORDS = 2
MIN_REPEAT_HEADER_FRAC = 0.4
HEADER_ZONE_FRAC = 0.10
FOOTER_ZONE_FRAC = 0.90

# Stage 1b-ii input/output paths and label/chunk settings.
CLEANED_PAGES_PATH = DATA_PROCESSED / "cleaned_pages.csv"
TOPIC_LABELS_REVIEW_PATH = DATA_PROCESSED / "topic_labels_review.csv"
CHUNKS_TEMPLATE = "chunks_{variant}.jsonl"
LABEL_TEXT_SNIPPET_CHARS = 300
CHUNK_COUNT_SIMILARITY_TOLERANCE = 0.10

# Stage 2a representation/index parameters.
TFIDF_SUBLINEAR_TF = True
BM25_TOKEN_PATTERN = r"(?u)\b\w+\b"
EMBEDDING_BATCH_SIZE = 32
BGE_MODEL_KEY = "bge"

# Each entry is matched against the detected page title OR first non-empty
# line only.  The title-slide rule is deliberately restricted to page 1.
NON_CONTENT_PAGE_PATTERNS = [
    {
        "name": "lecture title slide",
        "regex": r"\b(?:lecture\s*\d+|natural language processing|introduction to nlp|nlp pipeline|text representation|text classification|information extraction|chatbots?|retrieval[- ]augmented generation|\brag\b|transformer anatomy|text generation|course title)\b",
        "page1_only": True,
    },
    {"name": "TOC", "regex": r"\bTOC\b", "page1_only": False},
    {
        "name": "Table of Contents",
        "regex": r"\btable of contents\b",
        "page1_only": False,
    },
    {"name": "Outline", "regex": r"\boutline\b", "page1_only": False},
    {"name": "Agenda", "regex": r"\bagenda\b", "page1_only": False},
    {
        "name": "Course Contents",
        "regex": r"\bcourse contents\b",
        "page1_only": False,
    },
    {"name": "Thank you", "regex": r"\bthank\s+you\b", "page1_only": False},
    {"name": "Questions?", "regex": r"\bquestions?\b", "page1_only": False},
    {"name": "References", "regex": r"\breferences?\b", "page1_only": False},
    {"name": "Quiz", "regex": r"\bquiz\b", "page1_only": False},
    {"name": "Exam", "regex": r"\bexams?\b", "page1_only": False},
]


# ---------------------------------------------------------------------------
# Chunking and labeling thresholds
# ---------------------------------------------------------------------------
CHUNK_VARIANTS = {
    "180_40": {"size": 180, "overlap": 40},
    "45_10": {"size": 45, "overlap": 10},
    "slide": {"slide_based": True},
}
CHUNK_VARIANT_ACTIVE = "45_10"  # Final post-evaluation pin; changing this invalidates Role B chunk IDs.
MIN_CHUNK_WORDS = 30

MIN_CLASS_CHUNKS = 15
CV_FOLDS = 5
MIN_CLASS_PAGES = CV_FOLDS
CLASSIFIER_CONF_THRESHOLD = 0.60
CLASSIFIER_DROP_TITLE = False
CLASSIFIER_BASE_VARIANT = "180_40"  # OOF source variant; other variants inherit by page.
CLASSIFIER_C = 1.0
CLASSIFIER_CLASS_WEIGHT = "balanced"


# ---------------------------------------------------------------------------
# Retrieval representations and index filenames
# ---------------------------------------------------------------------------
DEFAULT_K = 3
RETRIEVAL_METHOD = "bm25"  # Final post-evaluation default; dense remains available through retrieve_with().

PRIMARY_MODEL_KEY = "minilm"  # supported choices: "minilm", "bge"
EMBEDDING_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
]
EMBEDDING_KEY_TO_NAME = {
    "minilm": EMBEDDING_MODELS[0],
    "bge": EMBEDDING_MODELS[1],
}
if PRIMARY_MODEL_KEY not in EMBEDDING_KEY_TO_NAME:
    raise ValueError(
        "PRIMARY_MODEL_KEY must be one of: "
        + ", ".join(sorted(EMBEDDING_KEY_TO_NAME))
    )
PRIMARY_EMBEDDING_MODEL = EMBEDDING_KEY_TO_NAME[PRIMARY_MODEL_KEY]

BGE_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)
FAISS_INDEX_TEMPLATE = "faiss_index_{model_key}_{chunk_variant}.bin"
TFIDF_TEMPLATE = "tfidf_{chunk_variant}.pkl"
BM25_TEMPLATE = "bm25_{chunk_variant}.pkl"
META_TEMPLATE = "faiss_meta_{chunk_variant}.jsonl"


# ---------------------------------------------------------------------------
# Topic-classifier training
# ---------------------------------------------------------------------------
RANDOM_SEEDS = [42, 43, 44, 45, 46]
DISTILBERT_FOLDS = 5
DISTILBERT_SEED = 42
SPLIT_GROUP_BY = ["source", "page"]
NUM_EPOCHS = 3
BATCH_SIZE = 16
MAX_SEQ_LEN = 256
TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM_RANGE = (1, 2)
LOGREG_MAX_ITER = 2000
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
DISTILBERT_LEARNING_RATE = 2e-5
DISTILBERT_WEIGHT_DECAY = 0.01
USE_FP16_IF_CUDA = True
DATALOADER_NUM_WORKERS = 0  # Windows-safe DataLoader setting (ADD-10)
BEST_CLASSIFIER_PATH = MODELS_DIR / "best_topic_classifier"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
EVAL_KS = [1, 3, 5, 10]
EVAL_METHODS = ["dense", "bm25", "tfidf"]
EVAL_TEMPLATE_PATH = EVAL_DIR / "eval_set_template.csv"
EVAL_SET_PATH = EVAL_DIR / "eval_set.csv"
EVAL_PAGE_SPLIT_PATH = EVAL_DIR / "page_split.csv"
EVAL_CANDIDATES_PATH = EVAL_DIR / "candidates.csv"
EVAL_RETRIEVAL_K = 50
MIN_TUNING_TEST_GAP_PAGES = 1
EVAL_TEST_FRACTION = 0.20
EVAL_TARGET_QUESTIONS = 30
EVAL_CANDIDATES_PER_PAGE = 2
EVAL_TOP_KEYWORDS = 6
EVAL_CANDIDATE_MAX_FEATURES = 10000
EVAL_CANDIDATE_NGRAM_RANGE = (1, 2)
EVAL_CANDIDATE_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]{1,}\b"
EVAL_CANDIDATE_STOP_WORDS = "english"
EVAL_CANDIDATE_TEMPLATES = [
    "How does {keyword_1} contribute to the problem discussed in this lecture section?",
    "How are {keyword_1} and {keyword_2} connected in the approach presented here?",
    "Under what conditions might a method based on {keyword_1} be useful?",
    "What limitation can arise when {keyword_1} is used for this type of task?",
]


# ---------------------------------------------------------------------------
# Optional supplementary material and stub mode
# ---------------------------------------------------------------------------
ENABLE_SUPPLEMENTARY = False
if ENABLE_SUPPLEMENTARY:
    raise NotImplementedError(
        "Supplementary material ingestion is not implemented for Role A. "
        "Keep ENABLE_SUPPLEMENTARY=False."
    )

USE_STUB = True


# ---------------------------------------------------------------------------
# Lazy device detection (ADD-13 + ADD-15)
# ---------------------------------------------------------------------------
def _detect_device():
    """Return 'cuda' when PyTorch and CUDA are available, otherwise 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def __getattr__(name):
    """Resolve config.DEVICE only when requested, keeping retrieval imports light."""
    if name == "DEVICE":
        return _detect_device()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
