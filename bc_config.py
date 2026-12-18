"""Settings for Part B (generation, grading, learner) and Part C (app, tests, agent).

Part A keeps its own `config.py` exactly as delivered (owner decision).
Every tunable value used by Parts B and C lives here, so no module hard-codes it.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = ROOT / "generation" / "prompts"
AGENT_PROMPTS_DIR = ROOT / "agent" / "prompts"
EVAL_B_DIR = ROOT / "eval" / "partB"
EVAL_C_DIR = ROOT / "eval" / "partC"
EVAL_AGENT_DIR = ROOT / "eval" / "agent"
HUMAN_EVAL_DIR = ROOT / "eval" / "human"

# --- Generator (open Qwen2.5-Instruct model, Hugging Face Transformers, run on a Colab GPU) ---
# Owner decision: no heavy LLM on the laptops. Start with 1.5B; 3B is the comparison model and
# can become the main one (set the env variable LLM_MODEL) if the GPU fits it and quality justifies it.
import os
GEN_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")   # main generator
COMPARE_MODEL = "Qwen/Qwen2.5-3B-Instruct"   # second model, used in the comparison table
TEMPERATURE = 0.3
SEED = 42
MAX_NEW_TOKENS = 512                # longest answer the model may write (explanations ~300 words)

# --- Retrieval use (Part A's retrieve() is called as delivered: BM25, 45_10) ---
LEARNING_TOPICS = [                 # the 4 topics with enough lecture pages (owner decision D5)
    "Introduction to NLP",
    "NLP pipeline",
    "Text representation",
    "Text classification",
]
CONTEXT_K = 5                       # chunks given to the LLM (45_10 chunks are short)
MIN_CHUNK_WORDS = 10                # drop slide-title-only chunks before generation
CANDIDATE_POOL_K = 80               # how many topic chunks we rotate through for new questions

# --- Question validation -------------------------------------------------------
MAX_RETRIES = 4                     # regenerate a rejected question at most 4 times (was 2; raised after the dev run, 17 Dec)
MIN_GROUNDING = 0.5                 # share of key words of the correct answer found in the sources

# --- Explanations and feedback (FIX-03, FIX-04, FIX-05) -------------------------------
EXPLANATION_MAX_WORDS = {"easy": 100, "medium": 150, "hard": 200}   # a different length per level
EXPLANATION_TOKENS = {"easy": 180, "medium": 260, "hard": 340}      # hard budget for the model's answer
EXPLANATION_RETRIES = 2             # extra attempts; the last one retrieves twice as many chunks
MIN_CITATION_SUPPORT = 0.3          # a cited chunk must contain >= 30% of the sentence's content words
FEEDBACK_MAX_WORDS = {"easy": 80, "medium": 60, "hard": 45}

# --- Learner profile (corrected progression rule, FIX-01) -----------------------
WINDOW = 5                          # mastery = share correct in the last 5 answers of a topic
STEP_STREAK = 2                     # 2 right in a row -> one level up; 2 wrong in a row -> one level down
PROMOTE_MIN_MASTERY = 0.6           # going up also needs mastery >= 0.6 (3 of the last 5 right)
MASTERED_FROM = 0.75                # mastered = 2 right in a row at hard AND mastery >= 0.75
DIFFICULTIES = ["easy", "medium", "hard"]
