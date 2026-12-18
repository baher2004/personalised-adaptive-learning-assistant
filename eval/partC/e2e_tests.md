# End-to-end test results

Run: 2026-12-17 23:16 · retriever: Part A real BM25 (45_10) · model: Qwen/Qwen2.5-1.5B-Instruct

| Scenario | Result | Seconds | Detail |
|---|---|---|---|
| 1. Every learning topic retrieves lecture chunks and gets a checked, cited explanation | FAIL | 56 | Introduction to NLP: accepted, 3 cited, 82 words; NLP pipeline: fallback, 2 cited, 114 words; Text representation: accepted, 2 cited, 79 words; Text classification: fallback, 2 cited, 86 words |
| 2. Right answers raise the difficulty one step at a time (easy -> medium -> hard, no jump) | PASS | 68 | difficulties: ['easy', 'easy', 'medium', 'medium', 'hard (next)']; reason: mastery 1.00; 2 right in a row -> up to hard |
| 3. Two wrong answers in a row lower the level and trigger a focused re-explanation | PASS | 60 | level before: medium; after 2 wrong: easy, re-explain=True, re-explanation status: fallback |
| 4. Reset clears the profile | PASS | 0 | all topics back to 0 attempts |
| 5. Bad model output gives a clear error, not a crash | PASS | 0 | rejected with QuestionGenerationError: could not make a valid question for Introduction to NLP: no valid question: format: option... |
| 6. Feedback never contradicts the grade (one right and one wrong answer) | PASS | 38 | right: source=llm, contradiction=False; wrong: source=llm, contradiction=False |
| 7. Streamlit app starts without errors | PASS | 4 | title: 📘 Adaptive Learning Assistant — NLP course; exceptions: 0 |

**6 / 7 passed**