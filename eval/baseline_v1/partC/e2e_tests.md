# End-to-end test results

Run: 2026-12-17 18:56 · retriever: Part A real BM25 (45_10) · model: Qwen/Qwen2.5-1.5B-Instruct

| Scenario | Result | Seconds | Detail |
|---|---|---|---|
| 1. Every learning topic retrieves lecture chunks and gets an explanation | PASS | 44 | Introduction to NLP: 5 chunks, 135 words; NLP pipeline: 5 chunks, 264 words; Text representation: 5 chunks, 247 words; Text classification: 5 chunks, 165 words |
| 2. Three right answers make the difficulty go up | PASS | 58 | difficulties: ['easy', 'hard', 'hard', 'easy (next)']; then: 'Text representation' mastered -> move to 'Introduction to NLP' |
| 3. Wrong answers drop to easy and trigger a focused re-explanation | PASS | 82 | level before wrong answers: hard; after 4 wrong: easy, re-explain=True |
| 4. Reset clears the profile | PASS | 0 | all topics back to 0 attempts |
| 5. Bad model output gives a clear error, not a crash | PASS | 0 | rejected with QuestionGenerationError: could not make a valid question for Introduction to NLP: no valid question: format: 4 vali... |
| 6. Streamlit app starts without errors | PASS | 4 | title: 📘 Adaptive Learning Assistant — NLP course; exceptions: 0 |

**6 / 6 passed**