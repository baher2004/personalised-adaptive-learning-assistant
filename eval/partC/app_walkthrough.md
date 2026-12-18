# Streamlit app walkthrough (real lectures, Qwen/Qwen2.5-1.5B-Instruct)

Run: 2026-12-17 23:16 (Colab clock)

## 1. App opened

title: 📘 Adaptive Learning Assistant — NLP course · exceptions: 0

## 2. Explain (core loop)

level: easy

Text representation refers to converting raw text into a numerical form that can be processed by computers [chunk 200]. Every day, when you type your thoughts into a computer, you're essentially creating a text representation of what you want to say [chunk 92].

Everyday example: Imagine you have a list of grocery items written down. Each item would be represented as a number in a spreadsheet, making it easier for the computer to sort through and find what you need quickly.

sources: 4 Text Representation.pdf p.20; 4 Text Representation.pdf p.19; 2 Introduction to NLP (Part 2) - new - updated.pdf p.40; 4 Text Representation.pdf p.3; 2 Introduction to NLP (Part 2) - new - updated.pdf p.39

## 3. Ask a question

[easy] What is the main difference between Distributed Representation and Embedding?

- 0) Distributed Representation maps words to a fixed-dimensional vector space.
- 1) Embedding represents words as high-dimensional vectors.
- 2) Distributed Representation learns word embeddings from a large corpus.
- 3) Both Distributed Representation and Embedding map words to a low-dimensional vector space.

key: 2

## 4. Answer wrong -> feedback and next step

chosen: Both Distributed Representation and Embedding map words to a low-dimensional vector space.

correct: False

❌ Not quite — the right answer is: Distributed Representation learns word embeddings from a large corpus.. Your statement about both Distributed Representation and Embedding mapping words to a low-dimensional vector space is incorrect because Distributed Representation specifically refers to learning word embeddings from a large corpus, whereas Embedding is more general and can refer to any mapping process. Therefore, Distributed Representation is unique in its approach to creating compact and densely populated vector spaces through word embedding techniques. (Source: 4 Text Representation.pdf, page 20)

next step: {'topic': 'Text representation', 'difficulty': 'easy', 'reexplain': True, 'reason': 'mastery 0.00; stay at easy (needs 2 in a row to change)'}

## 5. Automatic focused re-explanation

level: easy

I could not write an explanation that is clearly supported by the course material, so here is what the lecture itself says:
- • Distributed Representation: significant compress dimensionality. This results in vectors that are compact (low dimension) & dense (hardly any zeros). Output vector space is distributed representation • Embedding: mapping between vector space coming from distributional representation to vector space coming from distributed representation (compact). • [chunk 229]
- representation to vector space coming from distributed representation (compact). • Vector semantics: aim to learn the word representations based on distributional properties of words in a large corpus. Distributed Representations [chunk 230]

## 6. Tutor agent turn

- ASK_QUESTION (llm): The student has shown no prior knowledge or understanding of the topic, so asking a simple question will help reinforce their learning and ensure they grasp the basics.

question: What is the main difference between Distributed Representation and Embedding?

## Result

exceptions during the whole walkthrough: 0
