# Streamlit app walkthrough (real lectures, Qwen/Qwen2.5-1.5B-Instruct)

Run: 2026-12-17 19:46 (Colab clock) · Colab T4 GPU · `scripts/app_walkthrough.py` (Streamlit AppTest)

> **Provenance:** transcribed from Colab's rendered view of the file the script wrote.
> The original file was lost when the Colab runtime was deleted.
> The model's text is unchanged. The headings, list markers and option numbers were added back by hand, following the script's format.

## 1. App opened

title: 📘 Adaptive Learning Assistant — NLP course · exceptions: 0

## 2. Explain (core loop)

level: easy

In text representation, we convert natural language into numerical format to facilitate machine processing. There are two main types:

Distributed Representation: This involves creating high-dimensional vectors where each word corresponds to a point in a multi-dimensional space. These vectors capture semantic relationships among words. For example, if "cat" and "dog" are both associated with animals, they would likely have similar positions in the vector space.

Embedding: An embedding maps these distributed representations directly onto a lower-dimensional space called the vector space. The goal here is to preserve as much information as possible while reducing dimensions. Think of it like translating your words into simpler shapes that still convey meaning effectively.

The key idea is that similar words should map to nearby points in this reduced space. This makes it easier for computers to understand and process textual data without needing explicit instructions about how to interpret individual words.

For instance, consider two sentences: "I love cats" and "I hate dogs." If we represent them using distributed representations, "cats" and "dogs" might end up closer together because they share common themes related to pets. Similarly, embeddings ensure that phrases like "love" and "hate" remain connected within their respective spaces.

This approach simplifies complex linguistic structures into manageable numerical forms, making it easier for AI models to learn patterns and generalize across different texts. It's a fundamental technique in Natural Language Processing (NLP), enabling machines to comprehend and respond to written communication more accurately than ever before.

sources: 4 Text Representation.pdf p.20; 4 Text Representation.pdf p.19; 2 Introduction to NLP (Part 2) - new - updated.pdf p.40; 4 Text Representation.pdf p.3; 2 Introduction to NLP (Part 2) - new - updated.pdf p.39

## 3. Ask a question

[easy] What does the term 'Distributional Similarity' refer to?

- 0) The similarity between the frequency distributions of words
- 1) The closeness of the representation vectors derived from distributional properties
- 2) The correlation between the semantic meanings of words
- 3) The distance between the embedding spaces

key: 1

## 4. Answer wrong -> feedback and next step

chosen: The correlation between the semantic meanings of words

correct: False

❌ Not quite — the right answer is: The closeness of the representation vectors derived from distributional properties. Your understanding of Distributional Similarity is mostly correct but needs some clarification. It refers to how closely related the representation vectors for words that frequently co-occur in similar contexts are. Your explanation was good, but you could make it more straightforward by saying that these vectors should be closer together because they share similar meanings. Keep up the good work! (Source: 4 Text Representation.pdf, page 19)

next step: {'topic': 'Text representation', 'difficulty': 'easy', 'reexplain': True, 'reason': 'mastery 0.00 -> easy'}

## 5. Automatic focused re-explanation

level: easy

To understand what "Distributional Similarity" means, let's think about how we might represent words mathematically. Imagine each word has its own little dot on a graph, where the x-axis represents the meaning of the word and the y-axis shows its frequency in documents. Now, if two words appear together frequently in many documents, they would end up close to each other on our graph because they share similar meanings. This concept helps us see whether words that are used together often actually have similar meanings, even if those meanings aren't explicitly stated in the dictionary. It's like finding out that if someone says "dog," "cat," and "pet" all at once, they're likely talking about animals, without needing to know exactly what kind of animal they mean.

## 6. Tutor agent turn

- ASK_QUESTION (llm): The student has answered correctly once and needs more practice to master the topic.

question: What does the term 'Distributed Representation' refer to?

## Result

exceptions during the whole walkthrough: 0

---

## Live check in the browser (same Colab runtime, Colab's private proxy)

On 2026-12-17 the app was also opened in a browser through Colab's own proxy, and one round was clicked by hand:

- Topic "Introduction to NLP" (easy) → **Explain**: an easy explanation (Gmail spam filter, Siri, Alexa) with 5 cited chunks.
- **Ask me a question** → "[easy] What core application does modern search engines utilize in their functionality?"
- Answer "Query understanding" → "✅ Correct! ... (Source: 1 Introduction to NLP (Part 1) - new.pdf, page 24)".
  Then: "Next step: Introduction to NLP at hard level — mastery 1.00 → hard".

## Problems seen (reported, not hidden)

- Step 4: the feedback for a **wrong** answer also says "mostly correct ... Keep up the good work!". The message is mixed.
- Step 5: the re-explanation makes up a graph ("x-axis = meaning, y-axis = frequency"). The lecture does not say this.
- Step 6: the agent's chosen action is one the rules allow, but its reason text ("answered correctly once") is wrong.
- Live check: after only **one** right answer the level jumps from easy straight to hard.
  This follows the designed rule: mastery is the share of right answers among the last 5 answers, so 1/1 = 1.00, which is ≥ 0.75, so the next question is hard.
  Mastery itself still needs at least 3 answers. It is simple, but it can feel too fast to a student.
