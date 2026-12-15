# Hackathon-2_Week_9
Hackathon- Heart Tracker

# Heart Notes: calm weekly notes for parents

## Problem
My Week 3 heart tracker flags children whose weekly symptoms look worrying. A list of flags can scare parents or confuse them. This project turns each flag into a short, calm, plain-language note that never diagnoses and always points to the pediatrician. It runs fully on CPU.

## Pipeline
flags.json -> red-flag check -> RAG prompt (MiniLM + FAISS) -> flan-t5-small -> quality + ethics check -> retry once -> template fallback -> outputs/notes_draft.jsonl

1. **Plain reasons:** symptom codes (e.g. `tires_easily`) become plain words ("getting tired easily").
2. **Red-flag check:** urgent symptoms (chest pain, fainting, blue lips, trouble breathing) skip the model and return a fixed "get urgent medical care" message.
3. **RAG:** 3 trusted guidance pages, split into 17 chunks of about 100 tokens (T5 tokenizer), embedded with all-MiniLM-L6-v2 and stored in a FAISS IndexFlatIP. The top 3 chunks go into the prompt (about 360 tokens, under the 512 limit).
4. **Generation:** google/flan-t5-small with beam search and no-repeat n-grams.
5. **Quality + ethics check:** a note fails if it has a banned word (disease, diagnosis, defect, congenital, surgery, heart failure), is under 15 words, or misses the child's symptom.
6. **Retry, then fallback:** one retry with a stronger instruction. If it still fails, the parent gets a safe template note.

## Results (32 flagged children)
| Path | Count |
|------|-------|
| Passed first time | 5 |
| Passed on retry | 11 |
| Template fallback | 16 |

Average time per note on CPU: [ ] seconds.
Every parent got a safe note. The checks caught the model naming diseases and copying headings from the guidance.

## Ethics classifier (supervised learning)
A second safety layer that learns what an unsafe note looks like.
- **Data:** 64 notes (raw model notes labelled by the rule check, plus template notes as safe examples). 37 safe and 27 unsafe.
- **Features:** MiniLM sentence embeddings (384 dimensions, normalized).
- **Model:** logistic regression, 70/30 stratified train/validation split.
- **Loss:** log loss (cross-entropy).

| C | Train loss | Val loss | Val acc | Train acc |
|---|---|---|---|---|
| 0.01 | 0.669 | 0.662 | 0.60 | 0.57 |
| 0.1 | 0.564 | 0.570 | 0.75 | 0.84 |
| 1 | 0.285 | 0.316 | 0.95 | 0.93 |
| 10 | 0.079 | 0.119 | 0.95 | 1.00 |
| 100 | 0.014 | 0.073 | 0.95 | 1.00 |

**Regularization and overfitting:** a small C (strong regularization) underfits, at 60 to 75% accuracy. A large C drives train loss near 0 and train accuracy to 100%, which is the start of overfitting. I chose **C = 10** for its low validation loss while keeping some regularization. With only 20 validation notes, these numbers are rough. Saved as `outputs/ethics_clf.joblib`. `ethics_check(note)` returns the probability that a note is unsafe.

## Examples
- **Good note:** "[ "Taking note of your child's condition may be a sign of a serious medical problem.]"
- **Caught note:** "[Signs and symptoms", rejected by the quality and ethics check. ]", rejected for a banned word.

## Other tools from earlier days
- **Feature engineering + unsupervised learning:** 7 weekly features per child, KMeans clustering (best k = 2, silhouette 0.56). The "worse week" cluster matched most flagged children.
- **JSON** for flags, config, chunks and outputs.

## Limits and next steps
- flan-t5-small is tiny and often copies the prompt, so half the notes fall back to the template.
- The guidance set is small (3 pages), so retrieval scores are low.
- The classifier is trained on a small dataset.
- **Next:** LoRA fine-tuning of flan-t5-small on the safe notes, more guidance pages, and a FastAPI endpoint.

## Safety note
This is a student project, not a medical device. Notes never diagnose and always suggest talking to a pediatrician.
