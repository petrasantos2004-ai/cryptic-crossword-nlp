# How well do language models solve cryptic crossword clues?

CMPS 6730 Natural Language Processing, Tulane University, Fall 2026. Petra Ponte Dos Santos.

A cryptic clue hides its answer twice: once in a plain definition at the start or end of the clue, and once in wordplay (anagrams, hidden words, homophones, reversals...). In "HIJKLMNO (5)" the letters run from H to O, H₂O, so the answer is WATER. The task targets exactly what language models find hard: they read subword tokens rather than letters, and the clue's surface meaning is a deliberate trap.

This project compares three solvers on Guardian clues and on clues published after the models were trained, looks at which wordplay types break them, and tests whether T5 can solve a wordplay type it never saw in training.

The final report is `report/final_report.pdf`.

## Data

- **Guardian clues** (Rozner et al., 2021): 142,380 clues with a random split and an answer-disjoint split. Downloaded with `nlp dl-data`.
- **New clues** (Oct–Nov 2026): 1,424 clues scraped from fifteensquared.net with `nlp scrape`, each with the blogger's answer and wordplay explanation; 859 have the definition underlined. Stored in `data/new_clues_labeled.jsonl`.
- **Wordplay labels**: one main type per new clue, read from the blogger's explanation. The 408 clues used in the held-out experiment were checked by hand; 16 unclear clues are marked `unsure`. Each clue also has a `pure` flag (one device for the whole answer) and a `labelled_by` field.
- **Older blog posts** (2012–2020): 46,219 Guardian clues scraped with `python -m nlp.scrape_old`, merged into `data/old_posts.jsonl`. They give a blogger's explanation for 19,982 Guardian training clues, which is what makes it possible to remove one wordplay type from the training data.

## Solvers

- **Definition baseline**: matches WordNet and training answers of the right length to the first/last words of the clue with MiniLM embeddings. Ignores the wordplay.
- **Fine-tuned T5-base**: trained on each Guardian split, beam search with an optional length filter.
- **Prompted LLM**: Qwen2.5-7B-Instruct (4-bit), zero-shot, few-shot and step-by-step prompts.

## Results (exact-match accuracy, %)

| Solver | Random | Disjoint | New (2026) |
|---|---|---|---|
| Definition baseline | 1.8 | 2.9 | 3.7 |
| T5 (+ length filter) | 4.0 (6.1) | 1.8 (3.4) | 3.4–3.5 (5.8) |
| Qwen2.5-7B, best prompt | 0.3 | 1.0 | 1.3 |

- T5 does twice as well when test answers were seen in training, but that advantage disappears on the new clues.
- Giving the baseline the true definition nearly doubles its accuracy, so finding the definition is a major bottleneck.
- Qwen2.5-7B gives answers of the wrong length 74–81% of the time and scores below the baseline.
- **By type**, T5 does best on anagrams (about 9%) and never solves a reversal.
- **Held-out types**: training T5 without any anagram clues halves its accuracy on anagrams (8.8% to 4.4%, p = 0.06) compared with removing the same number of random clues. Hidden words point the same way but the test set is small; double definitions are at the floor.

## Repository layout

| Folder | Contents |
|---|---|
| `nlp/` | Python package and command-line tool (`dl-data`, `scrape`, `label`, `stats`, `baseline`), plus `scrape_old`, `type_flags` and `build_heldout` for the held-out experiment |
| `notebooks/` | Notebooks for T5 and the LLM, the held-out experiment, the baseline experiments, the fixed evaluation sample, tables and figure |
| `data/` | scraped clues and labels, older blog posts, held-out training sets (`heldout/`), and all saved results (`results/`) |
| `report/` | LaTeX milestone and final reports, with PDFs |

## Running it

```
pip install -e .
nlp dl-data
nlp stats
nlp baseline --split disjoint
python -m nlp.build_heldout        # rebuilds data/heldout/heldout.json from data/old_posts.jsonl
```

T5, the LLM and the held-out experiment need a GPU. They were run on free T4 GPUs (Colab, then Kaggle): open `notebooks/Colab_T5_and_LLM.ipynb` or `notebooks/Colab_T5_heldout_by_type.ipynb` and run all cells. Each one saves a results JSON, which goes in `data/results/`.
