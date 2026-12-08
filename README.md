# Candidate generation: one two-tower, four questions

Demo app for the RecSys Study Group session on embeddings and candidate generation.
It picks up the Session 2 two-tower ([mf-demo](https://github.com/sadelcarpio/mf-demo)),
trains it on MovieLens 1M, and asks four questions of it as a retrieval stage:

| Tab | Question | Flaw shown | Fix shown | Paper |
| --- | --- | --- | --- | --- |
| Intro | Cover: the four stages, retrieval highlighted | none | none | none |
| Where we left off | The two-tower, what K is and why it matters | none: it looks good | none | Session 2 |
| 1 | Is it good? | headline recall hides who it serves; sampled metrics inflate | full-catalogue recall@K, slices, coverage, logQ | Yi et al. 2019; Krichene & Rendle 2020 |
| 2 | What does it learn from? | easy in-batch negatives | hard negatives (small effect here, shown honestly) | Huang et al. 2020 |
| 3 | Can we search it fast enough? | exact search scales with N; ANN drops candidates | recall-latency dial, measured in retrieval recall | HNSW, FAISS, Huang et al. 2020 |
| 4 | Does it know new movies? | a stale index never returns new movies; naive merge crowds out old ones | fresh side index with a slot quota | Covington et al. 2016 |
| Case | Airbnb filter recommendation | ranking filters by usage cut bookings | add the booking term | Li et al. 2025 |

Each tab pairs a concept panel (diagrams, the Session 1 question, the formula, flaw and fix) with the demo. The gold poster in every diagram is the movie the user will love.

## Run it

```bash
pip install -r requirements.txt
# MovieLens 1M is not redistributable: download ml-1m.zip from
# https://grouplens.org/datasets/movielens/1m/ and put it in data/
streamlit run app.py
```

`artifacts/` holds every precomputed result, so the app needs no training on stage.
To rebuild them (about 45 minutes on a 2-core CPU, mostly t-SNE and the ANN benchmark):

```bash
python precompute.py all          # or one stage: models, users, negatives, tsne, ann, fresh
```

Optional live training: tab 1, "Train live" (about 9 seconds per epoch on 2 CPU cores).

## Setup decisions

- **Data:** MovieLens 1M. A rating of 4 or 5 is a positive, as in Session 2.
- **Split:** per user, the last 20% of each user's ratings by time are held out (5,974 users,
  106,082 held-out likes). A single global time cutoff is stricter but leaves only 1,122 users,
  and on it no model gets well above popularity (recall@100: popularity 0.28, best two-tower 0.32).
- **Model:** the Session 2 towers (features + ID + history bag; genres + decade + ID), k = 32,
  batch 1,024, temperature 0.05, 10 epochs, in-batch softmax with logQ and duplicate masking.
- **Hard negatives:** after 2 warm-up epochs, each epoch mines every user's ranks 101–500 from the
  current model and adds 8 per training row.
- **ANN timings:** one query at a time on 2 CPU threads, on a synthetic catalogue made from the
  real movie vectors plus noise. Absolute numbers depend on the machine; the shape does not.
- **New movies (tab 4):** the 152 movies released in 2000 are removed from training and from the
  index, then added back through a fresh index built from features only.

## Layout

```
app.py                  Streamlit app, one tab per act
precompute.py           builds artifacts/
retrievaldemo/data.py   MovieLens loading and splits
retrievaldemo/model.py  two-tower trainer (logQ, hard negatives, item exclusion)
retrievaldemo/metrics.py recall@K, coverage, popularity slices, sampled vs full
retrievaldemo/ui.py     Session 1 look: colours, cards, poster tiles, chart template
retrievaldemo/diagrams.py SVG concept diagrams (Session 2 visual language)
```
