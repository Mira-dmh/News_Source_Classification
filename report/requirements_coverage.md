# Coverage of course Section 1.5

The written report is five pages including references. The video deck remains 12 slides, with three members presenting four slides each and a suggested duration of about 9 minutes 35 seconds. Actual recording duration must be checked during rehearsal.

| Course requirement | Written report | Video/demo |
|---|---|---|
| Collection protocol, considerations, cleaning, splitting and final dataset | Data Collection and Curation: sources, throttling, canonical/input deduplication, label conflicts, fixed splits, final row/unique-input counts and EDA | Slides 2–4 |
| Model considerations, iterations and final design | Models and Training; Experiments and Results: lexical/shape motivation, neural baselines, C/shape/NB/character comparisons, final no-lookup configuration | Slides 5–8 |
| Evaluation protocol, metrics, selection and leaderboard results | Evaluation Protocol; Experiments and Results; Explaining the Leaderboard Gap: fixed/OOF regimes, reused holdouts, accuracy/log loss, validation selection, separate online records | Slides 5, 7–10 |
| Each member's individual contribution | Final section explicitly lists Muhan Ding, Chenran Xv and Muwen Liu's responsibilities, shared training/tuning and one-third overall contribution each | Named presenters and handoffs in `demo/video_demo/speaker_notes.txt` |
| Exploratory Analysis | Explicit questions: format shift after adding articles; retrieval versus feature-based classification. Training-only descriptive EDA, saved data/feature comparisons, lookup ablations, findings and non-causal limitations | Slides 4, 8–10 |
| Exploratory Technique | Hashed TF-IDF plus shape features, feature-scale/regularization tuning, NB and character ablations; citations for lexical baselines and hashing | Slides 5–7 |
| Exploratory Datasets | Missing video/program/live collection, integrity checks, ten training-derived quotas, size/class/format characteristics and reproducibility hashes | Slides 3–4 and 8 |
| Example predictions in Section 1.7 | Demo linked as an artifact | Slides 10–11: examples include errors and an interactive model |

The report selects Analysis, Technique and Datasets; the course does not require every listed exploratory direction. It does not claim a state-of-the-art comparison, independent audience feedback, or a new application-domain evaluation that was not performed.
