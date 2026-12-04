# Archived course-policy review: exact-title lookup

Review date: December 4, 2026. Scope: the local final-project PDF, the updated PDF attached to Ed, the course syllabus/policy slides, and accessible relevant Ed announcements and answers. This is an English edition of the recorded review, not a new policy check.

## Finding

**The reviewed guidance requires independent additional news collection, but does not explicitly approve predicting by exact headline-to-outlet lookup. No clause specifically prohibiting that method was found either. Permission remained unresolved, not confirmed either way.**

The professor's acceptance of naturally overlapping datasets independently collected by different teams concerns cross-team collection. It does not by itself authorize lookup exploiting overlap with hidden evaluation inputs, or an outlet bias based on lookup misses.

The team's request at that time was conditional on permission. Because permission was unresolved, that review created, fitted, exported or promoted no new combined model. Existing models, fixed splits and preceding diagnostics were retained. No Ed question or new leaderboard submission was sent. The review was published to GitHub later; its original execution-time records remain unchanged.

## Reviewed guidance and its scope

| Source | Recorded guidance | Relevance to exact-title lookup |
|---|---|---|
| Project PDF, p. 15, Sections 4.1 and 4.3 | Build a dataset from supplied and independently collected Fox/NBC links; extra collection is required | Permits additional training data, without specifically prescribing or approving full-title lookup |
| Project PDF, p. 15, Section 4.1.1 | Hidden test data are unavailable during training and validation | Hidden evaluation data/labels must not be accessed; independently occurring crawl overlap is not explicitly resolved |
| Project PDF, p. 7, Section 2.3 | General prohibition on cheating the leaderboard; staff can inspect code | Does not specifically classify this lookup method |
| Project PDF, p. 16, Section 4.3.1 | Cleaning suggestions include identifying and addressing duplicate headlines | Suggestions are not all mandatory; this is not a blanket prohibition on all duplicate headlines or lookup |
| Project PDF, p. 10, Section 2.7, and p. 18 FAQ | Multiple models and averaging logic can be packaged together | Ensemble permission is not separate approval of exact lookup |
| Ed #150, October 26, 2026 | Collect extra Fox/NBC links; use headline-only inputs matching evaluation | Does not specifically resolve lookup |
| Ed #229, November 24 announcement and November 27 professor reply | Teams should collect independently and document the process; natural cross-team overlap from the same sites is acceptable | Does not resolve hidden-evaluation overlap, lookup or miss bias |
| Ed #187, November 5 staff answer | Keep the final headline slug; remove domain, section and digit-containing tokens; defines label mapping | Specifies inputs, not lookup permission |
| Ed #240, November 29 staff answer | Briefly cover model iterations, emphasizing final design and evaluation | Does not resolve lookup; no staff reply to the December 4 student follow-up about small-model fine-tuning was observed |
| Syllabus, Files page and L00 policy slides | Syllabus points to L00 for general policy; the Files project section was a placeholder; L00 had no project-specific lookup rule | No additional approval or method-specific ban found |

Section 4.3.1 gives cleaning suggestions. An earlier progress update overstated it as requiring duplicate removal; this review corrects that interpretation. The old team report's pending-permission note is the team's own note, not a staff ruling.

## Document version check

The updated Ed #150 PDF was downloaded and matched the local project document by SHA-256:

`d2dfe9829bb935a4ac93d29d451f970f34f7d5107279b1ea97e9dfe24f04a26c`

The full extracted requirements were read, and the relevant clauses on pages 7, 15 and 16 were visually checked. The review therefore did not rely on an older URL-input specification. No method-specific approval for lookup, memorization or exact matching was found.

## Recorded sources

- [Project announcement #117](https://edstem.org/us/courses/102727/discussion/8397187): later clarifications and updates would be posted on Ed.
- [Leaderboard opening and document update #150](https://edstem.org/us/courses/102727/discussion/8443846).
- [Updated PDF attached to #150](https://static.us.edusercontent.com/files/dTtESfPDxoefLE5taRndG58d).
- [News Track input clarification #187](https://edstem.org/us/courses/102727/discussion/8484274?answer=19683883).
- [Data-collection policy #229](https://edstem.org/us/courses/102727/discussion/8552182).
- [Professor's reply on independently collected cross-team overlap](https://edstem.org/us/courses/102727/discussion/8552182?comment=19838825).
- [Final-report model-selection answer #240](https://edstem.org/us/courses/102727/discussion/8562406?answer=19848007).
- [Course syllabus](https://www.engineering.upenn.edu/~cis5190/fall2026/index.html).
- [L00 policy slides](https://www.engineering.upenn.edu/~cis5190/fall2026/docs_f26/L00.pdf).
- [Course Files page](https://www.engineering.upenn.edu/~cis5190/fall2026/files.html).

In the accessible course Ed search, `lookup` and `memorization` returned no results; `overlap` returned the collection policy and an unrelated Deep Dive post; `cheat` results concerned exams. `news` returned eight posts, and the relevant project, collection, input and model-selection guidance was reviewed. Missing search results do not rule out private replies, oral clarification or future updates.

## Unsent clarification draft

This question remained a local draft and was not posted:

> For Project B, may we use an offline exact-match lookup from normalized headline slugs to Fox/NBC labels, built only from the provided training links and additional links our team independently scraped from the two outlets? For an unambiguous match, it would return the stored label; for an unseen or conflicting headline, it would use our trained classifier. We would not access the hidden evaluation data or labels, or make network requests during inference. We would report deduplicated, grouped holdout results separately from results that benefit from public-crawl overlap. Is this approach allowed for the final leaderboard submission? Separately, would an unmatched-headline class bias estimated from training-data crawl coverage be allowed?

Lookup and coverage-based miss bias require separate clarification. Confirmation of lookup alone would not justify automatically restoring the old +2.43 bias.

## Conditional experiment design recorded at the time

1. Preserve current and historical models; use a separate experiment directory without changing validation/test files.
2. Use only authorized supplied data and independently collected public data, with provenance; fall back to the classifier on conflicts.
3. Exclude holdout overlap under actual model-input keys for unfamiliar-title evaluation. If public-crawl overlap is studied separately, report lookup coverage and hit/miss accuracy as diagnostics, not generalization.
4. Use the current classifier on misses. Keep miss bias at zero unless staff permission and training-only validation support it.
5. Check exported weights, inference parity and CPU limits; keep experimental results local at that stage.

The earlier 96.56% result was an offline overlap diagnostic, not a new experiment in this review or evidence of course approval. The team subsequently selected the model with title lookup disabled.
