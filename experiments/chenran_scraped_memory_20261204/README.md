# Additional teammate experiment, preserved separately

This directory preserves the submission files from `chenran-dev` commit `b336729cfd7574584979e62929918d3609a310eb`. It uses scraped Fox/NBC links and exact-title memory, so it is **not the selected root submission**. Main keeps the previously evaluated no-lookup model.

The branch's saved `runs/linear_extra/` result reports 85.615% validation and 88.308% local test for its 87,865-row no-memory training run. `runs/linear_extra_mem/` reports 95.810% validation and 96.424% test with memory. These are imported experiment records, not fresh integration evaluations or leaderboard submissions. Its no-memory validation result is lower than the selected model's 86.4525%; its higher test score does not independently establish a better generalizing model after repeated test reuse.

The archived `model.pt` corresponds to the final memory-enabled fit on 89,308 rows, including all 4,800 supplied examples. It therefore must not be evaluated as an unseen model on the supplied local validation/test subsets. Neither this export nor the imported results replace the final report's controlled experiment series or official online result.

For the complete historical training code and data paths, check out source commit `b336729` in a separate worktree; its commit history is merged into main. The alternative NBC collection is also preserved in `data/scraped/chenran_dev_20261204/nbc_links.csv`. The three files here are an exact snapshot for inspection and isolated inference. Do not overwrite the root submission files with them.
