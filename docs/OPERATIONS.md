# Operations and incident response

## Service objectives

This project is an individual weather monitoring toolkit for Houston, Texas ((29.7604, -95.3698), from 01/01/2020 to 12/31/2024) configured with configs/student.toml. 
It is built for coursework and exploring weather patterns or sensor data, not constant production uptime or emergency weather response.
Local and batch runs in the uv environment and dsm-project kernel should execute cleanly without errors. Data freshness follows updates to data/local/houston_weather_daily.csv from Open-Meteo, and model quality is judged by finite outputs, comparison against reference models and baselines and passing pytest and ruff.

## Logs and metrics

Observed signals across runs and checks include:
- Run and split details (notebook or CLI execution steps, split parameters from config.split)
- Active code and model identity (git branch/commit, registered algorithm names from registry.py)
- Validation errors (FileNotFoundError, missing columns, shape mismatches, unfitted-estimator calls)
- Execution timing, error counts, and non-finite NaN/infinite flags
- Feature summaries on training/input slices without leaking test targets
- Model predictions, binary rain labels (0/1), cluster assignments, and anomaly scores
- Operational outcomes (test and lint results, notebook runs, comparison against observed daily weather)

Secrets, API keys, .env files, and sensitive raw data are never logged or committed.

## Alerts and diagnosis

- Unregistered algorithm or estimator compatibility error:
  - Signal: "ValueError: Unknown student algorithm ..." or pipeline/estimator error during a run
  - Threshold: Any single failed model call, pipeline step, or test
  - Owner: Solo project author
  - First diagnostic query: Compare STUDENT_ALGORITHMS_TO_RUN against STUDENT_ALGORITHMS in src/dsm_project/algorithms/registry.py and check estimator inheritance/tags
  - Likely hypotheses: Leftover algorithm name (student_knn and student_cart) in a notebook cell, missing registry entry, or wrong base-class order
  - Escalation path: Update the notebook or registry/estimator code, rerun "uv run ruff check src tests scripts" and "uv run pytest -q" and document exclusions

- Stratified split or classification target mismatch:
  - Signal: ValueError in train_test_split or invalid class values on classification
  - Threshold: Any split error or nonbinary/broken target distribution
  - Owner: Solo project author
  - First diagnostic query: Check how targets is prepared for TaskKind.CLASSIFICATION in src/dsm_project/experiments/ and configs/student.toml
  - Likely hypotheses: Continuous rain values passed straight into stratify or classification fitting without thresholding into 0 and 1
  - Escalation path: Threshold continuous rain into binary 0/1 labels before stratified splitting, rerun notebook 02, and check pytest

- Notebook contract or kernel mismatch:
  - Signal: test_student_notebooks_replace_template_prompts failure on kernelspec.name, STUDENT WORK, or configs/example.toml
  - Threshold: Any failing notebook contract or execution test
  - Owner: Solo project author
  - First diagnostic query: Check metadata.kernelspec.name across project notebooks and run uv run pytest tests/test_repository_contract.py -q
  - Likely hypotheses: Notebook saved under python3 instead of dsm-project, or working directory mismatch
  - Escalation path: Set kernelspec.name to dsm-project, keep repo root path handling in setup cells, resave, and rerun pytest and ruff

## Deployment and rollback

Changes are managed through configs/student.toml, csv_adapter, ProjectDataset.validate(), and src/dsm_project/algorithms/registry.py on the working git branch. Promotion checks include passing uv run ruff check src tests scripts, uv run pytest -q, and clean notebook runs with models clearly distinguished from baseline models. Commands run through "uv run ...", functionality is checked via test/lint runs and CLI status checks, and rollback reverts to the last known-good commit, config, or artifact while keeping CSV schema and configs/student.toml aligned.

## Incident record

- Timeline: While running notebook 02 and uv run pytest -q, classification hit a split/target error on continuous rain values, then hit KeyError: 'student_knn' in STUDENT_ALGORITHMS_TO_RUN, and pytest failed on kernelspec.name (python3 vs dsm-project)
- Competing hypotheses: csv_adapter was loading columns wrong, vs continuous rain targets needed binarization for stratified splitting while stale notebook cells still had student_knn and saved with python3
- Evidence: csv_adapter.py behaved as expected, binarizing classification targets fixed the split error, updating STUDENT_ALGORITHMS_TO_RUN to registered names fixed the KeyError, and setting kernelspec.name to dsm-project fixed the pytest failure.
- Mitigation: Binarized continuous classification targets before splitting, removed student_knn from notebook 02's STUDENT_ALGORITHMS_TO_RUN, and updated notebook kernelspec.name metadata to dsm-project
- Recovery verification: Reran notebook 02 cleanly then ran uv run ruff check src tests scripts and uv run pytest -q with zero issues and all tests passing
- Follow-up action: Regularly check that dsm-project is selected in VSCode before saving notebooks, only use registered algorithm names in STUDENT_ALGORITHMS_TO_RUN, and finish the remaining docs before committing.
