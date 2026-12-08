# Release verification

`tutorials/esm2_protein_colab.ipynb` (`E2E`, **standalone** carrier) is a **release candidate** until the exact
notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests, JSON validation, code-cell
compilation, the generator parity checks and `tools/validate_release_assets.py` are necessary checks but are **not**
runtime evidence under DIMER Notebook Specification 2.2 (REL8). This file is the durable release-gate record.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version
  and the standalone carrier; `metadata.dimer` declares that profile, spec `2.2`, a §3.3 pedagogical mode,
  `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`pipeline.py`, `samples.py`, `metrics.py`), each equal to its source after the
  generator's documented rewrites; the inline `MANIFEST` equal to the committed snapshot manifest and the inline
  `PINS` equal to the `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to
  `tools/build_notebook.py` output for its recorded revision; exactly two kernel cells — the isolated
  install (pinned `uv` wheel checked by size and SHA-256, managed CPython, `--require-hashes --only-binary :all:`
  over the carried lock) and the router to the isolated worker — and seven cells titled `Infrastructure` and
  collapsed; `NOTEBOOK_SOURCE` recorded in exports; the guided-layer markers and the absence of the removed
  claims (review ESM-M1, ESM-M2, ESM-M4);
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `ESM2Pipeline.from_pretrained(weights_dir=...)`, `validate_dataset`, `split_dataset`, `write_dataset_csv`,
  `pipe.embed`, `majority_baseline`, `composition_baseline`, `residue_composition_baseline`, `longest_run_baseline`,
  `validate_splits`, `pipe.reset_adaptation`, `pipe.adapt` with its explicit hyperparameters,
  `pipe.evaluate` on both the validation and the test split, `validate_inputs`, `pipe.classify`,
  `pipe.save_artifact`, `ESM2Pipeline.from_artifact` and the reload-parity assertion), the six expected `outputs/`
  paths, the learner-facing statements (scores are not calibrated probabilities, validation is monitoring only,
  embeddings are representations, the excluded capabilities, homology-aware splitting) and the gated-off BYOD
  default; forbidden patterns (credential-in-URL, any `git clone` / `github.com` / repository import on the primary
  path, a mutable `revision='main'`, direct `transformers` / `huggingface_hub` / `safetensors` use **outside the
  carried module cells**, `trust_remote_code=True`, `pickle.load`, `torch.load(` without `weights_only=True`,
  `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also runs `ruff check src tests tools`, `tools/build_notebook.py --check`, and the offline unit suite
(`tests/test_pipeline.py`, `tests/test_adaptation.py`, `tests/test_role_helpers.py`,
`tests/test_import_boundary.py`, `tests/test_notebook_parity.py`; injected backends and temporary manifests, no
weights). These are source/provenance and unit checks. They are **not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU or GPU runtime (Linux x86_64; CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh Linux x86_64 CPU or GPU container; the committed notebook executed verbatim with **no repository checkout** (the notebook is standalone), its first cell building the isolated environment | Reproducible clean-room executor of the same class; promotion evidence |
| Local harness (pre-flight only) | Workstation, sequential cell executor with `DIMER_NOTEBOOK_CI_PREINSTALLED=1` (the isolated environment is skipped), a `google.colab` shim and pre-installed pins | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/esm2-t30-150m-ur50d/` (the standalone path writes the manifest itself and stages every listed
   file, so the directory may not be seeded);
3. choose **Run all once** without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `BYOD_PATH = ''`, `VAL_FRACTION = 0.2`, `TEST_FRACTION = 0.2`, `SEED = 42`, `EPOCHS = 4`,
   `LEARNING_RATE = 1e-4`, `BATCH_SIZE = 8`, `TRAINABLE_LAYERS = 2`); the run must complete every code cell with no
   error output and **no restart** — record `restarted: false`; a run that needed a restart is not promotion
   evidence (RUN1, RUN10);
4. verify that Section 1 builds the isolated environment (it prints the isolated Python 3.12.12 and the number of
   locked packages), that the runtime cell reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision
   recorded in `metadata.dimer.generated_from`, and that the imported core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `torchvision==0.29.0`, `torchaudio==2.11.0`, `transformers==5.20.2`,
   `huggingface-hub==1.32.0`, `safetensors==0.8.0`, `numpy==2.5.3`;
5. verify every default-path stage completes:
   - the isolated environment built from the carried hash-locked lock with no GitHub access, and every later cell
     routed to it;
   - the three carried module cells execute (defining `ESM2Pipeline`, `verify_snapshot`, `stage_missing_files`,
     `validate_inputs`, `validate_dataset`, `split_dataset`, `generate_sample_dataset`, `write_dataset_csv`,
     `classification_metrics`, `majority_baseline`, `composition_baseline`) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(..., allow_download=True)`
     reporting the 6 entries fetched from `facebook/esm2_t30_150M_UR50D` at the immutable revision, and
     `verify_snapshot` reporting 6 verified files before the model loads;
   - the dataset manifest printed with 96 records, classes `['scattered', 'segment']`, 48/48 class counts, the
     ceilings and the digest, and the splits 56 / 20 / 20;
   - `pipe.embed` reporting 640-dimensional vectors and writing `outputs/esm2_protein_embeddings.csv`;
   - four baselines reported on the test split (majority accuracy 0.5; hydrophobic fraction near chance; the
     20-residue composition centroid above chance; the longest-hydrophobic-run rule at or near 1.0);
   - `pipe.adapt` reporting the trainable/total parameter counts and a four-epoch history with per-epoch validation
     metrics;
   - `pipe.evaluate` reporting validation and test accuracy, macro-F1, AUROC and per-class rows, and writing
     `outputs/esm2_protein_evaluation_report.json` with both baselines and the delta against the majority baseline;
   - `validate_inputs` accepting the six new sequences and `pipe.classify` writing
     `outputs/esm2_protein_predictions.csv` with per-class scores;
   - `pipe.save_artifact` writing `outputs/esm2_protein_adapter/{adapter.safetensors,manifest.json}`, and
     `ESM2Pipeline.from_artifact` reloading it with identical labels and a maximum absolute score difference below
     `1e-5` (the cell asserts both);
   - `outputs/esm2_protein_result.json` written with `NOTEBOOK_SOURCE`, the model identity, revision and licence,
     the dataset manifest, the evaluation report, the predictions, the artifact manifest and the runtime versions;
6. verify the exports exist and the interpretation section matches the observed path;
   then, in the same runtime, the **BYOD gate (REL12)**: set `USE_BYOD = True` with a representative labelled file
   (for example 30 records in 3 classes) and **Run after** from Section 4 — it must pass through adaptation,
   evaluation, export and reload with the BYOD data source in the adapter metadata — and record one refused input
   (for example a UTF-16 file or an empty upload) with its one-line message;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model
   identifier and immutable revision, whether the model cache and the weights directory were clean, outcome,
   produced outputs, the observed metrics (as observations, not a benchmark) and any warning or applicable `SHOULD`
   deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `esm2_protein_colab.ipynb` | `22df052` / `638ec73e83d6` | 2026-09-18 | Kaggle batch kernel `dimer-nb2-esm2-protein` v1 (Python 3.12.13, Tesla T4, empty Hugging Face cache, no repository checkout) | **Passed only after a manual restart** — not a one-pass Run all, not promotion evidence. 13/13 code cells after a fresh-process restart following the in-kernel dependency install (review ESM-M1) |
| `esm2_protein_colab.ipynb` | `ae499e1` / `638ec73e83d6` | 2026-09-18 | Local pre-flight harness (Windows, CPython 3.12, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/esm2_protein_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/esm2_protein_colab.ipynb`). Wall times are the sum of per-cell times reported by
the executor and include the model download where it occurred; they are measurements for the stated runtime, not
general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-09-18 | `22df052` / `638ec73e83d6` | Kaggle batch kernel `dimer-nb2-esm2-protein` v1 (Python 3.12.13, Tesla T4, clean cache) | Default sample path (download and verify 6 model files → validate → split → embed → baselines → adapt → evaluate → classify → export → reload) | 243.7 s | **Passed only after a manual restart** — not a one-pass Run all, not promotion evidence. 13/13 code cells after one fresh-process restart following the in-kernel install; test accuracy/macro-F1/AUROC 1.0 (n=20) against majority accuracy 0.5; reload parity 0.0. |
| 2026-09-18 | `ae499e1` / `638ec73e83d6` | Local pre-flight harness (Windows, CPython 3.12, CPU float32) | Default sample path (validate → split → embed → baselines → adapt → evaluate → classify → export → reload) | 92.9 s | **PASSED** — pre-flight; hosted clean-runtime run still required |
| 2026-10-04 | review-fix branch (revised notebook, before commit) | Local pre-flight harness (Windows, CPython 3.12, CPU float32, torch 2.14.0+cpu, `DIMER_NOTEBOOK_CI_PREINSTALLED=1`, snapshot pre-staged, `CUDA_VISIBLE_DEVICES=-1`) | Default path (16/16 code cells; learner cells 55.4 s); Section 12 activity (`TRAINABLE_LAYERS = 0`, Run after from Section 7: 6/6 cells, test 0.90 / AUROC 1.0, every export `trainable_layers: 0`); BYOD via `BYOD_PATH`: 30-record 3-class JSONL (splits 18/6/6) and 12-record binary CSV (8/2/2), both through export and reload (parity 0.0); refusals: cancelled upload and UTF-16 CSV with one-line messages, and after a refusal evaluation and export refuse (no head) | 334.9 s (all journeys) | **PASSED** — pre-flight only, **not** promotion evidence; the isolated-environment install path (Linux) was not exercised |
| 2026-10-04 | `37f7112` / `c8b7a65eab9b` | Colab CLI 0.7.4 sequential execution, fresh Colab VM, Tesla T4 (kernel Python 3.13.15; isolated Python 3.12.12, torch 2.14.0+cu130, transformers 4.57.6, safetensors 0.8.0, `cuda: True`; empty Hugging Face cache, no repository checkout) — not a browser Run all | Default settings only (download and verify 6 model files → validate → split → embed → baselines → adapt → evaluate → classify → export → reload) | 98.2 s (session wall time, including the 49 s environment build) | **PASSED — one pass, no restart, 0 errors.** 16/16 code cells in order (see the record below) |
| 2026-12-08 (00:20:14 UTC start) | `2c2cf15898d42ba6aa8664670d2e9cf2ec098c17` (branch `deps/transformers-5.20.2`, unpushed; transformers 5.20.2 / huggingface-hub 1.32.0 lock) / `350ba0f8e48ee402179c36bec6bfc11e8b0b8ac5` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-esm2-2c2cf15-4cf7`), via the workspace `colab-cli-serial-test-suite`; not a browser Run all; kernel Python 3.13.16, isolated Python 3.12.12 (60 locked packages, 78 s), torch 2.14.0+cu130, transformers 5.20.2, `cuda: True`; the branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed | Default settings only, no overrides; no DAT20 refusal run of this blob | 133.5 s (`wall_s`) | **One pass, no restart, 0 errors.** 16/16 code cells in order; every printed metric equals the 2026-11-02 run of `2bd0a8df` (see the record below) |

### 2026-10-04 Colab CLI T4 run of `37f7112` (blob `c8b7a65eab9b`)

- **Executor:** Google Colab CLI 0.7.4 (`colab exec -f`) on a fresh Colab VM with a Tesla T4. The CLI executes every
  code cell in order in one kernel; it is **not** a browser Run all, it records no execution counts (order is taken
  from the `Executing cell k/16` lines in the log), and it renders no forms.
- **Source identity:** the notebook was fetched from `raw.githubusercontent.com` at the full commit
  `37f7112b75fa0e2b5dd0fc470ea0d100e21b008b`; its Git blob `c8b7a65eab9b91438e91f48054f1a77bbceb55ed` was checked
  before the VM was allocated, and the executed notebook's 16 code-cell sources equal the committed ones.
- **Outcome:** 16/16 code cells, one pass, **no restart** (`restarted: false`), 0 error outputs, no output asks for a
  restart. Cells 4–6 (the carried `pipeline`, `samples` and `metrics` modules) print nothing by design.
- **Runtime (cells 1–3):** isolated environment `/content/dimer_isolated_env`, Python 3.12.12, 47 locked packages,
  built in 49 s; every later cell routed to it; `NOTEBOOK_SOURCE.repository_revision` `23be8f5` equals
  `metadata.dimer.generated_from`.
- **Model (cell 7):** `facebook/esm2_t30_150M_UR50D` at `a695f6045e2e32885fa60af20c13cb35398ce30c` (MIT), 6 files
  (595,260,503 bytes) fetched and 6 verified; device `cuda:0`.
- **Observed metrics** (observations, not a benchmark; all equal to the worked answers quoted from the local CPU
  check): 96 records, 48/48, splits 56/20/20; embedding cosine within 0.961 / between 0.9434; test baselines majority
  0.5 (macro-F1 0.3333), composition centroid 0.75 (AUROC 0.8), hydrophobic fraction 0.45 (AUROC 0.47), longest
  hydrophobic run 1.0; 10,259,842 of 148,140,123 parameters trained (4.8 s), validation accuracy 0.85 → 1.0 → 1.0 →
  1.0; test accuracy, macro-F1 and AUROC 1.0 (n = 20); 6/6 new sequences correct (scores 0.572–0.8462); adapter
  reload parity PASS, maximum score difference 0.0; seven files under `outputs/`.
- **Evidence files** (`docs/execution-evidence/2026-10-04/`, byte-exact copies):
  - `esm2_protein_colab_37f7112_colab-cli-t4.ipynb` — SHA-256 `7001b067cde61263a74c928e709d1cfe13f7dcfe360122f3f7004e982f12b49b`
  - `esm2_protein_colab_37f7112_colab-cli-t4_exec.log` — SHA-256 `7c8c36046e5375826e16c52bce950bad4e456b99de48b5dc3e9eb18996015813`
  - `esm2_protein_colab_37f7112_colab-cli-t4_run_summary.json` — SHA-256 `4ef640738f75e760e8d38cb0078f6ca9992943a3a94b18e5e25998b13c1604ac`
- **Not exercised:** a browser Run all, the BYOD gate (REL12, step 6) and its refusals, and the Section 12 activity
  (`TRAINABLE_LAYERS = 0`; its worked answer of test 0.90 / AUROC 1.0 comes from the local CPU check only).

### Hosted Colab T4 runs of blob `8957ea6a` (2026-10-29)

These runs executed the PR head `48f5711c5113b81549900b324fb0017196ea13c6`, notebook `tutorials/esm2_protein_colab.ipynb` blob `8957ea6afbbd68badc6722fe1ee225422028b59b`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session (not a browser `Run all`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**Default path (2026-10-29 03:42:25 UTC start).** Default settings, no overrides; session `suite-esm2-48f5711-4cf7`; wall 114.1 s (`wall_s`); `code_cells` 16, `executed_cells` 13, 0 errors. Retained evidence: [`docs/execution-evidence/2026-10-29/`](execution-evidence/2026-10-29/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 6, 'revision': 'a695f6045e2e32885fa60af20c13cb35398ce30c'}
{'test_split': 'majority', 'accuracy': 0.5, 'macro_f1': 0.3333, 'auroc': None}
{'test_split': 'residue_composition', 'accuracy': 0.75, 'macro_f1': 0.7442, 'auroc': 0.8}
{'test_split': 'hydrophobic_fraction', 'accuracy': 0.45, 'macro_f1': 0.4373, 'auroc': 0.47}
{'test_split': 'longest_hydrophobic_run', 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'delta_vs_baselines': {'majority': 0.5, 'residue_composition': 0.25, 'hydrophobic_fraction': 0.55, 'longest_hydrophobic_run': 0.0}, 'report': 'outputs/esm2_protein_evaluation_report.json'}
{'split': 'test', 'n': 20, 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'reload_parity': 'PASS', 'labels_equal': True, 'max_abs_score_diff': 0.0, 'loaded_from': 'outputs/esm2_protein_adapter'}
```

**DAT20 refusal record (2026-10-29, blob `8957ea6a`).** Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'` (the run copy differs from the blob in exactly those 2 source lines). The suite cut the run copy right after the refusing cell `esm2_protein-17`, dropping 17 cells (8 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `1f20db21f4ce867edeefd0fe12d0a5cb709491c188822bd87d3d850b5072a31c` (Git blob `6011b491`), equal to the summary's `run_copy_sha256`. The cut copy's earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no traceback, and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: ValueError: CSV header ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income', 'median_house_value'] is missing required column(s) ['id', 'sequence', 'label']; fix the file, then run this cell and every cell after it again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 17 cut cells, which did not run in it. Session `suite-esm2-48f5711-4cf7`, wall 107.1 s. Retained evidence: [`docs/execution-evidence/2026-10-29/`](execution-evidence/2026-10-29/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-10-29/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `esm2_protein_colab_48f5711_colab-cli-t4_default.ipynb` | `fcb11a2abe68f52abb755b07238ddc551aa38fd17fa5c0785dfa15fff78533cd` | `fcb11a2abe68f52abb755b07238ddc551aa38fd17fa5c0785dfa15fff78533cd` (unchanged, no local path) |
| `esm2_protein_colab_48f5711_colab-cli-t4_default_exec.log` | `113008984948a7a80e1a9a42a2bd37a7d306e270f88a84228a6220371cae8bc2` | `3961027ec17dd8dfc95b05b8c7808d7bbaaccd4fd00d7da9951b381b8da24cee` (2 local-path replacements) |
| `esm2_protein_colab_48f5711_colab-cli-t4_default_run_summary.json` | `356ff073e5b8e3a71e3fba9f7ba60a29a1248d73e67370ee964a02ff6b0c31fe` | `356ff073e5b8e3a71e3fba9f7ba60a29a1248d73e67370ee964a02ff6b0c31fe` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-10-29/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `esm2_protein_colab_48f5711_colab-cli-t4_refusal.ipynb` | `1f1c3523d8845981f2f268b8b54652aa10febcb812424739f8c01b61842c5379` | `1f1c3523d8845981f2f268b8b54652aa10febcb812424739f8c01b61842c5379` (unchanged, no local path) |
| `esm2_protein_colab_48f5711_colab-cli-t4_refusal_exec.log` | `b3b3ee693be5c8cb0cd34c6edfe5ad7a95fbbdbe5e58f655b74fce8c5ec149e8` | `051e133bf519c4b16f33f222ba0a9107e22090d47d6cd3461389d70b6f6f5ae7` (2 local-path replacements) |
| `esm2_protein_colab_48f5711_colab-cli-t4_refusal_run_summary.json` | `f0fb214cb65da0fe7471a6f19c79797ea577e220380b9c57f78543c860424aed` | `f0fb214cb65da0fe7471a6f19c79797ea577e220380b9c57f78543c860424aed` (unchanged, no local path) |
| `esm2_protein_colab_48f5711_colab-cli-t4_refusal_run_copy.ipynb` | `1f20db21f4ce867edeefd0fe12d0a5cb709491c188822bd87d3d850b5072a31c` | `1f20db21f4ce867edeefd0fe12d0a5cb709491c188822bd87d3d850b5072a31c` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12) and a browser `Run all` of the interactive journeys (REL2).

### Hosted Colab T4 runs of blob `2bd0a8df` (2026-11-02)

These runs executed `main` at `bec13b9a70f8698de56312c6a02f49229a7d06b3`, notebook `tutorials/esm2_protein_colab.ipynb` blob `2bd0a8dff603cbcf874a3ebbb5ba124f59c83c07`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-02 18:46:01 UTC start). Default settings, no overrides; session `suite-esm2-bec13b9-4cf7`; wall 110 s (`wall_s`); `code_cells` 16, all logged in order by `exec.log` (`executed_cells` 13: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-02/`](execution-evidence/2026-11-02/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'verified_files': 6, 'revision': 'a695f6045e2e32885fa60af20c13cb35398ce30c'}
{'test_split': 'fine_tuned', 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'test_split': 'fine_tuned', 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'test_split': 'fine_tuned', 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'test_split': 'fine_tuned', 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'delta_vs_baselines': {'majority': 0.5, 'residue_composition': 0.25, 'hydrophobic_fraction': 0.55, 'longest_hydrophobic_run': 0.0}, 'report': 'outputs/esm2_protein_evaluation_report.json'}
{'split': 'test', 'n': 20, 'accuracy': 1.0, 'macro_f1': 1.0, 'auroc': 1.0}
{'reload_parity': 'PASS', 'labels_equal': True, 'max_abs_score_diff': 0.0, 'loaded_from': 'outputs/esm2_protein_adapter'}
```

**Refused as designed** (DAT20 refusal record, 2026-11-02 18:49:13 UTC start, blob `2bd0a8df`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'`. The suite cut the run copy right after the refusing cell `esm2_protein-17`, dropping 17 cells (8 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `4c6b56c33b21bed689ce25f791b131dcd435dbd1a32fc1b8812d6e90209c7db5` (Git blob `29600ae5`), equal to the summary's `run_copy_sha256`. Its 8 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: ValueError: CSV header ['longitude', 'latitude', 'housing_median_age', 'total_rooms', 'total_bedrooms', 'population', 'households', 'median_income', 'median_house_value'] is missing required column(s) ['id', 'sequence', 'label']; fix the file, then run this cell and every cell after it again (the earlier results of this session and their outputs/ files were removed).
```

This run says nothing about the 17 cut cells, which did not run in it. Session `suite-esm2-bec13b9-4cf7`, wall 106.4 s. Retained evidence: [`execution-evidence/2026-11-02/`](execution-evidence/2026-11-02/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-02/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `esm2_protein_colab_bec13b9_colab-cli-t4_default.ipynb` | `beff175f67ca12101c3b9ea1eaa6f332eed0f4dd57d282f9b8f9bc38e4ac1ed1` | `beff175f67ca12101c3b9ea1eaa6f332eed0f4dd57d282f9b8f9bc38e4ac1ed1` (unchanged, no local path) |
| `esm2_protein_colab_bec13b9_colab-cli-t4_default_exec.log` | `10509bd2a9c3de9d34d77513f902f74d6f77c8103b4a37c954ce396d90ebdf4e` | `9a9d118e61088bbd0f9fd6a7b1fd1e5ae02746e4a7eda2a11502a291ba33b14d` (2 local-path replacements) |
| `esm2_protein_colab_bec13b9_colab-cli-t4_default_run_summary.json` | `f62230b1ecdedcc0b459f6d6e581b76a6690f97a2fd0605516015dfcf4b2697d` | `f62230b1ecdedcc0b459f6d6e581b76a6690f97a2fd0605516015dfcf4b2697d` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-02/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `esm2_protein_colab_bec13b9_colab-cli-t4_refusal.ipynb` | `5cfbe1597f6793a89d2f1829c7f750841537a1c90893db39aa40d9f045709c17` | `5cfbe1597f6793a89d2f1829c7f750841537a1c90893db39aa40d9f045709c17` (unchanged, no local path) |
| `esm2_protein_colab_bec13b9_colab-cli-t4_refusal_exec.log` | `542f0fbe64fbdae7477678be4895269d0f5d690e4c97465d020f90639c114e63` | `06925cbe5d03505785fb935b9a724314daac5dae1a758418540ca8538fa100c3` (2 local-path replacements) |
| `esm2_protein_colab_bec13b9_colab-cli-t4_refusal_run_summary.json` | `ea1d22deacbdee0a471042f84088cc045bded6e5404649e0ad612a9788617250` | `ea1d22deacbdee0a471042f84088cc045bded6e5404649e0ad612a9788617250` (unchanged, no local path) |
| `esm2_protein_colab_bec13b9_colab-cli-t4_refusal_run_copy.ipynb` | `4c6b56c33b21bed689ce25f791b131dcd435dbd1a32fc1b8812d6e90209c7db5` | `4c6b56c33b21bed689ce25f791b131dcd435dbd1a32fc1b8812d6e90209c7db5` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

### Hosted Colab T4 run of blob `350ba0f8` (2026-12-08)

This run executed `2c2cf15898d42ba6aa8664670d2e9cf2ec098c17` (branch `deps/transformers-5.20.2`, unpushed; the transformers 5.20.2 / huggingface-hub 1.32.0 / safetensors 0.8.0 / tokenizers 0.23.3 lock), notebook `tutorials/esm2_protein_colab.ipynb` blob `350ba0f8e48ee402179c36bec6bfc11e8b0b8ac5`, with the Colab CLI 0.8.0 (`colab exec -f`) on a fresh Colab Tesla T4 session via the workspace `colab-cli-serial-test-suite`: sequential CLI execution, not a browser `Run all`. The branch was unpushed, so the suite was fed the committed bytes from `git cat-file`, and its Git-blob check passed. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true, `stop_verified` true (VM released), and the executed notebook's SHA-256 equals its `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-12-08 00:20:14 UTC start). Default settings, no overrides; session `suite-esm2-2c2cf15-4cf7`; wall 133.5 s (`wall_s`); `code_cells` 16, all logged in order by `exec.log` (`Executing cell 1/16` … `16/16`; `executed_cells` 13: the cells that printed output); 0 errors. Isolated Python 3.12.12, 60 locked packages, 78 s; `torch` 2.14.0+cu130, `transformers` 5.20.2, `cuda: True`; 6 of 6 snapshot files verified at `a695f6045e2e32885fa60af20c13cb35398ce30c`. Retained evidence: [`execution-evidence/2026-12-08/`](execution-evidence/2026-12-08/).

**Compared with the 2026-11-02 default run of `2bd0a8df`** (transformers 4.57.6; `execution-evidence/2026-11-02/esm2_protein_colab_bec13b9_colab-cli-t4_default.ipynb`), by `difflib` over every printed line with times, durations, progress-bar states and paths normalised (62 lines before, 113 after): every metric line equals — 96 records, splits 56/20/20, test baselines majority 0.5 (macro-F1 0.3333), residue composition 0.75 (AUROC 0.8), hydrophobic fraction 0.45 (AUROC 0.47), longest hydrophobic run 1.0, `delta_vs_baselines` 0.5 / 0.25 / 0.55 / 0.0, validation and test accuracy, macro-F1 and AUROC 1.0 (n = 20), 10,259,842 of 148,140,123 parameters trained, reload parity PASS with maximum score difference 0.0. The differences are: `locked_packages` 47 → 60 and, in the `NOTEBOOK_SOURCE` line, `repository_revision` `5379c26` → `34a32a7` and `transformers` 4.57.6 → 5.20.2 (the lock change); new under transformers 5.20.2 / huggingface-hub 1.32.0: the Hub's unauthenticated-request warning, a `Loading weights` progress bar at each of the 4 model loads, and a `LOAD REPORT` table at each load (`EsmModel`: 5 `lm_head.*` keys `UNEXPECTED`; `EsmForSequenceClassification`: the same 5 `UNEXPECTED` plus 4 `classifier.*` keys `MISSING`), which replace 4.57.6's two-line "Some weights of EsmForSequenceClassification were not initialized … You should probably TRAIN this model" notice at each of the 2 classifier loads. No DAT20 refusal run was made on this blob.

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-12-08/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `esm2_protein_colab_2c2cf15_colab-cli-t4_default.ipynb` | `5a765825173b8becd8b8547407ff58a60e2cd21d2ec657be71dfaefbcc955440` | `5a765825173b8becd8b8547407ff58a60e2cd21d2ec657be71dfaefbcc955440` (unchanged, no local path) |
| `esm2_protein_colab_2c2cf15_colab-cli-t4_default_exec.log` | `4b393905d0c34ac72964e3327f9b9c60c691d957e116e3ad0b67d26f7f4bf09b` | `95d4e1d0ac619601f9d8cc0fafa80de944c77e33090d657aaab546cf3c4dc612` (2 local-path replacements) |
| `esm2_protein_colab_2c2cf15_colab-cli-t4_default_run_summary.json` | `e23d101f3008faf15f5d7d045d515e26d2db9850e19041b4f9f4d928fe7a9176` | `e23d101f3008faf15f5d7d045d515e26d2db9850e19041b4f9f4d928fe7a9176` (unchanged, no local path) |

Not exercised by this run: the DAT20 refusal, an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and the Section 12 activity.

## Current status

**Candidate.** The current blob is `350ba0f8` (branch `deps/transformers-5.20.2` at `2c2cf15`, the transformers 5.20.2 / huggingface-hub 1.32.0 lock; not yet on `main`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 16 code cells, exit 0, 0 errors, 133.5 s), and every printed metric equals the 2026-11-02 run of `2bd0a8df` under transformers 4.57.6. No DAT20 refusal run was made on this blob. The hosted runs of earlier blobs, including `2bd0a8df`, are history for it (REL14). The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys).

**Previous blob (2026-11-02; history, REL14).** The blob `2bd0a8df` (the current blob on 2026-11-02, `main` at `bec13b9`, after the 2026-11 lock upgrades; history since the transformers 5.20.2 lock) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `esm2_protein-17`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `8957ea6a`, are history for it (REL14). The remaining gates are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys).

**History (earlier blob; REL14).** The blob `8957ea6a` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades) (code commit `d9dc7f3`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results and `outputs/` files and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); on 2026-10-29 its default path (16 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `esm2_protein-17`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`). The remaining gates then were REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser run of the interactive journeys); earlier blobs' runs are history (REL14).

**History (earlier blobs; REL14).** Status then: **Candidate.** The 2026-09-18 promotion rested on a Kaggle run of blob `638ec73e83d6` that completed only after a
manual restart following the in-kernel install; under NOTEBOOK_SPEC 2.2 (RUN1, RUN10) that is not a one-pass Run all,
so the Notebook Review Framework v1 review (2026-10-03, ESM-M1) returned the repository to Candidate. The revised
notebook builds an isolated, hash-locked environment instead (Linux x86_64 only), and also fixes the review's
baseline (ESM-M2), BYOD (ESM-M3, ESM-m2), guided-layer (ESM-M4) and activity (ESM-m1) findings. Its local CPU
pre-flight (above) is not promotion evidence. On 2026-10-04 blob `c8b7a65eab9b` (commit `37f7112`)
completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 under the Colab CLI (16/16 code cells,
recorded above). That run is sequential CLI execution, not a browser Run all. Status then stayed **Candidate**: promotion
then still needed the BYOD gate of step 6 (REL12) and the maintainer's approval.
