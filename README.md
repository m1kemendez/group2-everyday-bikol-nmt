# Group 2: Everyday Bikol NMT

Repository: https://github.com/m1kemendez/group2-everyday-bikol-nmt (private; instructor access required).

Submission report: [Group 2 capstone report](Group2_Mendez_Capstone_Report.docx). Adapter release: [v1.0-group2](https://github.com/m1kemendez/group2-everyday-bikol-nmt/releases/tag/v1.0-group2). Read [START_HERE.txt](START_HERE.txt) for the LMS steps and remaining instructor-access requirements.

Translation between English and Southern Catanduanes Bikol (Viracnon) or Northern Catanduanes Bikol (Pandan). The project uses a 1,500-row parallel corpus and a newly trained NLLB-200 LoRA adapter. The four directions are English to each dialect and each dialect to English.

Training completed 15 epochs on a local RTX 4050; epoch 14 was selected by validation loss. Final evaluation contains 1,800 predictions across four directions and two model conditions. Southern-to-English BLEU increased from 10.035 to 31.462. The complete scores, latency measurements, 40 AI-assisted error annotations, notebook execution and actual-model app checks are in `results/`. The 300 ms target was met only for the shortest of three LoRA timing cases; no general accuracy or speed guarantee is claimed.

## Project contents

- `data/cleaned_parallel_corpus.csv` and `.json`: all 1,500 complete triples.
- `data/splits/`: 1,050 training, 225 validation and 225 test rows, seed 42.
- `data/provenance.csv`, `docs/source_manifest.json`: row-level sourcing.
- `data/sources/`: the supplied workbook inputs and shared corpus.
- `prepare_data.py`: cleaning, frozen splits, leakage checks and vocabulary analysis.
- `train.py`, `nmt.py`: fresh LoRA fine-tuning, checkpointing and tokenization.
- `ml_runtime.py`, `main.py`, `static/index.html`: model inference, API, web interface and SQLite feedback.
- `evaluate.py`: zero-shot versus LoRA evaluation in all four directions and measured latency.
- `notebooks/Group2_Everyday_Bikol_NMT.ipynb`: reproducible workflow and full project code.
- `results/`: actual logs and measurements, populated by the corresponding commands.

## Set up

Python 3.12 is recommended. Create an isolated environment, install a PyTorch build matching the machine, then install the other dependencies. Use the official selector at https://pytorch.org/get-started/locally/ for a different GPU or operating system.

Windows with a compatible NVIDIA GPU:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_base.py
.\.venv\Scripts\python.exe check_project.py
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe main.py
```

Open http://127.0.0.1:8000. API documentation is at http://127.0.0.1:8000/docs. The base weights are about 2.46 GB and are excluded from the repository. `BIKOL_BASE_MODEL` may point to an existing verified local base folder. Training uses 15 full epochs, AdamW, a linear schedule with 6% warmup, r=16, alpha=32, dropout=0.05 and q_proj/v_proj adapters. Best-validation weights are exported to `adapter/`.

An interrupted training run can continue with the same arguments plus `--resume`. A checkpoint is accepted only when the recorded splits and settings match. The runtime checkpoint contains only this run's trainable matrices, optimizer, scheduler and RNG state. Never load an untrusted checkpoint.

To reproduce training while preserving the submitted adapter/results, create a fresh experiment folder. Point it to the verified base that was already downloaded:

```powershell
$env:BIKOL_BASE_MODEL = (Resolve-Path runtime/base_model).Path
.\.venv\Scripts\python.exe start_new_run.py --out runtime/reproduction
.\.venv\Scripts\python.exe runtime/reproduction/prepare_data.py
.\.venv\Scripts\python.exe runtime/reproduction/train.py --epochs 15 --batch-size 32 --accumulation 1
.\.venv\Scripts\python.exe runtime/reproduction/evaluate.py --batch-size 8
.\.venv\Scripts\python.exe runtime/reproduction/plot_results.py
```

The notebook provides the complete source and the equivalent reconstruction workflow. Its training and evaluation switches default to False so opening it cannot overwrite submitted evidence.

The CPU can run inference with a CPU PyTorch build, but full training is set to require CUDA. If GPU memory is insufficient, profile a fresh run with `--profile --batch-size 2 --accumulation 8` before training. Do not change batch size in the middle of a resumed run.

## Corpus and experiment controls

The workbook merge combined Southern and Northern translations by their English sentences. Later edits replaced incomplete rows, repeated translations and 333 less useful sentences with complete triples from the shared Pandan dataset. Final contributions are 1,097 workbook triples and 403 shared-corpus triples. These counts describe provenance, not independent native-speaker validation. No new dialect translations were invented during assembly.

Cleaning retains diacritics in Unicode NFC, removes stray HTML/control characters and normalizes whitespace. No unverified spelling substitutions are applied. Exact normalized sentence intersections are checked in all three language columns. The Tagalog-Ugnayan treebank is a reference for vocabulary overlap only and is not included in model training. Its small size limits interpretation of the overlap percentage.

NLLB does not provide native tokens for these two Catanduanes variants. This project explicitly uses the supported `tgl_Latn` token as a Tagalog proxy, with plain-text `[south]` and `[north]` tags to distinguish the desired dialect. English uses `eng_Latn`. The same convention and greedy decoding are used for baseline and adapter evaluation. This proxy is a limitation, not a claim of native Bikol coverage.

Hyperparameters and checkpoints use the validation split. The held-out test split is reserved for the final baseline/adapter comparison. `evaluate.py` records every prediction, metric signatures, software versions and file hashes. It resumes an interrupted evaluation only under the same protocol, and refuses to overwrite a completed evaluation. The saved results come from the Group 2 training run.

## API and feedback

```json
{"source_text":"Kumusta ka?","source_lang":"bcl_South","target_lang":"eng_Latn"}
```

POST this to `/api/v1/translate`. Success includes translated text, latency, token counts, a translation ID and a model score. The score is mean generated-token probability and is not translation accuracy. Feedback is linked to an actual translation ID and saved to `runtime/feedback.sqlite3` through `/api/v1/feedback`. Model-loading failures are reported; the app has no dictionary or fabricated-output fallback.

## Attribution and disclosure

The application structure builds on a previously assembled Bikol NMT prototype. Group 2 uses a new corpus, a supported proxy-token strategy, new training and newly measured results. Shared corpus material is credited in the data manifest. Original collection dates and written redistribution permissions were not included with the source files. Confirm the required permissions before wider distribution and keep the repository private until its sharing conditions are settled.

ChatGPT/Codex assisted with data preparation, code, the notebook, error annotations and report drafting, as recorded in Section 7.2. Review the reflection and annotations against the group's experience. The Git history records the actual dates of assembly, checks and packaging.

## Sources

- NLLB model: https://huggingface.co/facebook/nllb-200-distilled-600M
- NLLB usage: https://huggingface.co/docs/transformers/model_doc/nllb
- LoRA: https://huggingface.co/docs/peft/main/package_reference/lora
- PyTorch installation: https://pytorch.org/get-started/locally/
- SacreBLEU: https://github.com/mjpost/sacrebleu
- Tagalog reference: https://github.com/UniversalDependencies/UD_Tagalog-Ugnayan

## LMS submission

Upload `Group2_Mendez_Capstone_Report.docx` using the instructor's GroupName_Surnames filename pattern and paste the actual repository URL. The repository must be shared with the instructor. The report links the adapter release, corpus, notebook and results. The cover uses the supplied member details; add any additional group members before submission. Both local Windows checks and an actual Colab CPU verification are recorded. Keep the LMS confirmation after you submit.

### Colab environment check

`notebooks/Colab_Submission_Check.ipynb` is prepared for a fresh Colab runtime. Upload that notebook to Colab, choose **Runtime > Run all**, and upload `Group2_Mendez_Submission.zip` when prompted. It installs project dependencies in a separate environment using Colab's PyTorch, verifies the package hashes and recorded metrics, reconstructs the data splits, downloads the pinned base, and tests the saved model through the API and feedback store. It requires no GitHub token or Drive mount. It does not repeat training or alter submitted predictions.

An actual Colab CPU run completed on 9 December 2026 using Python 3.13.18 and PyTorch 2.14.1+cpu. The uploaded package's hashes, all eight metric rows, two API tests, reconstructed splits, base checksum, saved-adapter translation and feedback passed. The tested adapter hash matches this repository. Setup required the `--without-pip` environment fix. The receipt is in `results/colab_run/Group2_Colab_Verification.json`; `results/colab_verification_check.json` identifies the tested source commit and scope. Colab training was not repeated, and its CPU example latency does not replace the recorded local GPU latency table. pip logged compatibility warnings for inherited Colab packages; a clean global pip dependency check is not claimed.

For a future run, keep the JSON receipt and executed notebook outputs after all cells succeed. The exact edited notebook from the completed Colab session has not been downloaded; the receipt contains its successful command logs. The submitted primary code notebook was separately executed locally.
