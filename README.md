# English and Catanduanes Bikol Translation

Group 2, CSTRACKC2, BSCS 4B

We built a translator for short everyday sentences in English, Southern Catanduanes Bikol (Viracnon) and Northern Catanduanes Bikol (Pandan). It supports English to either dialect and either dialect to English.

The model uses NLLB-200 distilled 600M with a LoRA adapter. Training ran for 15 epochs on an RTX 4050 laptop GPU. Epoch 14 had the lowest validation loss and was used for the final model.

- [Report](Group I-2_Mendez_Oclarino_Capstone_Report.docx)
- [Adapter release](https://github.com/m1kemendez/group2-everyday-bikol-nmt/releases/tag/v1.0-group2)
- [Full results](results/evaluation_metrics.csv)

## Dataset

The corpus contains 1,500 complete English, Southern and Northern sentence triples. Seed 42 gives 1,050 training rows, 225 validation rows and 225 test rows. Each triple stays in one split before the four translation directions are created. The normalized sentence-overlap checks found no shared sentences between splits.

The merge and replacement records account for 1,097 workbook triples and 403 triples from the shared Pandan corpus. The last selection replaced 333 specialized or less useful entries with everyday sentences. Row sources are in `data/provenance.csv`, and the editing history is in `docs/`.

Translation credits supplied by the group are John Mike Mendez for Southern Bikol, and Henry Arimado and Randave Dana for Northern Bikol. Original translation dates and written source permissions have not been supplied.

Cleaning retains accents, normalizes Unicode and whitespace, and checks missing text and duplicates. Tagalog-Ugnayan is used only for the vocabulary comparison.

## Results

Each direction was evaluated on the same 225 held-out rows for the base and LoRA model.

| Direction | Base BLEU | LoRA BLEU |
| --- | ---: | ---: |
| Southern to English | 10.035 | 31.462 |
| Northern to English | 8.285 | 28.554 |
| English to Southern | 1.946 | 10.613 |
| English to Northern | 1.702 | 10.791 |

`results/` contains all 1,800 predictions, BLEU/chrF++/TER scores, training losses, latency measurements and 40 AI-assisted error annotations. The LoRA latency averages were 142.2, 332.4 and 327.9 ms for inputs of 10, 25 and 28 model tokens. Only the shortest case met the 300 ms target. The corpus and error annotations still need independent speaker review.

NLLB has no native language code for these Catanduanes variants. Both use `tgl_Latn` as a Tagalog proxy with `[south]` and `[north]` text tags. English uses `eng_Latn`. The same tags and greedy decoding are used in the base and LoRA comparisons.

## Run the application

Use Python 3.12 and a PyTorch build suited to the computer. For the tested Windows/NVIDIA setup:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_base.py
.\.venv\Scripts\python.exe check_project.py
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe main.py
```

Open http://127.0.0.1:8000. The API documentation is at http://127.0.0.1:8000/docs. The base weights are about 2.46 GB and are downloaded separately. Set `BIKOL_BASE_MODEL` to use an existing verified base folder. For another platform, select the appropriate PyTorch build from https://pytorch.org/get-started/locally/.

The translation endpoint is `POST /api/v1/translate`:

```json
{"source_text":"Kumusta ka?","source_lang":"bcl_South","target_lang":"eng_Latn"}
```

The response includes the translation, model score, token counts, latency and a translation ID. The score comes from generated-token probabilities; it is not percentage accuracy. The feedback endpoint links reports to translation IDs and saves them in `runtime/feedback.sqlite3`.

## Notebooks and Colab

`notebooks/Group2_Everyday_Bikol_NMT.ipynb` contains the full code, data checks and recorded results. Its training switches are off by default. It rebuilds code in a separate runtime folder when checking the workflow.

`notebooks/Colab_Submission_Check.ipynb` checks the uploaded project and saved model in Colab. A CPU run passed on 9 December 2026 using Python 3.13.18 and PyTorch 2.14.1+cpu. It checked the package hashes, scores, splits, API tests, base checksum, translation and feedback. The run record is in `results/colab_run/`; the verification summary is in `results/colab_verification_check.json`.

Colab setup needed `--without-pip`. Its installation log includes warnings about inherited Colab packages, although the project checks passed. The run did not repeat training. Its CPU response time is separate from the local GPU timing table. The exact edited Colab notebook has not been downloaded; its command logs are saved in the JSON record.

## Repeat training

Create a new experiment folder to keep the current model and results:

```powershell
$env:BIKOL_BASE_MODEL = (Resolve-Path runtime/base_model).Path
.\.venv\Scripts\python.exe start_new_run.py --out runtime/reproduction
.\.venv\Scripts\python.exe runtime/reproduction/prepare_data.py
.\.venv\Scripts\python.exe runtime/reproduction/train.py --epochs 15 --batch-size 32 --accumulation 1
.\.venv\Scripts\python.exe runtime/reproduction/evaluate.py --batch-size 8
.\.venv\Scripts\python.exe runtime/reproduction/plot_results.py
```

Training uses AdamW, learning rate 3e-4, rank 16, alpha 32, dropout 0.05 and q_proj/v_proj adapters. The schedule has linear decay and 6% warmup. A resumed run uses `--resume` with the same arguments and split hashes. Full training requires CUDA; inference also works on a CPU. Settings and package versions are recorded in `results/` and `requirements-lock.txt`.

## Sources and assistance

The application builds on an earlier Bikol NMT prototype. This project has its own merged corpus, supported proxy-token setup, trained adapter and measured results. Source permissions for wider distribution have not been supplied, so the repository remains private. The instructor needs access before submission.

We used ChatGPT/Codex for data preparation, coding, debugging, error annotations and report drafting. Section 7.2 of the report describes that assistance. Git commits show the actual dates of assembly and checking.

- [NLLB model](https://huggingface.co/facebook/nllb-200-distilled-600M)
- [NLLB documentation](https://huggingface.co/docs/transformers/model_doc/nllb)
- [LoRA documentation](https://huggingface.co/docs/peft/main/package_reference/lora)
- [SacreBLEU](https://github.com/mjpost/sacrebleu)
- [Tagalog-Ugnayan reference](https://github.com/UniversalDependencies/UD_Tagalog-Ugnayan)

## Submission

Upload the report and paste https://github.com/m1kemendez/group2-everyday-bikol-nmt into the LMS. Confirm instructor access to the private repository first. `START_HERE.txt` lists the files and remaining submission steps. The project has not been submitted to the LMS.
