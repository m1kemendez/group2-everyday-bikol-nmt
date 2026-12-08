---
base_model: facebook/nllb-200-distilled-600M
library_name: peft
tags:
- lora
- translation
- transformers
---

# Group 2: Everyday Catanduanes Bikol LoRA

Prepared for Group 2, CSTRACKC2, BSCS 4B. New training and evaluation used the frozen 1,500-triple English/Southern/Northern corpus in this repository. The adapter supports each dialect to English and English to each dialect. It uses the supported Tagalog proxy token `tgl_Latn` with `[south]` / `[north]` text prefixes; this is not native pretrained Catanduanes coverage.

The base revision is `f8d333a098d19b4fd9a8b18f94170487ad3f821d`. Download the base separately with `download_base.py`. The application loads the base explicitly and then this adapter through `ml_runtime.Engine`.

Training completed 15 epochs; epoch 14 had the lowest validation loss (2.078975). Settings: rank 16, alpha 32, dropout 0.05, q_proj/v_proj, learning rate 3e-4, AdamW, 119 warmup steps, effective batch 32, seed 42, BF16 on RTX 4050. Full settings and tensor SHA-256 are in `run_manifest.json`.

## Held-out measurements

Each row uses 225 held-out sentences. Higher BLEU/chrF++ and lower TER mean closer agreement with the supplied reference. These scores are not percentage accuracy.

| Condition | Direction | BLEU | chrF++ | TER |
| --- | --- | ---: | ---: | ---: |
| baseline | bcl_South to eng_Latn | 10.035 | 33.545 | 89.507 |
| baseline | bcl_North to eng_Latn | 8.285 | 30.334 | 93.051 |
| baseline | eng_Latn to bcl_South | 1.946 | 26.625 | 115.613 |
| baseline | eng_Latn to bcl_North | 1.702 | 25.384 | 119.298 |
| lora | bcl_South to eng_Latn | 31.462 | 49.277 | 55.038 |
| lora | bcl_North to eng_Latn | 28.554 | 47.327 | 57.957 |
| lora | eng_Latn to bcl_South | 10.613 | 38.140 | 73.829 |
| lora | eng_Latn to bcl_North | 10.791 | 35.861 | 74.635 |

## Limits and attribution

This is an academic prototype for short everyday sentences. It still produces incorrect meanings and should be reviewed by a speaker. Test references and error annotations have not received independent native-speaker sign-off. Exact normalized split overlap is zero; related sentences may still share vocabulary. The timing target was met only for the shortest of three tested LoRA inputs. See the full report and `results/`.

The corpus combines supplied workbooks and shared Pandan material; source permissions for wider redistribution were not independently supplied. Keep this repository private pending permission and instructor access. The base model's card lists CC-BY-NC-4.0; consult its terms separately. No new permission for third-party corpus material is asserted here.

Code structure was adapted from the earlier chat project, with new data, corrected supported proxy tokens, fresh learned weights and newly measured results. ChatGPT/Codex assistance with code, data preparation, annotations and reporting is disclosed in Section 7.2 of the report. No earlier group's adapter or scores are used.
