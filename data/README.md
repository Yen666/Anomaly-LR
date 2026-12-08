# IAD-LR-7.6K

`IAD-LR-7.6K.json`: 7,613 instances, 1,600 MMAD images (800 normal / 800 anomalous,
38 categories; DS-MVTec, MVTec-LOCO, VisA, GoodsAD). Images are **not** included; `image`
is a path relative to the MMAD image root.

| field | meaning |
|---|---|
| `dataset` | always `MMAD` |
| `source_key` | MMAD image key |
| `question_type` | MMAD subtask (Anomaly Detection, Defect Classification/Localization/Description/Analysis, Object Classification/Analysis/Structure/Details) |
| `is_defect` | whether the image is anomalous |
| `image` | list with one relative image path |
| `bboxes` | defect boxes `[x1, y1, x2, y2]`, normalised to `[0, 1]`; `[]` for normal images |
| `conversations` | `human`: MMAD question and options; `gpt`: `<think>…</think>\n<lvr>\n<answer>…</answer>` |
| `use_lvr`, `variant` | bookkeeping flags (`true`, `global_only`) |

Questions, options and answers are taken unchanged from MMAD. During training the `<lvr>`
placeholder is expanded to the visual tokens inside `bboxes`, whose image embeddings are the
targets of the latent loss.

