# Choosing training data

Start with the [detection and panoptic example](../data/configs/cv_unify/detection_panoptic.yaml)
to exercise text and image supervision. You can remove either group to
prepare a single task. The full [multitask recipe](../data/configs/cv_unify/cv_unify_baseline_v9.yaml)
also includes datasets for which you must supply a local JSONL path.

## Two-task example

Run commands from the repository root. Follow the [Corpus download and
extraction instructions](train_data_prepare.md#download-sensenova-vision-corpus-50m).
For each selected task, use the following paths relative to the repository.

| Entry | Annotation under `jsonl_generate/train_jsonls/` | Original images | Target |
| --- | --- | --- | --- |
| `GroceryStore_detect` | `structure_view_understanding/GroceryStore_total_unified_bbox_und.jsonl` | [GroceryStore](train_data_prepare.md#structured-visual-understanding) under `datas/train_data/GroceryStore/` | Text boxes in the JSONL |
| `Cityscapes_panoptic` | `segmentation/cityscapes_total_unified_genseg_edit_regenerated.jsonl` | [Cityscapes](train_data_prepare.md#source-images-for-released-segmentation-annotations) under `datas/train_data/Cityscapes/leftImg8bit/train/` | RGB masks under `datas/SenseNova-Vision-Corpus-50M/Cityscapes/genseg/` |

Keep the subdirectories named in each record, including the GroceryStore
split directory and the Cityscapes city name. If you only select detection,
you can skip the mask archives and fetch just the box annotations with the
command below. The GroceryStore JSONL includes paths under `test/`. If you
evaluate on this source, exclude any evaluation images from your training set.

```bash
python -m huggingface_hub.commands.huggingface_cli download \
  sensenova/SenseNova-Vision-Corpus-50M \
  structure_view_understanding/GroceryStore_total_unified_bbox_und.jsonl \
  --repo-type dataset --revision 03dd7edfa27ee8bf6b20f91b6861cc2ba06bfd18 \
  --local-dir jsonl_generate/train_jsonls
```

For this single-task run, copy the example YAML, remove the entire
`seg_instance_sft` group and set `CONFIG` below to your copy.

## Check local data

Use the project environment. This command reads local files on CPU without a
checkpoint. It checks the first 32 rows per dataset in file order by default.

```bash
CONFIG=data/configs/cv_unify/detection_panoptic.yaml
python tools/data_prepare/check_training_data.py --config "$CONFIG" \
  --sample-per-dataset 32 --report-dir results/data_check
```

For a complete scan, replace `--sample-per-dataset 32` with `--full`. This
reads all source rows and referenced media, including rows beyond the training
limit. It hashes each JSONL and keeps a set of row digests for one file at a
time. Allow extra memory and I/O for large sources. Sampling checks the file
prefix before any loader shuffle. It does not estimate training exposure.

- Exit **0** means no errors in the checked scope. Review warnings before
  training. They flag possible duplicates, EXIF rotations, size or palette
  differences and, on full scans, files shorter than their sampling limit.
- Exit **1** means an input failed. Check the path, the first ten invalid
  rows per source and their one-based line numbers. Fix the source or select
  a different entry. The checker leaves annotations and media unchanged.
- Exit **2** indicates invalid command arguments or configuration. Check task
  names, dataset order, sample limits and group weights.
- `--report-dir` writes `report.json` with per-source counts, paths and
  findings. A new run replaces that report. Keep reports local if they
  include private paths.

The checker decodes images and checks conversation placeholders. It checks
normalized box, point and OCR coordinates, instance mask colors, geometric
target images and reconstruction frame lists, depth files and camera records.
These checks do not establish annotation accuracy or benchmark independence.
Use the [dataset smoke test](TRAIN.md#dataset-smoke-test) to exercise the
tokenizer, transforms and packing on your training system.

## Selecting entries from the full recipe

Each entry is identified by a task group and dataset name. Use
[the registry](../data/dataset_info.py) to find its media roots and JSONL.
The table compares the default configuration with the
[Corpus-50M file list](https://huggingface.co/datasets/sensenova/SenseNova-Vision-Corpus-50M/tree/03dd7edfa27ee8bf6b20f91b6861cc2ba06bfd18).

- **Listed** means the relative JSONL path matches a released file. Obtain
  the referenced media separately.
- **Local** means the registry names a path outside that list. Follow the
  linked preparation guide and verify the generated filename.
- **Unset** means the registry leaves the path empty. Supply your own
  compatible annotations or omit the entry. Setting a group weight to zero
  still constructs its datasets.

| Task group | Listed | Local | Unset | Preparation |
| --- | ---: | ---: | ---: | --- |
| `seg_instance_sft` | 24 | 0 | 0 | [Segmentation](train_data_prepare.md#segmentation) |
| `seg_gcg_sft` | 16 | 0 | 0 | [Segmentation](train_data_prepare.md#segmentation) |
| `seg_sft` | 0 | 7 | 31 | [Segmentation](train_data_prepare.md#segmentation) |
| `vlm_sft` | 0 | 1 | 5 | [General understanding, generation, and editing](train_data_prepare.md#general-understanding-generation-and-editing) |
| `t2i_general` | 0 | 3 | 0 | [General understanding, generation, and editing](train_data_prepare.md#general-understanding-generation-and-editing) |
| `general_edit` | 0 | 0 | 6 | [General understanding, generation, and editing](train_data_prepare.md#general-understanding-generation-and-editing) |
| `cv_depth` | 5 | 1 | 6 | [Dense geometric prediction](train_data_prepare.md#dense-geometric-prediction) |
| `cv_normal` | 5 | 1 | 5 | [Dense geometric prediction](train_data_prepare.md#dense-geometric-prediction) |
| `cv_detection_bbox` | 1 | 5 | 3 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_point` | 9 | 0 | 1 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_point_dense` | 5 | 1 | 0 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_bbox_dense` | 3 | 7 | 17 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_bbox_referring` | 2 | 3 | 3 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_point_referring` | 2 | 3 | 3 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_ocr_text_box` | 1 | 1 | 7 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_ocr_text_poly` | 1 | 0 | 5 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_ocr_word_box` | 1 | 2 | 8 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_ocr_word_poly` | 1 | 1 | 7 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_visual` | 3 | 8 | 15 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_keypoint` | 0 | 8 | 0 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_layout` | 0 | 5 | 0 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `cv_detection_gui` | 0 | 6 | 0 | [Structured visual understanding](train_data_prepare.md#structured-visual-understanding) |
| `recon3d_jsonl_sft` | 4 | 0 | 0 | [Multi-view visual geometry](train_data_prepare.md#multi-view-visual-geometry) |
| `camera_pose_sft` | 0 | 0 | 14 | [Multi-view visual geometry](train_data_prepare.md#multi-view-visual-geometry) |
| **Total** | **83** | **63** | **136** | |
