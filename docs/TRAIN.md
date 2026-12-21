# Training

This guide describes the open-source SenseNova-Vision training entry and its
default multimodal dataset configuration.

Before launching training, prepare the required datasets by following
[docs/train_data_prepare.md](train_data_prepare.md).

## Environment

Use `setup.sh` to create the base Conda environment, install the Python
dependencies from `requirements.txt`, and build flash-attn:

```bash
bash setup.sh sensenova-vision
conda activate sensenova-vision
```

Set the pretrained model directory before launching training.
`SENSENOVA_REPO_DIR` and `SENSENOVA_ENV_PATH` are optional:

```bash
export SENSENOVA_MODEL_DIR=/path/to/pretrained/sensenova-vision
export SENSENOVA_REPO_DIR=/path/to/sensenova-vision
export SENSENOVA_ENV_PATH=/path/to/conda/env
```

## Select a configuration

Use the [dataset availability guide](dataset_availability.md) to prepare
the two-task example. Run commands from the repository root in the same shell.

```bash
CONFIG=data/configs/cv_unify/detection_panoptic.yaml
python tools/data_prepare/check_training_data.py --config "$CONFIG"
```

To use the full recipe, first supply the missing paths in
[`data/dataset_info.py`](../data/dataset_info.py) or remove unavailable entries
from a copy of [the baseline](../data/configs/cv_unify/cv_unify_baseline_v9.yaml).
Set `CONFIG` to your prepared file and run the checker again.

- `dataset_names` selects entries within a group. Omitting it selects every
  registered entry in that group. Remove whole groups you do not need.
- `num_used_data` sets one row limit per name in matching order. When omitted,
  each limit defaults to the entry's `num_total_samples`. For ordinary JSONL
  datasets, `shuffle_lines` shuffles rows before slicing to this limit.
- `weight` determines relative group sampling probability. The example gives
  both groups equal weight. Sequence packing and different target lengths
  affect the actual token mix.

## Custom data

The examples below use one illustrated record per task. Prepare enough
distinct examples for every rank and loader worker to receive data.
Use a fresh configuration filename for a new run. The launcher derives
its checkpoint directory from that name and enables automatic resume.

### Object detection

Store the input at `datas/custom/images/street.jpg`. Write one JSON object
per line in `jsonl_generate/train_jsonls/custom/boxes.jsonl`. Coordinates
are `[left, top, right, bottom]` divided by image width and height.

```json
{"image":"street.jpg","conversations":[{"from":"human","value":"<image>Locate every car."},{"from":"gpt","value":"<p>car</p><bbox>[0.125, 0.25, 0.75, 0.875]</bbox>."}]}
```

### Panoptic segmentation

For the same image, save a lossless RGB mask at
`datas/custom/masks/street.png` with the same dimensions. In this example
the car is red and the road is green. Use a separate color and instance
index for each additional car. Keep the legend and mask paired.
Write `jsonl_generate/train_jsonls/custom/panoptic.jsonl` as follows.

```json
{"image":"street.jpg","seg":"street.png","conversations":[{"from":"human","value":"<image>Segment the cars and road. Give each instance a color."},{"from":"gpt","value":"<p>car-0<color>(255,0,0)</color></p>, <p>road<color>(0,255,0)</color></p><SEG>"}]}
```

Each `<image>` consumes an input. Each `<SEG>` consumes one target mask.
Keep the sample configuration's `think_mode: true` to supervise the legend
text as well as the mask.

### Register the files

Append the following entries after the `DATASET_INFO` mapping in your local
`data/dataset_info.py`. The files must be available on each training node.
Replace the illustrative counts with the line count of each file
(`wc -l jsonl_generate/train_jsonls/custom/*.jsonl` for newline-terminated files).

```python
for group, name, filename, count in [
    ("cv_detection_bbox_dense", "street_boxes", "boxes.jsonl", 1),
    ("seg_instance_sft", "street_panoptic", "panoptic.jsonl", 1),
]:
    annotation = os.path.join(TRAIN_JSONL_ROOT, "custom", filename)
    DATASET_INFO[group][name] = {
        "data_dir": {
            "input_dir": os.path.join(DATA_ROOT, "custom", "images"),
            "output_dir": os.path.join(DATA_ROOT, "custom", "masks"),
        },
        "jsonl_path": annotation,
        "num_total_samples": count,
    }
```

Copy the example and change only the two `dataset_names` lists to
`[street_boxes]` and `[street_panoptic]` respectively. Retain the transform
settings. For a single task, register only that file and keep just its group.

```bash
CONFIG=data/configs/cv_unify/street.yaml
cp data/configs/cv_unify/detection_panoptic.yaml "$CONFIG"
# Edit the dataset_names lists in "$CONFIG" before checking it.
python tools/data_prepare/check_training_data.py --config "$CONFIG" --full
```

## Dataset smoke test

After the CPU checks, run the dataset test on a training node with the
model directory set. This exercises tokenization, transforms and packing.

```bash
SENSENOVA_TEST_TOTAL_STEPS=2 bash scripts/test_dataset.sh "$CONFIG"
```

## Launch Training

Training requires at least 2 machines with 8 x 80GB GPUs each; 32 or more such
machines are recommended.

Submit the following command through a multi-node training system. The launcher
reads `WORLD_SIZE`, `RANK`, `MASTER_ADDR`, and `MASTER_PORT` from the distributed
runtime. The number of GPUs per node is detected with `nvidia-smi` and can be
overridden with `SENSENOVA_GPU_PER_NODE` when necessary.

```bash
bash scripts/train_cv_unify.sh "$CONFIG"
```
