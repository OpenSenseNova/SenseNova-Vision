<div align="center">

# SenseNova-Vision: Vision as Unified Multimodal Generation

</div>

<div align="center">
  <a href="./README.md">English</a> | <a href="./README_CN.md">简体中文</a>
  <br>

  <a href="https://arxiv.org/abs/2607.06560"><img src="https://img.shields.io/badge/arXiv-SenseNova--Vision-b31b1b.svg" alt="arXiv"></a>
  <a href="https://paperswithcode.co/paper/2607.06560#results"><img src="https://img.shields.io/badge/Papers%20with%20Code-Leaderboard-21cbce.svg" alt="Papers with Code Leaderboard"></a>
  <a href="./docs/EVAL.md"><img src="https://img.shields.io/badge/Evaluation-Guide-green" alt="Evaluation Guide"></a>
  <a href="https://huggingface.co/sensenova/SenseNova-Vision-7B-MoT"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow" alt="HuggingFace Model"></a>
  <a href="https://huggingface.co/datasets/sensenova/SenseNova-Vision-Corpus-50M"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-yellow" alt="HuggingFace Dataset"></a>
  <a href="https://huggingface.co/spaces/sensenova/SenseNova-Vision"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20SenseNova--Vision-Demo-Green" alt="SenseNova-Vision Demo"></a>
  <a href="https://modelscope.cn/models/SenseNova/SenseNova-Vision-7B-MoT" target="_blank"><img src="https://img.shields.io/badge/🤖%20ModelScope-Model-blue" alt="ModelScope Model"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>

<br>
  <a href="./assets/showcase/fig2_one_case_for_all.webp"><img src="./assets/showcase/fig2_one_case_for_all.webp" alt="SenseNova-Vision handles diverse vision tasks in a unified model" width="900"></a>

<br>
  <img src="./assets/fig3_system_overview.webp" alt="SenseNova-Vision system overview" width="900">
</div>

## 📣 Updated News

- `[2026.12.17]` 🎉 Our paper **Vision as Unified Multimodal Generation** has been accepted to **ICLR 2027**!
- `[2026.07.22]` Enhancement of the end-to-end [training data preparation workflow](./docs/train_data_prepare.md).
- `[2026.07.17]` Release of the [training pipeline](./docs/TRAIN.md) adapted for open-source datasets.
- `[2026.07.17]` Addition of [benchmark and evaluation support](./docs/EVAL.md) for multi-view reconstruction and camera pose estimation.
- `[2026.07.08]` Release of the dataset for [SenseNova-Vision-Corpus-50M](https://huggingface.co/datasets/sensenova/SenseNova-Vision-Corpus-50M).
- `[2026.07.08]` Initial release of the weights for [SenseNova-Vision-7B-MoT](https://huggingface.co/sensenova/SenseNova-Vision-7B-MoT).
- `[2026.07.08]` Initial release of the [inference code](./docs/INFERENCE.md) for SenseNova-Vision.
- `[2026.07.08]` Release of the [Technical Report](https://arxiv.org/abs/2607.06560) for SenseNova-Vision.

## 🌟 Overview

🚀 **SenseNova-Vision** formulate computer vision as unified multimodal generation, 
where heterogeneous visual tasks are expressed through the native 
text and image generation spaces of a unified multimodal model (UMM).
Natural-language instructions and optional visual prompts specify the
task, target regions or views, output schema, and decoding convention, while
the model responds through native text, image, or mixed text-image generation.

Text generation expresses symbolic visual records such as categories, boxes,
points, OCR strings, keypoints, and camera parameters. Image generation handles
dense spatial targets such as segmentation masks, depth maps, surface normals,
and multi-view point maps. Mixed responses support compositional tasks that
combine symbolic and dense outputs. This shared formulation lets one model cover
structured visual understanding, dense geometric prediction, segmentation, and
multi-view visual geometry while keeping outputs decodable for standard
benchmarks.

To enable large-scale training, we convert heterogeneous computer-vision
annotations into instruction-response examples and construct the
**SenseNova-Vision Corpus**, spanning decodable text, image, and mixed
text-image targets. Starting from an off-the-shelf pretrained UMM,
SenseNova-Vision is trained primarily on this corpus, with auxiliary multimodal
data used to preserve general understanding and generation capability, and
requires no task-specific prediction heads, decoders, or architectural branches.

### 🏗️ Key Contributions

- 🔗 We introduce a unified multimodal generation formulation that casts heterogeneous computer vision tasks into the native input-output spaces of UMMs.
- 🧩 We construct the SenseNova-Vision Corpus, a large-scale computer-vision instruction-response corpus with decodable text, image, and mixed text-image targets.
- ✨ We train SenseNova-Vision and show strong results across structured visual understanding, dense geometric prediction, segmentation, and multi-view visual geometry, while supporting language-defined task variants beyond fixed benchmark schemas.

## 🛠️ Quick Start

See the [FAQ](./docs/FAQ.md) for help with inference, deployment and training.

This repository provides one entrypoint for examples, single-image inference,
interactive inference, and benchmark inference. For the full runtime guide, see
[`docs/INFERENCE.md`](./docs/INFERENCE.md). For benchmark evaluation guide, see
[`docs/EVAL.md`](./docs/EVAL.md).

Create the environment from the repository root:

```bash
git clone https://github.com/OpenSenseNova/SenseNova-Vision.git
cd SenseNova-Vision
bash setup.sh sensenova-vision
conda activate sensenova-vision
```

Run the curated example:

```bash
bash scripts/run_sensenova_vision.sh example
```

Run one inference request:

```bash
bash scripts/run_sensenova_vision.sh inference \
  binary_seg \
  "person" \
  examples/images/2.jpg
```

Launch the web demo. The wrapper prints the local URL before starting Gradio.
**Validated configuration:** the default BF16 web demo ran on 1 x NVIDIA A800
80GB GPU without CPU or disk offload. The recorded request peaked at 38,226 MiB
of process GPU memory. We recommend an 80GB GPU; GPUs with less memory have not
yet been validated across the full task set.

```bash
MODEL_PATH=/path/to/SenseNova-Vision-7B-MoT \
  bash scripts/run_sensenova_vision.sh demo
```

Run the full benchmark after preparing `datas/` and `jsonl_generate/` according
to [`docs/data_prepare.md`](./docs/data_prepare.md).
**Recommended:** at least one 8 x 80GB GPU machine for the full benchmark.

```bash
bash scripts/run_sensenova_vision.sh benchmark all \
  --num_gpus 8 \
  --tasks_per_gpu 2
```

For training, [choose datasets](./docs/dataset_availability.md) and
[prepare their annotations and media](./docs/train_data_prepare.md).
The full training recipe includes paths you must supply. Check the detection
and panoptic segmentation example on CPU. See the [training guide](./docs/TRAIN.md)
for custom data and distributed launch instructions. The reference training
setup requires at least two nodes with eight 80 GB GPUs each.

```bash
python tools/data_prepare/check_training_data.py --config data/configs/cv_unify/detection_panoptic.yaml
```

## Community Integrations

[LibreYOLO](https://www.libreyolo.com/docs/models/sensenova-vision) provides a
third-party interface for detection, segmentation, panoptic segmentation,
pose estimation, pointing, depth estimation and OCR.

## 🏆 Benchmark Results

SenseNova-Vision is evaluated across structured visual understanding, dense geometric prediction, segmentation, and multi-view visual geometry. All tasks are formulated with natural-language instructions: textual outputs are parsed into benchmark-specific structures such as boxes, points, recognized text, keypoints, and camera parameters, while image outputs are decoded into masks, depth maps, normal maps, or 3D point maps.

### Structured Visual Understanding

Structured visual understanding evaluates tasks whose outputs can be represented as structured textual predictions, such as bounding boxes, points, recognized text, and keypoint coordinates.

<table>
  <thead>
    <tr>
      <th align="center" rowspan="3">Method</th>
      <th align="center" colspan="6">Object Detection</th>
      <th align="center" colspan="2">OCR</th>
      <th align="center">GUI</th>
      <th align="center">Keypoint</th>
    </tr>
    <tr>
      <th align="center">COCO-Com.</th>
      <th align="center">HR/RefCOCOg V/T</th>
      <th align="center">LVIS</th>
      <th align="center">Dense200</th>
      <th align="center" colspan="2">VisDrone</th>
      <th align="center">HierText</th>
      <th align="center">ICDAR15</th>
      <th align="center">ScreenSpot-V2</th>
      <th align="center">COCO-Kpt.</th>
    </tr>
    <tr>
      <th align="center">bbox</th>
      <th align="center">bbox</th>
      <th align="center">bbox</th>
      <th align="center">bbox</th>
      <th align="center">bbox</th>
      <th align="center">point</th>
      <th align="center">bbox</th>
      <th align="center">bbox</th>
      <th align="center">bbox</th>
      <th align="center">point</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Grounding DINO-Swin-T</td>
      <td><strong>56.6</strong></td>
      <td>25.2 / 45.9 / 46.8</td>
      <td>38.8</td>
      <td>33.1</td>
      <td><u>38.5</u></td>
      <td>--</td>
      <td>--</td>
      <td>--</td>
      <td>--</td>
      <td>--</td>
    </tr>
    <tr>
      <td>Bagel</td>
      <td>50.2</td>
      <td>74.6 / 76.4 / <u>77.8</u></td>
      <td>46.8</td>
      <td>42.4</td>
      <td>23.0</td>
      <td>36.9</td>
      <td>7.1</td>
      <td>15.8</td>
      <td>81.1</td>
      <td>--</td>
    </tr>
    <tr>
      <td>Qwen3-VL-8B-Instruct</td>
      <td>46.6</td>
      <td>70.4 / 72.3 / 72.6</td>
      <td>43.2</td>
      <td>13.5</td>
      <td>28.7</td>
      <td>35.7</td>
      <td>22.4</td>
      <td>25.4</td>
      <td><u>90.5</u></td>
      <td>--</td>
    </tr>
    <tr>
      <td>Qwen3.5-9B</td>
      <td>49.3</td>
      <td>71.7 / 72.1 / 72.6</td>
      <td>43.2</td>
      <td>27.5</td>
      <td>26.8</td>
      <td>41.7</td>
      <td>19.6</td>
      <td>11.4</td>
      <td><strong>92.2</strong></td>
      <td>--</td>
    </tr>
    <tr>
      <td>LocateAnything</td>
      <td><u>54.7</u></td>
      <td>78.7 / <u>76.7</u> / 77.6</td>
      <td><u>50.7</u></td>
      <td><u>58.7</u></td>
      <td><u>39.9</u></td>
      <td><u>60.4</u></td>
      <td><u>29.1</u></td>
      <td>26.4</td>
      <td>85.5</td>
      <td>--</td>
    </tr>
    <tr>
      <td>Rex-Omni</td>
      <td>52.9</td>
      <td><u>79.9</u> / 73.6 / 74.3</td>
      <td>46.9</td>
      <td>58.3</td>
      <td>35.8</td>
      <td>58.9</td>
      <td>28.0</td>
      <td><u>28.1</u></td>
      <td>88.4</td>
      <td><u>32.6</u></td>
    </tr>
    <tr>
      <td>SenseNova-Vision</td>
      <td><strong>56.6</strong></td>
      <td><strong>80.2</strong> / <strong>79.6</strong> / <strong>80.5</strong></td>
      <td><strong>54.8</strong></td>
      <td><strong>66.8</strong></td>
      <td><strong>43.3</strong></td>
      <td><strong>62.9</strong></td>
      <td><strong>31.2</strong></td>
      <td><strong>49.5</strong></td>
      <td>85.9</td>
      <td><strong>34.6</strong></td>
    </tr>
  </tbody>
</table>

### Dense Geometric Prediction

Dense geometric prediction evaluates pixel-aligned geometric outputs, including monocular depth estimation and surface normal estimation.

<table>
  <thead>
    <tr>
      <th align="center" rowspan="3">Method</th>
      <th align="center" colspan="5">Depth</th>
      <th align="center" colspan="3">Normal</th>
    </tr>
    <tr>
      <th align="center">NYUv2</th>
      <th align="center">KITTI</th>
      <th align="center">ETH3D</th>
      <th align="center">ScanNet</th>
      <th align="center">DIODE</th>
      <th align="center">ScanNet</th>
      <th align="center">iBims-1</th>
      <th align="center">NYUv2</th>
    </tr>
    <tr>
      <th align="center" colspan="5">AbsRel↓ / δ1↑</th>
      <th align="center" colspan="3">Mean↓ / 11.25°↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>DSINE</td>
      <td>--</td><td>--</td><td>--</td><td>--</td><td>--</td>
      <td>16.2 / 61.0</td><td>17.1 / 67.4</td><td>16.4 / 59.6</td>
    </tr>
    <tr>
      <td>DepthAnything</td>
      <td>4.3 / <strong>98.1</strong></td><td>7.6 / 94.7</td><td>12.7 / 88.2</td><td>4.3 / 98.1</td><td>26.0 / 75.9</td>
      <td>--</td><td>--</td><td>--</td>
    </tr>
    <tr>
      <td>DepthAnything V2</td>
      <td>4.5 / 97.9</td><td>7.4 / 94.6</td><td>13.1 / 86.5</td><td>4.2 / 97.8</td><td>26.5 / 73.4</td>
      <td>--</td><td>--</td><td>--</td>
    </tr>
    <tr>
      <td>*MoGe-2</td>
      <td><strong>3.5</strong> / 98.0</td><td><strong>5.5</strong> / <strong>97.7</strong></td><td><strong>3.4</strong> / <strong>98.8</strong></td><td><strong>3.4</strong> / <strong>98.3</strong></td><td><strong>23.0</strong> / <strong>82.3</strong></td>
      <td><strong>12.8</strong> / <strong>68.4</strong></td><td><strong>14.7</strong> / <strong>70.4</strong></td><td><strong>14.7</strong> / <strong>62.3</strong></td>
    </tr>
    <tr>
      <td>Marigold</td>
      <td>5.5 / 96.4</td><td>9.9 / 91.6</td><td>6.5 / 95.9</td><td>6.4 / 95.2</td><td>30.8 / <u>77.3</u></td>
      <td>21.3 / 45.6</td><td>18.5 / 64.7</td><td>20.9 / 50.5</td>
    </tr>
    <tr>
      <td>DICEPTION</td>
      <td>6.1 / 96.0</td><td>6.9 / 94.9</td><td>5.0 / 97.5</td><td>7.2 / 94.4</td><td>28.9 / 72.2</td>
      <td>18.8 / 53.6</td><td>--</td><td>18.3 / 52.9</td>
    </tr>
    <tr>
      <td>FE2E</td>
      <td><u>4.1</u> / <u>97.7</u></td><td><u>6.6</u> / <strong>96.0</strong></td><td><strong>3.8</strong> / <strong>98.7</strong></td><td>4.4 / 97.5</td><td>22.8 / <strong>81.2</strong></td>
      <td><u>13.8</u> / <u>67.2</u></td><td><strong>15.1</strong> / <strong>70.6</strong></td><td><u>16.2</u> / <u>59.6</u></td>
    </tr>
    <tr>
      <td>Lotus-2</td>
      <td><u>4.1</u> / 97.6</td><td>6.7 / 94.5</td><td>4.6 / <u>98.1</u></td><td><u>4.2</u> / <u>97.6</u></td><td><u>22.1</u> / 75.2</td>
      <td>14.2 / 66.8</td><td><u>15.4</u> / <u>70.4</u></td><td>16.9 / 59.0</td>
    </tr>
    <tr>
      <td>SenseNova-Vision</td>
      <td><strong>4.0</strong> / <strong>98.1</strong></td><td><strong>5.9</strong> / <u>95.9</u></td><td><u>4.3</u> / 97.4</td><td><strong>3.9</strong> / <strong>98.0</strong></td><td><strong>20.6</strong> / 76.4</td>
      <td><strong>12.8</strong> / <strong>68.9</strong></td><td><u>15.4</u> / 69.1</td><td><strong>14.4</strong> / <strong>62.7</strong></td>
    </tr>
  </tbody>
</table>

### Segmentation

Segmentation evaluates mask prediction under semantic, referring, reasoning, grounded, and interactive guidance.

<table>
  <thead>
    <tr>
      <th align="center" rowspan="2">Method</th>
      <th align="center">Gen. Seg.</th>
      <th align="center">Ref. Seg.</th>
      <th align="center">Rea. Seg.</th>
      <th align="center">GCG Seg.</th>
      <th align="center">Inter. Seg.</th>
    </tr>
    <tr>
      <th align="center">Pan. / Sem.</th>
      <th align="center">RefCOCO / + / g</th>
      <th align="center">Val / Test</th>
      <th align="center">Val / Test</th>
      <th align="center">Point / Box</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>LISA-7B</td><td>--</td><td>74.9 / 65.1 / 67.9</td><td>52.9 / 47.3</td><td>62.0 / 61.7</td><td>--</td></tr>
    <tr><td>PSALM</td><td><strong>55.9</strong> / <strong>66.6</strong></td><td>83.6 / 72.9 / 73.8</td><td>--</td><td>--</td><td><u>64.3</u> / 67.3</td></tr>
    <tr><td>Text4Seg</td><td>--</td><td>79.2 / 72.8 / 74.0</td><td>59.1 / 57.1</td><td>--</td><td>--</td></tr>
    <tr><td>LENS</td><td>--</td><td><u>84.2</u> / <strong>79.4</strong> / <u>81.2</u></td><td><u>62.1</u> / 57.2</td><td>--</td><td>--</td></tr>
    <tr><td>ConverSeg</td><td>--</td><td>79.4 / 74.3 / 74.9</td><td>61.9 / 57.0</td><td>--</td><td>--</td></tr>
    <tr><td>X-SAM</td><td><u>54.7</u> / <u>66.5</u></td><td><strong>85.1</strong> / <u>78.0</u> / <strong>83.8</strong></td><td>56.6 / <u>57.8</u></td><td><strong>69.4</strong> / <strong>69.0</strong></td><td><strong>65.4</strong> / <u>70.0</u></td></tr>
    <tr><td>SenseNova-Vision</td><td>48.8 / 64.0</td><td>81.3 / 76.0 / 80.3</td><td><strong>63.2</strong> / <strong>60.7</strong></td><td><u>65.7</u> / <u>66.2</u></td><td>60.9 / <strong>73.9</strong></td></tr>
  </tbody>
</table>

### Multi-View Visual Geometry

Multi-view visual geometry evaluates geometric prediction from multiple input images, including multi-view point map reconstruction and camera pose estimation.

<table>
  <thead>
    <tr>
      <th align="center" rowspan="3">Method</th>
      <th align="center" colspan="2">Multi-View Reconstruction</th>
      <th align="center" colspan="2">Camera Pose</th>
    </tr>
    <tr>
      <th align="center" colspan="2">Acc.↓ / Comp.↓ / F1↑</th>
      <th align="center" colspan="2">RRA@30↑ / RTA@30↑ / AUC@30↑</th>
    </tr>
    <tr>
      <th align="center">7Scenes</th>
      <th align="center">ETH3D</th>
      <th align="center">Re10K</th>
      <th align="center">CO3Dv2</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>DUSt3R</td><td>0.026 / 0.034 / 87.1</td><td>0.359 / 0.531 / 66.6</td><td>99.8 / 84.9 / 67.6</td><td>97.7 / 93.4 / 78.3</td></tr>
    <tr><td>DepthAnything3</td><td><strong>0.020</strong> / <strong>0.026</strong> / <strong>90.5</strong></td><td>0.228 / 0.212 / 76.6</td><td><strong>100.0</strong> / <strong>96.4</strong> / <strong>89.6</strong></td><td><strong>99.3</strong> / <strong>98.0</strong> / <strong>91.8</strong></td></tr>
    <tr><td>VGGT</td><td>0.023 / 0.032 / 88.4</td><td><strong>0.177</strong> / <strong>0.155</strong> / <strong>80.9</strong></td><td><strong>100.0</strong> / 93.5 / 79.3</td><td>98.3 / 96.6 / 89.2</td></tr>
    <tr><td>MoRe</td><td>0.038 / 0.039 / 77.1</td><td>0.348 / 0.318 / 62.7</td><td><strong>100.0</strong> / 94.0 / 79.1</td><td>98.4 / 96.3 / 83.0</td></tr>
    <tr><td>MapAnything</td><td><strong>0.027</strong> / 0.029 / 87.8</td><td>0.400 / 0.524 / 67.0</td><td><strong>100.0</strong> / 93.5 / <strong>80.7</strong></td><td>95.5 / 91.6 / 70.9</td></tr>
    <tr><td>G2VLM</td><td>0.084 / 0.056 / 59.2</td><td>0.784 / 0.553 / 36.7</td><td>99.8 / 77.5 / 51.8</td><td>96.3 / 92.0 / 55.2</td></tr>
    <tr><td>SenseNova-Vision</td><td>0.028 / <strong>0.026</strong> / <strong>87.9</strong></td><td><strong>0.301</strong> / <strong>0.175</strong> / <strong>72.2</strong></td><td>99.8 / <strong>94.2</strong> / 77.3</td><td><strong>97.4</strong> / <strong>95.4</strong> / <strong>80.1</strong></td></tr>
  </tbody>
</table>

### Comparison with Generalist Vision Models

We further compare SenseNova-Vision with recent generalist visual models that span multiple visual capabilities.

<table>
  <thead>
    <tr><th align="center" rowspan="3">Method</th><th align="center">Detection</th><th align="center">Sem. Seg.</th><th align="center">Ref. Seg.</th><th align="center">Depth</th></tr>
    <tr><th align="center">mAP</th><th align="center">mIoU</th><th align="center">cIoU</th><th align="center">δ1</th></tr>
    <tr><th align="center">COCO</th><th align="center">Cityscapes</th><th align="center">RefCOCO / + / g</th><th align="center">NYUv2</th></tr>
  </thead>
  <tbody>
    <tr><td>Youtu-VL</td><td>47.1</td><td>70.4</td><td>80.7 / <strong>76.2</strong> / 76.5</td><td>90.4</td></tr>
    <tr><td>SenseNova-Vision</td><td><strong>53.7</strong></td><td><strong>71.2</strong></td><td><strong>81.3</strong> / 76.0 / <strong>80.3</strong></td><td><strong>98.1</strong></td></tr>
  </tbody>
</table>

<table>
  <thead>
    <tr><th align="center" rowspan="3">Method</th><th align="center">Sem. Seg.</th><th align="center">Ref. Seg.</th><th align="center">Rea. Seg.</th><th align="center" colspan="4">Depth</th><th align="center" colspan="3">Normal</th></tr>
    <tr><th align="center">mIoU</th><th align="center">cIoU</th><th align="center">gIoU</th><th align="center" colspan="4">δ1</th><th align="center" colspan="3">Mean Error↓</th></tr>
    <tr><th align="center">Cityscapes</th><th align="center">RefCOCOg</th><th align="center">ReasonSeg</th><th align="center">KITTI</th><th align="center">NYUv2</th><th align="center">DIODE</th><th align="center">ETH3D</th><th align="center">NYUv2</th><th align="center">ScanNet</th><th align="center">DIODE</th></tr>
  </thead>
  <tbody>
    <tr><td>Vision Banana</td><td>69.9</td><td>73.8</td><td>79.3</td><td>91.5</td><td>94.8</td><td>91.7</td><td>93.5</td><td>17.8</td><td>15.1</td><td><strong>13.8</strong></td></tr>
    <tr><td>SenseNova-Vision</td><td><strong>71.2</strong></td><td><strong>80.3</strong></td><td>63.2</td><td>95.9</td><td>98.1</td><td>76.4</td><td>97.4</td><td><strong>14.4</strong></td><td><strong>12.8</strong></td><td>15.3</td></tr>
  </tbody>
</table>

## 🎨 Showcase

<p align="center">
  <a href="./assets/showcase/fig7_sensenova_vision_results.webp"><img src="./assets/showcase/fig7_sensenova_vision_results.webp" alt="SenseNova-Vision qualitative results across vision tasks" width="900"></a>
</p>

<details>
<summary>Object Detection</summary>

<table align="center">
  <thead>
    <tr>
      <th align="center">COCO-Com.</th>
      <th align="center">LVIS</th>
      <th align="center">Dense200</th>
      <th align="center">VisDrone</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="./assets/showcase/object_detection/coco_common.jpg"><img height="180" alt="common object detection COCO case" src="./assets/showcase/object_detection/coco_common.jpg"></a></td>
      <td align="center"><a href="./assets/showcase/object_detection/LIVS.jpg"><img height="180" alt="long-tail object detection LVIS case" src="./assets/showcase/object_detection/LIVS.jpg"></a></td>
      <td align="center"><a href="./assets/showcase/object_detection/dense200.jpg"><img height="180" alt="dense object detection Dense200 case" src="./assets/showcase/object_detection/dense200.jpg"></a></td>
      <td align="center"><a href="./assets/showcase/object_detection/visdrone.jpg"><img height="180" alt="object detection VisDrone case" src="./assets/showcase/object_detection/visdrone.jpg"></a></td>
    </tr>
  </tbody>
</table>

</details>

<details>
<summary>Referring Detection</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/referring_detection/141964854306.jpg"><img height="260" alt="referring detection case 1" src="./assets/showcase/referring_detection/141964854306.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/referring_detection/COCO_train2014_000000204294.jpg"><img height="260" alt="referring detection case 2" src="./assets/showcase/referring_detection/COCO_train2014_000000204294.jpg"></a></td>
  </tr>
</table>

</details>

<details>
<summary>OCR</summary>

<table align="center">
  <tr>
    <th align="center" colspan="2">Textline Level</th>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/ocr/textline_1.jpg"><img height="220" alt="OCR textline case 1" src="./assets/showcase/ocr/textline_1.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/ocr/textline_2.jpg"><img height="220" alt="OCR textline case 2" src="./assets/showcase/ocr/textline_2.jpg"></a></td>
  </tr>
  <tr>
    <th align="center" colspan="2">Word Level</th>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/ocr/word_1.jpg"><img height="220" alt="OCR word case 1" src="./assets/showcase/ocr/word_1.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/ocr/word_2.jpg"><img height="220" alt="OCR word case 2" src="./assets/showcase/ocr/word_2.jpg"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Visual Prompting</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/visual_prompt/2009.jpg"><img height="220" alt="visual prompt bbox case 1" src="./assets/showcase/visual_prompt/2009.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/visual_prompt/2271.jpg"><img height="220" alt="visual prompt bbox case 2" src="./assets/showcase/visual_prompt/2271.jpg"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/visual_prompt/2916.jpg"><img height="220" alt="visual prompt bbox case 3" src="./assets/showcase/visual_prompt/2916.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/visual_prompt/7082.jpg"><img height="220" alt="visual prompt bbox case 4" src="./assets/showcase/visual_prompt/7082.jpg"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Layout Grounding</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/layout_grounding/layout_1.jpg"><img height="240" alt="layout grounding case 1" src="./assets/showcase/layout_grounding/layout_1.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/layout_grounding/layout_2.jpg"><img height="240" alt="layout grounding case 2" src="./assets/showcase/layout_grounding/layout_2.jpg"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Keypoint Detection</summary>

<table align="center">
  <tr>
    <th align="center" colspan="2">Human</th>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/keypoints/human_1.jpg"><img height="240" alt="human keypoint case 1" src="./assets/showcase/keypoints/human_1.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/keypoints/human_2.jpg"><img height="240" alt="human keypoint case 2" src="./assets/showcase/keypoints/human_2.jpg"></a></td>
  </tr>
  <tr>
    <th align="center" colspan="2">Animal</th>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/keypoints/animal_1.jpg"><img height="240" alt="animal keypoint case 1" src="./assets/showcase/keypoints/animal_1.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/keypoints/animal_2.jpg"><img height="240" alt="animal keypoint case 2" src="./assets/showcase/keypoints/animal_2.jpg"></a></td>
  </tr>
</table>

</details>

<details>
<summary>GUI Grounding</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/gui_grounding/gui_1.jpg"><img height="220" alt="GUI grounding case 1" src="./assets/showcase/gui_grounding/gui_1.jpg"></a></td>
    <td align="center"><a href="./assets/showcase/gui_grounding/gui_2.jpg"><img height="220" alt="GUI grounding case 2" src="./assets/showcase/gui_grounding/gui_2.jpg"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Dense Geometric Prediction</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/dense_geometry/dense_geometry.jpg"><img width="900" alt="dense geometric prediction depth and normal cases" src="./assets/showcase/dense_geometry/dense_geometry.jpg"></a></td>
  </tr>
</table>

</details>
<details>
<summary>Panoptic Segmentation</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/pan/000000439525_panoptic.webp"><img height="240" alt="panoptic segmentation case 1" src="./assets/showcase/segmentation/pan/000000439525_panoptic.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/pan/000000563603_panoptic.webp"><img height="240" alt="panoptic segmentation case 2" src="./assets/showcase/segmentation/pan/000000563603_panoptic.webp"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/pan/000000237928_panoptic.webp"><img height="240" alt="panoptic segmentation case 3" src="./assets/showcase/segmentation/pan/000000237928_panoptic.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/pan/000000009772_panoptic.webp"><img height="240" alt="panoptic segmentation case 4" src="./assets/showcase/segmentation/pan/000000009772_panoptic.webp"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Semantic Segmentation</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/sem/000000001000_semantic.webp"><img height="240" alt="semantic segmentation case 1" src="./assets/showcase/segmentation/sem/000000001000_semantic.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/sem/000000017627_semantic.webp"><img height="240" alt="semantic segmentation case 2" src="./assets/showcase/segmentation/sem/000000017627_semantic.webp"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/sem/000000028993_semantic.webp"><img height="240" alt="semantic segmentation case 3" src="./assets/showcase/segmentation/sem/000000028993_semantic.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/sem/000000074733_semantic.webp"><img height="240" alt="semantic segmentation case 4" src="./assets/showcase/segmentation/sem/000000074733_semantic.webp"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Referring Segmentation</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/ref/sample_003607_COCO_train2014_000000084712_42623_main_center_person_pred_vis.webp"><img height="240" alt="referring segmentation case 1" src="./assets/showcase/segmentation/ref/sample_003607_COCO_train2014_000000084712_42623_main_center_person_pred_vis.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/ref/sample_003854_COCO_train2014_000000232371_30263_left_giraffe_pred_vis.webp"><img height="240" alt="referring segmentation case 2" src="./assets/showcase/segmentation/ref/sample_003854_COCO_train2014_000000232371_30263_left_giraffe_pred_vis.webp"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/ref/sample_004283_COCO_train2014_000000388421_16726_older_man_pred_vis.webp"><img height="240" alt="referring segmentation case 3" src="./assets/showcase/segmentation/ref/sample_004283_COCO_train2014_000000388421_16726_older_man_pred_vis.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/ref/sample_010222_COCO_train2014_000000180179_34673_middle_zebra_pred_vis.webp"><img height="240" alt="referring segmentation case 4" src="./assets/showcase/segmentation/ref/sample_010222_COCO_train2014_000000180179_34673_middle_zebra_pred_vis.webp"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Reasoning Segmentation</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/rea/sample_000128_14013318558_59e559a0a5_o_in_a_music_class_students_usually_learn_to_play_various_instruments.__b2f4083db9_pred_vis.webp"><img height="240" alt="reasoning segmentation case 1" src="./assets/showcase/segmentation/rea/sample_000128_14013318558_59e559a0a5_o_in_a_music_class_students_usually_learn_to_play_various_instruments.__b2f4083db9_pred_vis.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/rea/sample_001270_4780863298_1e6c37d2b8_o_in_colder_seasons_when_the_weather_can_be_unpredictable_please_identi_8a93ad4d2c_pred_vis.webp"><img height="240" alt="reasoning segmentation case 2" src="./assets/showcase/segmentation/rea/sample_001270_4780863298_1e6c37d2b8_o_in_colder_seasons_when_the_weather_can_be_unpredictable_please_identi_8a93ad4d2c_pred_vis.webp"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/rea/sample_001431_5183659728_546436cdcb_o_what_object_in_the_picture_could_be_utilized_as_an_accessory_worn_aro_58d636e391_pred_vis.webp"><img height="240" alt="reasoning segmentation case 3" src="./assets/showcase/segmentation/rea/sample_001431_5183659728_546436cdcb_o_what_object_in_the_picture_could_be_utilized_as_an_accessory_worn_aro_58d636e391_pred_vis.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/rea/sample_001998_7302072422_9c406bf68a_o_when_sailing_on_water_adjusting_the_sails_is_necessary_for_controllin_cd00167b1f_pred_vis.webp"><img height="240" alt="reasoning segmentation case 4" src="./assets/showcase/segmentation/rea/sample_001998_7302072422_9c406bf68a_o_when_sailing_on_water_adjusting_the_sails_is_necessary_for_controllin_cd00167b1f_pred_vis.webp"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Grounded Conversation Generation Segmentation</summary>

<table align="center">
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/GCG/20260630-192539.webp"><img height="240" alt="grounded conversation generation segmentation case 1" src="./assets/showcase/segmentation/GCG/20260630-192539.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/GCG/20260630-201751.webp"><img height="240" alt="grounded conversation generation segmentation case 2" src="./assets/showcase/segmentation/GCG/20260630-201751.webp"></a></td>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/GCG/20260630-201826.webp"><img height="240" alt="grounded conversation generation segmentation case 3" src="./assets/showcase/segmentation/GCG/20260630-201826.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/GCG/20260630-202213.webp"><img height="240" alt="grounded conversation generation segmentation case 4" src="./assets/showcase/segmentation/GCG/20260630-202213.webp"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Interactive Segmentation</summary>

<table align="center">
  <tr>
    <th align="center" colspan="2">Point Prompt</th>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/inter/04_sample_000151_000000491497_point.webp"><img height="220" alt="interactive segmentation point prompt case 1" src="./assets/showcase/segmentation/inter/04_sample_000151_000000491497_point.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/inter/05_sample_000071_000000480985_point.webp"><img height="220" alt="interactive segmentation point prompt case 2" src="./assets/showcase/segmentation/inter/05_sample_000071_000000480985_point.webp"></a></td>
  </tr>
  <tr>
    <th align="center">Box Prompt</th>
    <th align="center">Scribble Prompt</th>
  </tr>
  <tr>
    <td align="center"><a href="./assets/showcase/segmentation/inter/20260630-145454.webp"><img height="220" alt="interactive segmentation box prompt case 1" src="./assets/showcase/segmentation/inter/20260630-145454.webp"></a></td>
    <td align="center"><a href="./assets/showcase/segmentation/inter/point_prompt_1.webp"><img height="220" alt="interactive segmentation scribble prompt case 1" src="./assets/showcase/segmentation/inter/point_prompt_1.webp"></a></td>
  </tr>
</table>

</details>

<details>
<summary>Multi-view Reconstruction</summary>
<table align="center">
  <tr>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/indoor_1_input.webp">
        <img height="220" alt="indoor 1 input" src="./assets/showcase/multi_view_reconstruction/indoor_1_input.webp">
      </a>
    </td>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/indoor_1_output.webp">
        <img height="220" alt="indoor 1 output" src="./assets/showcase/multi_view_reconstruction/indoor_1_output.webp">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/indoor_2_input.webp">
        <img height="220" alt="indoor 2 input" src="./assets/showcase/multi_view_reconstruction/indoor_2_input.webp">
      </a>
    </td>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/indoor_2_output.webp">
        <img height="220" alt="indoor 2 output" src="./assets/showcase/multi_view_reconstruction/indoor_2_output.webp">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/object_1_input.webp">
        <img height="220" alt="object 1 input" src="./assets/showcase/multi_view_reconstruction/object_1_input.webp">
      </a>
    </td>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/object_1_output.webp">
        <img height="220" alt="object 1 output" src="./assets/showcase/multi_view_reconstruction/object_1_output.webp">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/object_2_input.webp">
        <img height="220" alt="object 2 input" src="./assets/showcase/multi_view_reconstruction/object_2_input.webp">
      </a>
    </td>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/object_2_output.webp">
        <img height="220" alt="object 2 output" src="./assets/showcase/multi_view_reconstruction/object_2_output.webp">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/outdoor_1_input.webp">
        <img height="220" alt="outdoor 1 input" src="./assets/showcase/multi_view_reconstruction/outdoor_1_input.webp">
      </a>
    </td>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/outdoor_1_output.webp">
        <img height="220" alt="outdoor 1 output" src="./assets/showcase/multi_view_reconstruction/outdoor_1_output.webp">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/outdoor_2_input.webp">
        <img height="220" alt="outdoor 2 input" src="./assets/showcase/multi_view_reconstruction/outdoor_2_input.webp">
      </a>
    </td>
    <td align="center">
      <a href="./assets/showcase/multi_view_reconstruction/outdoor_2_output.webp">
        <img height="220" alt="outdoor 2 output" src="./assets/showcase/multi_view_reconstruction/outdoor_2_output.webp">
      </a>
    </td>
  </tr>
</table>
</details>

## Data Protocol

SenseNova-Vision converts heterogeneous computer vision annotations into a common instruction-response schema. Each sample contains one or more visual inputs, a natural-language instruction that defines the task and output convention, and a decodable target represented as text, an image, or a mixed text-image response.

<p align="center">
  <a href="./assets/fig4_training_data.webp"><img src="./assets/fig4_training_data.webp" alt="Representative SenseNova-Vision data protocol examples" width="900"></a>
</p>

## ✒️ Citation

If you find SenseNova-Vision useful, please cite our technical report:

```bibtex
@misc{sensenova2026sensenovavision,
      title={Vision as Unified Multimodal Generation}, 
      author={Xiaoyang Han and Jianhua Li and Kewang Deng and Zukai Chen and Xuanke Shi and Sihan Wang and Boxuan Li and Linyan Wang and Siyi Xie and Xin You and Jinsheng Quan and Zhongang Cai and Haiwen Diao and Ziwei Liu and Lei Yang and Dahua Lin and Quan Wang},
      year={2026},
      eprint={2607.06560},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.06560}, 
}
```

## License

This project is released under the [Apache 2.0 License](./LICENSE).
