# Frequently asked questions

## Inference and deployment

### How much GPU memory do I need?

One BF16 Gradio request peaked at 38,226 MiB of process GPU memory on a
single A800 80 GB without offload. Budget for the task, image sizes and
number of views. That measurement covers one request. We recommend 80 GB
for the demo. See the [inference guide](INFERENCE.md) for the reference setup.

### Why am I getting repeated text, empty outputs or implausible boxes?

1. Run the [environment checks](INFERENCE.md#environment) in the same
   environment that launches inference. Check the GPU architecture as well
   as PyTorch, CUDA and FlashAttention versions. In particular, check that
   the installed FlashAttention build supports your GPU on Blackwell systems.
2. Run a built-in example with the original checkpoint and attention backend.
   If you changed the backend, compare the raw output on the same example.
3. Compare the raw prediction with the overlay. Check the task, prompt,
   image order and coordinate convention. For missing CJK glyphs, set
   `SENSENOVA_CJK_FONT` as described in the [inference guide](INFERENCE.md).

For a reproducible issue, include a shareable input, prompt, command, model
revision, GPU, dependency versions and raw output. Remove credentials and
private paths.

### Can I serve the model with vLLM or SGLang?

The reference implementation uses [PyTorch](../inference/sensenova_vision.py)
with a [CLI and Gradio demo](INFERENCE.md). We have no end-to-end validation
to report for vLLM or SGLang. Check each task separately when adapting a
backend. Detection uses text output, while segmentation and depth require
image generation. Multi-view reconstruction also needs multiple image outputs.

### Can I mix portrait and landscape inputs for reconstruction?

Yes. The reconstruction preprocessing path resizes and pads different input
sizes. Keep view order consistent when pairing outputs with input images.
Use overlapping views of the same scene. Include the original resolutions
and view order in any reproduction report.

## Training and evaluation

### Is the Corpus-50M download sufficient for the full training recipe?

You also need source images, local conversions for some tasks and paths for
the datasets you select. Start with the [two-task example](dataset_availability.md)
and check your files before starting a distributed job.

### Where are the three BLIP3o image-generation JSONLs?

Use the released key lists with the original BLIP3o archives. The
[reconstruction guide](../tools/data_prepare/image_generation/README.md)
explains how to produce all three files, including the second long-caption part.

### Can I fine-tune on a single task or on my own masks?

Yes. Select the task group and pair every dataset name with its sampling
limit. See the [custom detection and panoptic examples](TRAIN.md#custom-data)
for paths, placeholders and RGB labels.

### Why does my benchmark score differ from a published number?

Check the split, metric, prompt, output parser, alignment and prediction
coverage. The [evaluation guide](EVAL.md#comparing-results) lists the
settings to record.
