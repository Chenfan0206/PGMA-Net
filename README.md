# PGMA-Net

**Visual and Textual Prior Guided Mask Assemble for Few-Shot Segmentation and Beyond**

[Paper](https://ieeexplore.ieee.org/document/10418263/) · [Model weights](https://github.com/Chenfan0206/PGMA-Net/releases)

## Reproduce with an AI agent

Copy this prompt into your coding agent.

```text
Follow the README at https://github.com/Chenfan0206/PGMA-Net to set up PGMA-Net.
Run PASCAL-5i Fold 0 1-shot validation with the official CLIP-RN101 checkpoint.
Report the final mIoU, FB-IoU and log path.
```

## Official checkpoints (recommended)

1. **Validate an official checkpoint.** Download the archive below, follow [Installation](#installation) and [Datasets](#datasets), then run the validation command.
2. [Train a new model](#training) if you want to reproduce the results with your own training run.

Each archive contains the weights for all four folds. Extract the archive into the repository root, keeping the folder structure intact.

| Dataset | Backbone | Official download | Fold 0 checkpoint |
| --- | --- | --- | --- |
| PASCAL-5<sup>i</sup> | CLIP-RN101 | [checkpoints.zip](https://github.com/Chenfan0206/PGMA-Net/releases/download/ckpt_for_pacal5i_CLIPRN101/checkpoints.zip) | `checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt` |
| COCO-20<sup>i</sup> | CLIP-RN101 | [coco20i-CLIPRN101.zip](https://github.com/Chenfan0206/PGMA-Net/releases/download/coco20i-cliprn101-rn50/coco20i-CLIPRN101.zip) | `checkpoints/coco20i-CLIPRN101/fold0/epoch_50_miou_55.23356628417969.pt` |
| COCO-20<sup>i</sup> | CLIP-RN50 | [coco20i-CLIPRN50.zip](https://github.com/Chenfan0206/PGMA-Net/releases/download/coco20i-cliprn101-rn50/coco20i-CLIPRN50.zip) | `checkpoints/coco20i-CLIPRN50/fold0/epoch_37_miou_49.84742736816406.pt` |

### Validate an official checkpoint

For PASCAL Fold 0 with CLIP-RN101, run the following from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --benchmark pascal --backbone RN101 --fold 0 --nshot 1 \
  --datapath Datasets_HSN --bsz 8 \
  --load checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt
```

For COCO, set `--benchmark coco` and select `--backbone RN101` or `--backbone RN50`. Match `--load` to the dataset, backbone and fold. Use `--nshot 5` for five-shot validation and `--visualize` to save predicted masks.

## Results (from the paper)

![Table I. Few-shot segmentation results on PASCAL-5i](assets/pascal-5i.png)

![Table II. Few-shot segmentation results on COCO-20i](assets/coco-20i.png)

`test.py` uses 14 query views by default and switches to a single view with `--no-tta`.

## Method

PGMA-Net is a prior-guided framework for few-shot segmentation. It brings together visual evidence from annotated support images and semantic knowledge from CLIP to segment previously unseen categories. Instead of relying on class-specific feature interactions, the network assembles class-agnostic probability maps using relationships within and across images.

![PGMA-Net framework](assets/framework.png)

PGMA-Net builds a segmentation mask through three complementary components:

- **Prior Adapter** transforms textual and visual information into class-agnostic prior maps. Support annotations guide the visual priors, while CLIP provides semantic cues for the episode class.
- **Prior-Guided Mask Assemble Module (PGMAM)** propagates and combines priors through support–support, support–query and query–query affinities. Its General Assemble Units (GAUs) bring parameter-free and high-order interactions into a common assembly process.
- **Hierarchical Decoder with Channel-Drop Mechanism (HDCDM)** integrates assembled maps at multiple scales with low-level query features to produce the final segmentation mask.

This formulation also supports settings beyond standard few-shot segmentation, including bounding-box supervision, cross-domain segmentation, co-segmentation and zero-shot segmentation. See the paper for the full evaluation.

<details class="orca-details">
<summary>Model components</summary>

| Component | Location |
| --- | --- |
| CLIP ResNet visual encoder | `model/clip_resnet.py` |
| Prior Adapter | `model/prior.py` |
| Affinity extraction | `model/affinity.py` |
| GAU and mask assembly | `model/mask_assembly.py` |
| Hierarchical decoder | `model/decoder.py` |
| Segmentation losses | `model/losses.py` |
| Complete network | `model/backbone.py` |

</details>

## Installation

The following example installs PyTorch 2.6.0 and torchvision 0.21.0 on Linux with an NVIDIA driver that supports CUDA 12.4.

```bash
conda create -n pgma-net python=3.9 -y
conda activate pgma-net
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For a different CUDA version, choose a matching build from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v260) and replace the PyTorch installation command above.

## Datasets

PASCAL-5<sup>i</sup> and COCO-20<sup>i</sup> use the four-fold episode lists included in `data/splits/`. The following steps build the corresponding image and category-mask directories from the original datasets.

For the PASCAL example, download only VOC 2012 and SBD. Skip the COCO extraction and preparation commands and run `python tools/prepare_datasets.py check --dataset pascal` for the final check.

### 1. Download the source data

Set `RAW_DATA` to a directory for the downloaded files. Download and extract:

- [PASCAL VOC 2012 train/validation](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar)
- [Semantic Boundaries Dataset (SBD)](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz)
- COCO 2014 [training images](https://s3.amazonaws.com/images.cocodataset.org/zips/train2014.zip), [validation images](https://s3.amazonaws.com/images.cocodataset.org/zips/val2014.zip) and [train/validation annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip)

For example, after placing the archives in `$RAW_DATA`:

```bash
export RAW_DATA=/absolute/path/to/raw-datasets
mkdir -p "$RAW_DATA/coco2014"
tar -xf "$RAW_DATA/VOCtrainval_11-May-2012.tar" -C "$RAW_DATA"
tar -xzf "$RAW_DATA/benchmark.tgz" -C "$RAW_DATA"
unzip "$RAW_DATA/train2014.zip" -d "$RAW_DATA/coco2014"
unzip "$RAW_DATA/val2014.zip" -d "$RAW_DATA/coco2014"
unzip "$RAW_DATA/annotations_trainval2014.zip" -d "$RAW_DATA/coco2014"
```

The commands below expect `VOCdevkit/VOC2012`, `benchmark_RELEASE/dataset` and `coco2014` under `$RAW_DATA`. They can also be pointed at existing extracted datasets.

### 2. Prepare category masks

Run these commands from the project root. Dataset preparation uses a separate environment with a pinned OpenCV version so that COCO polygon rasterization is reproducible:

```bash
conda create -n pgma-data python=3.9 -y
conda activate pgma-data
pip install -r requirements-data.txt

python tools/prepare_datasets.py pascal \
  --voc-root "$RAW_DATA/VOCdevkit/VOC2012" \
  --sbd-root "$RAW_DATA/benchmark_RELEASE/dataset"

python tools/prepare_datasets.py coco \
  --images-root "$RAW_DATA/coco2014" \
  --annotations-root "$RAW_DATA/coco2014/annotations"

python tools/prepare_datasets.py check
conda activate pgma-net
```

For PASCAL, SBD semantic labels are converted to PNG and the VOC labels are used when an image has both annotations. For COCO, the script draws non-crowd instance polygons in annotation order and assigns class labels in category ID order. The preparation script checks the files required by every fold before completing.

Either dataset can be prepared independently. To check only one, run `python tools/prepare_datasets.py check --dataset pascal` or `--dataset coco`.

By default, the result is written to `Datasets_HSN/`. The image directories are symbolic links to the extracted source images, which must remain available. Masks are stored in the output directory. Use `--output-root /path/to/datasets` to choose another location. The script will not replace an existing `VOC2012` or `COCO2014` directory.

```text
Datasets_HSN/
├── VOC2012/
│   ├── JPEGImages/                 # link to VOC images
│   └── SegmentationClassAug/       # VOC + SBD category masks
└── COCO2014/
    ├── train2014/                 # link to COCO training images
    ├── val2014/                   # link to COCO validation images
    └── annotations/
        ├── train2014/              # class-index PNG masks
        └── val2014/
```

To use an existing dataset in this layout, skip preparation and run `python tools/prepare_datasets.py check --output-root /path/to/datasets`. Pass the same directory to `--datapath` during training or evaluation.

## Training

### Reproduce the official results

Start with the [official checkpoint](#official-checkpoints-recommended) for your dataset and backbone. The command below extracts the frozen CLIP encoder and class priors for PASCAL. Training initializes the mask assembly module and decoder from scratch.

```bash
python -m model.checkpoint \
  checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt \
  pretrained/clip/voc-RN101.pt --frozen-only
```

For COCO, use the matching checkpoint and write the extracted weights to `pretrained/clip/coco-RN101.pt` or `pretrained/clip/coco-RN50.pt`.

> [!WARNING]
> Do not pass the full official checkpoint to `train.py --load`. First extract the frozen weights with `python -m model.checkpoint ... --frozen-only` as shown above. Loading the full checkpoint would also restore the trained mask assembly module and decoder.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --logpath pascal/RN101
```

The command trains CLIP-RN101 on PASCAL Fold 0 for 100 epochs with AdamW, a constant learning rate of `3e-4`, batch size 16 and 8 data workers. Channel masking and attention dropout are active only during epoch 0. Both trainable modules continue to receive gradient updates throughout training.

The default `--policy legacy` implements this recipe. `standard`, `disabled` and `scheduled` are experimental options and are not used to reproduce the official results.

### Resume training

The run directory printed at startup contains `config.json`, the saved checkpoints and `last.pt`. To continue from an epoch boundary, repeat the training command with `--resume /path/to/last.pt`. Keep the training settings and GPU count unchanged. Retain the previous best checkpoint because the new directory contains only subsequent improvements.

## Citation

```bibtex
@article{chen2024visual,
  title={Visual and Textual Prior Guided Mask Assemble for Few-Shot Segmentation and Beyond},
  author={Chen, Shuai and Meng, Fanman and Zhang, Runtong and Qiu, Heqian and Li, Hongliang and Wu, Qingbo and Xu, Linfeng},
  journal={IEEE Transactions on Multimedia},
  year={2024},
  publisher={IEEE}
}
```
