# PGMA-Net

**Visual and Textual Prior Guided Mask Assemble for Few-Shot Segmentation and Beyond**

[Paper](https://arxiv.org/abs/2308.07539) · [Model weights](https://github.com/Chenfan0206/PGMA-Net/releases)

PGMA-Net is a prior-guided framework for few-shot segmentation. It brings together visual evidence from annotated support images and semantic knowledge from CLIP to segment previously unseen categories. Instead of relying on class-specific feature interactions, the network assembles class-agnostic probability maps using relationships within and across images.

![PGMA-Net framework](assets/framework.png)

## Method

PGMA-Net builds a segmentation mask through three complementary components:

- **Prior Adapter** transforms textual and visual information into class-agnostic prior maps. Support annotations guide the visual priors, while CLIP provides semantic cues for the episode class.
- **Prior-Guided Mask Assemble Module (PGMAM)** propagates and combines priors through support–support, support–query and query–query affinities. Its General Assemble Units (GAUs) bring parameter-free and high-order interactions into a common assembly process.
- **Hierarchical Decoder with Channel-Drop Mechanism (HDCDM)** integrates assembled maps at multiple scales with low-level query features to produce the final segmentation mask.

This formulation also supports settings beyond standard few-shot segmentation, including bounding-box supervision, cross-domain segmentation, co-segmentation and zero-shot segmentation. See the paper for the full evaluation.

<details>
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

Create a Python environment, install a CUDA-compatible build of [PyTorch and torchvision](https://pytorch.org/get-started/locally/), and install the remaining dependencies:

```bash
conda create -n pgma-net python=3.11 -y
conda activate pgma-net
# Install torch and torchvision for your CUDA version, then:
pip install -r requirements.txt
```

The training and inference code is implemented in PyTorch; it does not require MaskCLIP, MMCV or MMSegmentation.

## Datasets

PASCAL-5<sup>i</sup> and COCO-20<sup>i</sup> use the four-fold episode lists included in `data/splits/`. The following steps build the corresponding image and category-mask directories from the original datasets.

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
conda create -n pgma-data python=3.11 -y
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

For PASCAL, SBD semantic labels are converted to PNG and the VOC labels are used when an image has both annotations. For COCO, non-crowd instance polygons are drawn in annotation order to create class-index masks; background is 0 and the 80 categories, ordered by COCO category ID, are labeled 1–80. The preparation script checks the files required by every fold before completing.

Preparation writes masks from the source annotations; the included fold lists select the images used in each experiment.

Either dataset can be prepared independently. To check only one, run `python tools/prepare_datasets.py check --dataset pascal` or `--dataset coco`.

By default, the result is written to `Datasets_HSN/`. The image directories are symbolic links to the extracted source images, which must remain available. Masks are stored in the output directory. Use `--output-root /path/to/datasets` to choose another location; the script will not replace an existing `VOC2012` or `COCO2014` directory.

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

## Evaluation

Download the checkpoint archive for your dataset and backbone:

| Dataset | Backbone | Checkpoints |
| --- | --- | --- |
| PASCAL-5<sup>i</sup> | CLIP-RN101 | [Download](https://github.com/Chenfan0206/PGMA-Net/releases/download/ckpt_for_pacal5i_CLIPRN101/checkpoints.zip) |
| COCO-20<sup>i</sup> | CLIP-RN101 | [Download](https://github.com/Chenfan0206/PGMA-Net/releases/download/coco20i-cliprn101-rn50/coco20i-CLIPRN101.zip) |
| COCO-20<sup>i</sup> | CLIP-RN50 | [Download](https://github.com/Chenfan0206/PGMA-Net/releases/download/coco20i-cliprn101-rn50/coco20i-CLIPRN50.zip) |

Each archive contains checkpoints for all four folds. Extract the downloaded archive in the project directory; for example:

```bash
unzip coco20i-CLIPRN101.zip -d .
```

For the PASCAL archive, use `unzip checkpoints.zip -d .`. Checksums for the COCO archives and individual weights are available in the [COCO release](https://github.com/Chenfan0206/PGMA-Net/releases/tag/coco20i-cliprn101-rn50).

For example, evaluate PASCAL-5<sup>i</sup> fold 0 with CLIP-RN101:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --benchmark=pascal --backbone=RN101 --fold=0 --nshot=1 \
  --datapath=Datasets_HSN --bsz=8 \
  --load=checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt
```

For COCO-20<sup>i</sup>, select the corresponding backbone and checkpoint. For example, evaluate fold 0 with CLIP-RN101:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --benchmark=coco --backbone=RN101 --fold=0 --nshot=1 \
  --datapath=Datasets_HSN --bsz=8 \
  --load=checkpoints/coco20i-CLIPRN101/fold0/epoch_50_miou_55.23356628417969.pt
```

Select folds 0–3 and their corresponding checkpoints. Set `--nshot=5` for five-shot evaluation; predictions from the support images are combined by averaging their probabilities. Add `--visualize` to save predictions.

The following results average the four folds, using 1,000 evaluation episodes per fold and setting:

| Dataset | Backbone | 1-shot mIoU | 1-shot FB-IoU | 5-shot mIoU | 5-shot FB-IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| PASCAL-5<sup>i</sup> | CLIP-RN101 | 77.62 | 86.23 | 78.57 | 86.92 |
| COCO-20<sup>i</sup> | CLIP-RN101 | 59.42 | 78.47 | 61.79 | 79.38 |
| COCO-20<sup>i</sup> | CLIP-RN50 | 54.27 | 75.79 | 57.03 | 76.69 |

## Training

Initialize the frozen visual encoder and text priors from a matching full checkpoint:

```bash
python -m model.checkpoint \
  checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt \
  pretrained/clip/voc-RN101.pt --frozen-only
```

For COCO, extract the corresponding weights to `pretrained/clip/coco-RN50.pt` or `pretrained/clip/coco-RN101.pt`. The mask assembly and decoder are trained while the visual encoder and prior adapter remain frozen.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --benchmark=pascal --backbone=RN101 --fold=0 --bsz=16 \
  --niter=100 --logpath=pascal/CLIPRN101 --nworker=8 --lr=1e-4
```

The optional strong augmentation mode additionally requires `imgaug`.

## Checkpoints

Released checkpoints can be passed directly to `--load`. To export the weights with the current module names, run:

```bash
python -m model.checkpoint original.pt converted.pt
```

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
