# PGMA-Net

Visual and Textual Prior Guided Mask Assemble for Few-Shot Segmentation and Beyond. [Link to paper](https://arxiv.org/abs/2308.07539)

## Abstract

Few-shot segmentation (FSS) aims to segment the novel classes with a few annotated images. Due to CLIP's advantages of aligning visual and textual information, the integration of CLIP can enhance the generalization ability of FSS model. However, even with the CLIP model, the existing CLIP-based FSS methods are still subject to the biased prediction towards base classes, which is caused by the class-specific feature level interactions. To solve this issue, we propose a visual and textual Prior Guided Mask Assemble Network (PGMA-Net). It employs a class-agnostic mask assembly process to alleviate the bias, and formulates diverse tasks into a unified manner by assembling the prior through affinity. Specifically, the class-relevant textual and visual features are first transformed to class-agnostic prior in the form of probability map. Then, a Prior-Guided Mask Assemble Module (PGMAM) including multiple General Assemble Units (GAUs) is introduced. It considers diverse and plug-and-play interactions, such as visual-textual, inter- and intra-image, training-free, and high-order ones. Lastly, to ensure the class-agnostic ability, a Hierarchical Decoder with Channel-Drop Mechanism (HDCDM) is proposed to flexibly exploit the assembled masks and low-level features, without relying on any class-specific information. It achieves new state-of-the-art results in the FSS task, with mIoU of $77.6$ on $\text{PASCAL-}5^i$ and $59.4$ on $\text{COCO-}20^i$ in 1-shot scenario. Beyond this, we show that without extra re-training, the proposed PGMA-Net can solve bbox-level and cross-domain FSS, co-segmentation, zero-shot segmentation (ZSS) tasks, leading an any-shot segmentation framework.

## motivation
![motivation](assets/motivation.png)

## framework
![framework](assets/framework.png)

## pascal-5i
![framework](assets/pascal-5i.png)

## coco-20i
![framework](assets/coco-20i.png)

## Installation

Install the CUDA-compatible PyTorch and torchvision build for your GPU, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The CLIP ResNet encoder, prior adapter, mask assembly and hierarchical decoder are implemented directly in PyTorch. The inference and training code does not require MaskCLIP, MMCV or MMSegmentation.

## Model structure

| File | Responsibility |
| --- | --- |
| `model/clip_resnet.py` | Frozen CLIP-RN50 / CLIP-RN101 visual encoder |
| `model/prior.py` | Visual and textual class-agnostic priors and affinities |
| `model/mask_assembly.py` | Training-free and high-order prior-guided mask assembly |
| `model/decoder.py` | Hierarchical decoder with channel-drop training |
| `model/losses.py` | Binary focal and Dice objective |
| `model/backbone.py` | PGMA-Net forward pass |
| `model/checkpoint.py` | Legacy checkpoint migration and strict loading |

A forward pass processes one support image. The evaluation script averages predicted probabilities from all support images for multi-shot segmentation.

## Dataset layout

The episodic split files are included in `data/splits/`. Provide the datasets under the directory passed to `--datapath` (default: `Datasets_HSN`).

```text
Datasets_HSN/
├── VOC2012/
│   ├── JPEGImages/
│   └── SegmentationClassAug/
└── COCO2014/
    ├── train2014/
    ├── val2014/
    └── annotations/
        ├── train2014/
        └── val2014/
```

For COCO, use the preprocessed class-index PNG masks corresponding to the images in the supplied fold metadata. For Pascal, use VOC 2012 with the augmented segmentation masks (SBD).

## Inference

The original [Pascal-5i RN101 release](https://github.com/Chenfan0206/PGMA-Net/releases/tag/ckpt_for_pacal5i_CLIPRN101) can be loaded directly. The inference script automatically migrates original checkpoint keys and validates the resulting state dictionary. No separate CLIP initialization files are needed for inference with a full checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
  --benchmark=pascal --backbone=RN101 --fold=0 --nshot=1 \
  --datapath=Datasets_HSN --bsz=8 \
  --load=checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt
```

For a COCO checkpoint, use `--benchmark=coco` and select `--backbone=RN50` or `--backbone=RN101`. Use `--nshot=5` for five-shot evaluation. Add `--visualize` to save episode predictions.

## Training

To initialize a new decoder, extract the frozen visual encoder and text priors from a complete matching checkpoint:

```bash
python -m model.checkpoint \
  checkpoints/pascal5i-CLIPRN101/fold0/epoch_65_miou_76.80891418457031.pt \
  pretrained/clip/voc-RN101.pt --frozen-only
```

For COCO, use the matching checkpoint and save the frozen weights as `pretrained/clip/coco-RN50.pt` or `pretrained/clip/coco-RN101.pt`. The code keeps the encoder and prior adapter frozen while training the mask assembly and hierarchical decoder.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --benchmark=pascal --backbone=RN101 --fold=0 --bsz=16 \
  --niter=100 --logpath=pascal/CLIPRN101 --nworker=8 --lr=1e-4
```

The optional legacy strong augmentation mode requires `imgaug` in addition to the listed dependencies.

## Migrating checkpoints

To export a checkpoint in the current layout:

```bash
python -m model.checkpoint original.pt converted.pt
```

The converter removes the unused CLIP query/key projections, moves the dense text priors into the prior adapter, and maps the original affinity and decoder keys to their corresponding modules. The original files can still be used directly with `--load`.

## Regression results

The refactored implementation was evaluated against the original checkpoints on PASCAL-5i and COCO-20i (four folds, 1,000 episodes per fold and shot setting). All 24 evaluations matched the pre-refactor mIoU and FB-IoU at the logged precision of 0.01 percentage points.

| Dataset | Backbone | 1-shot mIoU | 1-shot FB-IoU | 5-shot mIoU | 5-shot FB-IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| PASCAL-5i | CLIP-RN101 | 77.62 | 86.23 | 78.57 | 86.92 |
| COCO-20i | CLIP-RN101 | 59.42 | 78.47 | 61.79 | 79.38 |
| COCO-20i | CLIP-RN50 | 54.27 | 75.79 | 57.03 | 76.69 |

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
