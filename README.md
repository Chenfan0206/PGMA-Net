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
| `model/prior.py` | Prior Adapter for textual and support-guided visual maps |
| `model/affinity.py` | Parameter-free support/query affinities |
| `model/mask_assembly.py` | General Assemble Unit (GAU), PFMAU and HOMAU |
| `model/decoder.py` | Hierarchical Decoder with Channel-Drop Mechanism (HDCDM) |
| `model/losses.py` | Binary focal and Dice objective |
| `model/backbone.py` | PGMA-Net forward pass |
| `model/checkpoint.py` | Legacy checkpoint migration and strict loading |

A forward pass processes one support image. The evaluation script averages predicted probabilities from all support images for multi-shot segmentation.

## Paper contributions in the implementation

The method section of the arXiv v1 paper describes a class-agnostic mapping from priors and affinities to segmentation masks. The forward pass follows that sequence. [Paper, Section III](https://arxiv.org/html/2308.07539v1#S3)

1. **Prior Adapter** projects query and support features into CLIP's text space and selects the episode class, yielding query and support textual maps. It also produces visual maps using the support annotation and the support textual map.
2. **Affinity Extractor** computes support self-affinity `A_ss`, support-to-query affinity `A_sq` and query self-affinity `A_qq`. A further query self-affinity uses the query textual map as its mask.
3. **PGMAM** applies a shared GAU operation to a prior and its normalized affinity. PFMAU uses the parameter-free affinities, while HOMAU uses affinities refined by the two cross-attention layers.
4. **HDCDM** fuses assembled maps across feature scales and combines them with low-level query features. During training, channel drop samples groups of maps and a PFMAU/HOMAU fusion weight.

At 384 × 384 input resolution, HOMAU refines the final stage's 12 × 12 affinities. Its nine maps are fused with the corresponding PFMAU maps before entering the decoder. When the final feature grid has a different number of positions, the released implementation uses the parameter-free affinities in both branches. The ordered channels below are shared across stages and must retain their order when loading trained decoder weights.

| Channel | Input to the decoder |
| --- | --- |
| `query_text` | Query CLIP text prior |
| `support_visual` | Support-mask-guided visual prior |
| `query_self_from_text` | Query text prior assembled with `A_qq` |
| `query_self_from_support_visual` | Support-guided visual prior assembled with `A_qq` |
| `support_query_from_mask` | Support mask transferred through `A_sq` |
| `support_query_from_text` | Support text prior transferred through `A_sq` |
| `pseudo_support_visual` | Visual prior guided by the support text map |
| `query_self_from_pseudo_support_visual` | That visual prior assembled with `A_qq` |
| `pseudo_query_from_text` | Query text prior assembled with text-masked query self-affinity |

### Details of the released implementation

The executable path preserves the published checkpoints' behavior. The paper's equations describe a maximum over cross-affinity for the visual prior, whereas the released implementation uses a masked support-feature average followed by cosine similarity. The text prior is selected after a softmax over classes. The released cross-attention also omits the layer normalization and feed-forward layers shown in the paper's high-order affinity equations. The paper describes ten concatenated priors and a cross-entropy/Dice objective, while the released code uses the nine channels above, fuses PFMAU/HOMAU in the final stage, and uses focal/Dice loss. These details are important when comparing this implementation with the paper's equations.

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
