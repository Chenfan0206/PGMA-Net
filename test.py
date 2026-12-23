"""Evaluate trained PGMA-Net weights on few-shot segmentation episodes."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from common import utils
from common.evaluation import Evaluator
from common.logger import AverageMeter, Logger
from common.vis import Visualizer
from data.class_names import COCO_CLASSES, PASCAL_CLASSES
from data.dataset import FSSDataset
from model.backbone import PGMANet
from model.checkpoint import load_checkpoint
from model.tta import ANGLES, MultiViewInference


def predict_episode(model, batch, shot):
    if shot == 1:
        return model(batch).mask

    probabilities = []
    for index in range(shot):
        episode = {
            **batch,
            'support_imgs': batch['support_imgs'][:, index:index + 1],
            'support_masks': batch['support_masks'][:, index:index + 1],
        }
        probabilities.append(model(episode).logits.softmax(dim=1))
    return (sum(probabilities) / len(probabilities)).argmax(dim=1)


@torch.no_grad()
def evaluate(model, dataloader, args):
    utils.fix_randseed(0)
    model.eval()
    meter = AverageMeter(dataloader.dataset)
    class_ious = {class_id: [] for class_id in dataloader.dataset.class_ids}

    for index, batch in enumerate(tqdm(dataloader)):
        batch = utils.to_cuda(batch)
        prediction = model(batch) if args.tta else predict_episode(model, batch, args.nshot)
        intersection, union = Evaluator.classify_prediction(prediction.clone(), batch)
        meter.update(intersection, union, batch['class_id'], loss=None)
        meter.write_process(index, len(dataloader), epoch=-1, write_batch_idx=1)

        episode_ious = intersection[1].float() / union[1].float()
        if Visualizer.visualize:
            Visualizer.visualize_prediction_batch(
                batch['support_imgs'], batch['support_masks'],
                batch['query_img'], batch['query_mask'], prediction,
                batch['class_id'], index, episode_ious,
            )
        for class_id, iou in zip(batch['class_id'], episode_ious):
            class_ious[class_id.item()].append(iou.item() * 100)

    for class_id, values in class_ious.items():
        Logger.info(f'class_id: {class_id}, iou: {np.mean(values):.6f}')

    meter.write_result('Test', 0)
    miou, fb_iou = meter.compute_iou()
    print(f'fold:{args.fold}, nshot:{args.nshot}, miou:{miou:.1f}, fb_iou:{fb_iou:.1f}')
    save_histogram(class_ious, args, miou)
    return miou, fb_iou


def save_histogram(class_ious, args, miou):
    class_names = {'pascal': PASCAL_CLASSES, 'coco': COCO_CLASSES}.get(args.benchmark)
    if class_names is None:
        return
    labels = [
        f'{class_id}:{class_names[class_id]} IoU:{np.mean(values):.1f}'
        for class_id, values in class_ious.items()
    ]
    plt.figure(figsize=(10, 8) if args.benchmark == 'coco' else (5, 4))
    plt.hist(list(class_ious.values()), np.linspace(0, 100, 20), label=labels)
    plt.legend(loc='upper left', fontsize='small')
    plt.title(f'Fold:{args.fold} mIoU:{miou:.1f}')
    plt.xlabel('IoU (%)')
    plt.ylabel('Count Number')
    plt.tight_layout(pad=0.4, w_pad=0.5, h_pad=1.0)
    plt.savefig(Path(Logger.logpath) / f'histogram_fold_{args.fold}_shot_{args.nshot}.pdf')
    plt.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datapath', default='./Datasets_HSN')
    parser.add_argument('--benchmark', choices=['pascal', 'coco', 'fss'], default='pascal')
    parser.add_argument('--backbone', choices=['RN50', 'RN101'], default='RN101')
    parser.add_argument('--fold', type=int, choices=range(4), default=0)
    parser.add_argument('--nshot', type=int, default=1)
    parser.add_argument('--bsz', type=int, default=1)
    parser.add_argument('--nworker', type=int, default=0)
    parser.add_argument('--load', default='')
    parser.add_argument('--no-tta', dest='tta', action='store_false',
                        help='Use single-view inference instead of the default 14 views')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--strong_aug', type=bool, default=False)
    args = parser.parse_args(argv)
    if args.nshot < 1:
        parser.error('--nshot must be positive')
    return args


def main():
    args = parse_args()
    torch.set_num_threads(2)
    Logger.initialize(args, training=False)
    dataset = 'voc' if args.benchmark == 'pascal' else args.benchmark
    model = PGMANet(dataset, args.backbone, pretrained=not args.load)

    if args.load:
        Logger.info(f'Loading model from {args.load}')
        load_checkpoint(model, args.load)

    Logger.log_params(model)
    model.requires_grad_(False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    Logger.info(f'# available GPUs: {torch.cuda.device_count()}')
    if args.tta:
        Logger.info(f'Inference: 14 views, angles={ANGLES}, horizontal flips, equal weights')
        model = MultiViewInference(model)
    else:
        Logger.info('Inference: single view (--no-tta)')
    model = nn.DataParallel(model).to(device)

    Evaluator.initialize()
    Visualizer.initialize(args.visualize, vis_path=str(Path(Logger.logpath) / 'test_vis') + '/')
    FSSDataset.initialize(
        img_size=384, datapath=args.datapath, use_original_imgsize=False,
        debug=args.debug, strong_aug=args.strong_aug,
    )
    dataloader = FSSDataset.build_dataloader(
        args.benchmark, args.bsz, args.nworker, args.fold, 'val', args.nshot
    )
    miou, fb_iou = evaluate(model, dataloader, args)
    Logger.info(f'Fold {args.fold} mIoU: {miou.item():5.1f} \t FB-IoU: {fb_iou.item():5.1f}')


if __name__ == '__main__':
    main()
