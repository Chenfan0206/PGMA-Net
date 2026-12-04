"""Train the prior-guided mask assembly and hierarchical decoder."""
import argparse
import datetime
import time

import torch
from torch import nn, optim

from common import utils
from common.evaluation import Evaluator
from common.logger import AverageMeter, Logger
from data.dataset import FSSDataset
from model.backbone import PGMANet
from model.checkpoint import load_checkpoint


def run_epoch(epoch, model, dataloader, optimizer, training):
    utils.fix_randseed(None if training else 0)
    if training:
        model.module.freeze_and_set_to_train_mode()
    else:
        model.eval()
    meter = AverageMeter(dataloader.dataset)

    for index, batch in enumerate(dataloader):
        batch = utils.to_cuda(batch)
        with torch.set_grad_enabled(training):
            output = model(batch)
            loss = output.loss.mean()
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            intersection, union = Evaluator.classify_prediction(output.mask, batch)
            meter.update(intersection, union, batch['class_id'], loss.detach())
            meter.write_process(index, len(dataloader), epoch, write_batch_idx=50)

    meter.write_result('Training' if training else 'Validation', epoch)
    miou, fb_iou = meter.compute_iou()
    return utils.mean(meter.loss_buf), miou, fb_iou


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datapath', default='./Datasets_HSN')
    parser.add_argument('--benchmark', choices=['pascal', 'coco', 'fss'], default='pascal')
    parser.add_argument('--backbone', choices=['RN50', 'RN101'], default='RN101')
    parser.add_argument('--fold', type=int, choices=range(4), default=0)
    parser.add_argument('--logpath', default='')
    parser.add_argument('--bsz', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--niter', type=int, default=2000)
    parser.add_argument('--nworker', type=int, default=0)
    parser.add_argument('--load', default='')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--strong_aug', type=bool, default=False)
    parser.add_argument('--detect-anomaly', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(4)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    Logger.initialize(args, training=True)

    dataset = 'voc' if args.benchmark == 'pascal' else args.benchmark
    model = PGMANet(dataset, args.backbone, pretrained=not args.load)
    if args.load:
        Logger.info(f'Loading model from {args.load}')
        load_checkpoint(model, args.load)
    Logger.log_params(model)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    Logger.info(f'# available GPUs: {torch.cuda.device_count()}')
    model = nn.DataParallel(model).to(device)
    optimizer = optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)

    Evaluator.initialize()
    FSSDataset.initialize(
        img_size=384, datapath=args.datapath, use_original_imgsize=False,
        debug=args.debug, strong_aug=args.strong_aug,
    )
    train_loader = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, 'trn')
    val_loader = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, 'val')
    best_miou = float('-inf')

    for epoch in range(args.niter):
        start = time.time()
        train_loss, train_miou, train_fb_iou = run_epoch(epoch, model, train_loader, optimizer, training=True)
        Logger.info(f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}, epoch {epoch}, train time {time.time() - start:.2f}s')
        start = time.time()
        val_loss, val_miou, val_fb_iou = run_epoch(epoch, model, val_loader, optimizer, training=False)
        Logger.info(f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}, epoch {epoch}, val time {time.time() - start:.2f}s')
        if val_miou > best_miou:
            best_miou = val_miou
            Logger.save_model_miou(model, epoch, val_miou)
        Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': train_loss, 'val_loss': val_loss}, epoch)
        Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': train_miou, 'val_miou': val_miou}, epoch)
        Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': train_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
        Logger.tbd_writer.flush()
    Logger.tbd_writer.close()
    Logger.info('Finished training')


if __name__ == '__main__':
    main()
