"""Train the prior-guided mask assembly and hierarchical decoder."""
import argparse
import datetime
import math
import time
import random
import json
import os
from pathlib import Path

import torch
from torch import nn, optim

from common import utils
from common.evaluation import Evaluator
from common.logger import AverageMeter, Logger
from data.dataset import FSSDataset
from model.backbone import PGMANet
from model.checkpoint import load_checkpoint


def seed_all(seed):
    random.seed(seed)
    utils.fix_randseed(seed)


def regularization(epoch):
    """Return episode channel masking and attention dropout probabilities."""
    if epoch < 10:
        return 0.2, 0.1
    scale = min(1.0, max(0.0, (70 - epoch) / 30))
    return 0.1 * scale, 0.05 * scale


def scheduled_lr(step, steps_per_epoch, epochs, peak):
    """Index by absolute optimizer step so epoch-boundary resume needs no counter."""
    warmup = 2 * steps_per_epoch
    if step < warmup:
        return peak * (0.1 + 0.9 * step / warmup)
    fraction = (step - warmup) / max(1, epochs * steps_per_epoch - 1 - warmup)
    return peak * (0.05 + 0.475 * (1 + math.cos(math.pi * fraction)))


def configure_training(model, policy, epoch):
    """Legacy training kept both kinds of dropout off after validation."""
    model.train()
    net = model.module if isinstance(model, nn.DataParallel) else model
    net.freeze_and_set_to_train_mode()
    stochastic = policy == 'standard' or (policy == 'legacy' and epoch == 0)
    net.decoder.episode_drop_probability = None
    attention_p = 0.1
    if policy == 'scheduled':
        net.decoder.episode_drop_probability, attention_p = regularization(epoch)
        stochastic = attention_p > 0
    for layer in net.mask_assembly.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = attention_p
    net.decoder.train(stochastic)
    net.mask_assembly.train(stochastic)
    return stochastic


def resume_config(args):
    keys = ('benchmark', 'backbone', 'fold', 'bsz', 'lr', 'nworker',
            'strong_aug', 'seed', 'policy')
    if args.policy == 'scheduled':
        keys += ('niter',)
    return {**{key: getattr(args, key) for key in keys},
            'datapath': str(Path(args.datapath).resolve()),
            'gpu_count': torch.cuda.device_count()}


def save_resume(path, model, optimizer, epoch, best_miou, args):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(state_dict=model.module.state_dict(), optimizer=optimizer.state_dict(),
                    next_epoch=epoch + 1, best_miou=float(best_miou),
                    config=resume_config(args)), temporary)
    temporary.replace(path)


def restore_resume(path, model, optimizer, args):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('config') != resume_config(args):
        raise ValueError(f"Resume requires matching training configuration: {state.get('config')}")
    model.module.load_state_dict(state['state_dict'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    return state['next_epoch'], state['best_miou']


def run_epoch(epoch, model, dataloader, optimizer, training, policy='legacy', seed=42, peak_lr=None, epochs=None):
    # Recreate all random streams at each epoch boundary, including on resume.
    seed_all((seed + epoch) % (2**32) if training else 0)
    if training:
        stochastic = configure_training(model, policy, epoch)
        if policy == 'scheduled':
            mask_p, attention_p = regularization(epoch)
            steps = len(dataloader)
            first = scheduled_lr(epoch * steps, steps, epochs, peak_lr)
            last = scheduled_lr((epoch + 1) * steps - 1, steps, epochs, peak_lr)
            Logger.info(f'epoch={epoch} mask_p={mask_p:.6f} attention_p={attention_p:.6f} '
                        f'lr_first={first:.9g} lr_last={last:.9g}')
        Logger.info(f'epoch={epoch} policy={policy} stochastic={stochastic} seed={(seed + epoch) % (2**32)}')
    else:
        model.eval()
    meter = AverageMeter(dataloader.dataset)

    for index, batch in enumerate(dataloader):
        batch = utils.to_cuda(batch)
        with torch.set_grad_enabled(training):
            output = model(batch)
            loss = output.loss.mean()
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {index}')
                optimizer.zero_grad()
                loss.backward()
                if policy == 'scheduled':
                    lr = scheduled_lr(epoch * steps + index, steps, epochs, peak_lr)
                    for group in optimizer.param_groups:
                        group['lr'] = lr
                optimizer.step()

        with torch.no_grad():
            intersection, union = Evaluator.classify_prediction(output.mask, batch)
            meter.update(intersection, union, batch['class_id'], loss.detach())
            meter.write_process(index, len(dataloader), epoch, write_batch_idx=50)

    meter.write_result('Training' if training else 'Validation', epoch)
    miou, fb_iou = meter.compute_iou()
    return utils.mean(meter.loss_buf), miou, fb_iou


def parse_bool(value):
    if value.lower() in ('true', '1'):
        return True
    if value.lower() in ('false', '0'):
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--datapath', default='./Datasets_HSN')
    parser.add_argument('--benchmark', choices=['pascal', 'coco', 'fss'], default='pascal')
    parser.add_argument('--backbone', choices=['RN50', 'RN101'], default='RN101')
    parser.add_argument('--fold', type=int, choices=range(4), default=0)
    parser.add_argument('--logpath', default='')
    parser.add_argument('--bsz', type=int, default=16, help='Batch size for training and validation')
    parser.add_argument('--lr', type=float, default=3e-4, help='AdamW learning rate (peak for scheduled)')
    parser.add_argument('--niter', type=int, default=100, help='Total number of epochs')
    parser.add_argument('--nworker', type=int, default=8, help='Training data workers')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--load', default='', help='Initialize weights only')
    source.add_argument('--resume', default='', help='Continue from a last.pt epoch boundary')
    parser.add_argument('--policy', choices=['legacy', 'standard', 'disabled', 'scheduled'], default='legacy',
                        help='Legacy enables channel masking and attention dropout only in epoch 0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--strong_aug', nargs='?', const=True, default=False, type=parse_bool)
    parser.add_argument('--detect-anomaly', action='store_true')
    args = parser.parse_args(argv)
    if args.policy == 'scheduled' and args.niter <= 2:
        parser.error('scheduled requires more than two epochs for warmup and decay')
    return args


def main():
    args = parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)  # CUDA histc is metric-only.
    torch.set_num_threads(4)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    Logger.initialize(args, training=True)
    seed_all(args.seed % (2**32))
    Logger.info(json.dumps(vars(args), sort_keys=True))
    Path(Logger.logpath, 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n')

    dataset = 'voc' if args.benchmark == 'pascal' else args.benchmark
    model = PGMANet(dataset, args.backbone, pretrained=not (args.load or args.resume))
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
    start_epoch, best_miou = 0, float('-inf')
    if args.resume:
        start_epoch, best_miou = restore_resume(args.resume, model, optimizer, args)
        Logger.info(f'Resumed at epoch {start_epoch}, previous best mIoU={best_miou:.4f}')

    for epoch in range(start_epoch, args.niter):
        start = time.time()
        train_loss, train_miou, train_fb_iou = run_epoch(
            epoch, model, train_loader, optimizer, training=True, policy=args.policy,
            seed=args.seed, peak_lr=args.lr, epochs=args.niter,
        )
        Logger.info(f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}, epoch {epoch}, train time {time.time() - start:.2f}s')
        start = time.time()
        val_loss, val_miou, val_fb_iou = run_epoch(epoch, model, val_loader, optimizer, training=False)
        Logger.info(f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}, epoch {epoch}, val time {time.time() - start:.2f}s')
        if val_miou > best_miou:
            best_miou = val_miou.item()
            Logger.save_model_miou(model, epoch, val_miou)
        Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': train_loss, 'val_loss': val_loss}, epoch)
        Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': train_miou, 'val_miou': val_miou}, epoch)
        Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': train_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
        Logger.tbd_writer.flush()
        save_resume(Path(Logger.logpath, 'last.pt'), model, optimizer, epoch, best_miou, args)
    Logger.tbd_writer.close()
    Logger.info('Finished training')


if __name__ == '__main__':
    main()
