r""" Logging during training/testing """
import datetime
import logging
import os

from tensorboardX import SummaryWriter
import torch


class AverageMeter:
    r"""Stores loss, evaluation results"""

    def __init__(self, dataset):
        self.benchmark = dataset.benchmark
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_ids_interest = torch.tensor(dataset.class_ids, device=device)
        self.nclass = {'pascal': 20, 'coco': 80, 'fss': 1000}[self.benchmark]
        self.intersection_buf = torch.zeros(2, self.nclass, dtype=torch.float, device=device)
        self.union_buf = torch.zeros_like(self.intersection_buf)

        self.ones = torch.ones_like(self.union_buf)
        self.loss_buf = []

    def update(self, inter_b, union_b, class_id, loss):
        self.intersection_buf.index_add_(1, class_id, inter_b.float())
        self.union_buf.index_add_(1, class_id, union_b.float())
        if loss is None:
            loss = torch.tensor(0.0)
        self.loss_buf.append(loss)

    def compute_iou(self):
        iou = (
            self.intersection_buf.float()
            / torch.max(torch.stack([self.union_buf, self.ones]), dim=0)[0]
        )
        iou = iou.index_select(1, self.class_ids_interest)
        miou = iou[1].mean() * 100

        fb_iou = (
            self.intersection_buf.index_select(1, self.class_ids_interest).sum(dim=1)
            / self.union_buf.index_select(1, self.class_ids_interest).sum(dim=1)
        ).mean() * 100

        return miou, fb_iou

    def write_result(self, split, epoch):
        iou, fb_iou = self.compute_iou()

        loss_buf = torch.stack(self.loss_buf)
        msg = '\n*** %s ' % split
        msg += '[@Epoch %02d] ' % epoch
        msg += 'Avg L: %6.5f  ' % loss_buf.mean()
        msg += 'mIoU: %5.2f   ' % iou
        msg += 'FB-IoU: %5.2f   ' % fb_iou

        msg += '***\n'
        Logger.info(msg)

    def write_process(self, batch_idx, datalen, epoch, write_batch_idx=20):
        if batch_idx % write_batch_idx == 0:
            msg = '[Epoch: %02d] ' % epoch if epoch != -1 else ''
            msg += '[Batch: %04d/%04d] ' % (batch_idx + 1, datalen)
            iou, fb_iou = self.compute_iou()
            if epoch != -1:
                loss_buf = torch.stack(self.loss_buf)
                msg += 'L: %6.5f  ' % loss_buf[-1]
                msg += 'Avg L: %6.5f  ' % loss_buf.mean()
            msg += 'mIoU: %5.2f  |  ' % iou
            msg += 'FB-IoU: %5.2f' % fb_iou
            Logger.info(msg)


class Logger:
    r"""Writes evaluation results of training/testing"""

    @classmethod
    def initialize(cls, args, training):
        logtime = datetime.datetime.now().strftime('_%m%d_%H%M%S')
        if training:
            cls.logpath = os.path.join('logs', '_TRAIN_', args.logpath, str(args.fold), logtime + '.log')
        else:
            base = args.load.removesuffix('.pt') if args.load else os.path.join('logs', '_TEST_', args.benchmark)
            mode = 'tta14' if args.tta else 'single'
            cls.logpath = os.path.join(base, f'nshot_{args.nshot}', mode, logtime)
        cls.benchmark = args.benchmark
        os.makedirs(cls.logpath, exist_ok=True)
        print(f'Log path: {cls.logpath}')
        logging.basicConfig(
            level=logging.INFO,
            format='%(message)s',
            handlers=[
                logging.FileHandler(os.path.join(cls.logpath, 'log.txt'), mode='w'),
                logging.StreamHandler(),
            ],
            force=True,
        )
        if training:
            cls.tbd_writer = SummaryWriter(os.path.join(cls.logpath, 'tbd/runs'))

    @classmethod
    def info(cls, msg):
        r"""Writes log message to log.txt"""
        logging.info(msg)

    @classmethod
    def save_model_miou(cls, model, epoch, val_miou):
        model = model.module if isinstance(model, torch.nn.DataParallel) else model
        torch.save(model.state_dict(), os.path.join(cls.logpath, 'epoch_{}_miou_{}.pt'.format(epoch, val_miou)))
        cls.info('Model saved @%d w/ val. mIoU: %5.2f.\n' % (epoch, val_miou))

    @classmethod
    def log_params(cls, model):
        total = sum(parameter.numel() for parameter in model.parameters())
        frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
        Logger.info(f'Frozen # param.: {frozen}')
        Logger.info(f'Trainable # param.: {total - frozen}')
        Logger.info(f'Total # param.: {total}')

    log_frozen_trainable_params = log_params
