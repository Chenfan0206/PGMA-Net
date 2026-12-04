#!/usr/bin/env python3
"""Prepare the PASCAL-5i and COCO-20i datasets from their official releases."""

import argparse
import json
import pickle
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = REPO_ROOT / 'data' / 'splits'


def image_names(dataset):
    """Return the image paths used by every training and validation fold."""
    names = set()
    for split in ('trn', 'val'):
        for fold in range(4):
            if dataset == 'pascal':
                path = SPLITS / dataset / split / f'fold{fold}.txt'
                names.update(line.split('__', 1)[0] for line in path.read_text().splitlines() if line)
            else:
                path = SPLITS / dataset / split / f'fold{fold}.pkl'
                with path.open('rb') as handle:
                    classwise = pickle.load(handle)
                names.update(name for images in classwise.values() for name in images)
    return sorted(names)


def verify(dataset, dataset_dir, images_only=False):
    """Check all image and mask paths referenced by the included fold files."""
    missing = []
    names = image_names(dataset)
    for name in names:
        if dataset == 'pascal':
            image = dataset_dir / 'JPEGImages' / f'{name}.jpg'
            mask = dataset_dir / 'SegmentationClassAug' / f'{name}.png'
        else:
            image = dataset_dir / name
            mask = dataset_dir / 'annotations' / Path(name).with_suffix('.png')
        if not image.is_file():
            missing.append(image)
        if not images_only and not mask.is_file():
            missing.append(mask)
    if missing:
        examples = '\n'.join(f'  {path}' for path in missing[:10])
        raise FileNotFoundError(f'{dataset}: {len(missing)} required files are missing:\n{examples}')
    what = 'images' if images_only else 'image/mask pairs'
    print(f'{dataset}: {len(names):,} {what} found across all folds', flush=True)


def require_dir(path):
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'Directory does not exist: {path}')
    return path


def prepare_pascal(voc_root, sbd_root, destination):
    from scipy.io import loadmat

    voc_root, sbd_root = require_dir(voc_root), require_dir(sbd_root)
    images = require_dir(voc_root / 'JPEGImages')
    voc_masks = require_dir(voc_root / 'SegmentationClass')
    sbd_masks = require_dir(sbd_root / 'cls')
    mat_files = sorted(sbd_masks.glob('*.mat'))
    png_files = sorted(voc_masks.glob('*.png'))
    if not mat_files or not png_files:
        raise ValueError('Expected SBD cls/*.mat and VOC SegmentationClass/*.png')

    (destination / 'JPEGImages').symlink_to(images, target_is_directory=True)
    verify('pascal', destination, images_only=True)
    output = destination / 'SegmentationClassAug'
    output.mkdir()
    for index, path in enumerate(mat_files, 1):
        mask = loadmat(path)['GTcls'][0]['Segmentation'][0].astype(np.uint8)
        Image.fromarray(mask).save(output / f'{path.stem}.png')
        if index % 2000 == 0:
            print(f'SBD masks: {index:,}/{len(mat_files):,}', flush=True)
    # VOC labels take priority for images annotated by both sources.
    for path in png_files:
        shutil.copyfile(path, output / path.name)
    verify('pascal', destination)


def prepare_coco(images_root, annotations_root, destination):
    import cv2

    if cv2.__version__ != '4.5.5':
        raise RuntimeError(
            f'COCO mask preparation requires OpenCV 4.5.5; found {cv2.__version__}. '
            'Create the data preparation environment from requirements-data.txt.'
        )
    images_root, annotations_root = require_dir(images_root), require_dir(annotations_root)
    for split in ('train2014', 'val2014'):
        images = require_dir(images_root / split)
        (destination / split).symlink_to(images, target_is_directory=True)
        source = annotations_root / f'instances_{split}.json'
        if not source.is_file():
            raise FileNotFoundError(f'COCO instance annotations not found: {source}')
    verify('coco', destination, images_only=True)

    for split in ('train2014', 'val2014'):
        source = annotations_root / f'instances_{split}.json'
        print(f'Loading {source}...', flush=True)
        with source.open() as handle:
            coco = json.load(handle)
        category_ids = sorted(category['id'] for category in coco['categories'])
        if len(category_ids) != 80:
            raise ValueError(f'Expected 80 COCO categories in {source}, found {len(category_ids)}')
        labels = {category_id: index + 1 for index, category_id in enumerate(category_ids)}
        annotations = defaultdict(list)
        for annotation in coco['annotations']:
            if not annotation['iscrowd']:
                annotations[annotation['image_id']].append(annotation)
        output = destination / 'annotations' / split
        output.mkdir(parents=True)
        for index, image in enumerate(coco['images'], 1):
            mask = np.zeros((image['height'], image['width']), dtype=np.uint8)
            # Draw each polygon separately and preserve the annotation order.
            for annotation in annotations[image['id']]:
                label = labels[annotation['category_id']]
                for polygon in annotation['segmentation']:
                    points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
                    cv2.fillPoly(mask, [points], int(label))
            Image.fromarray(mask).save(output / (Path(image['file_name']).stem + '.png'))
            if index % 10000 == 0:
                print(f'{split} masks: {index:,}/{len(coco["images"]):,}', flush=True)
        print(f'{split}: wrote {len(coco["images"]):,} class-index masks', flush=True)
        del coco, annotations
    verify('coco', destination)


def build(dataset, output_root, prepare):
    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / ('VOC2012' if dataset == 'pascal' else 'COCO2014')
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'{target} already exists; choose an empty output directory')
    with tempfile.TemporaryDirectory(prefix=f'.{dataset}-prepare-', dir=output_root) as temp:
        staging = Path(temp) / target.name
        staging.mkdir()
        prepare(staging)
        staging.rename(target)
    print(f'Prepared {dataset}: {target}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pascal = sub.add_parser('pascal', help='combine VOC 2012 and SBD annotations')
    pascal.add_argument('--voc-root', type=Path, required=True, help='extracted VOCdevkit/VOC2012')
    pascal.add_argument('--sbd-root', type=Path, required=True, help='extracted benchmark_RELEASE/dataset')
    coco = sub.add_parser('coco', help='rasterize COCO 2014 instance annotations')
    coco.add_argument('--images-root', type=Path, required=True, help='directory containing train2014 and val2014')
    coco.add_argument('--annotations-root', type=Path, required=True, help='directory containing instances_*2014.json')
    check = sub.add_parser('check', help='check the files required by the four folds')
    check.add_argument('--dataset', choices=('pascal', 'coco', 'all'), default='all')
    for command in (pascal, coco, check):
        command.add_argument('--output-root', type=Path, default=Path('Datasets_HSN'), help='dataset root')
    args = parser.parse_args()
    try:
        if args.command == 'pascal':
            build('pascal', args.output_root, lambda out: prepare_pascal(args.voc_root, args.sbd_root, out))
        elif args.command == 'coco':
            build('coco', args.output_root, lambda out: prepare_coco(args.images_root, args.annotations_root, out))
        else:
            if args.dataset in ('pascal', 'all'):
                verify('pascal', args.output_root / 'VOC2012')
            if args.dataset in ('coco', 'all'):
                verify('coco', args.output_root / 'COCO2014')
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
