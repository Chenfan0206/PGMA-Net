"""End-to-end fixtures for the dataset preparation protocol."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.io import savemat

from tools import prepare_datasets as prep


class DatasetPreparationTest(unittest.TestCase):
    def test_pascal_merges_sbd_and_prefers_voc(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            voc, sbd = root / 'voc', root / 'sbd'
            for directory in (voc / 'JPEGImages', voc / 'SegmentationClass', sbd / 'cls'):
                directory.mkdir(parents=True)
            for name in ('shared', 'sbd_only'):
                (voc / 'JPEGImages' / f'{name}.jpg').touch()
                savemat(sbd / 'cls' / f'{name}.mat', {
                    'GTcls': {'Segmentation': np.full((3, 3), 3, dtype=np.uint8)}
                })
            Image.fromarray(np.full((3, 3), 7, dtype=np.uint8)).save(voc / 'SegmentationClass' / 'shared.png')
            output = root / 'output'
            with patch.object(prep, 'image_names', return_value=['shared', 'sbd_only']):
                prep.build('pascal', output, lambda out: prep.prepare_pascal(voc, sbd, out))
                result = output / 'VOC2012'
                self.assertEqual((result / 'JPEGImages').resolve(), (voc / 'JPEGImages').resolve())
                self.assertTrue(np.all(np.asarray(Image.open(result / 'SegmentationClassAug' / 'shared.png')) == 7))
                self.assertTrue(np.all(np.asarray(Image.open(result / 'SegmentationClassAug' / 'sbd_only.png')) == 3))
                prep.verify('pascal', result)
                with self.assertRaises(FileExistsError):
                    prep.build('pascal', output, lambda _: self.fail('existing data must not be replaced'))

    def test_coco_assembles_classes_in_annotation_order(self):
        import cv2
        if cv2.__version__ != '4.5.5':
            self.skipTest('the data preparation environment pins OpenCV 4.5.5')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images, annotations = root / 'images', root / 'annotations'
            annotations.mkdir()
            names = []
            for split in ('train2014', 'val2014'):
                (images / split).mkdir(parents=True)
                name = f'{split}/example.jpg'
                (images / name).touch()
                names.append(name)
                info = {
                    'images': [{'id': 1, 'file_name': 'example.jpg', 'height': 8, 'width': 8}],
                    'categories': [{'id': category} for category in range(1, 81)],
                    'annotations': [
                        {'image_id': 1, 'category_id': 1, 'iscrowd': 0,
                         'segmentation': [[1, 1, 4, 1, 4, 4, 1, 4]]},
                        {'image_id': 1, 'category_id': 2, 'iscrowd': 0,
                         'segmentation': [[3, 3, 6, 3, 6, 6, 3, 6]]},
                        {'image_id': 1, 'category_id': 3, 'iscrowd': 1, 'segmentation': {}},
                    ],
                }
                (annotations / f'instances_{split}.json').write_text(json.dumps(info))
            output = root / 'output'
            with patch.object(prep, 'image_names', return_value=names):
                prep.build('coco', output, lambda out: prep.prepare_coco(images, annotations, out))
                result = output / 'COCO2014'
                for name in names:
                    mask = np.asarray(Image.open(result / 'annotations' / Path(name).with_suffix('.png')))
                    self.assertEqual((mask[0, 0], mask[1, 1], mask[3, 3], mask[6, 6]), (0, 1, 2, 2))
                    self.assertEqual(set(np.unique(mask)), {0, 1, 2})
                prep.verify('coco', result)

    def test_failed_preparation_does_not_leave_a_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            voc, sbd = root / 'voc', root / 'sbd'
            for directory in (voc / 'JPEGImages', voc / 'SegmentationClass', sbd / 'cls'):
                directory.mkdir(parents=True)
            (voc / 'SegmentationClass' / 'missing.png').touch()
            (sbd / 'cls' / 'missing.mat').touch()
            output = root / 'output'
            with patch.object(prep, 'image_names', return_value=['missing']):
                with self.assertRaises(FileNotFoundError):
                    prep.build('pascal', output, lambda out: prep.prepare_pascal(voc, sbd, out))
            self.assertFalse((output / 'VOC2012').exists())
            self.assertEqual(list(output.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
