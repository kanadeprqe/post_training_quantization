import torch.utils.data as data
import os
import json
from PIL import Image

__all__ = ['VWWDataset']


class VWWDataset(data.Dataset):
    def __init__(self, dataset_dir='D://code//data//coco2014', anno_dir='D://code//data//vww',
                 split='train', transform=None):
        assert split in ['train', 'val', 'minival']
        if anno_dir is None:  # since now we cannot modify /dataset path, we store the labels in home.
            anno_dir = dataset_dir
        self.dataset_dir = dataset_dir
        self.anno_dir = anno_dir
        self.split = split

        anno_path = os.path.join(anno_dir, 'instances_{}.json'.format(split))
        with open(anno_path) as f:
            labels = json.load(f)  # keys: 'images', 'annotations', 'categories'

        file_names = [l['file_name'] for l in labels['images']]

        self.data_pairs = []

        img_id_to_label = {}

        for img in labels['images']:
            img_id_to_label[img['id']] = 0

        for ann in labels['annotations']:
            if ann['category_id'] == 1:  # person
                img_id_to_label[ann['image_id']] = 1

        for img in labels['images']:
            file_name = img['file_name']
            label = img_id_to_label[img['id']]
            self.data_pairs.append((file_name, label))

        self.transform = transform

    def __getitem__(self, index):
        f_name, label = self.data_pairs[index]

        if self.split in ['minival', 'val']:
            img_subdir = 'val2014'
        elif self.split == 'train':
            img_subdir = 'train2014'
        else:
            img_subdir = f'{self.split}2014'

        img_path = f"{self.dataset_dir}/{img_subdir}/{f_name}"

        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.data_pairs)
