import cv2
import numpy as np
import os
from torch.utils.data import Dataset

class makeDataset(Dataset):
    def __init__(self, data_path, data_list, img_format: str = "RGB", suffix=None):
        self.data_path = data_path
        self.data_list = data_list
        self.flipOrNot = img_format == "RGB"
        self.suffix = suffix

    def __getitem__(self, i):
        img_name = self.data_list[i]
        if self.suffix is not None:
            name, ext = os.path.splitext(img_name)
            img_name = name + self.suffix
        pre_path = os.path.join(self.data_path, 'T1', img_name)
        post_path = os.path.join(self.data_path, 'T2', img_name)
        label_path = os.path.join(self.data_path, 'GT', self.data_list[i])

        pre_img = cv2.imread(pre_path)
        post_img = cv2.imread(post_path)
        label = cv2.imread(label_path, 0)
        if not all(img is not None for img in (pre_img, post_img, label)):
            raise FileNotFoundError(f"The target file '{img_name}' failed to load")
        if self.flipOrNot:
            cv2.cvtColor(pre_img, cv2.COLOR_BGR2RGB, pre_img)
            cv2.cvtColor(post_img, cv2.COLOR_BGR2RGB, post_img)
        data_idx = self.data_list[i]
        return pre_img, post_img, label / 255, data_idx

    def __len__(self):
        return len(self.data_list)

class makeDatasetv2(Dataset):
    def __init__(self, data_path, data_list, target_color, img_format: str = "RGB"):
        self.data_path = data_path
        self.data_list = data_list
        self.flipOrNot = img_format == "RGB"
        self.color = np.array(target_color, dtype=np.uint8)

    def __getitem__(self, i):
        pre_path = os.path.join(self.data_path, 'T1', self.data_list[i])
        post_path = os.path.join(self.data_path, 'T2', self.data_list[i])
        label1_path = os.path.join(self.data_path, 'GT1', self.data_list[i])
        label2_path = os.path.join(self.data_path, 'GT2', self.data_list[i])

        pre_img = cv2.imread(pre_path)
        post_img = cv2.imread(post_path)
        if self.flipOrNot:
            cv2.cvtColor(pre_img, cv2.COLOR_BGR2RGB, pre_img)
            cv2.cvtColor(post_img, cv2.COLOR_BGR2RGB, post_img)

        label1 = cv2.imread(label1_path)
        label1_mask = np.all(label1 == self.color, axis=-1)
        label2 = cv2.imread(label2_path)
        label2_mask = np.all(label2 == self.color, axis=-1)
        label = np.logical_or(label1_mask, label2_mask)

        data_idx = self.data_list[i]
        return pre_img, post_img, label, data_idx

    def __len__(self):
        return len(self.data_list)