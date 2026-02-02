# 定义加载Helen分割数据的数据集类
from torch.utils.data import Dataset
import os
from PIL import Image
import torchvision
import numpy as np
import torch
import math


class FaceSegmentationDataReader(Dataset):
    # 构造函数，用于初始化一些成员变量，方便后续获取训练数据
    # 并且需要通过resize做内存对齐，否则容易OOM
    def __init__(self, root_dir: str, is_train: bool, resize: int):
        self.root_dir = root_dir
        self.is_train = is_train
        self.data_path = os.path.join(self.root_dir, "train_transform" if self.is_train else "test_transform")

        # 所有图像信息
        self.labels_paths = os.listdir(os.path.join(self.data_path, "labels"))
        self.img_paths = os.listdir(os.path.join(self.data_path, "imgs"))

        self.resize = resize

        self.img_transform = torchvision.transforms.Compose([
                                                    torchvision.transforms.Resize((self.resize, self.resize)),
                                                    torchvision.transforms.ToTensor()
                                                ])

        self.label_transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((math.ceil(self.resize / 8) + 2, math.ceil(self.resize / 8) + 2)),
            torchvision.transforms.ToTensor()
        ])

        # 检查输入与图像是否匹配，并抛出异常
        if len(self.labels_paths) != len(self.img_paths):
            raise Exception("输入{}数据 : {}与图像数量 : {}不匹配！请检查数据内容！".format(self.root_dir, len(self.labels_paths), len(self.img_paths)))

    # 获取数据内容以及标签的方法，其中item为输入的索引，此方法重写了操作符 []
    def __getitem__(self, item):
        # 需要把输入的数据内容转化为Tensor
        img = Image.open(os.path.join(self.data_path, "imgs", self.img_paths[item]))
        img = img.convert('RGB')

        img = self.img_transform(img)

        labels = os.listdir(os.path.join(self.data_path, "labels", self.labels_paths[item]))

        # 以灰度模型读取分类图
        label_stack = []

        # 将所有分类图像进行叠加
        for i in labels:
            label = os.path.join(self.data_path, "labels", self.labels_paths[item], i)
            image = Image.open(label).convert('L')
            image = self.label_transform(image)
            label_stack.append(image)

        label_resize = torch.squeeze(torch.stack(label_stack, dim=0), dim=1)

        return label_resize, img

    # 获取数据长度，即数据的数量
    def __len__(self):
        return len(self.img_paths)


# 测试函数
def main():
    root_dir = "../data/helen"
    dataset = FaceSegmentationDataReader(root_dir, True, 512)
    label, img = dataset[20]
    print(img.size())
    print(label.size())


# 测试是否能成功加载数据
if __name__ == "__main__":
    main()
