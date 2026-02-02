# 定义加载捏脸数据的数据集类
from torch.utils.data import Dataset
import os
from PIL import Image
import torchvision
import numpy as np
import torch


class FaceMorphDataReader(Dataset):
    # 构造函数，用于初始化一些成员变量，方便后续获取训练数据
    def __init__(self, root_dir: str, is_train: bool, transform):
        self.root_dir = root_dir
        self.is_train = is_train
        self.data_path = os.path.join(self.root_dir, "train" if self.is_train else "test")
        self.input_paths = os.listdir(os.path.join(self.data_path, "inputs"))
        self.img_paths = os.listdir(os.path.join(self.data_path, "images"))
        self.transform = transform
        # 检查输入与图像是否匹配，并抛出异常
        if len(self.input_paths) != len(self.img_paths):
            raise Exception("输入{}数据 : {}与图像数量 : {}不匹配！请检查数据内容！".format(self.root_dir, len(self.input_paths), len(self.img_paths)))

    # 获取数据内容以及标签的方法，其中item为输入的索引，此方法重写了操作符 []
    def __getitem__(self, item):
        # 需要把输入的数据内容转化为Tensor
        img = Image.open(os.path.join(self.data_path, "images", self.img_paths[item]))
        img = img.convert('RGB')
        img = self.transform(img)
        facemorph_params_path = self.input_paths[item]
        facemorph_params = torch.from_numpy(np.loadtxt(os.path.join(self.data_path, "inputs", facemorph_params_path),
                                                       delimiter=","))
        facemorph_params = torch.reshape(facemorph_params, (len(facemorph_params), 1, 1)).float()
        return facemorph_params, img

    # 获取数据长度，即数据的数量
    def __len__(self):
        return len(self.input_paths)


# 测试函数
def main():
    root_dir = "../data/engine/male"
    dataset = FaceMorphDataReader(root_dir, False, torchvision.transforms.ToTensor())
    for fp, img in dataset:
        if fp.size()[0] != 301:
            print(fp.size()[0])
        # print(fp.size()[0])
        # print(img.size())


# 测试是否能成功加载数据
if __name__ == "__main__":
    main()
