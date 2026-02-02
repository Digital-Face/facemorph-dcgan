# 生成 Helen 语义分割结果图的工具函数
import os
import cv2 as cv
import numpy as np
from PIL import Image


# 根据输入范围裁剪图像
def cropImage(inputPIL, box, outputsize):
    rect_on_big = inputPIL.crop(box)
    result_image = rect_on_big.resize(outputsize)
    return result_image


def main(is_train: bool):
    root_path = '../data/helen'
    train_test_path = "train" if is_train else "test"
    # 根据annotation分割脸部
    train_annotations = os.listdir(os.path.join(root_path, train_test_path, "annotation"))
    # 截取边缘填充
    padding = 100
    # 缩放大小
    outputsize = (512, 512)

    for _, train_annotation in enumerate(train_annotations, 0):
        with open(os.path.join(root_path, train_test_path, "annotation/", train_annotation), 'r') as file:
            i = 0
            name = ''
            dotx = []
            doty = []
            size = (0.0, 0.0)
            for line in file:
                # 处理每行内容
                if i == 0:
                    name = line.rstrip('\n')
                    image = Image.open(os.path.join(root_path, train_test_path, "imgs/", name + '.jpg'))
                    image = image.convert('RGB')
                    size = image.size
                else:
                    x = float(line.split(',')[0])
                    y = float(line.split(',')[1])
                    dotx.append(x)
                    doty.append(y)
                i = i + 1

        print(name)

        if os.path.exists(os.path.join('../data/helencrop/', train_test_path, 'imgs', name + '.jpg')):
            print('jump')
            # 删掉使用过的annoations
            # os.remove(os.path.join(root_path, train_test_path, "annotation/", train_annotation))
            continue

        # 裁剪框的四角
        max_x = min(float(size[0]), max(dotx) + padding)
        min_x = max(0.0, min(dotx) - padding)
        max_y = min(float(size[1]), max(doty) + padding)
        min_y = max(0.0, min(doty) - padding)

        # 裁切彩图
        img = Image.open(os.path.join(root_path, train_test_path, "imgs/", name + '.jpg'))
        crop_box = (int(min_x), int(min_y), int(max_x), int(max_y))
        img_crop = cropImage(img, crop_box, outputsize)

        img_crop.save(os.path.join('../data/helencrop/', train_test_path, 'imgs', name + '.jpg'))

        # 裁切语义分割图
        label_lists = os.listdir(os.path.join(root_path, train_test_path, "labels", name))
        label_dir = os.path.join('../data/helencrop/', train_test_path, "labels", name)
        if not os.path.exists(label_dir):
            os.mkdir(label_dir)
        for label_list in label_lists:
            # 将所有图像裁切并保存
            label = Image.open(os.path.join(root_path, train_test_path, "labels", name, label_list))
            label_crop = cropImage(label, crop_box, outputsize)
            label_crop.save(os.path.join('../data/helencrop/', train_test_path, "labels", name, label_list))

        # 删掉使用过的annoations
        # os.remove(os.path.join(root_path, train_test_path, "annotation/", train_annotation))


if __name__ == "__main__":
    # 先处理训练集
    main(True)
    # 再处理测试集
    main(False)