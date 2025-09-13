import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset
from utils import cvtColor, preprocess_input
import pdb


class DeeplabDataset(Dataset):
    def __init__(self, annotation_lines, input_shape, num_classes, train, dataset_path):
        super(DeeplabDataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length = len(annotation_lines)
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.train = train
        self.dataset_path = dataset_path
        self.den = input_shape[0]*input_shape[1]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        annotation_line = self.annotation_lines[index]
        name = annotation_line.split()[0]

        # -------------------------------#
        #   从文件中读取图像
        # -------------------------------#
        jpg = Image.open(os.path.join(os.path.join(self.dataset_path, "VOC2012/JPEGImages"), name + ".png"))
        dsm = Image.open(os.path.join(os.path.join(self.dataset_path, "VOC2012/nDSMImages"), name + ".png"))
        png = Image.open(os.path.join(os.path.join(self.dataset_path, "VOC2012/SegmentationClassGrey"), name + ".png"))
        # edge = Image.open(os.path.join(os.path.join(self.dataset_path, "VOC2012/edge_label"), name + ".png"))
        # -------------------------------#
        #   数据增强
        # -------------------------------#

        # jpg, dsm, png, edge = self.get_random_data(jpg, dsm, png, edge, self.input_shape, random=self.train)
        jpg, dsm, png = self.get_random_data(jpg, dsm, png, self.input_shape, random=self.train)
        jpg = np.transpose(preprocess_input(np.array(jpg, np.float64)), [2, 0, 1])
        """np.transpose:更改图片的维度，参考：https://blog.csdn.net/l8947943/article/details/105704696/"""
        png = np.array(png)
        # edge = np.array(edge)
        dsm = np.expand_dims(np.array(dsm, np.float32), 0)
        # breakpoint()

        png[png >= self.num_classes] = self.num_classes
        # -------------------------------------------------------#
        #   转化成one_hot的形式
        #   在这里需要+1是因为voc数据集有些标签具有白边部分
        #   我们需要将白边部分进行忽略，+1的目的是方便忽略。
        # -------------------------------------------------------#
        seg_labels = np.eye(self.num_classes + 1)[png.reshape([-1])]
        """np.eye:，除了生成对角阵外，还可以将一个label数组，大小为(1,m)或者(m,1)的数组，转化成one-hot数组"""
        seg_labels = seg_labels.reshape((int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1))
        # return jpg, dsm, png, edge, seg_labels
        return jpg, dsm, png, seg_labels

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, dsm, label, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.3, random=True):
        image = cvtColor(image)
        """对图像进行色彩空间上的转换"""
        dsm = Image.fromarray(np.array(dsm))
        label = Image.fromarray(np.array(label))
        # edge = Image.fromarray(np.array(edge))
        """将数组转换为图像"""
        # ------------------------------#
        #   获得图像的高宽与目标高宽
        # ------------------------------#
        iw, ih = image.size
        h, w = input_shape

        if not random:
            """为了防止失帧，不进行简单的resize，先放大图片，进行三次样条插值，创建一个300*300的灰度图，把
            放大后的图片粘贴到灰度图上，相当于在边缘加上灰条"""
            iw, ih = image.size
            scale = min(w / iw, h / ih)
            nw = int(iw * scale)
            nh = int(ih * scale)

            image = image.resize((nw, nh), Image.BICUBIC)  # 三次样条插值
            new_image = Image.new('RGB', [w, h], (128, 128, 128))
            new_image.paste(image, ((w - nw) // 2, (h - nh) // 2))
            """paste函数的作用为将一张图片覆盖到另一张图片的指定位置去"""
            label = label.resize((nw, nh), Image.NEAREST)
            # edge = edge.resize((nw, nh), Image.NEAREST)
            dsm = dsm.resize((nw, nh), Image.BICUBIC)

            new_dsm = Image.new('L', [w, h], (0))
            new_dsm.paste(dsm, ((w - nw) // 2, (h - nh) // 2))
            
            new_label = Image.new('L', [w, h], (0))
            new_label.paste(label, ((w - nw) // 2, (h - nh) // 2))
            
            # new_edge = Image.new('L', [w, h], (0))
            # new_edge.paste(edge, ((w - nw) // 2, (h - nh) // 2))
            # return new_image, new_dsm, new_label, new_edge
            return new_image, new_dsm, new_label

        # ------------------------------------------#
        #   对图像进行缩放并且进行长和宽的扭曲
        # ------------------------------------------#
        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(0.25, 2)
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)
        image = image.resize((nw, nh), Image.BICUBIC)
        label = label.resize((nw, nh), Image.NEAREST)
        # edge = edge.resize((nw, nh), Image.NEAREST)
        dsm = dsm.resize((nw, nh), Image.BICUBIC)

        # ------------------------------------------#
        #   翻转图像
        # ------------------------------------------#
        flip = self.rand() < .5
        if flip:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            label = label.transpose(Image.FLIP_LEFT_RIGHT)
            # edge = label.transpose(Image.FLIP_LEFT_RIGHT)
            dsm = dsm.transpose(Image.FLIP_LEFT_RIGHT)

        # ------------------------------------------#
        #   将图像多余的部分加上灰条
        # ------------------------------------------#
        dx = int(self.rand(0, w - nw))
        dy = int(self.rand(0, h - nh))
        new_image = Image.new('RGB', (w, h), (128, 128, 128))
        new_label = Image.new('L', (w, h), (0))
        # new_edge = Image.new('L', (w, h), (0))
        new_dsm = Image.new('L', (w, h), (0))
        new_image.paste(image, (dx, dy))
        new_label.paste(label, (dx, dy))
        # new_edge.paste(edge, (dx, dy))
        new_dsm.paste(dsm, (dx, dy))
        image = new_image
        label = new_label
        # edge = new_edge
        dsm = new_dsm

        image_data = np.array(image, np.uint8)
        dsm = np.array(dsm, np.uint8)

        # ------------------------------------------#
        #   高斯模糊
        # ------------------------------------------#
        blur = self.rand() < 0.25
        if blur:
            image_data = cv2.GaussianBlur(image_data, (5, 5), 0)

        # ------------------------------------------#
        #   旋转
        # ------------------------------------------#
        rotate = self.rand() < 0.25
        if rotate:
            center = (w // 2, h // 2)
            rotation = np.random.randint(-10, 11)
            M = cv2.getRotationMatrix2D(center, -rotation, scale=1)
            image_data = cv2.warpAffine(image_data, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128))
            label = cv2.warpAffine(np.array(label, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0))
            # edge = cv2.warpAffine(np.array(edge, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=(0))
            dsm = cv2.warpAffine(dsm, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(0))

        # ---------------------------------#
        #   对图像进行色域变换
        #   计算色域变换的参数
        # ---------------------------------#
        r = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1
        # ---------------------------------#
        #   将图像转到HSV上
        # ---------------------------------#
        hue, sat, val = cv2.split(cv2.cvtColor(image_data, cv2.COLOR_RGB2HSV))
        dtype = image_data.dtype
        # ---------------------------------#
        #   应用变换
        # ---------------------------------#
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

        image_data = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        image_data = cv2.cvtColor(image_data, cv2.COLOR_HSV2RGB)

        return image_data, dsm, label


# DataLoader中collate_fn使用
def deeplab_dataset_collate(batch):
    images = []
    dsms = []
    pngs = []
    # edges = []
    seg_labels = []
    # for img, dsm, png, edge, labels in batch:
    for img, dsm, png, labels in batch:
        images.append(img)
        dsms.append(dsm)
        pngs.append(png)
        # edges.append(edge)
        seg_labels.append(labels)
    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    dsms = torch.from_numpy(np.array(dsms)).long()
    pngs = torch.from_numpy(np.array(pngs)).long()
    # edges = torch.from_numpy(np.array(edges)).long()
    seg_labels = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)
    return images, dsms, pngs, seg_labels
    # return images, dsms, pngs, edges, seg_labels


if __name__ == "__main__":
    VOCdevkit_path = '../../dataset/vaihingen/VOCdevkit'
    with open(os.path.join(VOCdevkit_path, "VOC2012/ImageSets/Segmentation/train.txt"), "r") as f:
        train_lines = f.readlines()
    with open(os.path.join(VOCdevkit_path, "VOC2012/ImageSets/Segmentation/trainval.txt"), "r") as f:
        val_lines = f.readlines()
    with open(os.path.join(VOCdevkit_path, "VOC2012/ImageSets/Segmentation/train.txt"), "r") as f:
        dsm_lines = f.readlines()
    dsm_dataset = DeeplabDataset(dsm_lines, [256, 256], 6, False, VOCdevkit_path)

    branchs1 = []
    for _ in dsm_dataset:
        branchs1.append(_[3])
    print(branchs1)
