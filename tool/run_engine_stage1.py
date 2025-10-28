import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms

from tool.utils import calculate_metrics
from tqdm import tqdm

#
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
# import os
# os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import torch.nn.functional as F


def load_names(path, file_path):
    f = open(file_path, "r")
    data = f.read().split("\n")[:-1]
    #images = [os.path.join(path, "images", name) + ".jpg" for name in data]
    #masks = [os.path.join(path, "masks", name) + ".jpg" for name in data]
    images = [os.path.join(path, "images", name) + ".png" for name in data]
    masks = [os.path.join(path, "masks", name) + ".png" for name in data]
    return images, masks


def load_data(path, val_name=None):
    train_names_path = f"{path}/train.txt"
    # valid_names_path = f"{path}/val.txt"
    if val_name is None:
        valid_names_path = f"{path}/val.txt"
    else:
        valid_names_path = f"{path}/val_{val_name}.txt"

    train_x, train_y = load_names(path, train_names_path)
    valid_x, valid_y = load_names(path, valid_names_path)  # 读取图像和掩码的路径

    return (train_x, train_y), (valid_x, valid_y)


class DATASET(Dataset):
    def __init__(self, images_path, masks_path, size, transform=None):
        super().__init__()

        self.images_path = images_path
        self.masks_path = masks_path
        self.transform = transform
        self.n_samples = len(images_path)
        self.size = size

        # 检查文件是否存在
        self.valid_indices = []
        for idx in range(self.n_samples):
            if os.path.exists(self.images_path[idx]) and os.path.exists(self.masks_path[idx]):
                self.valid_indices.append(idx)
            else:
                print(f"Skipping invalid file: {self.images_path[idx]} or {self.masks_path[idx]}")

    def __getitem__(self, index):
        index = self.valid_indices[index]

        image_path = self.images_path[index]
        mask_path = self.masks_path[index]

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"Failed to load image or mask: {image_path}, {mask_path}")
            raise ValueError(f"Failed to load image or mask: {image_path}, {mask_path}")

        """ Resize Image & Mask """
        image = cv2.resize(image, self.size)
        mask = cv2.resize(mask, self.size)

        """ Applying Data Augmentation """
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        """ Image """
        image = np.transpose(image, (2, 0, 1))
        image = image / 255.0

        """ Mask """
        mask = np.expand_dims(mask, axis=0)
        mask = mask / 255.0

        """ Background """
        background = 255 - mask
        background = np.expand_dims(background, axis=0)
        background = background / 255.0

        return image, (mask, background)

    def __len__(self):
        return len(self.valid_indices)


class BinaryConsistencyLoss(nn.Module):
    def __init__(self):
        super(BinaryConsistencyLoss, self).__init__()

    def forward(self, mask1, mask2):

        mask1_binary = (mask1 > 0.5).float()
        mask2_binary = (mask2 > 0.5).float()

        loss1 = F.binary_cross_entropy(mask1, mask2_binary, reduction='mean')
        loss2 = F.binary_cross_entropy(mask2, mask1_binary, reduction='mean')

        loss = loss1 + loss2

        return loss


def train(model, loader, optimizer, loss_fn, device, consistency_loss_fn=BinaryConsistencyLoss()):
    model.train()

    epoch_loss = 0.0
    epoch_jac = 0.0
    epoch_f1 = 0.0
    epoch_recall = 0.0
    epoch_precision = 0.0

    augmentations = transforms.Compose([
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomGrayscale(p=0.5),
        transforms.GaussianBlur(kernel_size=(1, 7), sigma=(0.1, 3))
    ])

    for i, ((x), (y1, y2)) in enumerate(tqdm(loader, desc="Training", total=len(loader))):
        x = x.to(device, dtype=torch.float32)
        y1 = y1.to(device, dtype=torch.float32)
        y2 = y2.to(device, dtype=torch.float32)

        optimizer.zero_grad()

        # 前向传播
        outputs = model(x)
        mask_pred = outputs[0]  # 主预测结果
        aux_mask_small = outputs[4]  # 辅助头预测结果
        aux_mask_middle = outputs[5]
        aux_mask_large = outputs[6]

        # 计算主损失
        loss_mask = loss_fn(mask_pred, y1)

        # 计算辅助损失
        loss_aux_small = loss_fn(aux_mask_small, y1)
        loss_aux_middle = loss_fn(aux_mask_middle, y1)
        loss_aux_large = loss_fn(aux_mask_large, y1)

        # 总损失
        loss = loss_mask + 0.5 * (loss_aux_small + loss_aux_middle + loss_aux_large)

        # 反向传播和优化
        loss.backward()
        optimizer.step()

        # 累加损失和指标
        epoch_loss += loss.item()

        """ Calculate the metrics """
        batch_jac = []
        batch_f1 = []
        batch_recall = []
        batch_precision = []

        for yt, yp in zip(y1, mask_pred):
            score = calculate_metrics(yt, yp)
            batch_jac.append(score[0])
            batch_f1.append(score[1])
            batch_recall.append(score[2])
            batch_precision.append(score[3])

        epoch_jac += np.mean(batch_jac)
        epoch_f1 += np.mean(batch_f1)
        epoch_recall += np.mean(batch_recall)
        epoch_precision += np.mean(batch_precision)

    # 计算平均损失和指标
    epoch_loss = epoch_loss / len(loader)
    epoch_jac = epoch_jac / len(loader)
    epoch_f1 = epoch_f1 / len(loader)
    epoch_recall = epoch_recall / len(loader)
    epoch_precision = epoch_precision / len(loader)

    return epoch_loss, [epoch_jac, epoch_f1, epoch_recall, epoch_precision]


def evaluate(model, loader, loss_fn, device):
    model.eval()

    epoch_loss = 0.0
    epoch_jac = 0.0
    epoch_f1 = 0.0
    epoch_recall = 0.0
    epoch_precision = 0.0

    with torch.no_grad():
        for i, ((x), (y1, y2)) in enumerate(tqdm(loader, desc="Evaluation", total=len(loader))):
            x = x.to(device, dtype=torch.float32)
            y1 = y1.to(device, dtype=torch.float32)
            y2 = y2.to(device, dtype=torch.float32)

            # 前向传播
            outputs = model(x)
            mask_pred = outputs[0]  # 主预测结果
            aux_mask_small = outputs[4]  # 辅助头预测结果
            aux_mask_middle = outputs[5]
            aux_mask_large = outputs[6]

            # 计算主损失
            loss_mask = loss_fn(mask_pred, y1)

            # 计算辅助损失
            loss_aux_small = loss_fn(aux_mask_small, y1)
            loss_aux_middle = loss_fn(aux_mask_middle, y1)
            loss_aux_large = loss_fn(aux_mask_large, y1)

            # 总损失
            loss = loss_mask + 0.5 * (loss_aux_small + loss_aux_middle + loss_aux_large)

            # 累加损失
            epoch_loss += loss.item()

            """ Calculate the metrics """
            batch_jac = []
            batch_f1 = []
            batch_recall = []
            batch_precision = []

            for yt, yp in zip(y1, mask_pred):
                score = calculate_metrics(yt, yp)
                batch_jac.append(score[0])
                batch_f1.append(score[1])
                batch_recall.append(score[2])
                batch_precision.append(score[3])

            epoch_jac += np.mean(batch_jac)
            epoch_f1 += np.mean(batch_f1)
            epoch_recall += np.mean(batch_recall)
            epoch_precision += np.mean(batch_precision)

    # 计算平均损失和指标
    epoch_loss = epoch_loss / len(loader)
    epoch_jac = epoch_jac / len(loader)
    epoch_f1 = epoch_f1 / len(loader)
    epoch_recall = epoch_recall / len(loader)
    epoch_precision = epoch_precision / len(loader)

    return epoch_loss, [epoch_jac, epoch_f1, epoch_recall, epoch_precision]
