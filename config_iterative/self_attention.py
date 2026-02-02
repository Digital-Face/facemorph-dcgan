import torch
import torch.optim as optim
import torch.nn as nn
from torchvision.models import vgg19


# 平滑平均值
class ExponentialMovingAverage:
    def __init__(self, beta=0.9):
        self.beta = beta
        self.value = None

    def update(self, new_value):
        if self.value is None:  # 为空（第一次更新时），则将new_value直接赋值给self.value。
            self.value = new_value
        else:
            self.value = self.beta * self.value + (1 - self.beta) * new_value  # 按beta权重计算新值和当前值的加权和，更新self.value。
        return self.value




# 两个损失的初始权重
class DynamicLossWeighting:
    def __init__(self, initial_alpha=0.01, initial_beta=1.0, sensitivity=0.05, decay_rate=0.99):
        self.alpha = initial_alpha
        self.beta = initial_beta
        self.sensitivity = sensitivity
        self.decay_rate = decay_rate  # 每次更新后稍微衰减权重以平衡调整速度

    def update_weights(self, loss1, loss2):
        ratio = loss1 / (loss2 + 1e-8)
        adjustment_factor = (1 + self.sensitivity * (ratio - 1))
        self.alpha = self.alpha / adjustment_factor
        self.beta = self.beta * adjustment_factor

        # 权重范围限制
        self.alpha = max(0.001, min(self.alpha, 0.05))
        self.beta = max(0.1, min(self.beta, 5.0))

        # 每次更新后，稍微衰减权重，防止过度调整
        self.alpha *= self.decay_rate
        self.beta *= self.decay_rate

    def get_weights(self):
        return self.alpha, self.beta


