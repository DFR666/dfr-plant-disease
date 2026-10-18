import torch
import torch.nn as nn

class CenterLoss(nn.Module):
    """
    Center Loss: 为每个类别维护一个可学习的特征中心,
    惩罚样本特征离自己类别中心过远的情况,从而拉近类内距离。
    配合分类损失(CrossEntropy)一起用,可以间接拉大类间距离。
    """
    def __init__(self, num_classes, feat_dim, device):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim).to(device))

    def forward(self, features, labels):
        batch_size = features.size(0)
        centers_batch = self.centers[labels]
        loss = ((features - centers_batch) ** 2).sum(dim=1).mean()
        return loss