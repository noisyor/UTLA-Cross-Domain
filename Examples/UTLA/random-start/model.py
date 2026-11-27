import torch
from torch import nn
class_num=256
class UTLA_Net(nn.Module):

    def __init__(self, num_classes=class_num):
        super(UTLA_Net, self).__init__()
        self.features_1 = nn.Sequential(nn.Conv1d(1, 8, kernel_size=1), nn.SELU(), nn.BatchNorm1d(8), nn.AvgPool1d(kernel_size=2, stride=2))
        self.features_2 = nn.Sequential(nn.Conv1d(8, 16, kernel_size=9), nn.SELU(), nn.BatchNorm1d(16), nn.AvgPool1d(kernel_size=9, stride=9))
        self.features_3 = nn.Sequential(nn.Conv1d(16, 32, kernel_size=2), nn.SELU(), nn.BatchNorm1d(32), nn.AvgPool1d(kernel_size=3, stride=3))
        self.features_4 = nn.Sequential(nn.Conv1d(32, 64, kernel_size=2), nn.SELU(), nn.BatchNorm1d(64), nn.AvgPool1d(kernel_size=2, stride=2), nn.Flatten())
        self.classifier_1 = nn.Sequential(nn.Linear(192, 2), nn.SELU())
        self.final_classifier = nn.Sequential(nn.Linear(2, num_classes))

    def forward(self, target):
        if target.shape[2] == 1500:
            target = target[:, :, 450:450 + 500]
        target = self.features_1(target)
        target_0 = self.features_2(target)
        target_1 = self.features_3(target_0)
        target_2 = self.features_4(target_1)
        target_2 = target_2.view(target_2.size(0), -1)
        target_3 = self.classifier_1(target_2)
        result = self.final_classifier(target_3)
        return (result, target_2, target_1.view(target_1.size(0), -1), target_0.view(target_0.size(0), -1))
