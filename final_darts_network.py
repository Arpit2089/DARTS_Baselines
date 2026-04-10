import torch
import torch.nn as nn

class StdConv(nn.Module):
    def __init__(self, C_in, C_out, kernel_size, padding):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(C_in, C_out, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(C_out),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

def get_operation(op_name, C):
    if op_name == '3x3 Conv': return StdConv(C, C, 3, 1)
    if op_name == '5x5 Conv': return StdConv(C, C, 5, 2)
    if op_name == 'MaxPool':  return nn.MaxPool2d(3, 1, 1)
    if op_name == 'AvgPool':  return nn.AvgPool2d(3, 1, 1)
    if op_name == 'Skip':     return nn.Identity()
    raise ValueError(f"Unknown Op: {op_name}")

class StackedDartsModel(nn.Module):
    def __init__(self, blueprint, num_classes, layers=10, channels=64):
        super().__init__()
        # Initial Stem
        self.stem = StdConv(3, channels, 3, 1)
        
        # Stacking the optimal cell found by DARTS
        body_layers = []
        for _ in range(layers):
            body_layers.append(get_operation(blueprint, channels))
        self.body = nn.Sequential(*body_layers)
        
        # Global Pooling + Classifier
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)