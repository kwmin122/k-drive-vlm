"""화살표 분류 CNN 구조 (arrow_clf.py 학습, arrow_yolo.py 추론에서 공용)."""
import torch.nn as nn


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 6)))
        s.f = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 6, 1))
    def forward(s, x): return s.f(s.c(x)).squeeze(1)
