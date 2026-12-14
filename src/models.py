import torch
import torch.nn as nn


class FERCNN(nn.Module):
    def __init__(self, num_classes=7, filters=(32, 64, 128),
                 use_bn=False, dropout=0.0, fc_units=256):
        super().__init__()

        # conv blocks
        layers, in_ch = [], 1
        for out_ch in filters:
            layers.append(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
            )
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        with torch.no_grad():
            flat = self.features(torch.zeros(1, 1, 48, 48)).numel()

        # classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, fc_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = FERCNN()
    output = model(torch.randn(2, 1, 48, 48))
    print(output.shape)
    print(sum(p.numel() for p in model.parameters()), "params")

    bn_variant = FERCNN(use_bn=True, dropout=0.3)
    print(bn_variant(torch.randn(1, 1, 48, 48)).shape)
