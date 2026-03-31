import torch
import torch.nn as nn
import torchvision.models as models

class VenationNetFX(nn.Module):
    def __init__(self, num_classes):
        super(VenationNetFX, self).__init__()

        self.base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        self.base.fc = nn.Identity()

        # Shape feature branch
        self.shape_fc = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 64)
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(512 + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, image, shape_features):
        img_features = self.base(image)
        shape_out = self.shape_fc(shape_features)

        combined = torch.cat((img_features, shape_out), dim=1)
        output = self.fusion(combined)

        return output
