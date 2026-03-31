import os
import numpy as np
import torch
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from backend.model import VenationNetFX
from backend.shape_features import extract_shape_features

# ---------------------------------------------------
# DEVICE
# ---------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", DEVICE)

# ---------------------------------------------------
# TRANSFORMS
# ---------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor()
])

# ---------------------------------------------------
# CUSTOM DATASET (IMPORTANT FIX)
# ---------------------------------------------------
class LeafDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.dataset = datasets.ImageFolder(root_dir)
        self.samples = self.dataset.samples
        self.classes = self.dataset.classes
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        # Load image
        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Extract shape features correctly
        features = extract_shape_features(path)

        # Normalize shape features
        features = features / (np.linalg.norm(features) + 1e-8)

        features = torch.tensor(features, dtype=torch.float32)

        return image, features, label


# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------
dataset = LeafDataset("dataset/train", transform=transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

print("Classes:", dataset.classes)
print("Total Images:", len(dataset))

# ---------------------------------------------------
# MODEL
# ---------------------------------------------------
model = VenationNetFX(num_classes=len(dataset.classes))
model.to(DEVICE)

criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# ---------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------
EPOCHS = 20

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, shape_tensor, labels in loader:

        images = images.to(DEVICE)
        shape_tensor = shape_tensor.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images, shape_tensor)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}]  Loss: {total_loss:.4f}")

# ---------------------------------------------------
# SAVE MODEL + CLASS INFO
# ---------------------------------------------------
os.makedirs("backend/trained_model", exist_ok=True)

torch.save({
    "model_state": model.state_dict(),
    "classes": dataset.classes
}, "backend/trained_model/venationnet_fx.pth")

print("Training Completed Successfully ✅")
