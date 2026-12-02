
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
import numpy as np

from torchvision import transforms
from PIL import Image
from pathlib import Path

from gradcam import GradCAM


# ==========================================
# 1. CNN ARCHITECTURE
# ==========================================

class SteelDefectCNN(nn.Module):

    def __init__(self, num_classes=6):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)

        x = self.avgpool(x)

        return self.classifier(x)


# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = Path("steel_defect_cnn.pth")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Model checkpoint not found!")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = SteelDefectCNN(
    num_classes=checkpoint["num_classes"]
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model loaded successfully!")


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([

    transforms.Resize((200, 200)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[checkpoint["mean"]],
        std=[checkpoint["std"]]
    )

])


# ==========================================
# 5. LOAD INPUT IMAGE
# ==========================================

IMAGE_PATH = r"test_images/Sc_49.bmp"

image = Image.open(IMAGE_PATH).convert("L")

input_tensor = transform(image)

# Add batch dimension
input_tensor = input_tensor.unsqueeze(0).to(device)

print("Input tensor shape:", input_tensor.shape)


# ==========================================
# 6. NORMAL CNN PREDICTION
# ==========================================

with torch.no_grad():

    outputs = model(input_tensor)

    probabilities = F.softmax(outputs, dim=1)

    confidence, predicted = torch.max(
        probabilities, dim=1
    )

predicted_class = predicted.item()

print("\n" + "=" * 45)
print("INDUSTRIAL DEFECT DETECTION")
print("=" * 45)

print("Predicted class:", class_names[predicted_class])

print(f"Confidence: {confidence.item() * 100:.2f}%")

print("\nClass probabilities:")

for i, name in enumerate(class_names):

    print(
        f"{name:20s}: "
        f"{probabilities[0][i].item() * 100:.2f}%"
    )


# ==========================================
# 7. INITIALIZE GRAD-CAM
# ==========================================

target_layer = model.conv_block3[0]

gradcam = GradCAM(
    model,
    target_layer
)

print("\nGrad-CAM initialized successfully!")


# ==========================================
# 8. GENERATE HEATMAP
# ==========================================

# Grad-CAM needs gradients, so do not use torch.no_grad()
heatmap, cam_class = gradcam.generate_heatmap(
    input_tensor,
    target_class=predicted_class
)

print("Grad-CAM generated successfully!")

print("Explained class:", class_names[cam_class])


# ==========================================
# 9. CREATE HEATMAP OVERLAY
# ==========================================

original_image = np.array(
    image.resize((200, 200))
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

# Original image
axes[0].imshow(
    original_image,
    cmap="gray"
)

axes[0].set_title("Original Image")


# Grad-CAM heatmap
axes[1].imshow(
    heatmap,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[1].set_title("Grad-CAM Heatmap")


# Overlay
axes[2].imshow(
    original_image,
    cmap="gray"
)

axes[2].imshow(
    heatmap,
    cmap="jet",
    alpha=0.4,
    vmin=0,
    vmax=1
)

axes[2].set_title("Grad-CAM Overlay")


for ax in axes:
    ax.axis("off")


plt.suptitle(
    f"Predicted: {class_names[predicted_class]} "
    f"({confidence.item() * 100:.2f}%)",
    fontsize=14
)

plt.tight_layout()

plt.show()


# ==========================================
# 10. CLEANUP
# ==========================================

gradcam.remove_hooks()

print("\nGrad-CAM completed successfully!")
