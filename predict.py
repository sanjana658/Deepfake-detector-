from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image
import sys

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Build same model structure
model = resnet18(weights=None)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 2)
)

# Load trained weights
model.load_state_dict(torch.load("models/deepfake_resnet18.pth", map_location=device))
model = model.to(device)
model.eval()

# Same transform as training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load image
image_path = sys.argv[1]
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)
# Prepare target layer (last conv layer)
target_layer = model.features[-1]

cam = GradCAM(model=model, target_layers=[target_layer])

# Convert tensor to numpy image
rgb_img = cv2.imread(image_path)
rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
rgb_img = cv2.resize(rgb_img, (224, 224))
rgb_img = np.float32(rgb_img) / 255

grayscale_cam = cam(input_tensor=image)
grayscale_cam = grayscale_cam[0]

visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

cv2.imwrite("explanation.jpg", cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

print("Explanation heatmap saved as explanation.jpg")
# Predict
with torch.no_grad():
    outputs = model(image)
    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted = torch.max(probabilities, 1)

classes = ["fake", "real"]

print("Prediction:", classes[predicted.item()])
print("Confidence:", round(confidence.item() * 100, 2), "%")