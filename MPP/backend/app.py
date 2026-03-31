from flask import Flask, request, jsonify, render_template
import torch
import torchvision.transforms as transforms
import cv2
import os
import numpy as np
from gradcam import GradCAM

from model import VenationNetFX
from shape_features import extract_shape_features

# ---------------------------------------------------
# FLASK CONFIG
# ---------------------------------------------------
app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", DEVICE)

# ---------------------------------------------------
# LOAD MODEL (CORRECT WAY)
# ---------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(BASE_DIR, "trained_model", "venationnet_fx.pth")
print("Loading model...")


checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

classes = checkpoint["classes"]

model = VenationNetFX(num_classes=len(classes))
model.load_state_dict(checkpoint["model_state"])
model.to(DEVICE)
model.eval()

print("Model loaded successfully")
print("Classes:", classes)
# ---------------------------------------------------
# INITIALIZE GRAD-CAM
# ---------------------------------------------------

gradcam = GradCAM(model, model.base.layer4)
# ---------------------------------------------------
# IMAGE TRANSFORM
# ---------------------------------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---------------------------------------------------
# ROUTES
# ---------------------------------------------------
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']
    filepath = "temp.jpg"
    file.save(filepath)

    # Read image
    img = cv2.imread(filepath)
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    # Shape features
    shape_feat = extract_shape_features(filepath)
    shape_feat = shape_feat / (np.linalg.norm(shape_feat) + 1e-8)

    shape_tensor = torch.tensor(shape_feat,
                                dtype=torch.float32).unsqueeze(0).to(DEVICE)

    # Prediction
    with torch.no_grad():
        output = model(img_tensor, shape_tensor)
        probs = torch.softmax(output, dim=1)
        confidence, pred_idx = torch.max(probs, 1)

    # 🔥 Grad-CAM generation
    cam = gradcam.generate(img_tensor, shape_tensor, pred_idx.item())

    # Heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    # Save
    output_path = "../frontend/static/gradcam.jpg"
    cv2.imwrite(output_path, overlay)

    return jsonify({
        "prediction": classes[pred_idx.item()],
        "confidence": float(confidence.item() * 100),
        "gradcam": "/static/gradcam.jpg"
    })

@app.route('/dashboard')
def dashboard():
    return render_template("dashboard.html")
# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
