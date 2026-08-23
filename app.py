import gradio as gr
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image

class DeepGuardLite(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.features = base.features
        self.pool = base.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

device = "cuda" if torch.cuda.is_available() else "cpu"
model = DeepGuardLite().to(device)
model.load_state_dict(torch.load("deepguard_lite_c40.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

def predict(img):
    img = Image.fromarray(img).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = torch.sigmoid(model(x)).item()
    label = "FAKE (Deepfake)" if out > 0.5 else "REAL"
    return f"{label} - Confidence: {out*100:.1f}%"

gr.Interface(fn=predict, inputs=gr.Image(), outputs=gr.Textbox(label="Result"), title="DeepGuard Lite - c40 Blurry Detector").launch(server_name="0.0.0.0", server_port=7860)
