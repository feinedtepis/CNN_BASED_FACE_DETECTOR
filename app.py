from pathlib import Path

import gradio as gr
import torch
from PIL import Image
from torchvision import transforms

from efficientnet_analyzer import predict_efficientnet
from hf_analyzer import predict_hf
from models import CustomCNN, build_resnet18


CHECKPOINTS = {
    "Custom CNN": Path("outputs/custom_cnn.pt"),
    "ResNet18": Path("outputs/resnet18.pt"),
}
EXAMPLES = [
    ["examples/known_fake.png", "Custom CNN"],
    ["examples/known_real.png", "Custom CNN"],
    ["examples/known_fake.png", "ResNet18"],
    ["examples/known_real.png", "ResNet18"],
    ["examples/known_fake.png", "Hugging Face ViT"],
    ["examples/known_real.png", "Hugging Face ViT"],
    ["examples/known_fake.png", "Pretrained EfficientNet-B0 CNN"],
    ["examples/known_real.png", "Pretrained EfficientNet-B0 CNN"],
]


def load_local_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            "No trained checkpoint found. Run: python train.py --epochs 3 --max-samples 520"
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["type"] == "resnet18":
        model = build_resnet18()
    else:
        model = CustomCNN(stride=config["stride"], padding=config["padding"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


LOCAL_MODELS = {name: load_local_model(path) for name, path in CHECKPOINTS.items()}


def predict_local(image: Image.Image, model_name: str):
    model, checkpoint = LOCAL_MODELS[model_name]
    image_size = int(checkpoint["image_size"])
    labels = {int(k): v for k, v in checkpoint["labels"].items()}
    preprocess = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)
    scores = {labels[i]: float(probs[i]) for i in range(len(labels))}
    predicted = max(scores, key=scores.get)
    note = (
        f"{model_name} prediction: {predicted.upper()} with {scores[predicted]:.1%} confidence. "
        "This local model was trained on the small project dataset."
    )
    return scores, note


def predict(image: Image.Image, model_choice: str):
    if image is None:
        return None, "Upload a human face image."
    if model_choice == "Hugging Face ViT":
        return predict_hf(image)
    if model_choice == "Pretrained EfficientNet-B0 CNN":
        return predict_efficientnet(image)
    return predict_local(image, model_choice)


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Human face image"),
        gr.Radio(
            choices=["Custom CNN", "ResNet18", "Hugging Face ViT", "Pretrained EfficientNet-B0 CNN"],
            value="Custom CNN",
            label="Model",
        ),
    ],
    outputs=[
        gr.Label(num_top_classes=2, label="Deepfake probability"),
        gr.Textbox(label="Result"),
    ],
    title="Human Deepfake Detection",
    description="Switch between the project CNN, project ResNet18, and a pretrained Hugging Face ViT analyzer.",
    examples=[example for example in EXAMPLES if Path(example[0]).exists()],
    allow_flagging="never",
)


if __name__ == "__main__":
    demo.launch()
