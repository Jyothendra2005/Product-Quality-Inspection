import torch
from model_utils import get_model, get_transforms
from PIL import Image
import sys

def predict(image_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model()
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    model.eval()
    model = model.to(device)

    transform = get_transforms(train=False)  # Use validation transforms for inference
    img = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
        label = torch.argmax(probs).item()
        confidence = probs[label].item()
    print(f"Prediction: {'defect' if label==1 else 'good'} (confidence={confidence:.2f})")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python infer.py <image_path>")
    else:
        predict(sys.argv[1])
