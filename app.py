import os
import json
import torch
from PIL import Image
import gradio as gr
from data_preprocessing import get_eval_transforms
from models import get_all_models

# Constants
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")

DEVICE = (
    torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cuda") if torch.cuda.is_available()
    else torch.device("cpu")
)

# Global variables to store loaded models and metadata
MODELS = {}
IDX_TO_LABEL = {}
MODEL_ACCURACIES = {}
TRANSFORM = get_eval_transforms()

def load_resources():
    global MODELS, IDX_TO_LABEL, MODEL_ACCURACIES
    
    # Load label mapping
    mapping_path = os.path.join(OUTPUT_DIR, "label_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError("Label mapping not found. Please train models first.")
        
    with open(mapping_path, "r") as f:
        mapping_data = json.load(f)
        # Convert string keys back to int
        IDX_TO_LABEL = {int(k): v for k, v in mapping_data["idx_to_label"].items()}
        num_classes = mapping_data["num_classes"]

    # Load metrics for accuracy scores
    metrics_path = os.path.join(METRICS_DIR, "test_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)
            for model_name, metrics in metrics_data.items():
                MODEL_ACCURACIES[model_name] = f"{metrics.get('accuracy', 0):.2f}%"
    else:
        MODEL_ACCURACIES = {"CustomCNN": "N/A", "HybridCNN_BiLSTM": "N/A", "EfficientNet_B0": "N/A"}

    # Initialize and load models
    all_models = get_all_models(num_classes)
    for name, model in all_models.items():
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{name}_best.pth")
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(DEVICE)
            model.eval()
            MODELS[name] = model
            print(f"Loaded {name} successfully.")
        else:
            print(f"Warning: Checkpoint for {name} not found.")

def predict_handwriting(image):
    if image is None:
        return "Please upload an image.", "N/A", "N/A"
    
    if not MODELS:
        return "Models not loaded. Did you train them?", "N/A", "N/A"

    # Preprocess the image
    image = image.convert("L")  # Convert to grayscale
    img_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    
    results = {}
    
    with torch.no_grad():
        for name, model in MODELS.items():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred_idx = probs.max(1)
            
            label = IDX_TO_LABEL.get(pred_idx.item(), "Unknown")
            accuracy = MODEL_ACCURACIES.get(name, "N/A")
            
            # Formatting the result for this model
            results[name] = {
                "Prediction": label,
                "Confidence": f"{conf.item() * 100:.1f}%",
                "Model Test Accuracy": accuracy
            }
    
    # Format output for Gradio UI
    output_text = "### 🩺 Prescription Recognition Results\n\n"
    
    for name, data in results.items():
        output_text += f"**{name}** (Model Accuracy: {data['Model Test Accuracy']})\n"
        output_text += f"- Predicted Text: **{data['Prediction']}**\n"
        output_text += f"- Confidence: {data['Confidence']}\n\n"
        
    # Also find the most confident prediction across all models (ensemble-like vote)
    best_model = max(results.items(), key=lambda x: float(x[1]["Confidence"].strip("%")))
    
    output_text += f"---\n"
    output_text += f"### 💡 Best Guess: **{best_model[1]['Prediction']}**\n"
    output_text += f"*(Predicted by {best_model[0]} with {best_model[1]['Confidence']} confidence)*"
            
    return output_text

# Load everything before starting app
print("Loading models and labels...")
load_resources()

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🩺 Doctor's Handwritten Prescription OCR")
    gr.Markdown("Upload a cropped image of a handwritten medicine name from a prescription, and our 3 models will decipher it!")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Prescription Image")
            submit_btn = gr.Button("Analyze Handwriting", variant="primary")
        
        with gr.Column():
            text_output = gr.Markdown(label="Results")
            
    submit_btn.click(fn=predict_handwriting, inputs=image_input, outputs=text_output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=False)
