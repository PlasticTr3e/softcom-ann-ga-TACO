import gradio as gr
import cv2
import numpy as np
import joblib
from keras.applications import MobileNetV2
from pathlib import Path
from typing import Tuple


MODEL_DIR = Path(__file__).resolve().parent / "saved_models"
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.6


class NumPyNeuralNetwork:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.w1_size = input_dim * hidden_dim
        self.b1_size = hidden_dim
        self.w2_size = hidden_dim * output_dim
        self.b2_size = output_dim

    def relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def softmax(self, x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def decode_chromosome(self, chromosome: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = 0
        w1 = chromosome[idx : idx + self.w1_size].reshape(self.input_dim, self.hidden_dim)
        idx += self.w1_size
        b1 = chromosome[idx : idx + self.b1_size].reshape(1, self.hidden_dim)
        idx += self.b1_size
        w2 = chromosome[idx : idx + self.w2_size].reshape(self.hidden_dim, self.output_dim)
        idx += self.w2_size
        b2 = chromosome[idx : idx + self.b2_size].reshape(1, self.output_dim)
        return w1, b1, w2, b2

    def forward(self, X: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2 = self.decode_chromosome(chromosome)
        z1 = np.dot(X, w1) + b1
        a1 = self.relu(z1)
        z2 = np.dot(a1, w2) + b2
        a2 = self.softmax(z2)
        return a2

    def predict_with_fallback(self, X: np.ndarray, chromosome: np.ndarray, threshold: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
        predictions = self.forward(X, chromosome)
        max_probs = np.max(predictions, axis=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        predicted_classes[max_probs < threshold] = -1
        return predicted_classes, predictions

print("Memuat model optimasi GA-ANN...")
pca = joblib.load(MODEL_DIR / "pca_transformer.joblib")
label_encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
best_weights = joblib.load(MODEL_DIR / "ga_ann_best_weights.joblib")
scaler_path = MODEL_DIR / "feature_scaler.joblib"
feature_scaler = joblib.load(scaler_path) if scaler_path.exists() else None
mobilenet = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
)

input_dim = int(pca.n_components_)
output_dim = len(label_encoder.classes_)
hidden_dim, remainder = divmod(
    len(best_weights) - output_dim,
    input_dim + output_dim + 1,
)
if remainder:
    raise ValueError("Bobot ANN tidak cocok dengan PCA dan label encoder.")

nn = NumPyNeuralNetwork(
    input_dim=input_dim,
    hidden_dim=hidden_dim,
    output_dim=output_dim,
)
print("Sistem siap.")


def create_inference_views(image: np.ndarray) -> np.ndarray:
    """Create views that more closely resemble the cropped training objects."""
    height, width = image.shape[:2]
    views = []

    for scale in (1.0, 0.85, 0.70):
        crop_height = max(1, int(height * scale))
        crop_width = max(1, int(width * scale))
        y1 = (height - crop_height) // 2
        x1 = (width - crop_width) // 2
        crop = image[y1 : y1 + crop_height, x1 : x1 + crop_width]
        resized = cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))
        views.extend((resized, cv2.flip(resized, 1)))

    batch = np.asarray(views, dtype=np.float32) / 255.0
    return (batch * 2.0) - 1.0


def classify_trash(image):
    if image is None:
        return "Silakan unggah gambar.", {}

    X_preprocessed = create_inference_views(image)
    raw_features = mobilenet.predict(X_preprocessed, verbose=0)
    compressed_features = pca.transform(raw_features)
    if feature_scaler is not None:
        compressed_features = feature_scaler.transform(compressed_features)

    view_predictions = nn.forward(compressed_features, best_weights)
    predictions = np.mean(view_predictions, axis=0, keepdims=True)
    max_probability = float(np.max(predictions[0]))
    predicted_class = int(np.argmax(predictions[0]))

    class_names = label_encoder.classes_
    prob_dict = {str(class_names[i]): float(predictions[0][i]) for i in range(len(class_names))}

    if max_probability < CONFIDENCE_THRESHOLD:
        status_msg = "Peringatan: Confidence di bawah 60%. Status: UNKNOWN (Fallback)."
    else:
        status_msg = f"Klasifikasi Berhasil: {class_names[predicted_class]}"

    return status_msg, prob_dict

with gr.Blocks(theme=gr.themes.Soft()) as interface:
    gr.Markdown("# Demo Optimasi GA-ANN Klasifikasi Sampah")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(sources=["upload"], type="numpy", label="Unggah/Ambil Gambar Objek Sampah")
            submit_btn = gr.Button("Klasifikasi Gambar", variant="primary")
        
        with gr.Column():
            status_output = gr.Textbox(label="Status Sistem (Error Handling)")
            prob_output = gr.Label(num_top_classes=5, label="Probabilitas Softmax Kelas")

    submit_btn.click(fn=classify_trash, inputs=image_input, outputs=[status_output, prob_output])

if __name__ == "__main__":
    interface.launch()
