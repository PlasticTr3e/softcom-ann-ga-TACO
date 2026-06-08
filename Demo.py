import gradio as gr
import cv2
import numpy as np
import joblib
from keras.applications import MobileNetV2
from typing import Tuple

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
pca = joblib.load('saved_models/pca_transformer.joblib')
label_encoder = joblib.load('saved_models/label_encoder.joblib')
best_weights = joblib.load('saved_models/ga_ann_best_weights.joblib')
mobilenet = MobileNetV2(weights='imagenet', include_top=False, pooling='avg', input_shape=(224, 224, 3))
nn = NumPyNeuralNetwork(input_dim=16, hidden_dim=32, output_dim=5)
print("Sistem siap.")

def classify_trash(image):
    if image is None:
        return "Silakan unggah gambar.", {}
        
    resized_img = cv2.resize(image, (224, 224))
    normalize_image = resized_img.astype(np.float32) / 255.0
    X_batch = np.expand_dims(normalize_image, axis=0)
    X_preprocessed = (X_batch * 2.0) - 1.0
    
    raw_features = mobilenet.predict(X_preprocessed, verbose=0)
    compressed_features = pca.transform(raw_features)
    
    predicted_class, predictions = nn.predict_with_fallback(compressed_features, best_weights, threshold=0.6)
    
    class_names = label_encoder.classes_
    prob_dict = {str(class_names[i]): float(predictions[0][i]) for i in range(len(class_names))}
    
    if predicted_class[0] == -1:
        status_msg = "Peringatan: Confidence di bawah 60%. Status: UNKNOWN (Fallback)."
    else:
        status_msg = f"Klasifikasi Berhasil: {class_names[predicted_class[0]]}"
        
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