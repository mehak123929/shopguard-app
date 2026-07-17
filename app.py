import os
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ============ Model Definition (same as training) ============
class SimpleLSTM(nn.Module):
    def __init__(self, input_size=34, hidden_size=64, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

# ============ Load Models (runs once when the app starts) ============
pose_model = YOLO('yolov8n-pose.pt')

model_lstm = SimpleLSTM()
model_lstm.load_state_dict(torch.load('shopguard_lstm.pth', map_location='cpu'))
model_lstm.eval()

WINDOW = 10

# ============ Main Analysis Function ============
def analyze_video(video_path):
    # Step 1: Pose extraction
    sequence = []
    for r in pose_model(video_path, stream=True):
        if r.keypoints.xy.shape[0] > 0:
            person_0 = r.keypoints.xy[0].cpu().numpy()
            sequence.append(person_0.flatten())
        else:
            sequence.append(np.zeros(34))

    sequence = np.array(sequence)

    if len(sequence) <= WINDOW:
        return "Video too short to analyze (needs more than 10 frames with a detected person).", None

    # Step 2: Normalize
    sequence = (sequence - sequence.mean()) / (sequence.std() + 1e-8)

    # Step 3: Sliding windows
    windows = []
    for i in range(len(sequence) - WINDOW):
        windows.append(sequence[i:i + WINDOW])
    windows = np.array(windows)

    # Step 4: Prediction
    with torch.no_grad():
        X = torch.tensor(windows, dtype=torch.float32)
        outputs = model_lstm(X)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1).numpy()
        suspicious_conf = probs[:, 1].numpy()

    # Step 5: Overall verdict
    suspicious_pct = (preds == 1).mean() * 100
    verdict = "SUSPICIOUS ACTIVITY DETECTED" if suspicious_pct > 30 else "Normal Activity"

    result_text = (
        f"{verdict}\n\n"
        f"Total windows analyzed: {len(preds)}\n"
        f"Suspicious windows: {(preds == 1).sum()} ({suspicious_pct:.1f}%)\n"
        f"Normal windows: {(preds == 0).sum()}"
    )

    # Step 6: Timeline graph
    fig, ax = plt.subplots(figsize=(10, 3))
    colors = ['green' if p == 0 else 'red' for p in preds]
    ax.bar(range(len(suspicious_conf)), suspicious_conf, color=colors)
    ax.set_xlabel("Window (time progression)")
    ax.set_ylabel("Suspicious Confidence")
    ax.set_title("Suspicious Activity Timeline")
    ax.axhline(y=0.5, color='black', linestyle='--', alpha=0.5, label='Threshold')
    ax.legend()
    plt.tight_layout()

    return result_text, fig


demo = gr.Interface(
    fn=analyze_video,
    inputs=gr.Video(label="Upload Surveillance Video"),
    outputs=[
        gr.Textbox(label="Detection Result"),
        gr.Plot(label="Suspicious Activity Timeline")
    ],
    title="ShopGuard - Pose-Based Shoplifting Detection",
    description="Upload a video to detect suspicious (shoplifting-like) activity using YOLOv8-Pose + LSTM classification."
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
