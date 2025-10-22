import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import cv2
import json

# ---------------- CONFIG ----------------
MODEL_PATH = "sign_model.pth"
LABELS_PATH = "labels.json"
IMG_SIZE = 160
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SKIP_FRAMES = 3  # Process every N-th frame

st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🖐️",
    layout="wide"
)

# ---------------- LOAD LABELS ----------------
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)

num_classes = len(labels)

# ---------------- LOAD MODEL ----------------
model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = torch.nn.Linear(model.last_channel, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ---------------- IMAGE TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ---------------- STREAMLIT GUI ----------------
st.title("🖐️ Real-Time Sign Language Recognition")
st.markdown(
    "<h4 style='text-align: center; color: #4CAF50;'>Recognize hand signs from your webcam in real-time!</h4>",
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🏆 Predictions")
st.sidebar.write("Top predictions will appear here:")

# ---------------- WEBCAM CAPTURE ----------------
run = st.checkbox("Start Webcam")
FRAME_WINDOW = st.image([])

if run:
    cap = cv2.VideoCapture(0)
    frame_count = 0
    last_predicted_class = None

    while run:
        ret, frame = cap.read()
        if not ret:
            st.error("⚠️ Could not access webcam")
            break

        frame_count += 1
        display_frame = frame.copy()

        # Process only every SKIP_FRAMES
        if frame_count % SKIP_FRAMES == 0:
            # Resize frame for faster processing
            small_frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            pil_img = Image.fromarray(cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB))

            # Prediction
            input_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.nn.functional.softmax(output, dim=1)
                top_prob, top_pred = torch.topk(probs, k=5)
                predicted_class = labels[str(top_pred[0][0].item())]

            # Update sidebar only if prediction changes
            if predicted_class != last_predicted_class:
                st.sidebar.markdown("### 🔹 Top Predictions")
                for i in range(top_pred.size(1)):
                    label = labels[str(top_pred[0][i].item())]
                    probability = top_prob[0][i].item() * 100
                    st.sidebar.markdown(f"**{label}** : {probability:.2f}%")
                last_predicted_class = predicted_class

            # Draw top prediction on frame
            cv2.putText(display_frame, f"{predicted_class}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

        # Display video
        FRAME_WINDOW.image(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))

    cap.release()
