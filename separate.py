import os
import shutil

# Path to your RAVDESS dataset
data_dir = "RAVDESS"
output_dir = "RAVDESS_by_emotion"

# Map emotion codes to labels
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Make output folders
os.makedirs(output_dir, exist_ok=True)
for emotion in emotion_map.values():
    os.makedirs(os.path.join(output_dir, emotion), exist_ok=True)

# Sort files
for root, _, files in os.walk(data_dir):
    for file in files:
        if file.endswith(".wav"):
            parts = file.split("-")
            emotion_code = parts[2]  # 3rd part = emotion
            emotion_label = emotion_map.get(emotion_code)
            if emotion_label:
                src = os.path.join(root, file)
                dst = os.path.join(output_dir, emotion_label, file)
                shutil.copy(src, dst)  # use shutil.move if you want to move instead of copy

print("✅ Files separated into folders by emotion!")
