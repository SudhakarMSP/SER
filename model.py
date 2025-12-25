# model.py
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import ConvLSTM2D, Dense, Dropout, LSTM, Input, Reshape
from tensorflow.keras.utils import to_categorical
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Parameters
sample_rate = 22050
max_len = 216
num_emotions = 8  # neutral, calm, happy, sad, angry, fear, disgust, surprised
timesteps = 6
height = max_len // timesteps

# Emotion mapping for RAVDESS
emotion_dict = {
    '01': 0, '02': 1, '03': 2, '04': 3, '05': 4, '06': 5, '07': 6, '08': 7
}
emotion_reverse_dict = {v: k for k, v in emotion_dict.items()}
emotion_names = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fear', '07': 'disgust', '08': 'surprised'
}

# Feature extraction function
def extract_features(audio_data, sr=sample_rate):
    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=13)
    if len(mfccs[0]) < max_len:
        pad_width = max_len - len(mfccs[0])
        mfccs = np.pad(mfccs, ((0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :max_len]
    return mfccs.T  # Shape: (216, 13)

# Load and preprocess RAVDESS data
def load_ravdess_data(data_dir):
    X, y = [], []
    if not os.path.exists(data_dir):
        raise ValueError(f"Directory {data_dir} does not exist.")
    
    for actor_folder in os.listdir(data_dir):
        actor_path = os.path.join(data_dir, actor_folder)
        if os.path.isdir(actor_path):
            for file in os.listdir(actor_path):
                if file.endswith('.wav'):
                    file_path = os.path.join(actor_path, file)
                    try:
                        emotion_code = file.split('-')[2]
                        if emotion_code in emotion_dict:
                            audio, sr = librosa.load(file_path, sr=sample_rate)
                            features = extract_features(audio, sr)
                            X.append(features)
                            y.append(emotion_dict[emotion_code])
                    except IndexError:
                        pass
    
    if not X:
        raise ValueError("No valid audio files found.")
    X = np.array(X)
    y = to_categorical(np.array(y), num_emotions)
    return X, y

# Build the ADRNN-ConvLSTM model
def build_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),  # (216, 13, 1)
        Reshape((timesteps, height, 13, 1)),  # (6, 36, 13, 1)
        ConvLSTM2D(filters=32, kernel_size=(3, 3), padding='same', return_sequences=True),
        Dropout(0.2),
        ConvLSTM2D(filters=16, kernel_size=(3, 3), padding='same', return_sequences=True),
        Dropout(0.2),
        Reshape((timesteps, height * 13 * 16)),  # (6, 36*13*16 = 7488)
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_emotions, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Train or load model
def get_model(data_dir):
    model_path = 'speech_emotion_ravdess_model.h5'
    if os.path.exists(model_path):
        return load_model(model_path)
    
    X, y = load_ravdess_data(data_dir)
    if len(X) == 0:
        raise ValueError("Dataset is empty. Cannot train model.")
    
    X = np.expand_dims(X, axis=-1)  # (samples, 216, 13, 1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    input_shape = (X_train.shape[1], X_train.shape[2], 1)
    
    model = build_model(input_shape)
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=20, batch_size=32)
    
    # Plot training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['accuracy'], label='Training Accuracy', color='#ff6f61')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', color='#6b5b95')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    ax2.plot(history.history['loss'], label='Training Loss', color='#ff6f61')
    ax2.plot(history.history['val_loss'], label='Validation Loss', color='#6b5b95')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    plt.close(fig)  # Close to avoid displaying here
    model.save(model_path)
    return model

# Predict emotion
def predict_emotion(audio_data, sr, model):
    features = extract_features(audio_data, sr)
    features = np.expand_dims(features, axis=(0, -1))  # (1, 216, 13, 1)
    prediction = model.predict(features)
    emotion_idx = np.argmax(prediction)
    confidence = prediction[0][emotion_idx]
    emotion_code = emotion_reverse_dict[emotion_idx]
    emotion_name = emotion_names[emotion_code]
    return emotion_name, confidence