# EmoVoice PRO - Interactive Speech Emotion Analyzer (2025 Edition)
import os
import json
import hashlib
from io import BytesIO
import numpy as np
import librosa
import librosa.display
import wave
import sounddevice as sd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tensorflow.keras.models import load_model
import time

# ==================== CONFIG ====================
SAMPLE_RATE = 22050
MAX_LEN = 216
N_MFCC = 13
MODEL_PATH = "speech_emotion_ravdess_model.h5"
DEFAULT_DATA_DIR = r"C:\Users\User\OneDrive\Desktop\Sudhakar\SER\RAVDASS"
USERS_FILE = "users.json"

emotion_labels = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
emotion_emojis = {'neutral': 'Neutral', 'calm': 'Calm', 'happy': 'Happy', 'sad': 'Sad', 
                  'angry': 'Angry', 'fearful': 'Fearful', 'disgust': 'Disgust', 'surprised': 'Surprised'}
colors = ['#7f8c8d', '#3498db', '#f1c40f', '#2c3e50', '#e74c3c', '#9b59b6', '#27ae60', '#e67e22']

# ==================== AUTH (Same as before - shortened) ====================
def load_users(): 
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, 'r') as users_file:
        return json.load(users_file)
def save_users(u): 
    with open(USERS_FILE, 'w') as users_file:
        json.dump(u, users_file, indent=4)
def hash_password(p): 
    return hashlib.sha256(p.encode()).hexdigest()

# ==================== MODEL & FEATURES (Keep your working ones) ====================
def extract_features(audio_data, sr=SAMPLE_RATE):
    mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=N_MFCC)
    if mfccs.shape[1] < MAX_LEN:
        pad_width = MAX_LEN - mfccs.shape[1]
        mfccs = np.pad(mfccs, ((0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :MAX_LEN]
    return mfccs.T

@st.cache_resource
def load_model_once():
    return load_model(MODEL_PATH)  # Make sure your model exists

def predict_emotion(audio_data, sr, model):
    mfcc_matrix = extract_features(audio_data, sr)
    model_input = np.expand_dims(mfcc_matrix, axis=(0, -1))
    pred = model.predict(model_input, verbose=0)[0]
    confidence = float(np.max(pred))
    emotion_idx = int(np.argmax(pred))
    return emotion_labels[emotion_idx], confidence, pred, mfcc_matrix

# ==================== INTERACTIVE VISUALIZATIONS ====================
def plot_waveform(audio):
    fig = go.Figure()
    time_axis = np.linspace(0, len(audio)/SAMPLE_RATE, len(audio))
    fig.add_trace(go.Scatter(x=time_axis, y=audio, line=dict(color='#6366f1', width=2)))
    fig.update_layout(
        title="🔊 Audio Waveform", template="plotly_dark",
        xaxis_title="Time (s)", yaxis_title="Amplitude",
        height=300, margin=dict(l=0,r=0,t=40,b=0)
    )
    return fig

def plot_spectrogram(audio, sr):
    D = librosa.stft(audio)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    fig = go.Figure(go.Heatmap(
        z=S_db, colorscale='Viridis',
        colorbar=dict(title="dB")
    ))
    fig.update_layout(
        title="🎵 Mel Spectrogram", template="plotly_dark",
        xaxis_title="Time Frames", yaxis_title="Frequency Bins",
        height=400
    )
    return fig

def plot_mfcc_heatmap(mfccs):
    fig = px.imshow(
        mfccs.T, aspect="auto", origin='lower',
        labels=dict(x="Time Frames", y="MFCC Coefficients", color="Amplitude"),
        color_continuous_scale="Plasma"
    )
    fig.update_layout(title="🧠 MFCC Heatmap (13 Coefficients)", template="plotly_dark", height=500)
    return fig

def plot_3d_mfcc(mfccs):
    x, y = np.meshgrid(range(mfccs.shape[0]), range(mfccs.shape[1]))
    fig = go.Figure(data=[go.Surface(z=mfccs.T, x=x, y=y, colorscale='Turbo')])
    fig.update_layout(
        title="✨ 3D MFCC Surface Plot",
        scene=dict(xaxis_title='Time', yaxis_title='MFCC Coeff', zaxis_title='Amplitude'),
        height=600
    )
    return fig

def plot_emotion_radar(probabilities):
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=probabilities, theta=emotion_labels,
        fill='toself', name='Emotion Confidence',
        line_color='#ff6b6b'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False, title="🎯 Emotion Probability Radar",
        template="plotly_dark", height=500
    )
    return fig

def plot_probability_bars(probabilities):
    prob_percent = [float(p) * 100 for p in probabilities]
    ordered = sorted(zip(emotion_labels, prob_percent), key=lambda item: item[1])
    labels_sorted = [item[0].title() for item in ordered]
    values_sorted = [item[1] for item in ordered]
    fig = px.bar(
        x=values_sorted,
        y=labels_sorted,
        orientation='h',
        color=values_sorted,
        color_continuous_scale='IceFire',
        labels={'x': 'Confidence (%)', 'y': 'Emotion'}
    )
    fig.update_layout(
        title="📊 Emotion Distribution", template="plotly_dark",
        height=450, margin=dict(l=0, r=0, t=50, b=0),
        xaxis=dict(range=[0, 100])
    )
    fig.update_traces(text=[f"{v:.1f}%" for v in values_sorted], textposition='outside')
    return fig

def plot_confidence_meter(confidence, emotion):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"<b>{emotion_emojis[emotion]}</b><br>Confidence", 'font': {'size': 24}},
        delta = {'reference': 80, 'increasing': {'color': "green"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': colors[emotion_labels.index(emotion)]},
            'steps': [
                {'range': [0, 50], 'color': 'red'},
                {'range': [50, 75], 'color': 'orange'},
                {'range': [75, 100], 'color': 'green'}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 90}
        }
    ))
    fig.update_layout(height=400, template="plotly_dark")
    return fig

# ==================== MAIN APP ====================
def main():
    st.set_page_config(page_title="EmoVoice PRO - Interactive SER", layout="wide")
    
    # Epic CSS
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
        html, body, [class*="css"]  {font-family: 'Space Grotesk', sans-serif;}
        body {background:#04040c; color:#f5f6ff;}
        .main {background: radial-gradient(circle at top, rgba(75,0,130,0.35), rgba(0,0,0,0.95)); padding:0 !important;}
        .app-shell {padding:2.5rem 3rem 1.5rem 3rem;}
        .hero {
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:3rem;
            background:linear-gradient(125deg, rgba(54,115,255,0.35), rgba(197,76,238,0.55));
            border-radius:32px;
            border:1px solid rgba(255,255,255,0.15);
            padding:2.75rem 3rem;
            box-shadow:0 25px 60px rgba(3,3,8,0.65);
            position:relative;
            overflow:hidden;
        }
        .hero::after {
            content:"";
            position:absolute;
            inset:0;
            background:radial-gradient(circle at 20% 20%, rgba(255,255,255,0.25), transparent 45%);
            mix-blend-mode:soft-light;
            opacity:0.6;
        }
        .hero-copy {position:relative; z-index:2; max-width:60%;}
        .hero h1 {font-size:3.8rem; margin:0;}
        .eyebrow {letter-spacing:0.3rem; text-transform:uppercase; font-size:0.85rem; color:#fddf73;}
        .hero-subtitle {color:#000528; font-size:1.2rem; margin-top:0.75rem;}
        .hero-stats {margin-top:1.6rem; display:flex; flex-wrap:wrap; gap:1rem;}
        .glow-card {
            background:rgba(10,14,40,0.65);
            border:1px solid rgba(255,255,255,0.12);
            border-radius:22px;
            padding:1.25rem 1.5rem;
            box-shadow:0 18px 40px rgba(2,4,24,0.6);
            backdrop-filter:blur(16px);
        }
        .glow-card h2 {margin:0; font-size:2rem; color:#fff;}
        .glow-card span {font-size:0.85rem; color:#a9b6ff; letter-spacing:0.08em; text-transform:uppercase;}
        .glow-card.mini {padding:1rem 1.25rem; min-width:150px;}
        .hero-visual {position:relative; z-index:2; text-align:center;}
        .hero-visual .orb {
            width:220px; height:220px; border-radius:50%;
            background:radial-gradient(circle, rgba(253,214,146,0.9), rgba(255,111,145,0.65));
            box-shadow:0 0 80px rgba(255,111,145,0.55);
            margin:auto; animation:pulse 6s ease-in-out infinite;
        }
        @keyframes pulse {0% {transform:scale(0.95);} 50% {transform:scale(1.05);} 100% {transform:scale(0.95);}}
        .stButton>button {
            background:linear-gradient(130deg, #ff6b6b, #fdd365);
            border:none; border-radius:50px; padding:14px 30px;
            font-weight:700; color:#1b1427; box-shadow:0 12px 24px rgba(255,107,107,0.35);
        }
        .section-heading {font-size:1.4rem; font-weight:700; color:#1CB9C0; margin:2rem 0 0.6rem 0; display:flex; align-items:center; gap:0.6rem;}
        .section-heading .chip {margin-bottom:0;}
        .chip {
            display:inline-flex; align-items:center; gap:0.35rem;
            padding:4px 14px; border-radius:999px; font-size:0.8rem;
            background:rgba(255,255,255,0.12); color:#fefefe;
        }
        .neon-divider {
            width:100%; height:1px; background:linear-gradient(90deg, transparent, rgba(255,255,255,0.35), transparent);
            margin:1.5rem 0;
        }
        .panel-note {color:#FE9900; font-size:0.9rem; margin-top:0.5rem;}
        .insight-grid {display:flex; gap:1rem;}
        .insight-grid .glow-card {flex:1; text-align:left;}
        .section-subtitle {color:#c7ceff; margin-bottom:0.8rem;}
        .acoustic-grid {display:flex; gap:1rem; flex-wrap:wrap;}
        .acoustic-grid > div {flex:1; min-width:300px;}
        .stTabs [data-baseweb="tab"] button {font-weight:600; color:#c7d1ff; background:transparent; border:none;}
        .stTabs [data-baseweb="tab"] button[aria-selected="true"] {color:#ffd369; border-bottom:2px solid #ffd369;}
        .sidebar-card {
            background:rgba(14,18,48,0.8);
            border-radius:18px;
            padding:1.2rem;
            border:1px solid rgba(255,255,255,0.1);
            box-shadow:0 18px 40px rgba(0,0,0,0.45);
        }
        .sidebar-card ul {padding-left:1.2rem; color:#d6dbff;}
    </style>
    """, unsafe_allow_html=True)

    # Login (simplified for beauty)
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        users = load_users()

        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.markdown("<h1 class='title'>EmoVoice PRO</h1>", unsafe_allow_html=True)
            st.markdown("<p class='hero-subtitle'>Welcome to EmoVoice PRO - Interactive Speech Emotion Analyzer</p>", unsafe_allow_html=True)
            login_tab, signup_tab = st.tabs(["Login", "Sign Up"])

            with login_tab:
                username = st.text_input("Username", placeholder="Enter username", key="login_username")
                password = st.text_input("Password", type="password", placeholder="Enter password", key="login_password")
                if st.button("Login", use_container_width=True, key="login_button"):
                    if not username or not password:
                        st.warning("Please enter both username and password.")
                    elif username in users and users[username] == hash_password(password):
                        st.session_state.logged_in = True
                        st.session_state.username = username
                        st.success("Welcome back! Redirecting...")
                        st.rerun()
                    else:
                        st.error("Account not found. Please sign up first.")

            with signup_tab:
                new_username = st.text_input("Create Username", placeholder="Pick a unique username", key="signup_username")
                new_password = st.text_input("Create Password", type="password", placeholder="Enter password", key="signup_password")
                confirm_password = st.text_input("Confirm Password", type="password", placeholder="Re-enter password", key="signup_confirm_password")
                if st.button("Create Account", use_container_width=True, key="signup_button"):
                    if not new_username or not new_password or not confirm_password:
                        st.warning("All fields are required to sign up.")
                    elif len(new_password) < 4:
                        st.warning("Password must be at least 4 characters.")
                    elif new_password != confirm_password:
                        st.error("Passwords do not match.")
                    elif new_username in users:
                        st.error("Username already exists. Please choose another.")
                    else:
                        users[new_username] = hash_password(new_password)
                        save_users(users)
                        st.session_state.logged_in = True
                        st.session_state.username = new_username
                        st.success("Account created! Logging you in...")
                        st.rerun()
        return

    with st.sidebar:
        st.markdown("""
        <div class='sidebar-card'>
            <h3>Session Palette</h3>
            <ul>
                <li>Upload mono/stereo WAV or record live input.</li>
                <li>Preview acoustic views before triggering inference.</li>
                <li>Download the generated emotion intelligence report.</li>
            </ul>
            <p class='panel-note'>Signed in as <b>{}</b></p>
        </div>
        """.format(st.session_state.username), unsafe_allow_html=True)

    st.markdown(f"""
    <div class='app-shell'>
        <section class='hero'>
            <div class='hero-copy'>
                <p class='eyebrow'>Interactive Emotion Studio · {st.session_state.username}</p>
                <h1>EmoVoice PRO</h1>
                <p class='hero-subtitle'>Sculpt immersive SER journeys with waveform artistry, spectrogram couture and neural intuition.</p>
                <div class='hero-stats'>
                    <div class='glow-card mini'>
                        <span>Sample Rate</span>
                        <h2>{SAMPLE_RATE} Hz</h2>
                    </div>
                    <div class='glow-card mini'>
                        <span>Feature Stack</span>
                        <h2>{N_MFCC} MFCC</h2>
                    </div>
                    <div class='glow-card mini'>
                        <span>Model</span>
                        <h2>RAVDESS</h2>
                    </div>
                </div>
            </div>
            <div class='hero-visual'>
                <div class='orb'></div>
                <p class='panel-note'>Stream, analyze & feel every nuance</p>
            </div>
        </section>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='neon-divider'></div>", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='section-heading'>Audio Input Studio <span class='chip'>Upload · Capture · Preview</span></div>", unsafe_allow_html=True)
        col1, col2 = st.columns([1.2, 0.8])
        with col1:
            uploaded_file = st.file_uploader("Upload Audio (WAV)", type=['wav'])
        with col2:
            if st.button("Record Live (5 sec)", use_container_width=True, type="primary"):
                with st.spinner("Recording..."):
                    rec = sd.rec(int(5 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
                    sd.wait()
                    buf = BytesIO()
                    with wave.open(buf, 'wb') as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(SAMPLE_RATE)
                        wf.writeframes((rec * 32767).astype(np.int16).tobytes())
                    buf.seek(0)
                    buf.name = "live_recording.wav"
                    uploaded_file = buf
                    st.success("Recorded!")
        st.markdown("<p class='panel-note'>Tip · Use neutral environments for best inference fidelity. Audio is auto-resampled to 22.05 kHz.</p>", unsafe_allow_html=True)

    if uploaded_file:
        audio_bytes = uploaded_file.read()
        st.audio(audio_bytes)
        
        audio, sr = librosa.load(BytesIO(audio_bytes), sr=SAMPLE_RATE)
        model = load_model_once()

        with st.spinner("🔮 Analyzing emotions with deep learning..."):
            emotion, confidence, probabilities, mfcc_features = predict_emotion(audio, sr, model)
            time.sleep(1)

        # RESULT DASHBOARD
        st.markdown("<div class='section-heading'>Emotion Intelligence Dashboard</div>", unsafe_allow_html=True)
        st.markdown("<p class='section-subtitle'>Confidence instrumentation and style-forward readouts.</p>", unsafe_allow_html=True)
        st.balloons() if emotion in ["happy", "surprised"] else None
        probabilities = probabilities.tolist()
        highlight_color = colors[emotion_labels.index(emotion)]

        top_cols = st.columns([1.2, 0.8])
        with top_cols[0]:
            st.plotly_chart(plot_confidence_meter(confidence, emotion), use_container_width=True)
        with top_cols[1]:
            st.markdown(
                f"""
                <div class='glow-card' style='text-align:center;'>
                    <div class='chip'>Dominant Emotion</div>
                    <h2 style='color:{highlight_color}; font-size:2.5rem; margin:0;'>{emotion_emojis[emotion]} {emotion.upper()}</h2>
                    <p class='panel-note'>Confidence pulse {confidence*100:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Insight cards
        duration = len(audio) / sr
        rms_energy = float(np.sqrt(np.mean(np.square(audio))))
        peak_amplitude = float(np.max(np.abs(audio)))
        insight_data = [
            ("⏱️ Clip Duration", f"{duration:.2f}s", "Length of processed snippet"),
            ("⚡ RMS Energy", f"{rms_energy:.3f}", "Average energy footprint"),
            ("📈 Peak Amplitude", f"{peak_amplitude:.2f}", "Maximum normalized magnitude"),
        ]
        st.markdown("<div class='section-heading'>Insight Highlights</div>", unsafe_allow_html=True)
        ic1, ic2, ic3 = st.columns(3)
        for col, (title, value, caption) in zip([ic1, ic2, ic3], insight_data):
            col.markdown(
                f"""
                <div class='glow-card'>
                    <span class='eyebrow'>{title}</span>
                    <h2>{value}</h2>
                    <p class='panel-note'>{caption}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Always-on acoustic visuals
        st.markdown("<div class='section-heading'>Acoustic Canvas</div>", unsafe_allow_html=True)
        st.markdown("<p class='section-subtitle'>Juxtapose temporal and spectral storytelling.</p>", unsafe_allow_html=True)
        acoustic_cols = st.columns(2)
        with acoustic_cols[0]:
            st.markdown("##### Waveform", unsafe_allow_html=True)
            st.plotly_chart(plot_waveform(audio), use_container_width=True)
        with acoustic_cols[1]:
            st.markdown("##### Spectrogram", unsafe_allow_html=True)
            st.plotly_chart(plot_spectrogram(audio, sr), use_container_width=True)

        # Feature intelligence tabs
        st.markdown("<div class='section-heading'>Feature Intelligence Studio</div>", unsafe_allow_html=True)
        st.markdown("<p class='section-subtitle'>Explore MFCC geometry, surfaces and confidence constellations.</p>", unsafe_allow_html=True)
        tab1, tab2, tab3 = st.tabs(["MFCC Heatmap", "3D MFCC Surface", "Emotion Insights"])

        with tab1:
            st.plotly_chart(plot_mfcc_heatmap(mfcc_features), use_container_width=True)

        with tab2:
            st.plotly_chart(plot_3d_mfcc(mfcc_features), use_container_width=True)

        with tab3:
            radar_col, bar_col = st.columns(2)
            with radar_col:
                st.plotly_chart(plot_emotion_radar(probabilities), use_container_width=True)
            with bar_col:
                st.plotly_chart(plot_probability_bars(probabilities), use_container_width=True)

        # Download Report
        report = f"""
        # Emotion Analysis Report
        **Detected Emotion:** {emotion.upper()} {emotion_emojis[emotion]}
        **Confidence:** {confidence:.1%}
        **Duration:** {len(audio)/sr:.2f} seconds
        **Sample Rate:** {sr} Hz
        """
        st.download_button("Download Report", report, "emotion_report.md")

if __name__ == "__main__":
    main()