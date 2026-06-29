import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
import time
import pickle
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sign Language Translator 🤟",
    page_icon="🤟",
    layout="wide"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
}
.hero h1 {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #10b981, #3b82f6, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero p { color: #888; font-size: 1rem; margin-top: -6px; }

.letter-display {
    background: #0a0a0a;
    border: 2px solid #10b981;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    margin: 12px 0;
}
.big-letter {
    font-size: 7rem;
    font-weight: 700;
    color: #10b981;
    line-height: 1;
}
.confidence-text { color: #666; font-size: 0.85rem; margin-top: 8px; }

.word-display {
    background: #111;
    border: 1px solid #222;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
    margin: 12px 0;
    min-height: 70px;
}
.word-text {
    font-size: 2rem;
    font-weight: 700;
    color: #f0f0f0;
    letter-spacing: 6px;
    font-family: monospace;
}

.stat-box {
    background: #111;
    border: 1px solid #1e1e1e;
    border-radius: 10px;
    padding: 14px;
    text-align: center;
}
.stat-value { font-size: 1.6rem; font-weight: 700; color: #10b981; }
.stat-label { font-size: 0.65rem; color: #555; text-transform: uppercase; letter-spacing: 1px; }

.landmark-info {
    background: #0a1a0f;
    border: 1px solid #10b98133;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 0.8rem;
    color: #6ee7b7;
    margin-top: 8px;
}

.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


# ── ASL gesture recognition using landmark geometry ───────────────────────────
def get_finger_states(landmarks):
    """Returns [thumb, index, middle, ring, pinky] — 1=up, 0=down"""
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    fingers = []

    # Thumb — compare x (left/right)
    if landmarks[4].x < landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers — compare y (up/down)
    for tip, pip in zip(tips[1:], pips[1:]):
        if landmarks[tip].y < landmarks[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


def classify_asl(landmarks):
    """Rule-based ASL letter classification using hand landmark geometry."""
    lm = landmarks
    fingers = get_finger_states(lm)
    thumb, index, middle, ring, pinky = fingers

    # Helper distances
    def dist(a, b):
        return ((lm[a].x - lm[b].x)**2 + (lm[a].y - lm[b].y)**2) ** 0.5

    index_thumb_close = dist(8, 4) < 0.07
    middle_thumb_close = dist(12, 4) < 0.07
    pinky_up = lm[20].y < lm[18].y
    index_curl = lm[8].y > lm[6].y

    # ASL letter rules
    if fingers == [0, 0, 0, 0, 0]:
        return "A", 0.85
    if fingers == [0, 1, 1, 1, 1]:
        return "B", 0.85
    if fingers == [1, 1, 0, 0, 0] and dist(8, 4) < 0.1:
        return "C", 0.75
    if fingers == [0, 1, 0, 0, 0] and not index_thumb_close:
        return "D", 0.80
    if fingers == [0, 0, 0, 0, 0] and dist(4, 8) < 0.06:
        return "E", 0.75
    if fingers == [0, 1, 1, 0, 0]:
        return "V", 0.85
    if fingers == [1, 1, 0, 0, 1]:
        return "Y", 0.80
    if fingers == [0, 1, 0, 0, 1]:
        return "L" if lm[8].y < lm[5].y else "Y", 0.80
    if fingers == [1, 1, 1, 1, 1]:
        return "5", 0.90
    if fingers == [0, 1, 1, 1, 0]:
        return "3", 0.85
    if fingers == [0, 0, 0, 0, 1]:
        return "I", 0.82
    if fingers == [1, 0, 0, 0, 0]:
        return "A", 0.70
    if index_thumb_close and fingers[1] == 0:
        return "O", 0.78
    if fingers == [0, 1, 1, 0, 1]:
        return "W", 0.75
    if fingers == [1, 1, 1, 0, 0]:
        return "K", 0.75
    if fingers == [0, 0, 1, 0, 0]:
        return "M", 0.70
    if fingers == [0, 0, 0, 1, 0]:
        return "N", 0.70

    # Fallback
    count = sum(fingers)
    fallback_map = {0: "A", 1: "D", 2: "V", 3: "W", 4: "B", 5: "5"}
    return fallback_map.get(count, "?"), 0.50


def draw_landmarks(image, hand_landmarks):
    """Draw hand landmarks on image."""
    img_copy = image.copy()
    mp_drawing.draw_landmarks(
        img_copy,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style()
    )
    return img_copy


def process_frame(frame):
    """Process a single frame and return letter, confidence, annotated image."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.6
    ) as hands:
        results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_lm = results.multi_hand_landmarks[0]
        letter, confidence = classify_asl(hand_lm.landmark)
        annotated = draw_landmarks(rgb, hand_lm)
        landmark_count = len(hand_lm.landmark)
        return letter, confidence, annotated, landmark_count, True
    else:
        return "?", 0.0, rgb, 0, False


# ── Session state ──────────────────────────────────────────────────────────────
if "word" not in st.session_state:
    st.session_state.word = ""
if "letter_history" not in st.session_state:
    st.session_state.letter_history = []
if "total_detected" not in st.session_state:
    st.session_state.total_detected = 0


# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
    <h1>🤟 Sign Language Translator</h1>
    <p>Show ASL hand signs to the camera — watch them translate in real time</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

left, right = st.columns([1.2, 1], gap="large")

with left:
    st.markdown("<div class='section-label'>📷 Camera — Show your hand sign</div>", unsafe_allow_html=True)
    camera_input = st.camera_input("", label_visibility="collapsed")

    if camera_input:
        img = Image.open(camera_input).convert("RGB")
        frame = np.array(img)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        with st.spinner("Analyzing hand landmarks... 🖐️"):
            letter, confidence, annotated, lm_count, hand_found = process_frame(frame_bgr)

        st.image(annotated, caption="Hand landmarks detected", use_column_width=True)

        if hand_found:
            st.markdown(f"""
            <div class='landmark-info'>
                ✅ Hand detected · {lm_count} landmarks tracked · Confidence: {confidence*100:.0f}%
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background:#1a0a00; border:1px solid #f9731633; border-radius:10px; padding:10px 16px; font-size:0.8rem; color:#fb923c; margin-top:8px'>
                ⚠️ No hand detected — make sure your hand is clearly visible
            </div>
            """, unsafe_allow_html=True)

        # Store result
        if hand_found and letter != "?":
            st.session_state.total_detected += 1
            st.session_state.letter_history.append(letter)

with right:
    st.markdown("<div class='section-label'>🔤 Detected Letter</div>", unsafe_allow_html=True)

    if camera_input and hand_found and letter != "?":
        color = "#10b981"
        display_letter = letter
        conf_pct = f"{confidence*100:.0f}%"
    else:
        color = "#333"
        display_letter = "—"
        conf_pct = "—"

    st.markdown(f"""
    <div class='letter-display'>
        <div class='big-letter' style='color:{color}'>{display_letter}</div>
        <div class='confidence-text'>Confidence: {conf_pct}</div>
    </div>
    """, unsafe_allow_html=True)

    # Word builder
    st.markdown("<div class='section-label' style='margin-top:16px'>📝 Word Builder</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='word-display'>
        <div class='word-text'>{st.session_state.word if st.session_state.word else "..."}</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("➕ Add Letter", use_container_width=True, type="primary"):
            if camera_input and hand_found and letter != "?":
                st.session_state.word += letter
                st.rerun()
    with col2:
        if st.button("⌫ Backspace", use_container_width=True):
            st.session_state.word = st.session_state.word[:-1]
            st.rerun()
    with col3:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.word = ""
            st.rerun()

    if st.button("➕ Add Space", use_container_width=True):
        st.session_state.word += " "
        st.rerun()

    # Stats
    st.markdown("<div class='section-label' style='margin-top:20px'>📊 Session Stats</div>", unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(f"""<div class='stat-box'>
            <div class='stat-value'>{len(st.session_state.word.replace(" ",""))}</div>
            <div class='stat-label'>Letters</div>
        </div>""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""<div class='stat-box'>
            <div class='stat-value'>{len(st.session_state.word.split())}</div>
            <div class='stat-label'>Words</div>
        </div>""", unsafe_allow_html=True)
    with s3:
        st.markdown(f"""<div class='stat-box'>
            <div class='stat-value'>{st.session_state.total_detected}</div>
            <div class='stat-label'>Detected</div>
        </div>""", unsafe_allow_html=True)

    # ASL reference
    with st.expander("📖 ASL Quick Reference"):
        st.markdown("""
        | Sign | Letter | Sign | Letter |
        |------|--------|------|--------|
        | Fist | A | All fingers up | B |
        | Circle shape | C/O | Index up | D |
        | Two fingers up | V | Thumb + pinky | Y |
        | Index + pinky | L | Pinky only | I |
        | Three fingers | W | All five | 5 |
        """)

# ── No camera yet ──────────────────────────────────────────────────────────────
if not camera_input:
    with right:
        st.markdown("""
        <div style='text-align:center; padding:3rem 0; color:#333'>
            <div style='font-size:4rem'>🤟</div>
            <div style='margin-top:1rem; color:#555'>Take a photo with your hand sign to begin</div>
            <div style='color:#444; font-size:0.85rem; margin-top:0.5rem'>Make sure your hand is well-lit and clearly visible</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align:center; color:#333; font-size:0.8rem'>Built with Python · MediaPipe · OpenCV · Streamlit</p>", unsafe_allow_html=True)
