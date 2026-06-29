# 🤟 Sign Language Translator

A real-time ASL (American Sign Language) hand sign translator that uses your webcam to detect hand gestures and convert them into letters — spell out full words letter by letter.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-green?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-blue?style=flat-square&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 🎯 What It Does

- 📷 **Captures webcam photos** directly in the browser
- 🖐️ **Detects 21 hand landmarks** using Google's MediaPipe
- 🔤 **Classifies ASL letters** using geometric landmark analysis
- 📝 **Word builder** — add letters one by one to spell full words
- 📊 **Live confidence scores** and session stats
- 🗺️ **ASL reference guide** built into the app

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| MediaPipe | Hand landmark detection (21 points) |
| OpenCV | Image processing & BGR conversion |
| Streamlit | Web app + camera input |
| NumPy | Landmark coordinate math |

---

## 💡 How It Works

```
Webcam Photo
     ↓
MediaPipe Hands → 21 3D hand landmarks
     ↓
Finger state detection (up/down per finger)
     ↓
Geometric rule engine → ASL letter
     ↓
Letter displayed + added to word builder
```

MediaPipe tracks 21 key points on the hand (fingertips, joints, wrist). The classifier uses the **relative positions and distances** between these landmarks to identify which ASL letter is being signed — no ML training required.

---

## 🚀 Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/Navld14/sign-language-translator.git
cd sign-language-translator
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501`, allow camera access, and start signing!

---

## 🤟 Supported ASL Signs

| Gesture | Letter | Gesture | Letter |
|---------|--------|---------|--------|
| Closed fist | A | All fingers straight up | B |
| Curved hand | C | Index finger up | D |
| Two fingers up (peace) | V | Thumb + pinky out | Y |
| Index + pinky up | L | Pinky only | I |
| Three fingers | W | All five fingers | 5 |

---

## 📁 Project Structure

```
sign-language-translator/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

---

## 🙋 Author

**Naveen Ladha**
[GitHub](https://github.com/Navld14)

---

## 📄 License

MIT License — free to use and modify.
