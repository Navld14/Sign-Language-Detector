# 🤟 Sign Language Translator

A real-time ASL (American Sign Language) hand sign translator that uses your webcam to detect hand gestures and convert them into letters — spell out full words letter by letter.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-green?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-blue?style=flat-square&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?style=flat-square&logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-Deployed-2496ED?style=flat-square&logo=docker)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

🌐 **Live Demo:** [Try it here](https://sign-language-detector-dj8o.onrender.com/)

> ⚠️ First load may take 30-50 seconds as the server wakes from idle (Render free tier).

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
| Python 3.10 | Core language |
| MediaPipe | Hand landmark detection (21 points) |
| OpenCV | Image processing |
| Streamlit | Web app + camera input |
| Docker | Containerized deployment on Render |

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

---

## 🤟 Supported ASL Signs

| Gesture | Letter | Gesture | Letter |
|---------|--------|---------|--------|
| Closed fist | A | All fingers up | B |
| Index finger up | D | Two fingers up (peace) | V |
| Thumb + pinky out | Y | Index + pinky up | L |
| Pinky only | I | Circle shape | O |
| Three fingers | W | All five fingers | 5 |

---

## 🚀 Setup & Run Locally

```bash
git clone https://github.com/Navld14/Sign-Language-Detector.git
cd Sign-Language-Detector
pip install -r requirements.txt
streamlit run app.py
```

### Or run with Docker
```bash
docker build -t sign-language .
docker run -p 8501:8501 sign-language
```

---

## 📁 Project Structure

```
Sign-Language-Detector/
│
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker config for Render
└── README.md
```

---

## 🙋 Author

**Naveen Ladha**
[GitHub](https://github.com/Navld14)

---

## 📄 License

MIT License — free to use and modify.
