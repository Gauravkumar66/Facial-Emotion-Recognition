# 😊 EmotiScan AI – Facial Emotion Recognition

An AI-powered Facial Emotion Recognition application built using Deep Learning, TensorFlow, OpenCV and Streamlit.

## 🚀 Live Demo

Try the application here:

👉 **[EmotiScan AI – Open Live Application](https://facial-emotion-recognition-eq6wjbaylnw7algouxvt9c.streamlit.app/)**

Upload a facial image or capture a photo to explore the seven emotion categories using our Custom CNN model.


## Overview

EmotiScan AI analyzes facial images and predicts one of seven facial expression categories using a trained Custom Convolutional Neural Network (CNN).

## Features

- Facial image upload
- Camera image capture
- Automatic face detection using OpenCV
- Seven emotion classifications
- Prediction confidence score
- Emotion probability visualization
- Interactive Streamlit dashboard

## Emotion Classes

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

## Technologies Used

- Python
- TensorFlow / Keras
- Convolutional Neural Network (CNN)
- OpenCV
- NumPy
- Pandas
- Streamlit

## Model Information

- Architecture: Custom CNN
- Input Size: 48 × 48
- Input Channels: Grayscale
- Number of Classes: 7
- Test Accuracy: 61.84%

## Installation

```bash
git clone https://github.com/Gauravkumar66/Facial-Emotion-Recognition.git

cd Facial-Emotion-Recognition

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app.py
```

## Project Structure

```text
Facial-Emotion-Recognition/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    └── final_fer_model.keras
```

## Disclaimer

This project is developed for educational and research purposes. Model predictions represent facial expression classifications and should not be treated as reliable measurements of actual emotional or mental states.

## Author

Gaurav Kumar

GitHub: https://github.com/Gauravkumar66
