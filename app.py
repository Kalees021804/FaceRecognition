# app.py
import os
import cv2
import numpy as np
import pandas as pd
from flask import Flask, render_template, Response
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# --------------------
# CONFIG
# --------------------
CSV_PATH = r"dataset/Dataset.csv"       # path to your csv
IMG_DIR = "images"                # folder where images are stored
MODEL_PATH = "face_model.h5"
LABELS_PATH = "labels.npy"
IMG_SIZE = 96

# --------------------
# STEP 1: Load dataset from CSV
# --------------------
def load_dataset():
    df = pd.read_csv(CSV_PATH)
    X, y = [], []
    label_map = {}
    label_inv = {}
    label_id = 0

    for _, row in df.iterrows():
        img_path = os.path.join(IMG_DIR, row['id'])
        if not os.path.exists(img_path):
            continue  # skip missing files

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        if row['label'] not in label_map:
            label_map[row['label']] = label_id
            label_inv[label_id] = row['label']
            label_id += 1

        X.append(img)
        y.append(label_map[row['label']])

    X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = to_categorical(y, num_classes=len(label_map))
    return X, y, label_inv

# --------------------
# STEP 2: Build CNN model
# --------------------
def build_model(num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# --------------------
# STEP 3: Train or Load
# --------------------
if not os.path.exists(MODEL_PATH):
    print("Training model...")
    X, y, labels = load_dataset()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model = build_model(y.shape[1])
    model.fit(X_train, y_train, validation_data=(X_val,y_val), epochs=10, batch_size=32)
    model.save(MODEL_PATH)
    np.save(LABELS_PATH, labels)
else:
    print("Loading model...")
    model = load_model(MODEL_PATH)
    labels = np.load(LABELS_PATH, allow_pickle=True).item()

# --------------------
# STEP 4: Flask + Webcam
# --------------------
app = Flask(__name__)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
camera = cv2.VideoCapture(0)

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE)) / 255.0
            face_resized = face_resized.reshape(1, IMG_SIZE, IMG_SIZE, 1)
            preds = model.predict(face_resized, verbose=0)
            class_id = np.argmax(preds)
            confidence = np.max(preds)
            name = labels[class_id] if confidence>0.6 else "Unknown"
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, f"{name} {confidence*100:.1f}%", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
