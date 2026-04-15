#!/usr/bin/env python
# coding: utf-8

# In[2]:


import cv2
import numpy as np
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import messagebox

# ---------------- LOAD MODELS ---------------- #

emotion_model = load_model(r"D:\Now\emotion_model.h5")
gender_model = load_model(r"D:\Now\gender_model.h5")

face_cascade = cv2.CascadeClassifier(r"D:\Now\haarcascade_frontalface_default (1).xml")

emotion_labels = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]
gender_labels = ["Male","Female"]

captured_face = None
display_text = "Click Capture"

# ---------------- ATTRACTIVE CHATBOT GUI ---------------- #

def open_chatbot():
    global captured_face

    if captured_face is None:
        messagebox.showerror("Error", "Please capture image first!")
        return

    root = tk.Tk()
    root.title("AI Image Chatbot 🤖")
    root.geometry("450x500")
    root.configure(bg="#1e1e2f")

    # Title
    title = tk.Label(root, text="Ask Questions About Image",
                     font=("Helvetica", 16, "bold"),
                     bg="#1e1e2f", fg="white")
    title.pack(pady=15)

    # preprocess face
    face = captured_face / 255.0
    face = np.reshape(face, (1,48,48,1))

    # Helper function
    def show_result(text, label):
        label.config(text=text)

    # ---------- PREDICT GENDER ---------- #
    frame1 = tk.Frame(root, bg="#1e1e2f")
    frame1.pack(pady=10)

    result1 = tk.Label(frame1, text="", bg="#1e1e2f", fg="yellow", font=("Arial", 11))
    result1.pack()

    def predict_gender():
        pred = gender_model.predict(face)
        gender = gender_labels[int(pred > 0.5)]
        show_result(f"Gender: {gender}", result1)

    tk.Button(frame1, text="Predict Gender",
              command=predict_gender,
              bg="#4CAF50", fg="white",
              font=("Arial", 12), width=20).pack()

    # ---------- PREDICT EMOTION ---------- #
    frame2 = tk.Frame(root, bg="#1e1e2f")
    frame2.pack(pady=10)

    result2 = tk.Label(frame2, text="", bg="#1e1e2f", fg="yellow", font=("Arial", 11))
    result2.pack()

    def predict_emotion():
        pred = emotion_model.predict(face)
        emotion = emotion_labels[np.argmax(pred)]
        show_result(f"Emotion: {emotion}", result2)

    tk.Button(frame2, text="Predict Emotion",
              command=predict_emotion,
              bg="#2196F3", fg="white",
              font=("Arial", 12), width=20).pack()

    # ---------- IS HAPPY ---------- #
    frame3 = tk.Frame(root, bg="#1e1e2f")
    frame3.pack(pady=10)

    result3 = tk.Label(frame3, text="", bg="#1e1e2f", fg="yellow", font=("Arial", 11))
    result3.pack()

    def is_happy():
        pred = emotion_model.predict(face)
        emotion = emotion_labels[np.argmax(pred)]
        if emotion == "Happy":
            show_result("Yes 😊 Person is Happy", result3)
        else:
            show_result(f"No 😐 Emotion is {emotion}", result3)

    tk.Button(frame3, text="Is Person Happy?",
              command=is_happy,
              bg="#FF9800", fg="white",
              font=("Arial", 12), width=20).pack()

    # ---------- GENDER CONFIDENCE ---------- #
    frame4 = tk.Frame(root, bg="#1e1e2f")
    frame4.pack(pady=10)

    result4 = tk.Label(frame4, text="", bg="#1e1e2f", fg="yellow", font=("Arial", 11))
    result4.pack()

    def gender_confidence():
        pred = gender_model.predict(face)[0][0]
        male_conf = (1 - pred) * 100
        female_conf = pred * 100
        show_result(f"Male: {male_conf:.2f}% | Female: {female_conf:.2f}%", result4)

    tk.Button(frame4, text="Gender Confidence",
              command=gender_confidence,
              bg="#9C27B0", fg="white",
              font=("Arial", 12), width=20).pack()

    root.mainloop()


# ---------------- BUTTON POSITIONS ---------------- #

buttons = {
    "capture": (100, 400, 300, 460),
    "ask": (350, 400, 550, 460)
}

# ---------------- MOUSE CLICK ---------------- #

def mouse_click(event, x, y, flags, param):
    global captured_face, display_text

    if event == cv2.EVENT_LBUTTONDOWN:

        # CAPTURE IMAGE
        if buttons["capture"][0] < x < buttons["capture"][2] and buttons["capture"][1] < y < buttons["capture"][3]:

            ret, frame = cap.read()
            if not ret:
                display_text = "Camera Error"
                return

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray,1.3,5)

            if len(faces) == 0:
                display_text = "No Face Detected"
                return

            (x1,y1,w,h) = faces[0]
            face = gray[y1:y1+h, x1:x1+w]
            face = cv2.resize(face,(48,48))

            captured_face = face
            display_text = "Image Captured ✅"

        # OPEN CHATBOT
        elif buttons["ask"][0] < x < buttons["ask"][2] and buttons["ask"][1] < y < buttons["ask"][3]:
            open_chatbot()


# ---------------- CAMERA ---------------- #

cap = cv2.VideoCapture(0)
cv2.namedWindow("App")
cv2.setMouseCallback("App", mouse_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Capture Button
    cv2.rectangle(frame, (100,400), (300,460), (255,0,0), -1)
    cv2.putText(frame, "Capture Image", (110,440),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    # Ask Button
    cv2.rectangle(frame, (350,400), (550,460), (0,255,0), -1)
    cv2.putText(frame, "Ask Question", (360,440),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

    # Display Status
    cv2.putText(frame, display_text, (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("App", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


# In[ ]:




