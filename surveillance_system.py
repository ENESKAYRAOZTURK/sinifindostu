import os

# DO NOT REMOVE: This environment variable must be set BEFORE importing tensorflow/keras
# It tells TensorFlow to use the legacy Keras (v2) behavior for model loading.
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
import tensorflow as tf
import tf_keras as keras
from tf_keras.models import load_model, Model
from tf_keras.utils import get_file
from tf_keras.preprocessing.image import img_to_array
import sys
from pathlib import Path
from wide_resnet import WideResNet

class SurveillanceSystem:
    def __init__(self):
        self.emotion_classes = {
            0: 'Kızgın', 
            1: 'Korku', 
            2: 'Mutlu', 
            3: 'Nötr', 
            4: 'Üzgün', 
            5: 'Şaşkın'
        }
        
        # Model Parameters
        self.depth = 16
        self.k = 8
        self.margin = 0.4
        self.img_size = 64
        
        # Explicitly set backend format
        keras.backend.set_image_data_format('channels_last')
        
        # Load Models
        try:
            # Using compile=False and the legacy loader (via tf_keras)
            print("Duygu modeli yükleniyor...")
            self.classifier = load_model('./model/emotion_little_vgg_2.h5', compile=False)
            print("✓ Duygu modeli yüklendi.")
            
            # Age/Gender Model
            pretrained_model = "https://github.com/yu4u/age-gender-estimation/releases/download/v0.5/weights.28-3.73.hdf5"
            modhash = 'fbe63257a054c1c5466cfd7bf14646d6'
            
            # Robust path for weights
            cache_dir = Path(__file__).resolve().parent
            print("Yaş-Cinsiyet ağırlıkları indirilip yükleniyor...")
            self.weight_file = get_file("weights.28-3.73.hdf5", pretrained_model, cache_subdir="pretrained_models",
                                   file_hash=modhash, cache_dir=cache_dir)
                                   
            self.age_gender_model = WideResNet(self.img_size, depth=self.depth, k=self.k)()
            self.age_gender_model.load_weights(self.weight_file)
            print("✓ Yaş-Cinsiyet modeli yüklendi.")
            
        except Exception as e:
            print(f"MODEL YÜKLEME HATASI: {e}")
            raise e
        
        # OpenCv Haar Cascade (No dlib dependency)
        # Scale factor 1.1 instead of 1.3 makes detection more sensitive
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def draw_label(self, image, point, label, font=cv2.FONT_HERSHEY_SIMPLEX,
                   font_scale=0.8, thickness=2):
        size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        x, y = point
        # Background rectangle for text
        cv2.rectangle(image, (x, y - size[1]), (x + size[0], y), (255, 0, 0), cv2.FILLED)
        # Text
        cv2.putText(image, label, point, font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)

    def detect(self, frame, min_neighbors=5):
        """
        Process the frame to detect faces, age, gender, and emotion.
        Returns:
            frame: Annotated frame
            stats: Dictionary with 'person_count', 'avg_age', 'dominant_emotion', 'emotion_counts'
        """
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        
        # min_neighbors: Lower values detect more faces but more false positives
        # scaleFactor 1.1 is more sensitive than 1.3
        detected_small = self.face_cascade.detectMultiScale(gray, 1.1, min_neighbors, minSize=(20, 20))
        
        # Scale detected faces back to original size
        detected = []
        for (x, y, w, h) in detected_small:
            detected.append((x*2, y*2, w*2, h*2))
        
        stats = {
            'person_count': len(detected),
            'avg_age': 0,
            'dominant_emotion': "Yok",
            'emotion_counts': {v: 0 for v in self.emotion_classes.values()}
        }
        
        if len(detected) > 0:
            img_h, img_w, _ = np.shape(frame)
            faces = np.empty((len(detected), self.img_size, self.img_size, 3))
            preprocessed_faces_emo = []
            
            for i, (x, y, w, h) in enumerate(detected):
                x1, y1 = x, y
                x2, y2 = x + w, y + h
                
                xw1 = max(int(x1 - self.margin * w), 0)
                yw1 = max(int(y1 - self.margin * h), 0)
                xw2 = min(int(x2 + self.margin * w), img_w - 1)
                yw2 = min(int(y2 + self.margin * h), img_h - 1)
                
                # Draw face rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Prepare for Age/Gender (64x64x3)
                faces[i, :, :, :] = cv2.resize(frame[yw1:yw2 + 1, xw1:xw2 + 1, :], (self.img_size, self.img_size))
                
                # Prepare for Emotion (48x48x1)
                face = frame[yw1:yw2 + 1, xw1:xw2 + 1, :]
                face_gray_emo = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face_gray_emo = cv2.resize(face_gray_emo, (48, 48), interpolation=cv2.INTER_AREA)
                face_gray_emo = face_gray_emo.astype("float") / 255.0
                face_gray_emo = img_to_array(face_gray_emo)
                face_gray_emo = np.expand_dims(face_gray_emo, axis=0)
                preprocessed_faces_emo.append(face_gray_emo)

            # Predict Age/Gender
            results = self.age_gender_model.predict(np.array(faces), verbose=0)
            predicted_genders = results[0]
            ages = np.arange(0, 101).reshape(101, 1)
            predicted_ages = results[1].dot(ages).flatten()

            total_age = 0
            
            # Predict & Annotate
            for i, (x, y, w, h) in enumerate(detected):
                # Emotion Prediction
                preds = self.classifier.predict(preprocessed_faces_emo[i], verbose=0)[0]
                emotion_label = self.emotion_classes[preds.argmax()]
                
                # Update Stats
                stats['emotion_counts'][emotion_label] += 1
                total_age += predicted_ages[i]
                
                gender = "Kadın" if predicted_genders[i][0] > 0.4 else "Erkek"
                age = int(predicted_ages[i])
                
                label = "{}, {}, {}".format(age, gender, emotion_label)
                self.draw_label(frame, (x, y), label)

            stats['avg_age'] = int(total_age / len(detected))
            stats['dominant_emotion'] = max(stats['emotion_counts'], key=stats['emotion_counts'].get)
            
        return frame, stats
