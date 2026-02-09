[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=flat&logo=opencv&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)

# Deep Surveillance Monitor - Facial Emotion, Age & Gender Recognition System

A comprehensive computer vision system for detecting emotion, age, and gender of people in images, videos, or real-time webcam feeds. This system leverages deep learning models trained on large-scale facial datasets to provide accurate facial attribute recognition.

## 🎯 Features

- **Real-time Facial Detection**: Detect faces in images, videos, and webcam streams
- **Emotion Recognition**: Classify emotions (Happy, Sad, Angry, Surprised, Neutral, etc.)
- **Age Estimation**: Predict age groups of detected faces
- **Gender Classification**: Identify gender (Male/Female)
- **Multi-format Support**: Works with images (JPG, PNG), videos (MP4), and live webcam
- **Fast Inference**: Optimized models for real-time processing
- **Jupyter Notebook Interface**: Easy-to-use notebook for experimentation

## 📋 Table of Contents

- [Features](#-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Technologies](#-technologies)
- [Model Architecture](#-model-architecture)
- [License](#-license)

## 💻 Installation

### Prerequisites

- Python 3.7+
- pip or conda

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Deep-Surveillance-Monitor-Facial-Emotion-Age-Gender-Recognition-System.git
cd Deep-Surveillance-Monitor-Facial-Emotion-Age-Gender-Recognition-System
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages

- **keras**: Deep learning framework
- **opencv-python**: Computer vision library
- **numpy**: Numerical computing
- **dlib**: Face detection and landmark detection

## 🚀 Usage

### Option 1: Jupyter Notebook (Recommended for Beginners)

```bash
jupyter notebook "Age, Gender with Emotion.ipynb"
```

This notebook provides an interactive interface to:
- Load and preprocess images
- Run inference on faces
- Visualize results with bounding boxes and labels

### Option 2: Command Line Scripts

#### Process a Single Image

```bash
python app.py --image path/to/image.jpg
```

#### Process a Video

```bash
python surveillance_system.py --video path/to/video.mp4
```

#### Real-time Webcam Processing

```bash
python surveillance_system.py --webcam
```

### Option 3: Direct Python Script

```python
from surveillance_system import EmotionAgeGenderDetector

detector = EmotionAgeGenderDetector()
results = detector.detect_from_image('image.jpg')

for face in results:
    print(f"Emotion: {face['emotion']}")
    print(f"Age: {face['age']}")
    print(f"Gender: {face['gender']}")
```

## 📁 Project Structure

```
.
├── Age, Gender with Emotion.ipynb    # Main Jupyter notebook
├── app.py                            # Flask app for web interface
├── surveillance_system.py            # Main detection system
├── wide_resnet.py                    # Wide ResNet model implementation
├── inspect_model.py                  # Model inspection utilities
├── images/                           # Sample images for testing
├── output_images/                    # Output results with annotations
├── videos/                           # Sample videos for testing
├── model/                            # Pre-trained models
│   └── emotion_little_vgg_2.h5      # VGG emotion model
├── pretrained_models/                # Additional pre-trained weights
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License
└── README.md                         # This file
```

## 🛠️ Technologies

### Core Libraries

- **OpenCV (cv2)**: Real-time computer vision
- **Keras/TensorFlow**: Deep learning models
- **NumPy**: Numerical operations
- **dlib**: Face detection using CNN/traditional methods

### Models Used

- **VGG16-based CNN**: For emotion classification
- **Custom Deep Learning Models**: Optimized for age and gender detection
- **dlib Face Detector**: Robust face detection

## 🧠 Model Architecture

### Emotion Recognition Model
- Custom VGG16 variant
- Trained on FER2013 and IMDB datasets
- Input: 48x48 grayscale images
- Output: 7 emotion classes

### Age and Gender Models
- Deep CNN architecture
- Trained on large-scale facial datasets
- Input: 224x224 RGB images
- Output: Age groups and binary gender classification

## 📊 Sample Results

### Image Processing
The system can process images and mark detected faces with:
- Bounding boxes around faces
- Emotion labels with confidence scores
- Predicted age and gender

### Video Processing
Real-time processing of video files with frame-by-frame analysis

### Webcam Stream
Live detection from webcam with overlay of predictions

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Original author: Kaushik Jadhav
- Datasets: FER2013, IMDB, Kaggle Facial Expression Recognition

## 📞 Contact & Support

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Last Updated**: February 2026
