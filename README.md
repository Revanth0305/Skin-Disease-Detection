# Skin Disease Detection

A Python and Flask-based skin image classification project exploring CNN-based detection with OpenCV and TensorFlow/Keras.

## Overview

This project implements a web application for skin image classification using deep learning. It provides a simple HTML frontend for uploading skin images and a Flask backend that processes the images through a trained classification model.

**Note:** This project is for educational and exploratory purposes. It is not intended for medical diagnosis and should not be used as a substitute for professional medical advice.

## Features

- Upload skin images via a browser-based HTML interface
- Classify uploaded images using a machine learning model
- Flask backend with image upload and prediction endpoint
- Simple, user-friendly web interface

## Tech Stack

- **Backend:** Python, Flask
- **Deep Learning:** PyTorch (model definition and inference)
- **Image Processing:** PIL/Pillow, torchvision transforms
- **Frontend:** HTML5

## Project Structure

```
Skin-Disease-Detection/
  README.md
  app.py            # Flask application with prediction endpoint
  index.html        # Frontend HTML interface
  main.py           # Model training script (PyTorch, ResNet-18)
  predicition.py    # Standalone prediction script (tkinter file picker)
```

## Setup

### Prerequisites

- Python 3.x
- Flask
- PyTorch and torchvision
- PIL/Pillow

### Installation

> **Note:** A `requirements.txt` dependency manifest is not currently included in this repository. The required dependencies can be inferred from the source imports but have not been formally pinned. You may need to install them manually:

```bash
pip install flask torch torchvision Pillow
```

### Model Assets

> **Note:** The trained model file (`best_model.pth`) is not included in this repository and needs to be provided separately. The application expects this file to be present in the project directory for inference to work.

### Running the Application

```bash
# Start the Flask development server
python app.py
```

The application will be available at `http://127.0.0.1:5000/`.

## Limitations

- **No dependency manifest:** A `requirements.txt` or similar file is not present; dependencies must be installed manually.
- **Model file not included:** The trained model weights (`best_model.pth`) are not part of the repository; the training script (`main.py`) also expects local `dataset/train` and `dataset/validation` directories that are not included.
- **Educational use only:** This project explores image classification techniques and is not validated for clinical or diagnostic use.
- **No accuracy metrics:** No model accuracy or performance benchmarks are documented or verified.
