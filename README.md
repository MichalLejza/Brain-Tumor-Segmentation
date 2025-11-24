# MRI Brain Tumor Segmentation using U-Net

This project implements a U-Net based semantic segmentation model designed to analyze **MRI brain scans** and extract tumor regions.  
The goal is to build a modular, reproducible machine learning pipeline — from data preprocessing and augmentation to training, validation, and experiment tracking using **MLflow**.

---

## To do
- Mlflow może poszerzyć
- Skomentować wszystkie pliki
- Napisać testy wszystkiego
- Rozpisać gitignore na nowo
- Napisać pipeline
- Odpowiednio rozpisać configi
- Podpiąć MLFLow do treningu
- Przetestować pipeline na samplu
- Puścić treningi
- Streamlit aplikacja - podpiąć (opcjonalnie)
---

## Project Overview

- **Model**: U-Net (Convolutional Encoder–Decoder)
- **Dataset**: BraTS (Brain Tumor Segmentation) MRI dataset
- **Framework**: PyTorch + MONAI
- **Experiment Tracking**: MLflow server
- **Augmentation**: Albumentations & MONAI transforms
- **Purpose**: Research and experimentation in medical image segmentation

---

## Project Structure

PracaInzynierska/

├── config/ # Configuration files (YAML)  
├── data/ # MRI data (not tracked by Git)  
├── src/ # Source code (data loaders, models, training)  
├── scripts/ # CLI scripts for training & evaluation  
├── notebooks/ # Jupyter notebooks for analysis  
├── requirements.txt # Python dependencies  
├── README.md # Project documentation  
└── .gitignore # Git ignore rules

---

## Installation

### Clone the repository

git clone https://github.com/yourusername/PracaInzynierska.git  
cd PracaInzynierska  
python -m venv venv
#### Windows

venv\Scripts\activate

#### Linux / macOS

source venv/bin/activate  

pip install --upgrade pip  
pip install -r requirements.txt

