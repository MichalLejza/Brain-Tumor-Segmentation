# MRI Brain Tumor Segmentation using U-Net

This project implements a U-Net based semantic segmentation model designed to analyze **MRI brain scans** and extract tumor regions.  
The goal is to build a modular, reproducible machine learning pipeline — from data preprocessing and augmentation to training, validation, and experiment tracking using **MLflow**.

---

## TODO
- Wizualizacja danych
- Testy Transforms


- Dodanie do MLFlow dodatkowych wykresów
- Dodanie do MLFlow funkcji zapisującej wszystkie dane
- Dodanie MLFlow do pętli treningowej
- Pobieranie danych, wag z MLFlow
- Notatnik z kontynuacją treningu


- Komentarze dla model/core
- Komentarze dla model/functional
- Komentarze dla config_load
- Komentarze dla Dataset_handler
- Komentarze dla preprocessing
- Komentarze dla training
- Komentarze dla utils
- Testy dla config_load
- Testy dla dataset_handler
- Testy dla training
- Puszczenie treningu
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

