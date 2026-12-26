# Afghan Vehicle Classification Using Deep Learning

A deep learning research project for passenger vehicle type classification using Afghan transportation images.

## About the Project

This project develops an image-based passenger vehicle classification system using deep learning.

It includes:
- Dataset preparation and preprocessing.
- Deep learning model development and evaluation.
- Passenger vehicle image classification.
- A Django-based web application for image uploads and predictions.

## Research Title

**Comparative Evaluation of Lightweight Deep Learning Models for Passenger Vehicle Type Classification Using Afghan Transportation Images**

## Models

The research evaluates three deep learning architectures:

| Model | Description |
|---|---|
| ResNet50 | Deep residual convolutional neural network |
| EfficientNet-B0 | Efficient convolutional architecture |
| MobileNetV3-Large | Lightweight architecture for efficient inference |

## Technologies

- Python 3.11
- Django 5.2
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow

## Project Structure

```text
afghan-vehicle-classification/
│
├── classifier/          # Classification application
├── vehicle_web/         # Django project
├── src/                 # Research and processing source code
├── outputs/             # Model outputs and research results
├── uploads/             # Local dataset (not included in Git)
│
├── manage.py
├── config.py
├── test_config.py
├── requirements.txt
├── requirements-training.txt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/qudratullah98/afghan-vehicle-classification.git
cd afghan-vehicle-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure the dataset and model files

The original dataset is not included in this repository because of its large size.

Download or obtain the dataset separately if you need to reproduce training.

Obtain the required trained model weights separately if they are not included in the repository, and configure their paths.

### 6. Apply database migrations

```bash
python manage.py migrate
```

### 7. Start the application

```bash
python manage.py runserver
```

Open your browser:

http://127.0.0.1:8000/

## Dataset

The research uses passenger vehicle images collected from Afghan transportation data.

The dataset is approximately 9 GB and is intentionally excluded from this repository.

## Academic Research

**Researcher:** Qudratullah Sharafat

**Research:** Comparative Evaluation of Lightweight Deep Learning Models for Passenger Vehicle Type Classification Using Afghan Transportation Images.

## Repository

GitHub: https://github.com/qudratullah98/afghan-vehicle-classification

## License

See the LICENSE file for usage and distribution terms.