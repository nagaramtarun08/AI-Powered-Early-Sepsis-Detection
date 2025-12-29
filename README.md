# AI-Powered Early Sepsis Detection

An AI-based system designed to predict the early onset of sepsis using clinical patient data. The project leverages a GRU deep learning model to analyze health indicators and estimate sepsis risk, helping support early clinical intervention.

---

## Project Overview

Sepsis is a life-threatening condition that requires rapid diagnosis. This project demonstrates how machine learning can assist in early sepsis detection by learning patterns from patient vitals and laboratory data.

The system includes a trained GRU model, a preprocessing pipeline, and a simple web interface for interacting with the prediction engine.

---

## Key Features

- Early sepsis risk prediction using deep learning  
- GRU-based model for sequential/time-series data  
- Pretrained model and scaler included  
- Web interface for easy input and result display  
- Modular and easy to extend  

---

## Tech Stack

- Python  
- TensorFlow / Keras  
- Scikit-learn  
- Flask  
- HTML, CSS  

---

## Project Structure

```
AI-Powered-Early-Sepsis-Detection/
├── static/
├── templates/
├── scaler.pkl
├── sepsis_gru_model.h5
├── sepsis.py
├── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/nagaramtarun08/AI-Powered-Early-Sepsis-Detection.git
cd AI-Powered-Early-Sepsis-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Application

```bash
python sepsis.py
```

Open your browser and visit:

http://127.0.0.1:5000

---

## How It Works

1. User enters patient clinical data through the web interface  
2. Input data is scaled using the saved scaler  
3. The GRU model processes the input sequence  
4. The system outputs a sepsis risk prediction  

---

## Model Details

- Model Type: GRU (Gated Recurrent Unit)  
- Model File: sepsis_gru_model.h5  
- Preprocessing: scaler.pkl  
- Output: Sepsis risk classification  

---

## Use Cases

- Academic projects  
- Healthcare AI research  
- Learning clinical decision support systems  
- Machine learning model deployment practice  

---

## Future Improvements

- Real-time EHR data integration  
- Model evaluation metrics and dashboards  
- REST API support  
- Improved UI and visual analytics  
- Multi-level sepsis severity prediction  

---

## Disclaimer

This project is intended for educational and research purposes only. It should not be used for real-world medical diagnosis or treatment decisions.

---

## Author

Tarun Nagaram  
B.Tech – Artificial Intelligence & Machine Learning  

GitHub: https://github.com/nagaramtarun08
