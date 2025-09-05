#  Handwritten Digit Recognition (KNN + Streamlit)

##  Overview
This project implements a **K-Nearest Neighbors (KNN)** classifier to recognize handwritten digits.  
It uses the **MNIST dataset (28x28 images)** and allows interactive testing through a **Streamlit app**.

## Features
- Achieves ~97% accuracy on MNIST dataset.
- **Hyperparameter tuning** via GridSearchCV + K-Fold Cross Validation.
- Interactive **Streamlit demo**:
  - Test with random digits from dataset.
  - Upload your own handwritten digit image for prediction.
- Scalable ML pipeline with preprocessing + caching.

##  Tech Stack
- Python
- Scikit-learn
- TensorFlow/Keras
- NumPy, Matplotlib
- Streamlit

##  How to Run
1. Clone this repo:
   ```bash
   git clone https://github.com/Manjunatha2003/Handwritten-Digit-Recognition-KNN-on-MNIST-.git
   cd digit-recognition-knn

2.Install dependencies
pip install -r requirements.txt

3.Run the app
streamlit run app.py
