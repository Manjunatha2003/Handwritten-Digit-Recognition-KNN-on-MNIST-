import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from tensorflow.keras.datasets import mnist

# ----------------------------
# Load MNIST Dataset (Keras)
# ----------------------------
st.title("🖊️ Handwritten Digit Recognition (KNN)")
st.write("This demo uses **K-Nearest Neighbors** trained on MNIST digits (28x28 images).")

@st.cache_resource
def train_model():
    st.write("🔄 Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # Flatten 28x28 -> 784
    X_train = X_train.reshape(-1, 784) / 255.0
    X_test = X_test.reshape(-1, 784) / 255.0

    # Train KNN with GridSearchCV
    st.write("🔄 Training KNN model...")
    param_grid = {"n_neighbors": [3, 5, 7]}
    knn = KNeighborsClassifier()
    grid = GridSearchCV(knn, param_grid, cv=3, verbose=0, n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    acc = best_model.score(X_test, y_test)
    return best_model, X_test, y_test, acc

model, X_test, y_test, accuracy = train_model()

st.success(f"✅ Model trained with accuracy: **{accuracy*100:.2f}%**")

# ----------------------------
# User Input Section
# ----------------------------
st.subheader("🎨 Try it out!")

option = st.radio("Choose input type:", ["Random Test Image", "Upload Your Own"])

if option == "Random Test Image":
    idx = np.random.randint(0, len(X_test))
    img = X_test[idx].reshape(28, 28)

    st.image(img, width=150, caption="Random Test Digit")

    pred = model.predict([X_test[idx]])[0]
    st.info(f"🔮 Predicted Digit: **{pred}**")

else:
    uploaded_file = st.file_uploader("Upload a 28x28 grayscale digit image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        import cv2
        import PIL.Image as Image

        # Load & preprocess
        img = Image.open(uploaded_file).convert("L").resize((28, 28))
        img_array = np.array(img)
        st.image(img_array, width=150, caption="Uploaded Digit")

        # Invert colors if needed (MNIST is white digit on black bg)
        if np.mean(img_array) > 127:
            img_array = 255 - img_array

        img_flat = img_array.reshape(1, 784) / 255.0
        pred = model.predict(img_flat)[0]
        st.info(f"🔮 Predicted Digit: **{pred}**")
