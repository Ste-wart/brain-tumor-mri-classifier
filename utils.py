# Useful Functions
from datetime import datetime as dt
import os
import requests
import zipfile
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# Constants
BATCH_SIZE = 16  # Due to resources constraints shift between 32, 16 and 8
IMAGE_SIZE = (300, 300)
IMG_SHAPE = IMAGE_SIZE + (3,)
CLASS_NAMES = ('glioma', 'meningioma', 'notumor', 'pituitary')


def download_file(url, filename="dataset.zip"):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept": "*/*",
        "Referer": "https://data.mendeley.com/",
        "Connection": "keep-alive"
    }

    with requests.get(url, headers=headers, stream=True, allow_redirects=True) as r:
        r.raise_for_status()

        with open(filename, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                if chunk:
                    f.write(chunk)

    return os.path.abspath(filename)


def unzip_file(zip_path, extract_to="/content"):
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)
        # Get the top-level folder created by the ZIP (first name inside archive)
        top_level = z.namelist()[0].split("/")[0]
    return os.path.join(extract_to, top_level)


def save_plot(filename, folder="plots", dpi=300):
    """
    Save the current matplotlib/seaborn figure to a folder.

    Args:
        filename (str): Name of the file (e.g., 'chart.png')
        folder (str): Folder to save images (default: 'plots')
        dpi (int): Image quality (default: 300)
    """
    # Create folder if it doesn't exist
    os.makedirs(folder, exist_ok=True)
    
    # Full path
    base, ext = os.path.splitext(filename)
    counter = 1
    filepath = os.path.join(folder, filename)
    
    while os.path.exists(filepath):
        filepath = os.path.join(folder, f"{base}_{counter}{ext}")
        counter += 1
    
    # Save figure
    plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
    
    print(f"Saved to: {filepath}")


def save_model(model, base_model_name):
    """
    Save a Keras model to a versioned folder.

    Args:
        model: tf.keras.Model, the model to save.
        base_model_name: str, base model used in naming version.
    """
    # Define versioned folder path
    model_version = dt.now().strftime("%y%m%d") + f"/{base_model_name}_001"
    model_path = Path(base_model_name) / model_version

    # Create folder if it doesn't exist
    model_path.mkdir(parents=True, exist_ok=True)

    # Save the model (Keras 3 uses the same save method)
    model.save(model_path.as_posix() + ".keras")

    # Create a zip file
    print(f"Model saved to {model_path}")



def collect_predictions(model, dataset):
    """
    Collects y_true and y_pred from a TensorFlow dataset.

    Parameters:
        model: Trained TF/Keras model
        dataset: tf.data.Dataset yielding (images, labels)

    Returns:
        y_true (np.ndarray): true class indices
        y_pred (np.ndarray): predicted class indices
    """

    y_true = []
    y_pred = []

    for images, labels in dataset:
        pred = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(pred, axis=1))

        labels = labels.numpy()

        # Convert one-hot encoded labels if necessary
        if labels.ndim > 1:
            labels = np.argmax(labels, axis=1)

        y_true.extend(labels)

    return np.array(y_true).astype(int), np.array(y_pred).astype(int)


def preprocess_image(image_input):
    """
    Preprocesses an input image for the brain tumour classification model.

    This function handles loading (if path provided), decoding, resizing to (300, 300),
    casting to float32, and adding a batch dimension. The model (e.g., EfficientNetB3)
    expects inputs in [0, 255] range as float32, with internal normalisation handled
    by the model's rescaling layer.

    Args:
        image_input (str, Path, or tf.Tensor/np.array):
            - Path to the image file (str or Path), or
            - A preloaded image tensor/array (e.g., from cv2.imread or PIL).

    Returns:
        tf.Tensor: Preprocessed image tensor with shape (1, 300, 300, 3).

    Example usage:
        preprocessed_img = preprocess_image('path/to/image.jpg')
        predictions = model.predict(preprocessed_img)
        predicted_class = CLASS_NAMES[tf.argmax(predictions, axis=1)[0]]
    """
    if isinstance(image_input, (str, Path)):
        # Load from file path
        image_path = str(image_input)
        inp_img = tf.io.read_file(image_path)
        inp_img = tf.io.decode_image(inp_img, channels=3, expand_animations=False)
    else:
        # Assume it's a tensor or array; convert to tf.Tensor
        inp_img = tf.convert_to_tensor(image_input)
        if inp_img.shape.rank == 4:  # Already batched, remove batch dim if present
            inp_img = tf.squeeze(inp_img, axis=0)
        if inp_img.shape[-1] != 3:
            raise ValueError("Input image must have 3 channels (RGB).")

    # Resize to model input size
    inp_img = tf.image.resize(inp_img, IMAGE_SIZE)

    # Cast to float32 (model expects [0, 255] floats)
    inp_img = tf.cast(inp_img, tf.float32)

    # Add batch dimension
    inp_img = tf.expand_dims(inp_img, axis=0)

    return inp_img


def predict_tumor(image_path, model, label_names=CLASS_NAMES):
    """
    Takes an image file path, preprocesses it, and predicts the tumour class with confidence.
    Also returns the second most likely class and its confidence.

    Args:
    - image_path (str): Path to the input image file (e.g., MRI scan).
    - model (tf.keras.Model): The loaded TensorFlow/Keras model for classification.
    - label_names (list): List of class names (default: CLASS_NAMES).

    Returns:
    - dict(tuple): Containing (top_class, top_confidence), (second_class, second_confidence).
    """
    # Preprocess the image
    image_tensor = preprocess_image(image_path)

    # Predict (TensorFlow model.predict returns numpy array)
    probs = model.predict(image_tensor)[0]  # Remove batch dimension

    values, indices = tf.math.top_k(probs, k=2)

    top_class = label_names[indices[0]]
    second_class = label_names[indices[1]]

    return {
        "top_class": (top_class, np.round(values[0] * 100, 2)),
        "second_class": (second_class, np.round(values[1] * 100, 2))
    }

def unfreeze_last_percent(base_model_, percent=0.30):
    """
    Unfreeze the last `percent` of layers in a Keras model.
    Example: percent=0.30 → unfreeze last 30% of layers.
    """

    total_layers = len(base_model_.layers)
    unfreeze_count = int(total_layers * percent)
    fine_tune_at = total_layers - unfreeze_count

    print(f"Total layers in model: {total_layers}")
    print(f"Unfreezing last {unfreeze_count} layers ({percent*100:.1f}%)")
    print(f"Fine-tuning starts at layer index: {fine_tune_at}")

    # Freeze layers before the cutoff
    for layer in base_model_.layers[:fine_tune_at]:
        layer.trainable = False

    # Unfreeze layers after the cutoff
    for layer in base_model_.layers[fine_tune_at:]:
        layer.trainable = True

    return fine_tune_at
