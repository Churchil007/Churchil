import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import argparse

def predict_image(model_path, img_path, img_width=150, img_height=150):
    """
    Predicts the class of an image.

    Args:
        model_path (str): Path to the saved model.
        img_path (str): Path to the image to classify.
        img_width (int): The width of the images the model was trained on.
        img_height (int): The height of the images the model was trained on.

    Returns:
        str: The predicted class ('Cattle' or 'Buffalo').
    """
    model = tf.keras.models.load_model(model_path)

    img = image.load_img(img_path, target_size=(img_width, img_height))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.

    prediction = model.predict(img_array)

    if prediction[0][0] > 0.5:
        return "Cattle"
    else:
        return "Buffalo"

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Classify an image as Cattle or Buffalo.')
    parser.add_argument('model_path', type=str, help='Path to the trained model file (e.g., model.h5)')
    parser.add_argument('img_path', type=str, help='Path to the image to be classified')
    args = parser.parse_args()

    prediction = predict_image(args.model_path, args.img_path)
    print(f'The image is classified as: {prediction}')
