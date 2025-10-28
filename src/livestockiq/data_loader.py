import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(train_dir, validation_dir, img_width=150, img_height=150, batch_size=32):
    """
    Loads and preprocesses the image data.

    Args:
        train_dir (str): Path to the training data directory.
        validation_dir (str): Path to the validation data directory.
        img_width (int): The width to resize images to.
        img_height (int): The height to resize images to.
        batch_size (int): The batch size for training.

    Returns:
        tuple: A tuple containing the training and validation data generators.
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    validation_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='binary'
    )

    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(img_width, img_height),
        batch_size=batch_size,
        class_mode='binary'
    )

    return train_generator, validation_generator
