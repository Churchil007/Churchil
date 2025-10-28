import argparse
from .data_loader import load_data
from .model import create_model

def main(train_dir, validation_dir, model_path, epochs, steps_per_epoch, validation_steps):
    """
    Main function to train the model.
    """
    train_generator, validation_generator = load_data(train_dir, validation_dir)

    model = create_model()

    model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=validation_steps
    )

    model.save(model_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train the image classification model.')
    parser.add_argument('train_dir', type=str, help='Path to the training data directory.')
    parser.add_argument('validation_dir', type=str, help='Path to the validation data directory.')
    parser.add_argument('model_path', type=str, help='Path to save the trained model.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train for.')
    parser.add_argument('--steps_per_epoch', type=int, default=62, help='Steps per epoch.')
    parser.add_argument('--validation_steps', type=int, default=25, help='Validation steps.')
    args = parser.parse_args()

    main(args.train_dir, args.validation_dir, args.model_path, args.epochs, args.steps_per_epoch, args.validation_steps)
