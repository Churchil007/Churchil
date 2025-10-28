import unittest
import tensorflow as tf
from src.livestockiq.model import create_model

class TestModel(unittest.TestCase):

    def test_create_model(self):
        """
        Tests that the create_model function returns a valid Keras model.
        """
        model = create_model()
        self.assertIsInstance(model, tf.keras.models.Sequential)
        self.assertEqual(len(model.layers), 9)
        self.assertEqual(model.input_shape, (None, 150, 150, 3))
        self.assertEqual(model.output_shape, (None, 1))

if __name__ == '__main__':
    unittest.main()
