import unittest
from unittest.mock import patch, MagicMock
import numpy as np
from src.livestockiq.predict import predict_image

class TestPredict(unittest.TestCase):

    @patch('tensorflow.keras.models.load_model')
    @patch('tensorflow.keras.preprocessing.image.load_img')
    @patch('tensorflow.keras.preprocessing.image.img_to_array')
    def test_predict_image_cattle(self, mock_img_to_array, mock_load_img, mock_load_model):
        """
        Tests that a high prediction value returns 'Cattle'.
        """
        # Mock the model to return a high value (for Cattle)
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.9]])
        mock_load_model.return_value = mock_model

        # Mock the image loading functions
        mock_load_img.return_value = MagicMock()
        mock_img_to_array.return_value = np.zeros((150, 150, 3))

        prediction = predict_image('dummy_model_path', 'dummy_img_path')
        self.assertEqual(prediction, "Cattle")
        mock_load_model.assert_called_with('dummy_model_path')


    @patch('tensorflow.keras.models.load_model')
    @patch('tensorflow.keras.preprocessing.image.load_img')
    @patch('tensorflow.keras.preprocessing.image.img_to_array')
    def test_predict_image_buffalo(self, mock_img_to_array, mock_load_img, mock_load_model):
        """
        Tests that a low prediction value returns 'Buffalo'.
        """
        # Mock the model to return a low value (for Buffalo)
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.1]])
        mock_load_model.return_value = mock_model

        # Mock the image loading functions
        mock_load_img.return_value = MagicMock()
        mock_img_to_array.return_value = np.zeros((150, 150, 3))

        prediction = predict_image('dummy_model_path', 'dummy_img_path')
        self.assertEqual(prediction, "Buffalo")
        mock_load_model.assert_called_with('dummy_model_path')


if __name__ == '__main__':
    unittest.main()
