import unittest
import os
import shutil
from src.livestockiq.data_loader import load_data
from tensorflow.keras.preprocessing.image import DirectoryIterator

class TestDataLoader(unittest.TestCase):

    def setUp(self):
        """
        Set up a temporary directory structure for testing.
        """
        self.temp_dir = 'temp_test_data'
        os.makedirs(os.path.join(self.temp_dir, 'train', 'cattle'), exist_ok=True)
        os.makedirs(os.path.join(self.temp_dir, 'train', 'buffalo'), exist_ok=True)
        os.makedirs(os.path.join(self.temp_dir, 'validation', 'cattle'), exist_ok=True)
        os.makedirs(os.path.join(self.temp_dir, 'validation', 'buffalo'), exist_ok=True)
        # Create dummy image files
        from PIL import Image
        import numpy as np
        for folder in ['train/cattle', 'train/buffalo', 'validation/cattle', 'validation/buffalo']:
            img_path = os.path.join(self.temp_dir, folder, '1.jpg')
            img = Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8))
            img.save(img_path)


    def tearDown(self):
        """
        Remove the temporary directory after tests.
        """
        shutil.rmtree(self.temp_dir)

    def test_load_data(self):
        """
        Tests that the load_data function returns valid data generators.
        """
        train_dir = os.path.join(self.temp_dir, 'train')
        validation_dir = os.path.join(self.temp_dir, 'validation')
        train_generator, validation_generator = load_data(train_dir, validation_dir)
        self.assertIsInstance(train_generator, DirectoryIterator)
        self.assertIsInstance(validation_generator, DirectoryIterator)
        self.assertEqual(train_generator.num_classes, 2)
        self.assertEqual(validation_generator.num_classes, 2)


if __name__ == '__main__':
    unittest.main()
