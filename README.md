# Animal Identification with a CNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NKEMBEH/ANIMAL_IDENTICATION/blob/main/animal_identification_cnn.ipynb)

This project builds a Convolutional Neural Network (CNN) that looks at a photo of an animal and predicts which species it is.

## How it works

1. **Load the images** – one folder per animal, plus a text file with the list of animal names.
2. **Prepare the images** – resize every image to 224 × 224 pixels and scale pixel values to 0–1.
3. **Data augmentation** – small random rotations, shifts and flips, so the model sees more variety.
4. **Build the CNN**:
   - 3 blocks of `Conv2D` + `MaxPooling2D` (32, 64 and 128 filters)
   - `Flatten` → `Dense(128)` → `Dropout(0.5)` → `Dense(num_classes, softmax)`
5. **Train** with the Adam optimizer and categorical cross-entropy for 40 epochs.
6. **Predict** on new test images and show each image with its predicted name.

## Results

| Measure | Value |
|---|---|
| Training accuracy (last epoch, with augmentation) | 39% |
| Accuracy on the training images (no augmentation) | 66% |

**Note:** the 66% was measured on the same images used for training, so it is not a true test score. To get a fair score, keep a separate test split (for example with `train_test_split`, which is already imported in the notebook).

## Ideas to improve

- Hold out a validation/test set and report accuracy on it.
- Use transfer learning (for example MobileNetV2 or ResNet50 pretrained on ImageNet), which usually gives much higher accuracy on small animal datasets.
- Train for more epochs with early stopping.

## How to run

The notebook was written for **Google Colab** and reads data from Google Drive:

- `/content/drive/MyDrive/animals/animals/` – one folder of images per animal
- `/content/drive/MyDrive/name_of_the_ animals.txt` – one animal name per line
- `/content/drive/MyDrive/test_animals/` – new images to predict

Click the **Open in Colab** badge above and run the cells from top to bottom. The first cell connects your Google Drive. Change the paths above if your data is somewhere else.

The code was checked with TensorFlow 2.22 / Keras 3 (current Colab versions).

Main libraries: TensorFlow/Keras, OpenCV, NumPy, scikit-learn, Matplotlib. To run outside Colab: `pip install -r requirements.txt`.

## License

[MIT](LICENSE)
