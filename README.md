Handwritten Digit Recognition (0-9) using TensorFlow and Keras

A small project that recognizes handwritten digits from 0 to 9 using a simple neural network. It is trained on the MNIST dataset and shows the input image, the predicted digit, and the model's confidence.

Features
Trains a neural network on 60,000 handwritten digit images
Shows the selected input image using Matplotlib
Predicts the digit (0-9) for any image from the test set
Displays the prediction confidence in percentage
Technologies Used
Python 3.12
TensorFlow
Keras
NumPy
Matplotlib
Dataset

The project uses the MNIST dataset, which is built into Keras and downloads automatically on the first run.

60,000 training images
10,000 test images
Each image is 28 x 28 pixels (grayscale)
Labels are digits from 0 to 9
Model Architecture
Layer	Units	Activation
Input	784	-
Hidden Layer 1	25	ReLU
Hidden Layer 2	15	ReLU
Output Layer	10	Linear (Softmax applied at prediction)
Loss function: Sparse Categorical Crossentropy (from_logits=True)
Optimizer: Adam
Epochs: 10
How It Works
The MNIST dataset is loaded and each 28 x 28 image is flattened into 784 values.
Pixel values are scaled from 0-255 to 0-1.
The model is trained on the training images.
An image is chosen from the test set using its index i.
The image is displayed with Matplotlib.
The model predicts the digit. Softmax converts the output into probabilities, and the digit with the highest probability is the final answer.
