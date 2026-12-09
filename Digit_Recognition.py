# Implementing the Neural Network to recogrnize digit via giving a picture 
# representing certain digit .. We are using the Softmax Activation via which we will be able 
# to predict the no. represented in the image .. 0,1,2,3,4,5,6,7,8,9.
# if the one with hihgher prediction will be sent in the o/p that this is the output we observed

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Input
from keras.datasets import mnist
#Specified the model with 2 hidden layers and 1 ouput layer
(X, Y), (X_test, Y_test) = mnist.load_data()

X = X.reshape(-1, 784) / 255.0
X_test = X_test.reshape(-1, 784) / 255.0


model=Sequential([
    Input(shape=(784,)),
    Dense(units=25,activation='relu'),
    Dense(units=15,activation='relu'),
    Dense(units=10,activation='linear')
])

#specify the Loss and Cost 

from keras.losses import SparseCategoricalCrossentropy

model.compile(
    optimizer='adam',
    loss=SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

#Train on the data to minimize J(w,b) i.e Cost function

model.fit(X,Y,epochs=10)
# Show the input image the model will receive
import matplotlib.pyplot as plt

i = 15   # change only this number to pick a different image

# Show the input image
plt.imshow(X_test[i].reshape(28, 28), cmap="gray")
plt.title("Label: " + str(Y_test[i]))
plt.show()

# Predict on the same image
logits = model.predict(X_test[i:i+1])
probs = tf.nn.softmax(logits)
print("Predicted digit:", np.argmax(probs))
print("Actual digit:", Y_test[i])

print("Confidence:", round(float(np.max(probs)) * 100, 1), "%")