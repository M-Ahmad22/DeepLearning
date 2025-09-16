import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout 
from tensorflow.keras.optimizers import Adam , RMSprop

# MLP MultiLayerPerceptron is the fully connected Model, this may calls overfitting, it is also know as feetforward neural network, maily used in logistic Regression

# import The Dataset 
from tensorflow.keras.datasets import mnist 
# Splitting the DataSet into training and testing sets
(x_train , y_train),(x_test,y_test) =mnist.load_data()
# checking the label Distribution in test Set 
unique , counts = np.unique(y_test , return_counts=True)\
    # This give the result with the datatypes Hard to Read 
# print("Test has:", dict(zip(unique, counts)))

# So We Cast the dictionary first in python datatype not the numpy datatype { /// np.int64(980) /// }
result = {int(u): int(c) for u, c in zip(unique, counts)}
print("Test has : ", result)

# visualize the DataSet 

indexes = np.random.randint(0,x_train.shape[0], size =25)
num_classes = len(np.unique(y_train))
images = x_train[indexes]
labels = y_train[indexes]

import matplotlib.pyplot as plt 

# IT is for the jupyter notebook to show the plot in the notebook itself
# %matplotlib inline 

plt.figure(figsize = (8,8))
# Maping all the random images selected in the ndex by rand function 
for i in range (len(indexes)):
    plt.subplot(5,5,i+1)
    image = images[i]
    
    plt.imshow(image, cmap = 'gray')
    plt.axis('off')
    plt.title(labels[i])
    
# Giving a cleaner look to the Image     
plt.tight_layout(pad=0.3)    
plt.show()
# plt.savefig("mnist-samples.png")
plt.close('all')

from tensorflow.keras.utils import to_categorical, plot_model
# we has to do the one hot label encoding for the categoriesLabel

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# tensor applies to scalers, vectors, so we will calculate image dimension, image scaling, image size by tranforming, DataPreprocessing
# normalization of data 

# convert 2d image to 1d

    # Checking DataSet Shape And Pixel 
print("Shape Of X-Train :", x_train.shape)
print("Max Of X-Train :", x_train[1:].max())

    # Flattens the Image to 1D 
image_size = x_train.shape[1]
input_size = image_size*image_size
x_train = np.reshape(x_train,[-1,input_size])
# normalizing the values to 0-1
x_train = x_train.astype('float32')/255.0

x_test = np.reshape(x_test,[-1,input_size])
x_test = x_test.astype('float32')/255.0
# Flatten images: 28x28 → 784 As We Know about the mnist so we can do it directly 
# x_train = x_train.reshape(60000, 784).astype("float32") / 255.0
# x_test = x_test.reshape(10000, 784).astype("float32") / 255.0


# Network Parameters ....
Batch_size = 128
hidden_units = 256
dropout = 0.45

# Model Structure/Architecture 

model = Sequential([
    Dense(hidden_units, input_dim = input_size),
    Activation('relu'),
    Dropout(dropout),
    Dense(hidden_units),
    Activation('relu'),
    Dropout(dropout),
    Dense(num_classes),
    Activation('softmax')
])

print("Model Summary : ", model.summary())

plot_model(model, to_file='nlp.mnist.png' , show_shapes=True, show_layer_names=True)

# Training of Model 
model.compile(
    loss='categorical_crossentropy', 
    optimizer = 'adam',
    metrics = ['accuracy']
)

# model fitting 
model.fit(x_train,y_train, epochs = 20, batch_size = Batch_size)

# loss and accuracy 
loss , acc = model.evaluate(x_test,y_test, batch_size=Batch_size)
print((f"Test Loss: {loss :.4f}, Test Accuracy: {acc*100 :.2f}%"))

# regularization 

from tensorflow.keras.regularizers import l2
model.add(Dense(hidden_units, kernel_regularizer=l2(0.001),input_dim=input_size))
model.add(Dense(num_classes))
model.add(Activation('softmax'))

# summary 
model.summary()

# compile model 
model.compile(loss='categorical_crossentropy' ,optimizer = 'adam' , metrics = ['accuracy'])

# fit model 
model.fit(x_train, y_train, epochs=20, batch_size=Batch_size, validation_split=0.1)

# again accuracy and loss 
print("Loss, Accuracy After Regularization")
loss , acc = model.evaluate(x_test,y_test, batch_size=Batch_size)
print((f"Test Loss: {loss :.4f}, Test Accuracy: {acc*100 :.2f}%"))