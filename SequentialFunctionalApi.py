import tensorflow as tf
import tensorflow.keras as keras

Version = tf.__version__
print("Version :", Version)

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(10, input_shape=(8,)))
model.add(Dense(10))
model.add(Dense(23))
model.add(Dense(14))
model.add(Dense(43))
model.add(Dense(1)) 

# The order of layers cant be change in Sequential api once set 

# Functional Api Model 

from tensorflow.keras import Model
from tensorflow.keras import Input
from tensorflow.keras.layers import Dense

x_in = Input(shape=(8,))
x=Dense(10)(x_in)
x_out = Dense(1)(x)

model = Model(inputs=x_in , outputs=x_out)
