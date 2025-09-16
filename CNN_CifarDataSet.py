import tensorflow as tf 
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical, plot_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout ,Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall

import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

print(f"Shape of x_train :{x_train.shape}")
print(f"Shape of y_train :{y_train.shape}")
print(f"Shape of x_test :{x_test.shape}")
print(f"Shape of y_test :{y_test.shape}")

# oneHotEncoding 
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Normalize the data
x_trainNorm = x_train.astype('float32') / 255.0
x_testNorm = x_test.astype('float32') / 255.0

model_seq = Sequential()
# modelParameters 

# modelStructure
model_seq.add(Input(shape=(32,32,3)))
model_seq.add(Conv2D(32, (3,3), activation ='relu' ))
model_seq.add(MaxPooling2D(pool_size=(2,2)))
model_seq.add(Conv2D(32, (3,3), activation ='relu', padding='same' ))
model_seq.add(MaxPooling2D(pool_size=(2,2)))
model_seq.add(Conv2D(64, (2,2), activation ='relu', padding='same' ))
model_seq.add(MaxPooling2D(pool_size=(2,2)))
model_seq.add(Conv2D(64, (2,2), activation ='relu', padding='same' ))
model_seq.add(MaxPooling2D(pool_size=(2,2)))
model_seq.add(Flatten())
model_seq.add(Dropout(0.3))
model_seq.add(Dense(128, activation='relu'))
model_seq.add(Dropout(0.3))
model_seq.add(Dense(64, activation='relu'))
model_seq.add(Dropout(0.3))
model_seq.add(Dense(10, activation='softmax'))

model_seq.summary()

plot_model(model_seq, to_file='nlp.Cifar10.png' , show_shapes=True, show_layer_names=True)

model_seq.compile(
    optimizer='adam',
    loss = 'categorical_crossentropy',
    # metrics = ['accuracy']
    metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
)

training_history = model_seq.fit (x_trainNorm , y_train, epochs=30, batch_size=128, validation_data=(x_testNorm, y_test), verbose=1)

# saving model Wight and structure 
from tensorflow.keras.models import model_from_json
# Writting model File 
model_json = model_seq.to_json() 
with open('CNNmodel.json' , 'w') as json_file: 
    json_file.write (model_json) 
    
    model_seq.save_weights('CNN_Weight_model.weights.h5') 
    
# reading model file    
json_file = open('CNNmodel.json' , 'r')
loaded_model_json = json_file.read()
json_file.close()
loaded_model = model_from_json(loaded_model_json)
loaded_model.summary()
loaded_model.load_weights('CNN_Weight_model.weights.h5')

# Pridiction and Comparision 
Predict = loaded_model.predict(x_testNorm)
print("Prediction of Loaded Model x_testNorm : ", Predict )

import numpy as np
import pandas as pd 

labels_test_predicted = np.argmax(Predict,1)
print("Prediction of Loaded Model labels_test_predicted : ", labels_test_predicted )

print(pd.crosstab(np.argmax(y_test , axis =1 ), labels_test_predicted))




import matplotlib.pyplot as plt
ind = 7102
sample_image = x_testNorm[ind,:,:,:]
pixels = sample_image.reshape((32,32,3))
plt.imshow(pixels , cmap='gray')
plt.show()

print("Real Label : ",np.argmax(y_test[ind]) )
print("Predicted Label : ",np.argmax(labels_test_predicted[ind]) )


# Perfomance Curve Visualiztion 
def show_performance_curve(training_result, metric, metric_label):
    train_perf = training_result.history[str(metric)]
    validation_perf = training_result.history['val_' + str(metric)]

    plt.plot(train_perf, label=metric_label)
    plt.plot(validation_perf, label='val_' + str(metric))

    # check if curves intersect
    intersection_idx = np.argwhere(np.isclose(train_perf, validation_perf, atol=1e-2)).flatten()
    if intersection_idx.size > 0:
        idx = intersection_idx[0]
        intersection_value = train_perf[idx]
        plt.axvline(x=idx, color='r', linestyle='--', label='Intersection')
        plt.annotate(f'Optimal Value: {intersection_value:.4f}',
                     xy=(idx, intersection_value),
                     xycoords='data',
                     fontsize=10,
                     color='green')

    plt.xlabel('Epoch')
    plt.ylabel(metric_label)
    plt.legend(loc='lower right')
    plt.show()

show_performance_curve(training_history, 'accuracy', 'accuracy')
show_performance_curve(training_history, 'recall', 'recall')
show_performance_curve(training_history, 'precision', 'precision')


# Confusion Matrix 

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Use the trained model on normalized test data
test_predictions = loaded_model.predict(x_testNorm)
test_predicted_labels = np.argmax(test_predictions, axis=1)
test_true_labels = np.argmax(y_test, axis=1)

# Confusion matrix
cm = confusion_matrix(test_true_labels, test_predicted_labels)
cmd = ConfusionMatrixDisplay(confusion_matrix=cm)
cmd.plot(include_values=True, cmap='viridis', xticks_rotation='horizontal')
plt.show()
