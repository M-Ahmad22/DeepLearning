import tensorflow as tf 
import tensorflow_datasets as tfds 
# Loading the Citrus Leave dataSet and the metadata with Other Info and shuffling
data , meta = tfds.load('citrus_leaves', with_info=True, split='train', shuffle_files=True)
# we dont need the full dataset but the small batch to check the data augmentation 
data = data.batch(32)


import matplotlib.pyplot as plt

fig, ax = plt.subplots(3,3, sharex= True, sharey=True, figsize=(6,6))

for sample in data.take(1):
    images , labels = sample["image"], sample["label"]
    for i in range(3):
        for j in range(3):
            ax[i][j].imshow(images[i*3+j].numpy().astype("uint8"))
            ax[i][j].set_title(meta.features['label'].int2str(labels[i*3+j]))
        
plt.show()


# keras pre processing layer is used to change the image aspects size zoom, contract color and all as the function seperatly adn too as the intial layers on our model 

out_height, out_width = 128 , 256

resize = tf.keras.layers.Resizing(out_height, out_width)
height = tf.keras.layers.RandomHeight(0.3)
width = tf.keras.layers.RandomWidth(0.3)
zoom = tf.keras.layers.RandomZoom(0.3)
Rotate = tf.keras.layers.RandomRotation(factor=0.3)
crop = tf.keras.layers.RandomCrop(out_height, out_width)
flip = tf.keras.layers.RandomFlip("horizontal_and_vertical")
contrast = tf.keras.layers.RandomContrast(factor=0.2)


fig, ax = plt.subplots(6,3, sharex= True, sharey=True, figsize=(10,10))

for sample in data.take(1):
    images , labels = sample["image"], sample["label"]
    for i in range(3):
            ax[0][i].imshow(images[i].numpy().astype("uint8"))
            ax[0][i].set_title('orignal')
            # Resize 
            ax[1][i].imshow(resize(images[i].numpy().astype("uint8")))
            ax[1][i].set_title('Resize')
            # height 
            img_float = tf.cast(images[i], tf.float32) / 255.0  
            aug_img = height(tf.expand_dims(img_float, 0))  
            ax[2][i].imshow(tf.squeeze(aug_img)) 
            ax[2][i].set_title("Random Height")
            # zoom 
            ax[3][i].imshow(zoom(images[i].numpy().astype("uint8")))
            ax[3][i].set_title('zoom')
            # crop 
            ax[4][i].imshow(crop(images[i].numpy().astype("uint8")))
            ax[4][i].set_title('crop')
            # # contrast 
            img = tf.cast(images[i] ,tf.float32)/255.0
            aug_img = contrast (tf.expand_dims(img_float, 0))  
            ax[5][i].imshow(tf.squeeze( aug_img))
            ax[5][i].set_title('contrast')
        
plt.show()
 
 
# One of the Way to add the layers to add in your Model 
# just and idea 
# # we can use the layer in the model as the initial layers 
from tensorflow.keras.models import Sequential

model = Sequential()

model.add(RandomCrop())
model.add(RandomFlip())
