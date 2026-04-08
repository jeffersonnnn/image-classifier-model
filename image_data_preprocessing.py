import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

def load_image_data(directory, image_size):
    images = []
    labels = []
    for label in os.listdir(directory):
        for filename in os.listdir(os.path.join(directory, label)):
            img = Image.open(os.path.join(directory, label, filename))
            img = img.resize((image_size, image_size))
            img = np.array(img)
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)

def split_data(images, labels, test_size=0.2):
    return train_test_split(images, labels, test_size=test_size, random_state=42)