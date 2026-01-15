import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os

# ===== CONFIG =====
MODEL_PATH = "fruit_model.keras"

# 🔴 CHANGE THIS PATH IF NEEDED
IMG_PATH = "image-testing/Banana-Single.jpg"   # example: images/images.jpeg

IMG_SIZE = (100, 100)

# MUST MATCH TRAINING CLASS ORDER
classes = ['apple fruit', 'banana fruit', 'cherry fruit']

# ===== CHECK IMAGE EXISTS =====
if not os.path.exists(IMG_PATH):
    raise FileNotFoundError(f"Image not found: {IMG_PATH}")

# ===== LOAD MODEL =====
model = tf.keras.models.load_model(MODEL_PATH)

# ===== LOAD & PREPROCESS IMAGE =====
img = image.load_img(IMG_PATH, target_size=IMG_SIZE)
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ===== PREDICT =====
prediction = model.predict(img_array)
class_index = np.argmax(prediction)
confidence = prediction[0][class_index] * 100
fruit_name = classes[class_index]

# ===== DISPLAY IMAGE =====
plt.imshow(image.load_img(IMG_PATH))
plt.title(f"{fruit_name} ({confidence:.2f}%)")
plt.axis("off")
plt.show()

# ===== PRINT RESULT =====
print("Raw prediction:", prediction)
print(f"🍎 Detected Fruit: {fruit_name}")
print(f"✅ Confidence: {confidence:.2f}%")
