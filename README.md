# 🍎 Automated Fruit Classification System

**Week 7: Implementation – Image Processing & CNN**

---

## 📌 Project Overview
This project implements an **Automated Fruit Classification System** using **Image Processing** and a **Convolutional Neural Network (CNN)**. The system classifies fruits such as **Apple, Banana, and Cherry** from input images.

**Real-world applications:**
- Smart agriculture
- Supermarket fruit sorting
- Quality inspection systems

---

## 🧠 Methodology

### Image Processing Techniques
- Image resizing to 100×100 pixels
- Pixel normalization (0–1 range)
- Convolution layers for feature extraction
- Max pooling for dimensionality reduction
- Data augmentation (rotation, zoom, flipping)

### Expected Outcome
- Accurate fruit classification
- Automated recognition system
- Can be extended to real-time detection

---

## 📁 Dataset Structure
```
images/
 ├── apple fruit/
 ├── banana fruit/
 └── cherry fruit/
```

Each folder represents one class.

---

## 🏗️ Project Structure
```
PythonProject1
 ├── images/
 ├── images.jpeg
 ├── train_fruit.py
 ├── detect_fruit.py
 ├── fruit_model.keras
 └── README.md
```

---

## ⚙️ Technologies Used
- Python 3
- TensorFlow / Keras
- NumPy
- Matplotlib
- PyCharm IDE

---

## 🧪 Training
**File:** train_fruit.py  
- Loads dataset  
- Applies data augmentation  
- Trains CNN  
- Saves trained model  

---

## 🔍 Detection
**File:** detect_fruit.py  
- Loads trained model  
- Predicts fruit from image  
- Displays image with result and confidence  

---

## ✅ Advantages
- Fully automated
- Simple and efficient
- Extendable to more fruits

---

## 🚀 Future Enhancements
- Real-time camera detection
- Bounding box detection
- GUI or mobile app

---

## 🎓 Conclusion
This project demonstrates how deep learning and image processing can be combined to build an automated fruit classification system suitable for smart agriculture applications.
