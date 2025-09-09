# 🖼️ Image Classification with Deep Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-CNN-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> A comprehensive deep learning project featuring two distinct image classification approaches: CNN from scratch for CIFAR-10 and Transfer Learning for Oxford Pet Dataset classification.

## 🌟 Overview

This repository contains two powerful image classification implementations:

1. **CIFAR-10 Classification**: A custom Convolutional Neural Network built from scratch to classify images into 10 different categories
2. **Oxford Pet Classification**: A transfer learning approach using pre-trained MobileNetV2 for pet breed classification

Both models demonstrate different deep learning techniques and showcase the versatility of neural networks in computer vision tasks.

## ✨ Features

- 🚀 **Dual Classification Systems**: CIFAR-10 custom CNN + Oxford Pets transfer learning
- 🔄 **Transfer Learning**: Leverages pre-trained MobileNetV2 for efficient training
- 📊 **Data Augmentation**: Advanced image augmentation techniques for better generalization
- 🎯 **Multi-class Classification**: CIFAR-10 (10 classes) and Pet breeds classification
- 📈 **Training Visualization**: Real-time training progress and data exploration
- 💻 **Easy Implementation**: Clean, well-documented code structure
- 🔍 **Model Analysis**: Comprehensive model summaries and performance evaluation

## 🎯 Project Components

### 1. CIFAR-10 Classification
- **Dataset**: 60,000 32x32 color images in 10 classes
- **Classes**: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck
- **Architecture**: Custom CNN with Conv2D, MaxPooling2D, and Dense layers
- **Training**: 10 epochs with Adam optimizer

### 2. Oxford Pet Classification
- **Dataset**: Oxford-IIIT Pet Dataset with 37 pet categories
- **Approach**: Transfer Learning with MobileNetV2
- **Architecture**: Pre-trained MobileNetV2 + Custom classification head
- **Training**: Fine-tuning with RMSprop optimizer

## 🏗️ Architecture Details

### CIFAR-10 CNN Architecture
```
Input (32, 32, 3)
    ↓
Conv2D(32, 3x3) + ReLU
    ↓
MaxPooling2D(2x2)
    ↓
Conv2D(64, 3x3) + ReLU
    ↓
MaxPooling2D(2x2)
    ↓
Conv2D(64, 3x3) + ReLU
    ↓
Flatten()
    ↓
Dense(64) + ReLU
    ↓
Dense(10) - Output
```

### Oxford Pet Transfer Learning Architecture
```
MobileNetV2 (Frozen)
    ↓
GlobalAveragePooling2D()
    ↓
Dense(1) - Binary Classification
```

## 📋 Requirements

```txt
tensorflow>=2.8.0
keras>=2.8.0
numpy>=1.21.0
matplotlib>=3.5.0
tensorflow-datasets>=4.4.0
PIL>=8.3.0
```

## 🚀 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/pavan-2030/Image-Classification.git
   cd Image-Classification
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Datasets

### CIFAR-10 Dataset
- **Total Images**: 60,000 (50,000 train + 10,000 test)
- **Image Size**: 32×32 pixels
- **Classes**: 10 categories
- **Format**: RGB color images
- **Source**: Automatically downloaded via Keras

### Oxford-IIIT Pet Dataset  
- **Total Images**: ~7,000 images
- **Classes**: 37 pet breeds
- **Image Size**: Variable (resized to 160×160)
- **Split**: 80% train, 10% validation, 10% test
- **Source**: TensorFlow Datasets

## 🔧 Usage

### Running CIFAR-10 Classification

```python
import tensorflow as tf
from keras import datasets, layers, models

# Load and preprocess data
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
train_images, test_images = train_images / 255.0, test_images / 255.0

# Create and train model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10)
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Train the model
history = model.fit(train_images, train_labels, epochs=10, 
                   validation_data=(test_images, test_labels))
```

### Running Oxford Pet Classification

```python
import tensorflow as tf
import tensorflow_datasets as tfds

# Load dataset
(raw_train, raw_validation, raw_test), metadata = tfds.load(
    'oxford_iiit_pet',
    split=['train[:80%]', 'train[80%:90%]', 'train[90%:]'],
    with_info=True,
    as_supervised=True
)

# Create transfer learning model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1)
])

# Compile and train
model.compile(
    optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.0001),
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=['accuracy']
)
```

## 🎨 Data Augmentation

The project includes sophisticated data augmentation techniques:

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=40,        # Random rotation ±40°
    width_shift_range=0.2,    # Horizontal shift
    height_shift_range=0.2,   # Vertical shift  
    shear_range=0.2,          # Shear transformation
    zoom_range=0.2,           # Random zoom
    horizontal_flip=True,     # Random horizontal flip
    fill_mode='nearest'       # Fill strategy
)
```

## 📈 Model Performance

### CIFAR-10 CNN
| Metric | Performance |
|--------|-------------|
| **Architecture** | Custom CNN |
| **Parameters** | ~1.2M |
| **Training Epochs** | 10 |
| **Optimizer** | Adam |
| **Loss Function** | Sparse Categorical Crossentropy |

### Oxford Pet Classification
| Metric | Performance |
|--------|-------------|
| **Architecture** | MobileNetV2 + Custom Head |
| **Parameters** | ~2.3M (trainable: ~1,281) |
| **Training Epochs** | 3 |
| **Optimizer** | RMSprop (lr=0.0001) |
| **Loss Function** | Binary Crossentropy |

## 🔍 Class Labels

### CIFAR-10 Classes
```python
class_names = [
    "airplane", "automobile", "bird", "cat", "deer", 
    "dog", "frog", "horse", "ship", "truck"
]
```

### Data Preprocessing
- **CIFAR-10**: Pixel normalization (0-1 scale)
- **Oxford Pets**: Normalization (-1 to 1 scale) + Resize to 160×160

## 📁 Project Structure

```
Image-Classification/
├── cifar10_classification.py    # CIFAR-10 CNN implementation
├── oxford_pets_transfer.py      # Transfer learning implementation
├── data_augmentation.py         # Image augmentation utilities
├── requirements.txt             # Project dependencies
├── README.md                   # Project documentation
└── models/                     # Saved model files
    ├── cifar10_model.h5
    └── oxford_pets_model.h5
```

## ⚙️ Configuration Parameters

### CIFAR-10 Model
```python
INPUT_SHAPE = (32, 32, 3)
NUM_CLASSES = 10
EPOCHS = 10
BATCH_SIZE = 32
```

### Oxford Pets Model  
```python
IMG_SIZE = 160
INPUT_SHAPE = (160, 160, 3)
BATCH_SIZE = 32
SHUFFLE_BUFFER_SIZE = 1000
BASE_LEARNING_RATE = 0.0001
INITIAL_EPOCHS = 3
```

## 🔬 Key Features Implemented

- **Custom CNN Architecture**: Built from scratch for CIFAR-10
- **Transfer Learning**: Leveraging pre-trained MobileNetV2
- **Data Augmentation**: Comprehensive image transformation pipeline
- **Model Evaluation**: Performance metrics and validation
- **Visualization**: Training progress and sample predictions
- **Batch Processing**: Efficient data loading and processing

## 🛠️ Advanced Techniques Used

1. **Normalization**: Different scaling strategies for each dataset
2. **Transfer Learning**: Frozen base model with custom classification head
3. **Data Augmentation**: Rotation, shifting, shearing, zooming, and flipping
4. **Batch Processing**: Efficient memory usage with batched data loading
5. **Model Freezing**: Preventing base model weight updates during initial training

## 📚 Learning Outcomes

This project demonstrates:
- Building CNNs from scratch
- Implementing transfer learning
- Data preprocessing and augmentation
- Model compilation and training
- Performance evaluation techniques
- Working with different dataset formats

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Adding model evaluation metrics visualization
- Implementing fine-tuning for transfer learning
- Adding more data augmentation techniques  
- Creating prediction utilities
- Adding model saving/loading functionality

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Pavan**
- GitHub: [@pavan-2030](https://github.com/pavan-2030)

## 🙏 Acknowledgments

- **TensorFlow/Keras Team** for the excellent deep learning framework
- **CIFAR-10 Dataset** creators for the benchmark dataset
- **Oxford-IIIT Pet Dataset** team for the comprehensive pet classification dataset
- **MobileNetV2** authors for the efficient pre-trained model
- **TensorFlow Datasets** for easy dataset access

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Check TensorFlow documentation
- Review Keras tutorials for additional examples

---

⭐ **If this project helped you learn about image classification, please star the repository!** ⭐
