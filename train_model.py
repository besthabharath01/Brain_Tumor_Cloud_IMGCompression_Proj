import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import os

print("Checking folders...")
print("Train exists:", os.path.exists("dataset/train"))
print("Test exists:", os.path.exists("dataset/test"))

print("Train subfolders:", os.listdir("dataset/train"))
print("Test subfolders:", os.listdir("dataset/test"))

print("Tumor count:", len(os.listdir("dataset/train/tumor")))
print("No Tumor count:", len(os.listdir("dataset/train/no_tumor")))

# ---------------------------
# 1. Dataset Paths
# ---------------------------

train_dir = "dataset/train"
test_dir = "dataset/test"

# ---------------------------
# 2. Data Preprocessing
# ---------------------------

train_datagen = ImageDataGenerator(
    rescale=1./255,
    
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

# ---------------------------
# 3. Build CNN Model (From Scratch)
# ---------------------------

model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))

model.add(Dense(1, activation='sigmoid'))

# ---------------------------
# 4. Compile Model
# ---------------------------

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ---------------------------
# 5. Train Model
# ---------------------------

history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=10
)

# ---------------------------
# 6. Save Model
# ---------------------------

os.makedirs("models", exist_ok=True)
model.save("models/custom_cnn_model")

print("Model training completed and saved successfully!")

# ---------------------------
# 7. Plot Accuracy Graph
# ---------------------------

# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
# plt.legend()
# plt.title("Model Accuracy")
# plt.show()
