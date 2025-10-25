# CLASIFICACIÓN MULTICLASE - RNA CONV (FER_2013)
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

#dtsets
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'archive/train', image_size=(48,48), color_mode='grayscale', batch_size=32
)
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'archive/test', image_size=(48,48), color_mode='grayscale', batch_size=32
)

class_names = train_ds.class_names
print("Clases:", class_names)

#normalización
train_ds = train_ds.map(lambda x,y: (x/255.0, y))
test_ds = test_ds.map(lambda x,y: (x/255.0, y))


model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(48,48,1)),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(class_names), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()


history = model.fit(train_ds, validation_data=test_ds, epochs=10)


y_true, y_pred = [], []
for images, labels in test_ds:
    preds = np.argmax(model.predict(images), axis=1)
    y_pred.extend(preds)
    y_true.extend(labels.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Accuracy
accuracy = np.mean(y_pred == y_true)
print(f"Accuracy CNN: {accuracy:.4f}")

# Precision
for i, cname in enumerate(class_names):
    tp = np.sum((y_pred == i) & (y_true == i))
    fp = np.sum((y_pred == i) & (y_true != i))
    fn = np.sum((y_pred != i) & (y_true == i))
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    print(f"Clase {cname}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")

# Matriz de confusión manual
num_classes = len(class_names)
cm = np.zeros((num_classes, num_classes), dtype=int)
for t, p in zip(y_true, y_pred):
    cm[t, p] += 1

plt.figure(figsize=(6,5))
plt.imshow(cm, cmap='Blues')
plt.title("Matriz de Confusión - CNN")
plt.xlabel("Predicción")
plt.ylabel("Etiqueta Real")
plt.colorbar()
plt.show()

# Curvas de entrenamiento
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Test')
plt.title("Accuracy CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Test')
plt.title("Loss CNN")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()


def dataset_to_array(dataset):
    X, y = [], []
    for images, labels in dataset:
        X.extend(images.numpy().reshape(images.shape[0], -1))
        y.extend(labels.numpy())
    return np.array(X), np.array(y)

X_train, y_train = dataset_to_array(train_ds)
X_test, y_test = dataset_to_array(test_ds)

# KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
accuracy_knn = np.mean(y_pred_knn == y_test)
print(f"Accuracy KNN: {accuracy_knn:.4f}")

# SVM 
svm = SVC(kernel='linear')
svm.fit(X_train[:5000], y_train[:5000])
y_pred_svm = svm.predict(X_test[:1000])
accuracy_svm = np.mean(y_pred_svm == y_test[:1000])
print(f"Accuracy SVM (subset): {accuracy_svm:.4f}")


plt.figure(figsize=(12,4))
for i, (images, labels) in enumerate(test_ds.take(1)):
    for j in range(10):
        plt.subplot(2,5,j+1)
        plt.imshow(images[j].numpy().reshape(48,48), cmap='gray')
        plt.title(f"Pred: {class_names[y_pred[j]]}")
        plt.axis('off')
plt.show()

