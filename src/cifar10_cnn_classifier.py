#=======================================================================================
# EXPERIMENTO 05 - CLASSIFICADOR COM REDE NEURAL CONVOLUCIONAL PARA O CONJUNTO CIFAR-10
#========================================================================================

import tensorflow as tf

from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------------------
#  1. CARREGAR O CONJUNTO DE DADOS CIFAR-10
# ---------------------------------------------------------------------------------------

(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# ---------------------------------------------------------------------------------------
#  2. NORMALIZAR OS VALORES DOS PIXELS NA FAIXA DE 0 a 1
# ---------------------------------------------------------------------------------------

train_images = train_images / 255.0
test_images  = test_images / 255.0

print(f"X_train shape: {train_images.shape}")
print(f"y_train shape: {train_labels.shape}")
print(f"X_test shape: {test_images.shape}")
print(f"y_test shape: {test_labels.shape}")

# ---------------------------------------------------------------------------------------
#  3. VISUALIZAR ALGUMAS AMOSTRAS
# ---------------------------------------------------------------------------------------

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(train_images[i])
    plt.xlabel(class_names[train_labels[i][0]])
plt.show()

# ---------------------------------------------------------------------------------------
#  4. DEFINIR A ARQUITETURA DO MODELO
# ---------------------------------------------------------------------------------------

model = models.Sequential()

# PROJETO 1

# model.add(layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu', input_shape=(32, 32, 3)))
# model.add(layers.MaxPooling2D(pool_size=(2, 2)))
# model.add(layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
# model.add(layers.MaxPooling2D(pool_size=(2, 2)))
# model.add(layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
# model.add(layers.Flatten())
# model.add(layers.Dense(units=64, activation='relu'))
# model.add(layers.Dense(units=10, activation='softmax'))

# model.summary()

# PROJETO 2


model.add(layers.Conv2D(filters=32, kernel_size=(3, 3), input_shape=(32, 32, 3), activation='relu', padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(filters=32, kernel_size=(3, 3), input_shape=(32, 32, 3), activation='relu', padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPool2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

model.add(layers.Conv2D(filters=64, kernel_size=(3, 3), input_shape=(32, 32, 3), activation='relu', padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(filters=64, kernel_size=(3, 3), input_shape=(32, 32, 3), activation='relu', padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPool2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

model.add(layers.Conv2D(filters=128, kernel_size=(3, 3), input_shape=(32, 32, 3), activation='relu', padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(filters=128, kernel_size=(3, 3), input_shape=(32, 32, 3), activation='relu', padding='same'))
model.add(layers.BatchNormalization())
model.add(layers.MaxPool2D(pool_size=(2, 2)))
model.add(layers.Dropout(0.25))

model.add(layers.Flatten())
model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dropout(0.25))
model.add(layers.Dense(10, activation='softmax'))

# ---------------------------------------------------------------------------------------
#  5. EXIBIR O DESENHO DE ARQUITETURA DO MODELO
# ---------------------------------------------------------------------------------------

model.summary()

# ---------------------------------------------------------------------------------------
#  6. COMPILAR O MODELO
# ---------------------------------------------------------------------------------------

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
    )

# ---------------------------------------------------------------------------------------
#  7. TREINAR O MODELO
# ---------------------------------------------------------------------------------------

history = model.fit(
    train_images, 
    train_labels, 
    epochs=50,
    validation_data=(test_images, test_labels)
    )


plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim([0.5, 1])
plt.legend(loc='lower right')
plt.show()

# ---------------------------------------------------------------------------------------
#  8. TESTAR O MODELO
# ---------------------------------------------------------------------------------------

test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)

