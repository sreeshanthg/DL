import tensorflow as tf 
import matplotlib.pyplot as plt 
from tensorflow.keras import datasets, layers, models 
 
# ------------------------ 
# 1) Data 
# ------------------------ 
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data() 
x_train, x_test = x_train.astype("float32")/255.0, 
x_test.astype("float32")/255.0 
 
class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck'] 
 
# Visualize 25 samples 
plt.figure(figsize=(10,10)) 
for i in range(25): 
    plt.subplot(5,5,i+1) 
    plt.xticks([]); plt.yticks([]); plt.grid(False) 
    plt.imshow(x_train[i]) 
    plt.xlabel(class_names[y_train[i, 0]]) 
plt.show() 
 
# ------------------------ 
# 2) Model 
# ------------------------ 
model = models.Sequential([ 
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(32,32,3)), 
    layers.MaxPooling2D((2,2)), 
    layers.Conv2D(64, (3,3), activation="relu"), 
    layers.MaxPooling2D((2,2)), 
    layers.Conv2D(64, (3,3), activation="relu"), 
    layers.Flatten(), 
    layers.Dense(64, activation="relu"), 
    layers.Dense(10) # logits 
]) 
 
 
model.summary() 
model.compile( 
    optimizer="adam", 
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), 
    metrics=["accuracy"] 
) 
 
# ------------------------ 
# 3) Train 
# ------------------------ 
history = model.fit( 
    x_train, y_train, 
    epochs=10, 
    validation_data=(x_test, y_test), 
    verbose=1 
) 
 
# ------------------------ 
# 4) Plot + Evaluate 
# ------------------------ 
plt.figure(figsize=(7,4)) 
plt.plot(history.history["accuracy"], label="train_acc") 
plt.plot(history.history["val_accuracy"], label="val_acc") 
plt.xlabel("Epoch"); plt.ylabel("Accuracy") 
plt.ylim([0.5, 1.0]) 
plt.legend(loc="lower right") 
plt.show() 
 
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2) 
print("Test accuracy:", test_acc) 