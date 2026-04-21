import tensorflow as tf
from tensorflow import keras
import numpy as np

# Corrected: Wrapped the Dense layer in a list []
model = tf.keras.Sequential([tf.keras.layers.Dense(units=1, input_shape=[1])])

# Compile the model
model.compile(optimizer="sgd", loss="mean_squared_error")

# Provide the data
xs = np.array([-1.0, 0.0, 0.1, 2.0, 3.0, 4.0], dtype="float")
ys = np.array([-3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype="float")

# Train the neural network
model.fit(xs, ys, epochs=500)

# Make a prediction
input_data = np.array([10.0])
print(model.predict(input_data))