import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
(x_train, y_train), _ = tf.keras.datasets.mnist.load_data()

# Normalize to [-1, 1]
x_train = (x_train.astype("float32") / 255.0 - 0.5) * 2
x_train = x_train[..., None]

dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)) \
    .shuffle(1024).batch(64)

latent_dim = 100
num_classes = 10

# ======================
# Generator
# ======================
noise_in = layers.Input(shape=(latent_dim,))
label_in = layers.Input(shape=(1,), dtype="int32")

label_emb = layers.Flatten()(
    layers.Embedding(num_classes, latent_dim)(label_in)
)

x = layers.Concatenate()([noise_in, label_emb])
x = layers.Dense(7 * 7 * 128)(x)
x = layers.Reshape((7, 7, 128))(x)

x = layers.Conv2DTranspose(64, 4, strides=2, padding="same", activation="relu")(x)
out = layers.Conv2DTranspose(1, 4, strides=2, padding="same", activation="tanh")(x)

generator = tf.keras.Model([noise_in, label_in], out)

# ======================
# Discriminator
# ======================
img_in = layers.Input(shape=(28, 28, 1))
label_in = layers.Input(shape=(1,), dtype="int32")

label_emb = layers.Embedding(num_classes, 28 * 28)(label_in)
label_emb = layers.Reshape((28, 28, 1))(label_emb)

x = layers.Concatenate()([img_in, label_emb])

x = layers.Conv2D(64, 4, strides=2, padding="same", activation="relu")(x)
x = layers.Conv2D(128, 4, strides=2, padding="same", activation="relu")(x)

x = layers.Flatten()(x)
out = layers.Dense(1)(x)

discriminator = tf.keras.Model([img_in, label_in], out)

# ======================
# Loss & Optimizers
# ======================
loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)

g_opt = tf.keras.optimizers.Adam(0.0002, 0.5)
d_opt = tf.keras.optimizers.Adam(0.0002, 0.5)

# ======================
# Training Step
# ======================
@tf.function
def train_step(real_imgs, real_labels):
    bs = tf.shape(real_imgs)[0]

    # Expand labels for discriminator
    real_labels = tf.expand_dims(real_labels, 1)

    # Random noise + labels
    noise = tf.random.normal((bs, latent_dim))
    rand_labels = tf.random.uniform((bs, 1), 0, num_classes, dtype=tf.int32)

    # ------------------
    # Train Discriminator
    # ------------------
    with tf.GradientTape() as d_tape:
        fake_imgs = generator([noise, rand_labels], training=True)

        real_out = discriminator([real_imgs, real_labels], training=True)
        fake_out = discriminator([fake_imgs, rand_labels], training=True)

        d_loss = loss_fn(tf.ones_like(real_out), real_out) + \
                 loss_fn(tf.zeros_like(fake_out), fake_out)

    d_grads = d_tape.gradient(d_loss, discriminator.trainable_variables)
    d_opt.apply_gradients(zip(d_grads, discriminator.trainable_variables))

    # ------------------
    # Train Generator
    # ------------------
    noise = tf.random.normal((bs, latent_dim))
    rand_labels = tf.random.uniform((bs, 1), 0, num_classes, dtype=tf.int32)

    with tf.GradientTape() as g_tape:
        fake_imgs = generator([noise, rand_labels], training=True)
        fake_out = discriminator([fake_imgs, rand_labels], training=True)

        g_loss = loss_fn(tf.ones_like(fake_out), fake_out)

    g_grads = g_tape.gradient(g_loss, generator.trainable_variables)
    g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))

    return d_loss, g_loss

# ======================
# Training Loop
# ======================
for epoch in range(1, 11):
    for real_imgs, real_labels in dataset:
        d_loss, g_loss = train_step(real_imgs, real_labels)

    print(f"Epoch {epoch}: D={d_loss:.4f}, G={g_loss:.4f}")

    # Generate samples (one per class)
    noise = tf.random.normal((10, latent_dim))
    labels = tf.constant(np.arange(10).reshape(-1, 1), dtype=tf.int32)
    gen_imgs = generator([noise, labels], training=False)
    gen_imgs = 0.5 * gen_imgs + 0.5  # scale to [0,1]

    plt.figure(figsize=(12, 3))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(gen_imgs[i].numpy().reshape(28, 28), cmap="gray")
        plt.title(str(i))
        plt.axis("off")

    plt.suptitle(f"Generated Samples per Class (Epoch {epoch})")
    plt.tight_layout()
    plt.show()
