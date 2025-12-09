import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

print("TensorFlow version:", tf.__version__)

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# Display sample images
n_rows = 4
n_cols = 10
plt.figure(figsize=(n_cols * 1.2, n_rows * 1.2))
for row in range(n_rows):
    for col in range(n_cols):
        index = n_cols * row + col
        plt.subplot(n_rows, n_cols, index + 1)
        plt.imshow(X_train[index], cmap="binary", interpolation="nearest")
        plt.axis('off')
        plt.title(class_names[y_train[index]], fontsize=8)
plt.subplots_adjust(wspace=0.3, hspace=0.5)
plt.show()


# Sandals = 5 and Ankle boots = 9
train_reshape = X_train.reshape((X_train.shape[0], 784))
train_sandals = train_reshape[y_train == 5]
train_ankle_boots = train_reshape[y_train == 9]

# Combine sandals and ankle boots
trainsandals = np.concatenate([train_sandals, train_ankle_boots])

# Create labels
target_sandals = np.ones((len(train_sandals), 1))
target_ankle_boots = np.zeros((len(train_ankle_boots), 1))
targetsandals = np.concatenate([target_sandals, target_ankle_boots])

# Merge into one table
merged = np.concatenate([trainsandals, targetsandals], axis=1)

# Shuffle rows
rng = np.random.default_rng(seed=101)
rng.shuffle(merged)

# Train/test split
sample_sz = int(len(merged) * 0.8)
train, test = merged[:sample_sz], merged[sample_sz:]

X_trainsandals = train[:, :-1]
y_trainsandals = train[:, -1:].flatten()

X_testsandals = test[:, :-1]
y_testsandals = test[:, -1:].flatten()

# Reshape back to a 28x28 image
X_trainsandals = X_trainsandals.reshape((-1, 28, 28))
X_testsandals = X_testsandals.reshape((-1, 28, 28))

print("Train set size:", X_trainsandals.shape)
print("Test set size:", X_testsandals.shape)

# Build model
tf.keras.backend.clear_session()
tf.random.set_seed(101)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.LayerNormalization(),
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(5, activation='relu'),
    tf.keras.layers.Dense(1)  # raw score, using MSE
])

model.summary()

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-2)
model.compile(
    loss='mse',
    optimizer=optimizer,
    metrics=[tf.keras.metrics.MeanAbsoluteError()]
)

# Train the model
history = model.fit(
    X_trainsandals, y_trainsandals,
    epochs=5,
    validation_data=(X_testsandals, y_testsandals)
)

# Evaluate predictions
raw_preds = model.predict(X_testsandals[:100])

# Convert model outputs to classes (0 or 1)
preds = [1.0 if p[0] >= 0.5 else 0.0 for p in raw_preds]
labels = y_testsandals[:100]

# precision = true positive / predicted positive
# recall = true positive / actual positive
true_pos = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
all_pos_preds = sum(preds)
all_pos_labels = sum(labels)

precision = true_pos / all_pos_preds if all_pos_preds > 0 else 0
recall = true_pos / all_pos_labels if all_pos_labels > 0 else 0

print(f"precision={precision*100:.0f}%  recall={recall*100:.0f}%")
