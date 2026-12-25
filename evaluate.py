
import tensorflow as tf
import matplotlib.pyplot as plt

(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_test = x_test / 255.0

model = tf.keras.models.load_model("results/digit_model.keras")

loss, accuracy = model.evaluate(x_test, y_test)

print("Test Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)

predictions = model.predict(x_test[:10])

plt.figure(figsize=(12, 5))

for i in range(10):
    predicted_digit = predictions[i].argmax()

    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Actual: {y_test[i]}\nPredicted: {predicted_digit}")
    plt.axis("off")

plt.tight_layout()
plt.show()
