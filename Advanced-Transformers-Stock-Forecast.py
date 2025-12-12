"""
Time-Series Forecasting with a Custom Transformer Encoder in TensorFlow

This script:
1. Generates synthetic stock price data
2. Prepares the data for time-series forecasting
3. Builds a custom Transformer-based model
4. Trains the model
5. Plots predictions vs. true values
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Layer, Dense, LayerNormalization, Dropout


# -------------------------------
# Data generation & preparation
# -------------------------------

def generate_synthetic_stock_data(data_length: int = 2000,
                                  seed: int = 42) -> pd.DataFrame:
    """
    Generate a simple synthetic stock price time series:
    linear trend + Gaussian noise.
    """
    np.random.seed(seed)
    trend = np.linspace(100, 200, data_length)
    noise = np.random.normal(0, 2, data_length)
    synthetic_data = trend + noise

    data = pd.DataFrame(synthetic_data, columns=["Close"])
    return data


def create_dataset(data: np.ndarray, time_step: int = 1):
    """
    Convert a 1D time series into supervised data for sequence models.

    Args:
        data: np.ndarray of shape (N, 1), scaled time series.
        time_step: number of timesteps to use as input.

    Returns:
        X: (num_samples, time_step, 1)
        y: (num_samples,)
    """
    X, y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), 0])
        y.append(data[i + time_step, 0])
    X = np.array(X)
    y = np.array(y)
    return X, y


# -------------------------------
# Transformer components
# -------------------------------

class MultiHeadSelfAttention(Layer):
    def __init__(self, embed_dim: int, num_heads: int = 8):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads

        self.query_dense = Dense(embed_dim)
        self.key_dense = Dense(embed_dim)
        self.value_dense = Dense(embed_dim)
        self.combine_heads = Dense(embed_dim)

    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights

    def split_heads(self, x, batch_size):
        # (batch_size, seq_len, embed_dim) ->
        # (batch_size, num_heads, seq_len, projection_dim)
        x = tf.reshape(
            x, (batch_size, -1, self.num_heads, self.projection_dim)
        )
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]

        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)

        query = self.split_heads(query, batch_size)
        key = self.split_heads(key, batch_size)
        value = self.split_heads(value, batch_size)

        attention, _ = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(
            attention, (batch_size, -1, self.embed_dim)
        )
        output = self.combine_heads(concat_attention)
        return output


class TransformerBlock(Layer):
    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 ff_dim: int,
                 rate: float = 0.1):
        super().__init__()
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = tf.keras.Sequential(
            [
                Dense(ff_dim, activation="relu"),
                Dense(embed_dim),
            ]
        )
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)


class TransformerEncoder(Layer):
    def __init__(self,
                 num_layers: int,
                 embed_dim: int,
                 num_heads: int,
                 ff_dim: int,
                 rate: float = 0.1):
        super().__init__()
        self.num_layers = num_layers
        self.enc_layers = [
            TransformerBlock(embed_dim, num_heads, ff_dim, rate)
            for _ in range(num_layers)
        ]
        self.dropout = Dropout(rate)

    def call(self, inputs, training=False):
        x = self.dropout(inputs, training=training)
        for layer in self.enc_layers:
            x = layer(x, training=training)
        return x


# -------------------------------
# Plotting helper
# -------------------------------

def plot_predictions(true_values, predictions, time_step: int):
    plt.figure(figsize=(8, 6))
    plt.plot(true_values, label="True Data")
    plt.plot(
        np.arange(time_step, time_step + len(predictions)),
        predictions,
        label="Predictions",
    )
    plt.xlabel("Time")
    plt.ylabel("Stock Price")
    plt.legend()
    plt.title("Predictions vs True Data (Both Scaled Back)")
    plt.tight_layout()
    plt.show()


# -------------------------------
# Main routine
# -------------------------------

def main():
    # 1. Generate synthetic data
    data = generate_synthetic_stock_data(data_length=2000, seed=42)
    data.to_csv("stock_prices.csv", index=False)
    print("Synthetic stock_prices.csv created and loaded.")

    # 2. Load and scale
    values = data[["Close"]].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_values = scaler.fit_transform(values)

    # 3. Prepare supervised dataset
    time_step = 100
    X, y = create_dataset(scaled_values, time_step=time_step)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    print("Shape of X:", X.shape)
    print("Shape of y:", y.shape)

    # 4. Define model parameters
    embed_dim = 128
    num_heads = 8
    ff_dim = 512
    num_layers = 4

    # 5. Build Transformer model
    input_shape = (X.shape[1], X.shape[2])
    inputs = tf.keras.Input(shape=input_shape)
    x = Dense(embed_dim)(inputs)  # project to embedding dimension
    encoder = TransformerEncoder(num_layers, embed_dim, num_heads, ff_dim)
    x = encoder(x)
    x = tf.keras.layers.Flatten()(x)
    outputs = Dense(1)(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer="adam", loss="mse")

    model.summary()

    # 6. Train
    model.fit(X, y, epochs=20, batch_size=32, verbose=1)

    # 7. Predict and inverse scale
    predictions = model.predict(X)
    predictions_rescaled = scaler.inverse_transform(predictions)
    true_rescaled = scaler.inverse_transform(scaled_values.reshape(-1, 1))

    # 8. Plot
    plot_predictions(true_rescaled, predictions_rescaled, time_step=time_step)


if __name__ == "__main__":
    main()
