"""Feature-based baselines and a compact 1D convolutional network."""
import numpy as np


def extract_features(x):
    return np.concatenate([x.mean(axis=1), x.std(axis=1), x.min(axis=1), x.max(axis=1), np.sqrt(np.mean(x*x, axis=1))], axis=1)


def make_baseline(name, seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    if name == "forest":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    raise ValueError(name)


def make_cnn(seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(128, 6)),
        tf.keras.layers.Conv1D(32, 7, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(), tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64, 5, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(), tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.GlobalAveragePooling1D(), tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(.25), tf.keras.layers.Dense(6, activation="softmax")])
