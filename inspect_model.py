import tensorflow as tf
try:
    model = tf.keras.models.load_model('./model/emotion_little_vgg_2.h5', compile=False)
    print("Model loaded successfully.")
    print(f"Input shape: {model.input_shape}")
    model.summary()
except Exception as e:
    print(f"Error: {e}")
