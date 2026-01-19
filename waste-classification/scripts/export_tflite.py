import argparse
import os

import tensorflow as tf


def main(model_path: str, output_path: str) -> None:
    model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    print("Saved TFLite model to", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best_model.keras")
    parser.add_argument("--output", default="models/waste_classifier.tflite")
    args = parser.parse_args()
    main(args.model, args.output)
