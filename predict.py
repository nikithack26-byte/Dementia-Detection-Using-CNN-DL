import sys, json
import numpy as np
import tensorflow as tf

if len(sys.argv) < 2:
    print('Usage: python predict.py "path/to/image.jpg"')
    raise SystemExit(1)

model = tf.keras.models.load_model("model/dementia_model.keras")
with open("model/class_names.json") as f:
    classes = json.load(f)

img = tf.keras.utils.load_img(sys.argv[1], target_size=(128,128), color_mode="rgb")
arr = tf.keras.utils.img_to_array(img)[None, ...]
probs = model.predict(arr, verbose=0)[0]
for idx in np.argsort(probs)[::-1]:
    print(f"{classes[idx]}: {probs[idx]*100:.2f}%")
print("Academic demonstration only—not a medical diagnosis.")
