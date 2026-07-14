import json
import h5py
from keras.models import model_from_json

MODEL = "safehop_emotion_model.h5"

with h5py.File(MODEL, "r") as f:
    config = f.attrs["model_config"]
    if isinstance(config, bytes):
        config = config.decode("utf-8")

cfg = json.loads(config)

# Remove unsupported keys recursively
def patch(obj):
    if isinstance(obj, dict):
        obj.pop("optional", None)
        obj.pop("batch_shape", None)
        obj.pop("renorm", None)
        obj.pop("renorm_clipping", None)
        obj.pop("renorm_momentum", None)

        for v in obj.values():
            patch(v)

    elif isinstance(obj, list):
        for item in obj:
            patch(item)

patch(cfg)

patched_json = json.dumps(cfg)

print("Building model...")
model = model_from_json(patched_json)

print("Loading weights...")
model.load_weights(MODEL)

print("Saving...")
model.save("safehop_emotion_model_fixed.keras")

print("Done!")