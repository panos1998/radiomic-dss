"""Load and score with the research stacked radiomics checkpoint."""

from hashlib import file_digest
from io import BytesIO
from pathlib import Path
from threading import Lock

MODEL_VERSION = "stacked-bce-attn-20261014-s123-f2"
CHECKPOINT = Path(__file__).with_name("models") / f"{MODEL_VERSION}.keras"
CHECKPOINT_SHA256 = "37b9fc5de5538d6e21dd8306d464020c9b6efcf718632cddec7004782184ca65"
SLICE_SHAPE = (224, 224, 93)
BATCH_SIZE = 8
MAX_STACKED_PNG_BYTES = 16 * 1024**2
MAX_SOURCE_PIXELS = 16_777_216

_model = None
_inference_lock = Lock()


def load_model():
    import tensorflow as tf

    class InferenceIdentity(tf.keras.layers.Layer):
        def call(self, inputs, training=False):
            if training is not None and training is not False:
                raise ValueError("This layer is for inference only")
            return inputs

    with CHECKPOINT.open("rb") as checkpoint:
        if file_digest(checkpoint, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise RuntimeError("Stacked radiomics checkpoint checksum mismatch")

    model = tf.keras.models.load_model(
        CHECKPOINT,
        compile=False,
        safe_mode=True,
        custom_objects={
            "Radiomics>RadiomicGPUAugmentation": InferenceIdentity,
            "RadiomicGPUAugmentation": InferenceIdentity,
        },
    )
    if tuple(model.inputs[0].shape) != (None, *SLICE_SHAPE) or tuple(
        model.outputs[0].shape
    ) != (None, 1):
        raise RuntimeError("Unexpected stacked radiomics model shape")
    return model



def decode_png_slice(png):
    from PIL import Image

    if len(png) > MAX_STACKED_PNG_BYTES:
        raise ValueError("PNG exceeds the 16 MiB limit")
    with Image.open(BytesIO(png)) as image:
        if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Each file must be a single-frame PNG")
        if image.width * image.height > MAX_SOURCE_PIXELS:
            raise ValueError("PNG exceeds the 16 megapixel limit")
        image.verify()
    with Image.open(BytesIO(png)) as image:
        return image.convert("L").resize(SLICE_SHAPE[:2], Image.Resampling.BILINEAR).tobytes()


def predict_stacks(stacks):
    import numpy as np
    import tensorflow as tf

    global _model
    with _inference_lock:
        if _model is None:
            _model = load_model()

        batch = np.empty((min(BATCH_SIZE, len(stacks)), *SLICE_SHAPE), dtype=np.float32)
        slice_scores = []
        for offset in range(0, len(stacks), BATCH_SIZE):
            chunk = stacks[offset:offset + BATCH_SIZE]
            for index, stack in enumerate(chunk):
                pixels = np.frombuffer(stack, dtype=np.uint8).reshape(SLICE_SHAPE)
                np.divide(pixels, np.float32(255), out=batch[index], dtype=np.float32)

            inputs = tf.nest.pack_sequence_as(_model.input, [batch[:len(chunk)]])
            scores = np.asarray(_model(inputs, training=False))
            if scores.shape != (len(chunk), 1) or not np.isfinite(scores).all():
                raise RuntimeError("Stacked radiomics model returned invalid slice scores")
            slice_scores.extend(scores[:, 0].tolist())

    return slice_scores, float(np.mean(slice_scores, dtype=np.float64))
