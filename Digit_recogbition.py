import os
import sys
import struct
import gzip

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

script_directory = os.path.dirname(os.path.abspath(__file__))
data_directory = script_directory
result_directory = os.path.join(script_directory, "results")
model_path = os.path.join(result_directory, "digit_ann.keras")

seed = 42
epochs = 10
batch_size = 128
validation_fraction = 0.1
holdout_test_size = 10_000
hidden_layers = (128, 64)


# Data loading and preprocessing

def _open(path):
    # open idx file also accepting a .gz version
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


def _exists(path):
    return os.path.exists(path) or os.path.exists(path + ".gz")


def read_idx_images(path):
    with _open(path) as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError(f"{path}: incomplete IDX header")
        magic, n, rows, columns = struct.unpack(">IIII", header)
        if magic != 2051:
            raise ValueError(f"{path}: not an IDX image file (magic={magic})")
        payload = f.read()
        expected = n * rows * columns
        if len(payload) != expected:
            raise ValueError(
                f"{path}: expected {expected} image bytes, found {len(payload)}"
            )
        data = np.frombuffer(payload, dtype=np.uint8)
    return data.reshape(n, rows, columns)


def read_IDX_labels(path):
    with _open(path) as t:
        header = t.read(8)
        if len(header) != 8:
            raise ValueError(f"{path}: incomplete IDX label header")
        magic, n = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"{path}: not an IDX label file (magic={magic})")
        payload = t.read()
        if len(payload) != n:
            raise ValueError(f"{path}: expected {n} labels, found {len(payload)}")
        return np.frombuffer(payload, dtype=np.uint8)


def stratified_holdout(x, y, size, seed):
    if size < 0 or size > len(y):
        raise ValueError("holdout size must be between 0 and the number of samples")
    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=10)
    exact = size * counts / len(y)
    take = np.floor(exact).astype(int)

    remaining = size - int(take.sum())
    for d in np.argsort(-(exact - take), kind="stable")[:remaining]:
        take[d] += 1
    test_IDX = []
    for digits in range(10):
        idx = np.flatnonzero(y == digits)
        test_IDX.append(rng.choice(idx, size=int(take[digits]), replace=False))
    test_IDX = np.concatenate(test_IDX)
    mask = np.zeros(len(y), dtype=bool)
    mask[test_IDX] = True
    return (x[~mask], y[~mask]), (x[mask], y[mask])


def load_minst():
    tr_images = os.path.join(data_directory, "train-images.idx3-ubyte")
    tr_labels = os.path.join(data_directory, "train-labels.idx1-ubyte")
    te_images = os.path.join(data_directory, "t10k-images.idx3-ubyte")
    te_labels = os.path.join(data_directory, "t10k-labels.idx1-ubyte")

    if _exists(tr_images) and _exists(tr_labels):
        x_train, y_train = read_idx_images(tr_images), read_IDX_labels(tr_labels)
        if len(x_train) != len(y_train):
            raise ValueError(
                f"Training data mismatch: {len(x_train)} images and "
                f"{len(y_train)} labels"
            )
        if _exists(te_images) and _exists(te_labels):
            x_test, y_test = read_idx_images(te_images), read_IDX_labels(te_labels)
            if len(x_test) != len(y_test):
                raise ValueError(
                    f"Test data mismatch: {len(x_test)} images and "
                    f"{len(y_test)} labels"
                )
            source = "local MNIST files (official train + 10k test set)"
        else:
            (x_train, y_train), (x_test, y_test) = stratified_holdout(
                x_train, y_train, holdout_test_size, seed
            )
            source = (
                "local MNIST training files:"
                f"{holdout_test_size} images are being held as test set"
            )
    else:
        from tensorflow.keras.datasets import mnist
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        source = "keras built-in mnist loader"
    return (x_train, y_train), (x_test, y_test), source


load_mnist = load_minst


def preprocesses(x):
    return (x.astype("float32") / 255.0).reshape(len(x), -1)


preprocess = preprocesses


# Custom real-world image preprocessing (MNIST-style normalization)

def preprocess_custom_image(image_source):
    """
    Converts any user image (path, file-like object, or PIL Image) into
    a centered 28x28 white-on-black MNIST-compatible array.
    """
    if isinstance(image_source, Image.Image):
        img = image_source.convert("L")
    elif isinstance(image_source, (str, os.PathLike)):
        if not os.path.exists(image_source):
            raise FileNotFoundError(f"Image not found: {image_source}")
        img = Image.open(image_source).convert("L")
    else:
        img = Image.open(image_source).convert("L")
    arr = np.array(img, dtype=np.float32)

    # 1. Detect background brightness from image borders; invert if light background
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(border_pixels) > 127:
        arr = 255.0 - arr

    # 2. Remove background noise / shadows via adaptive thresholding & contrast stretch
    low = np.percentile(arr, 40)
    high = np.max(arr)
    if high - low < 15:
        raise ValueError("Image appears blank or has almost no contrast.")
    arr = np.clip((arr - low) / (high - low) * 255.0, 0, 255)
    arr[arr < 55] = 0.0  # suppress faint paper grain

    # 3. Crop tightly around the foreground ink
    ys, xs = np.nonzero(arr > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Could not detect any digit strokes in the image.")
    cropped = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # 4. Resize so longest side is 20px (preserving aspect ratio, just like MNIST)
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = np.array(
        Image.fromarray(cropped.astype(np.uint8)).resize(
            (new_w, new_h), Image.Resampling.LANCZOS
        ),
        dtype=np.float32,
    )

    # 5. Place onto a 28x28 canvas and shift by center-of-mass
    canvas = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    total_mass = canvas.sum()
    if total_mass > 0:
        grid_y, grid_x = np.indices((28, 28))
        com_y = (grid_y * canvas).sum() / total_mass
        com_x = (grid_x * canvas).sum() / total_mass
        shift_y = int(round(14.0 - com_y))
        shift_x = int(round(14.0 - com_x))
        canvas = np.roll(canvas, shift=(shift_y, shift_x), axis=(0, 1))

    flattened = (canvas / 255.0).reshape(1, 784)
    return flattened, canvas.astype(np.uint8), img


def predict_custom_image(image_path, model=None):
    from tensorflow import keras

    if model is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run training first!"
            )
        model = keras.models.load_model(model_path)

    x_input, processed_28x28, original_img = preprocess_custom_image(image_path)
    probs = model.predict(x_input, verbose=0)[0]

    top3_idx = np.argsort(-probs)[:3]
    pred_digit = int(top3_idx[0])
    confidence = float(probs[pred_digit])

    print("\n" + "=" * 46)
    print(f"Image           : {os.path.basename(image_path)}")
    print(f"Predicted Digit : {pred_digit} ({confidence * 100:.2f}% confidence)")
    print("-" * 46)
    print("Top 3 guesses:")
    for rank, idx in enumerate(top3_idx, start=1):
        print(f"  {rank}. Digit {idx}: {probs[idx] * 100:.2f}%")
    print("=" * 46)

    # Save a side-by-side preview of Original vs. 28x28 AI Input
    os.makedirs(result_directory, exist_ok=True)
    preview_path = os.path.join(result_directory, "last_prediction.png")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(original_img, cmap="gray")
    axes[0].set_title("Your Input Image")
    axes[0].axis("off")

    axes[1].imshow(processed_28x28, cmap="gray")
    axes[1].set_title(f"AI View (28x28)\nPred: {pred_digit} ({confidence:.1%})")
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(preview_path, dpi=150)
    plt.close(fig)
    print(f"Preview saved to: {preview_path}\n")
    return model


# Model creation and training

def build_mdle():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(seed)
    model = keras.Sequential(name="digit_ANN")
    model.add(layers.Input(shape=(784,)))
    for units in hidden_layers:
        model.add(layers.Dense(units, activation="relu"))
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


build_model = build_mdle


def train_modle(model, x_train, y_train):
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_fraction,
        verbose=2,
    )
    return history.history


train_model = train_modle


# Evaluation of the model

def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def plot_curves(history, path):
    epoch_numbers = range(1, len(history["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epoch_numbers, history["accuracy"], marker="o", label="training")
    ax[0].plot(epoch_numbers, history["val_accuracy"], marker="o", label="validation")
    ax[0].set_title("Accuracy")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("accuracy")
    ax[1].plot(epoch_numbers, history["loss"], marker="o", label="training")
    ax[1].plot(epoch_numbers, history["val_loss"], marker="o", label="validation")
    ax[1].set_title("Loss (cross-entropy)")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("loss")

    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion matrix (test set)")
    ax.set_xlabel("predicted digit")
    ax.set_ylabel("true digit")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(images, y_true, y_pred, probs, indices, title, path, colour):
    indices = list(indices)
    n = len(indices)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "No examples available", ha="center", va="center")
        ax.axis("off")
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return
    columns = 5
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.2, rows * 2.5))
    axes = np.atleast_1d(axes).ravel()
    for ax, i in zip(axes, indices):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(
            f"true: {y_true[i]} pred: {y_pred[i]}\n"
            f"conf {probs[i, y_pred[i]]:.1%}",
            fontsize=9,
            color=colour,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(indices):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_cofusion(cm, k=8):
    pairs = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j]
    pairs.sort(reverse=True)
    return pairs[:k]


top_confusions = top_cofusion


def analyse_report(history, probs, x_test_raw, y_test, source, out_directory=None):
    if out_directory is None:
        out_directory = result_directory
    os.makedirs(out_directory, exist_ok=True)
    y_pred = probs.argmax(axis=1)
    acc = float((y_pred == y_test).mean())
    cm = confusion_matrix(y_test, y_pred)
    row_totals = cm.sum(axis=1)
    per_class = np.divide(
        cm.diagonal(),
        row_totals,
        out=np.zeros(len(row_totals), dtype=float),
        where=row_totals != 0,
    )

    plot_curves(history, os.path.join(out_directory, "training_curves.png"))
    plot_confusion_matrix(cm, os.path.join(out_directory, "confusion_matrix.png"))

    rng = np.random.default_rng(seed)
    correct = np.flatnonzero(y_pred == y_test)
    wrong = np.flatnonzero(y_pred != y_test)
    ok_idx = rng.choice(correct, size=min(15, len(correct)), replace=False)

    wrong_sorted = wrong[np.argsort(-probs[wrong, y_pred[wrong]])]
    bad_idx = wrong_sorted[:15]
    plot_examples(
        x_test_raw,
        y_test,
        y_pred,
        probs,
        ok_idx,
        "correctly classified test images",
        os.path.join(out_directory, "correct_examples.png"),
        "green",
    )
    plot_examples(
        x_test_raw,
        y_test,
        y_pred,
        probs,
        bad_idx,
        "wrongly classified test images",
        os.path.join(out_directory, "misclassified_examples.png"),
        "red",
    )

    line = []
    line.append("Handwritten digit recognition - ANN result so far")
    line.append("=" * 52)
    line.append(f"data source       : {source}")
    line.append(f"test images       : {len(y_test)}")
    line.append(f"architecture      : 784-> {'->'.join(map(str, hidden_layers))} -> 10")
    line.append(f"epochs            : {len(history['loss'])} / {epochs}")
    line.append(f"batch size        : {batch_size}")
    line.append(f"final train acc   : {history['accuracy'][-1]:.4f}")
    line.append(f"final val acc     : {history['val_accuracy'][-1]:.4f}")
    line.append(f"test accuracy     : {acc:.4f} ({acc*100:.2f}%)")
    line.append(f"misclassified     : {len(wrong)} of {len(y_test)}")
    line.append(f"target(proposed)  : >= 95% -> {'met' if acc >= 0.95 else 'not met'}")
    line.append("")
    line.append("per-digit accuracy: ")
    for digits in range(10):
        line.append(f"digit {digits}: {per_class[digits]*100:.6f}")
    line.append("")
    line.append("most frequently confused pairs (true -> predicted):")

    for coutn, t, p in top_cofusion(cm):
        line.append(f" {t} -> {p}: {coutn} times")
    tect = "\n".join(line)

    with open(os.path.join(out_directory, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(tect + "\n")
    np.savetxt(
        os.path.join(out_directory, "confusion_matrix.csv"),
        cm,
        fmt="%d",
        delimiter=",",
    )
    print("\n" + tect)
    return acc, cm


analyse_and_report = analyse_report


def train_pipeline():
    os.makedirs(result_directory, exist_ok=True)
    (x_train_raw, y_train), (x_test_raw, y_test), source = load_minst()
    print(f"data: {source}")
    print(f"train images : {len(x_train_raw)}, test images: {len(x_test_raw)}")

    x_train, x_test = preprocesses(x_train_raw), preprocesses(x_test_raw)

    modle = build_mdle()
    modle.summary()
    history = train_modle(modle, x_train, y_train)

    probs = modle.predict(x_test, verbose=0)
    analyse_report(history, probs, x_test_raw, y_test, source)

    modle.save(model_path)
    print(f"\nall outputs saved in: {result_directory}")
    return modle


def interactive_predict_loop(model=None):
    print("\n--- Real-Time Digit Prediction ---")
    print("Tip: Drag & drop an image file into this terminal, or paste its path.\n")
    while True:
        raw_path = input("Image path (or 'q' to quit): ").strip().strip('"').strip("'")
        if raw_path.lower() in {"q", "quit", "exit"}:
            print("Exiting...")
            break
        if not raw_path:
            continue
        try:
            model = predict_custom_image(raw_path, model=model)
        except Exception as e:
            print(f"Error: {e}\n")

        again = input("Test another image? [Y/n]: ").strip().lower()
        if again in {"n", "no", "q", "quit", "exit"}:
            print("Exiting...")
            break
        print()


def main():
    # Allow direct CLI usage: python Digit_recogbition.py path/to/digit.png
    if len(sys.argv) > 1:
        predict_custom_image(sys.argv[1])
        return

    # If a trained model already exists, ask whether to predict or retrain
    if os.path.exists(model_path):
        print("Found existing trained model:", model_path)
        print("  [1] Predict a custom digit image (real-time)")
        print("  [2] Retrain the model from scratch")
        choice = input("Choose an option (1 or 2): ").strip()
        if choice == "2":
            model = train_pipeline()
            interactive_predict_loop(model)
        else:
            interactive_predict_loop()
    else:
        model = train_pipeline()
        interactive_predict_loop(model)


if __name__ == "__main__":
    main()