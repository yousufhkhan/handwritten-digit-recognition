# Handwritten Digit Recognition Using a Basic ANN
CSL-325 Artificial Intelligence Lab, Fall 2026

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit web app for interactive digit prediction and model evaluation |
| `Digit_recogbition.py` | Core pipeline: load data, preprocess, build/train the ANN, evaluate, examine results |
| `extract_mnist.py` | (Optional) converts the IDX files to PNG images, one folder per digit. Not needed for training |
| `train-images.idx3-ubyte`, `train-labels.idx1-ubyte` | MNIST training data (copy them into this folder) |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Streamlit server configuration |

## How to run

### Streamlit Web App
1. `pip install -r requirements.txt` (TensorFlow supports Python 3.9-3.12+)
2. `streamlit run app.py`

On first launch, if `results/digit_ann.keras` is not present, the app automatically trains the ANN using Keras's built-in MNIST loader (~1 minute) and caches it.

### Deploying to Streamlit Community Cloud
1. Push this repository to GitHub (ensuring `app.py`, `Digit_recogbition.py`, `requirements.txt`, and `.streamlit/config.toml` are committed).
2. On [share.streamlit.io](https://share.streamlit.io), select your repository and branch, and set **Main file path** to `app.py`.

### CLI Training & Prediction
1. Put the two MNIST files in this folder, next to `Digit_recogbition.py`.
2. `pip install -r requirements.txt`
3. `python Digit_recogbition.py`

No GPU needed; training takes about a minute on a laptop.

## Test set
Only the 60,000 training files are used here, so 10,000 images (stratified, fixed seed) are held out as
the test set. The remaining 50,000 are split 90/10 by Keras into training (45,000) and validation (5,000).
If you add `t10k-images.idx3-ubyte` and `t10k-labels.idx1-ubyte` to the folder, the official 10,000-image
test set is used instead. If no data files are present, the Keras built-in loader is used (needs internet once).

## Model
`784 inputs -> Dense(128, ReLU) -> Dense(64, ReLU) -> Dense(10, Softmax)`
Adam optimizer, cross-entropy loss, 10 epochs, batch size 128.

## Outputs (in `results/`)
- `metrics.txt` - test accuracy, per-digit accuracy, most confused digit pairs
- `training_curves.png` - training vs validation accuracy and loss
- `confusion_matrix.png` / `.csv`
- `correct_examples.png` - random correctly classified test images
- `misclassified_examples.png` - the most confident mistakes, with true and predicted labels
- `digit_ann.keras` - the trained model

## Mapping to the proposal
| Proposal item | Where |
|---|---|
| Normalize to 0-1, flatten to 784 | `preprocess()` |
| ANN 784-128-64-10, ReLU + softmax | `build_model()` |
| Adam, cross-entropy, ~10 epochs, validation split | `build_model()`, `train_model()` |
| Test accuracy, confusion matrix, curves | `analyse_and_report()`, `plot_curves()`, `plot_confusion_matrix()` |
| Correct / incorrect examples with labels | `plot_examples()` |
| Which digits are confused (e.g. 4 vs 9) | `top_confusions()` -> `metrics.txt` |
