import struct
import os
import gzip
from PIL import Image

def open_mnist_file(filepath):
    if not os.path.exists(filepath) and os.path.exists(filepath + '.gz'):
        filepath = filepath + '.gz'
    
    if filepath.endswith('.gz'):
        return gzip.open(filepath, 'rb')
    else:
        return open(filepath, 'rb')

def convert_mnist_to_images(image_file, label_file, output_dir):
    # Read label file
    with open_mnist_file(label_file) as f:
        magic, num_items = struct.unpack(">II", f.read(8))
        labels = f.read()

    # Read image file
    with open_mnist_file(image_file) as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        image_data = f.read()

    # Create output directories for digits 0-9
    for i in range(10):
        os.makedirs(os.path.join(output_dir, str(i)), exist_ok=True)

    # Extract and save each image into its respective digit folder
    image_size = rows * cols
    for idx in range(num_items):
        label = labels[idx]
        start = idx * image_size
        end = start + image_size
        img_bytes = image_data[start:end]

        # Convert bytes to a Pillow Image
        img = Image.frombytes('L', (cols, rows), img_bytes)
        
        # Save into the folder matching its label
        img.save(os.path.join(output_dir, str(label), f"{idx}.png"))

# Automatically get the folder where this script is saved
script_dir = os.path.dirname(os.path.abspath(__file__))

# Updated with the exact dots (.) matching your files
image_path = os.path.join(script_dir, 'train-images.idx3-ubyte')
label_path = os.path.join(script_dir, 'train-labels.idx1-ubyte')
output_path = os.path.join(script_dir, 'mnist_extracted')

# Run the parser
convert_mnist_to_images(image_path, label_path, output_path)
input("\nExtraction complete! Press Enter to exit.")