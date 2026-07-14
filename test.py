
"""
Grain B&W Photo Generator — Universal Model
=============================================
Trains a SINGLE model on ALL images in the input folder simultaneously.
The model learns to convert ANY image into a grainy B&W dot pattern,
generalizing across different image types.

Folder Structure:
    your_project/
    ├── grain_generator.py   (this file)
    ├── input/               (place your photos here)
    │   ├── photo1.jpg
    │   ├── photo2.png
    │   └── ...
    ├── output/              (generated grain images appear here)
    │   ├── photo1_grain.png
    │   ├── photo2_grain.png
    │   └── ...
    └── models/              (saved universal model)
        └── universal_grain/
            ├── model.weights.h5
            └── metadata.txt

Requirements:
    pip install tensorflow numpy pillow

Usage:
    python grain_generator.py
"""

import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path


# =============================================================================
# FOLDER SETUP
# =============================================================================

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = SCRIPT_DIR / "input"
OUTPUT_DIR = SCRIPT_DIR / "output"
MODELS_DIR = SCRIPT_DIR / "models"

SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def setup_folders():
    """Create input/output/models folders if they don't exist."""
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)


def get_input_images():
    """Get all valid image files from the input folder."""
    images = []
    for file in sorted(INPUT_DIR.iterdir()):
        if file.suffix.lower() in SUPPORTED_EXTENSIONS:
            images.append(file)
    return images


# =============================================================================
# UNIVERSAL MODEL DEFINITION
# =============================================================================

class UniversalGrainModel(tf.keras.Model):
    """
    A convolutional encoder-decoder that takes ANY grayscale image as input
    and outputs a grain/dot pattern on a white canvas.

    Unlike the per-image model, this one:
    - Accepts variable input (an actual image tensor, not a learned latent)
    - Learns GENERAL rules for where to place dots based on pixel intensity
    - Generalizes across all image types after training on the full dataset
    """

    def __init__(self):
        super(UniversalGrainModel, self).__init__()

        # Encoder: Extract features from input image
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
        ])

        # Bottleneck: Contextual understanding
        self.bottleneck = tf.keras.Sequential([
            tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(256, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
        ])

        # Decoder: Generate dot probability map
        self.decoder = tf.keras.Sequential([
            tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
            tf.keras.layers.Conv2D(1, 1, padding='same', activation='sigmoid'),
        ])

    def call(self, x, training=False):
        """
        Args:
            x: Input grayscale image tensor [batch, h, w, 1] normalized to [0, 1]
        Returns:
            Dot probability map (1 = white/no dot, 0 = black/dot)
        """
        # Encode
        features = self.encoder(x)

        # Bottleneck
        context = self.bottleneck(features)

        # Decode to dot probability
        dot_probability = self.decoder(context)

        if not training:
            # Stochastic grain sampling during inference
            noise = tf.random.uniform(tf.shape(dot_probability))
            hard_dots = tf.cast(noise < dot_probability, tf.float32)
            return hard_dots

        return dot_probability


# =============================================================================
# DATASET LOADING
# =============================================================================

def load_image_as_tensor(image_path, target_size=256):
    """
    Load a single image, resize to fixed dimensions for batching,
    convert to grayscale, normalize.
    """
    img = Image.open(image_path).convert('L')

    # Resize to fixed square for consistent batching during training
    img = img.resize((target_size, target_size), Image.LANCZOS)

    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = img_array[:, :, np.newaxis]  # Add channel dim [h, w, 1]

    return img_array


def load_full_image(image_path, max_size=512):
    """
    Load image at full resolution (for conversion/inference).
    Keeps aspect ratio, pads to be divisible by 8.
    """
    img = Image.open(image_path).convert('L')

    ratio = max_size / max(img.size)
    if ratio < 1:
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    img_array = np.array(img, dtype=np.float32) / 255.0

    # Pad to be divisible by 8
    h, w = img_array.shape
    h_pad = (8 - h % 8) % 8
    w_pad = (8 - w % 8) % 8
    if h_pad or w_pad:
        img_array = np.pad(img_array, ((0, h_pad), (0, w_pad)), mode='edge')

    img_array = img_array[np.newaxis, :, :, np.newaxis]

    return img_array, (h, w)  # Return original dims for cropping output


def build_dataset(image_paths, target_size=256, augment=True):
    """
    Load all images into a TensorFlow dataset for training.
    Applies augmentation for better generalization.
    """
    images = []
    for path in image_paths:
        try:
            img = load_image_as_tensor(str(path), target_size)
            images.append(img)
        except Exception as e:
            print(f"    ⚠ Skipping {path.name}: {e}")
            continue

    if not images:
        return None, 0

    # Stack into a batch [N, H, W, 1]
    dataset_array = np.stack(images, axis=0)

    # Create TF dataset
    dataset = tf.data.Dataset.from_tensor_slices(dataset_array)

    if augment:
        # Augment: random flips, crops, brightness shifts for variety
        def augment_fn(img):
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            # Random brightness shift (simulates different exposures)
            img = tf.image.random_brightness(img, max_delta=0.1)
            img = tf.clip_by_value(img, 0.0, 1.0)
            return img

        dataset = dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.shuffle(buffer_size=len(images) * 4)
    dataset = dataset.batch(min(8, len(images)))  # Batch size
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, len(images)


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

def downsample(tensor, scale):
    """Downsample using avg_pool2d (fully differentiable)."""
    if scale <= 1:
        return tensor
    return tf.nn.avg_pool2d(tensor, ksize=scale, strides=scale, padding='VALID')


def multi_scale_loss(generated, target):
    """
    Multi-scale structural loss comparing generated dots to target image.
    """
    losses = []
    for scale in [1, 2, 4, 8]:
        g_scaled = downsample(generated, scale)
        t_scaled = downsample(target, scale)

        min_h = min(g_scaled.shape[1], t_scaled.shape[1])
        min_w = min(g_scaled.shape[2], t_scaled.shape[2])
        g_scaled = g_scaled[:, :min_h, :min_w, :]
        t_scaled = t_scaled[:, :min_h, :min_w, :]

        losses.append(tf.reduce_mean(tf.square(g_scaled - t_scaled)))

    return tf.add_n(losses) / len(losses)


def grain_texture_loss(generated):
    """
    Encourages high-frequency grain texture (small dots, not blobs).
    """
    kernel_size = 3
    mean = tf.nn.avg_pool2d(generated, kernel_size, 1, 'SAME')
    variance = tf.nn.avg_pool2d(tf.square(generated - mean), kernel_size, 1, 'SAME')
    # Want high local variance = lots of dot edges
    return -tf.reduce_mean(variance)


def binary_sharpness_loss(generated):
    """
    Encourages output values to be near 0 or 1 (crisp dots, not gray).
    This is the entropy-based loss that pushes toward binary.
    """
    return -tf.reduce_mean(
        generated * tf.math.log(generated + 1e-7) +
        (1.0 - generated) * tf.math.log(1.0 - generated + 1e-7)
    )


# =============================================================================
# TRAINING
# =============================================================================

def train_universal(epochs=100, learning_rate=0.001, target_size=256, batch_size=8):
    """
    Train a single universal model on ALL images in the input folder.
    The model learns general grain-conversion rules.
    """
    print(f"\n{'═' * 60}")
    print(f"  TRAINING UNIVERSAL GRAIN MODEL")
    print(f"{'═' * 60}")

    # Load all images
    image_paths = get_input_images()
    if not image_paths:
        print(f"\n  ⚠  No images found in: {INPUT_DIR}")
        print(f"     Place your images in the 'input' folder and try again.")
        return None

    print(f"\n  Images found: {len(image_paths)}")
    for img in image_paths:
        print(f"    • {img.name}")

    print(f"\n  Building dataset (size: {target_size}x{target_size}, augmented)...")
    dataset, num_images = build_dataset(image_paths, target_size)

    if dataset is None:
        print("  ✗ Failed to load any images.")
        return None

    # Create model
    print(f"  Initializing universal model...")
    model = UniversalGrainModel()

    # Build model with a dummy input
    dummy = tf.zeros([1, target_size, target_size, 1])
    _ = model(dummy, training=True)

    total_params = sum([tf.reduce_prod(v.shape).numpy() for v in model.trainable_variables])
    print(f"  Model parameters: {total_params:,}")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    # Training loop
    print(f"\n  Training for {epochs} epochs on {num_images} images...\n")
    print(f"  {'Epoch':<10}{'Total Loss':<15}{'Structure':<15}{'Grain':<15}{'Sharpness':<15}")
    print(f"  {'-' * 65}")

    for epoch in range(1, epochs + 1):
        epoch_losses = []

        for batch in dataset:
            with tf.GradientTape() as tape:
                # Forward pass: input image → dot pattern
                generated = model(batch, training=True)

                # Losses
                l_structure = multi_scale_loss(generated, batch)
                l_grain = grain_texture_loss(generated)
                l_sharp = binary_sharpness_loss(generated)

                total_loss = (
                    5.0 * l_structure +   # Match image structure
                    0.5 * l_grain +       # Granular texture
                    0.2 * l_sharp         # Crisp binary dots
                )

            gradients = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            epoch_losses.append(total_loss.numpy())

        # Log progress
        avg_loss = np.mean(epoch_losses)
        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(f"  {epoch:<10}{avg_loss:<15.6f}{l_structure.numpy():<15.6f}"
                  f"{l_grain.numpy():<15.6f}{l_sharp.numpy():<15.6f}")

    # Save model
    model_dir = MODELS_DIR / "universal_grain"
    model_dir.mkdir(exist_ok=True)

    weights_path = str(model_dir / "model.weights.h5")
    model.save_weights(weights_path)

    metadata = f"{target_size},{num_images},{epochs}"
    (model_dir / "metadata.txt").write_text(metadata)

    print(f"\n  ✓ Model saved to: models/universal_grain/")
    print(f"    Trained on {num_images} images for {epochs} epochs")

    return model


# =============================================================================
# CONVERSION (INFERENCE)
# =============================================================================

def convert_images(max_size=512, num_samples=5):
    """
    Load the trained universal model and convert all input images to grain.
    Works at full resolution (not limited to training size).
    """
    print(f"\n{'═' * 60}")
    print(f"  CONVERTING IMAGES WITH UNIVERSAL MODEL")
    print(f"{'═' * 60}")

    # Check model exists
    model_dir = MODELS_DIR / "universal_grain"
    weights_path = model_dir / "model.weights.h5"

    if not weights_path.exists():
        print("\n  ⚠  No trained model found.")
        print("     Train the model first (option 2) before converting.")
        return

    # Load metadata
    metadata_file = model_dir / "metadata.txt"
    if metadata_file.exists():
        meta = metadata_file.read_text().strip().split(",")
        print(f"  Model info: trained at {meta[0]}px on {meta[1]} images for {meta[2]} epochs")

    # Recreate and load model
    print(f"  Loading model...")
    model = UniversalGrainModel()

    # Build with dummy (any size works since it's fully convolutional)
    dummy = tf.zeros([1, 64, 64, 1])
    _ = model(dummy, training=False)
    model.load_weights(str(weights_path))

    # Get images
    image_paths = get_input_images()
    if not image_paths:
        print(f"\n  ⚠  No images in input folder.")
        return

    print(f"  Converting {len(image_paths)} image(s)...\n")

    for img_path in image_paths:
        try:
            # Load at full resolution
            img_tensor, original_dims = load_full_image(str(img_path), max_size)
            orig_h, orig_w = original_dims

            # Generate multiple stochastic samples and average
            samples = []
            for _ in range(num_samples):
                sample = model(tf.constant(img_tensor), training=False)
                samples.append(sample)

            averaged = tf.reduce_mean(tf.stack(samples), axis=0)

            # Final stochastic threshold for crisp dots
            noise = tf.random.uniform(tf.shape(averaged))
            final = tf.cast(noise < averaged, tf.float32)

            # Crop back to original dimensions and save
            img_array = final.numpy()[0, :orig_h, :orig_w, 0]
            img_array = (img_array * 255).astype(np.uint8)

            output_path = OUTPUT_DIR / f"{img_path.stem}_grain.png"
            img = Image.fromarray(img_array, mode='L')
            img.save(str(output_path))

            print(f"    ✓ {img_path.name} → {output_path.name} ({orig_w}x{orig_h})")

        except Exception as e:
            print(f"    ✗ {img_path.name}: {e}")
            continue

    print(f"\n  ✓ Done! Check the output/ folder.")


# =============================================================================
# RESET
# =============================================================================

def reset_model():
    """Delete the trained universal model."""
    import shutil

    model_dir = MODELS_DIR / "universal_grain"

    if not model_dir.exists():
        print("\n  No model to reset.")
        return

    confirm = input("  ⚠  Delete the trained universal model? (y/n): ").strip().lower()
    if confirm == 'y':
        shutil.rmtree(model_dir)
        print("  ✓ Model deleted. Train again to create a new one.")
    else:
        print("  Cancelled.")


# =============================================================================
# CLI MENU
# =============================================================================

def print_banner():
    """Print the application banner."""
    os.system('cls' if os.name == 'nt' else 'clear')
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║         ░░░  GRAIN B&W GENERATOR  ░░░                        ║
║         ─────────────────────────────                        ║
║         Universal Model · TensorFlow                         ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)


def print_menu():
    """Print the main menu with model status."""
    # Check model status
    model_dir = MODELS_DIR / "universal_grain"
    metadata_file = model_dir / "metadata.txt"

    if metadata_file.exists():
        meta = metadata_file.read_text().strip().split(",")
        status = f"TRAINED ({meta[1]} imgs, {meta[2]} epochs)"
    else:
        status = "NOT TRAINED"

    num_input = len(get_input_images())

    print(f"  Model Status: {status}")
    print(f"  Input Images: {num_input}")
    print()
    print("┌──────────────────────────────────────────┐")
    print("│              MAIN MENU                    │")
    print("├──────────────────────────────────────────┤")
    print("│  [1]  Convert — Apply model to images    │")
    print("│  [2]  Train   — Train universal model    │")
    print("│  [3]  Reset   — Delete trained model     │")
    print("│  [4]  Quit    — Exit program             │")
    print("└──────────────────────────────────────────┘")
    print()


def get_training_settings():
    """Prompt user for training settings."""
    print("\n  ┌─ TRAINING SETTINGS ────────────────────────────┐")
    print("  │")

    # Epochs
    epochs_input = input("  │  Epochs [default: 100]: ").strip()
    epochs = int(epochs_input) if epochs_input.isdigit() else 100

    # Learning rate
    lr_input = input("  │  Learning rate [default: 0.001]: ").strip()
    try:
        lr = float(lr_input) if lr_input else 0.001
    except ValueError:
        lr = 0.001

    # Training image size
    size_input = input("  │  Training patch size px [default: 256]: ").strip()
    target_size = int(size_input) if size_input.isdigit() else 256
    # Ensure divisible by 8
    target_size = (target_size // 8) * 8

    print("  │")
    print("  └────────────────────────────────────────────────┘")
    print(f"\n  Settings: epochs={epochs}, lr={lr}, patch_size={target_size}")

    return epochs, lr, target_size


def get_convert_settings():
    """Prompt user for conversion settings."""
    print("\n  ┌─ CONVERSION SETTINGS ──────────────────────────┐")
    print("  │")

    size_input = input("  │  Max output size px [default: 512]: ").strip()
    max_size = int(size_input) if size_input.isdigit() else 512

    samples_input = input("  │  Grain samples (more=smoother) [default: 5]: ").strip()
    num_samples = int(samples_input) if samples_input.isdigit() else 5

    print("  │")
    print("  └────────────────────────────────────────────────┘")

    return max_size, num_samples


def menu_convert():
    """Handle the Convert option."""
    print("\n" + "=" * 60)
    print("  CONVERT — Apply trained model to all input images")
    print("=" * 60)

    model_dir = MODELS_DIR / "universal_grain"
    if not (model_dir / "model.weights.h5").exists():
        print("\n  ⚠  No trained model found!")
        print("     Use option [2] to train the model first.")
        input("\n  Press Enter to return to menu...")
        return

    max_size, num_samples = get_convert_settings()
    convert_images(max_size=max_size, num_samples=num_samples)

    input("\n  Press Enter to return to menu...")


def menu_train():
    """Handle the Train option."""
    print("\n" + "=" * 60)
    print("  TRAIN — Train universal model on ALL input images")
    print("=" * 60)

    images = get_input_images()
    if not images:
        print(f"\n  ⚠  No images found in: {INPUT_DIR}")
        print(f"     Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        input("\n  Press Enter to return to menu...")
        return

    # Check if model already exists
    model_dir = MODELS_DIR / "universal_grain"
    if (model_dir / "model.weights.h5").exists():
        print("\n  ⚠  A trained model already exists.")
        print("     Training again will OVERWRITE it.")
        confirm = input("     Continue? (y/n): ").strip().lower()
        if confirm != 'y':
            input("\n  Press Enter to return to menu...")
            return

    epochs, lr, target_size = get_training_settings()
    train_universal(epochs=epochs, learning_rate=lr, target_size=target_size)

    input("\n  Press Enter to return to menu...")


def menu_reset():
    """Handle the Reset option."""
    print("\n" + "=" * 60)
    print("  RESET — Delete trained universal model")
    print("=" * 60)

    reset_model()
    input("\n  Press Enter to return to menu...")


def main():
    """Main CLI loop."""
    setup_folders()

    while True:
        print_banner()
        print_menu()

        choice = input("  Enter choice [1-4]: ").strip()

        if choice == "1":
            menu_convert()
        elif choice == "2":
            menu_train()
        elif choice == "3":
            menu_reset()
        elif choice == "4":
            print("\n  Goodbye! ░░░\n")
            sys.exit(0)
        else:
            print("  ✗ Invalid option. Please choose 1-4.")
            input("\n  Press Enter to continue...")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()

