"""Training script for E2E driving model (PilotNet-style)."""

import argparse
import logging
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF


def setup_logging() -> logging.Logger:
    """Configure logging for training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


# =============================================================================
# Model Definition: PilotNet-style CNN
# =============================================================================


class PilotNet(nn.Module):
    """
    PilotNet-inspired CNN for end-to-end steering prediction.

    Architecture:
        - 5 convolutional layers with BatchNorm and ReLU
        - 4 fully connected layers: 100 -> 50 -> 10 -> 1
        - Single steering angle output (regression)

    Input: RGB image (3 x 66 x 200) - standard PilotNet input size
    Output: Steering angle (scalar)
    """

    def __init__(self, input_channels: int = 3, dropout_rate: float = 0.2):
        super().__init__()

        # Convolutional layers with BatchNorm
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 24, kernel_size=5, stride=2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Calculate flattened size for 66x200 input
        # After conv layers: 64 channels x 1 x 18 = 1152
        self.flatten = nn.Flatten()

        # Fully connected layers
        self.fc1 = nn.Sequential(
            nn.Linear(64 * 1 * 18, 100),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(100, 50),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
        )
        self.fc3 = nn.Sequential(
            nn.Linear(50, 10),
            nn.ReLU(inplace=True),
        )
        self.fc4 = nn.Linear(10, 1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights using Xavier/He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)

        return x.squeeze(-1)


# =============================================================================
# Dataset and Data Augmentation
# =============================================================================


class DrivingDataset(Dataset):
    """
    Dataset for loading driving images and steering labels.

    Expected directory structure:
        data_dir/
            images/
                frame_000001.jpg
                frame_000002.jpg
                ...
            labels.csv  (or labels.txt)

    Labels file format (CSV):
        image_name,steering_angle
        frame_000001.jpg,0.15
        frame_000002.jpg,-0.23
        ...
    """

    def __init__(
        self,
        data_dir: str,
        transform: Optional[T.Compose] = None,
        augment: bool = False,
        image_size: Tuple[int, int] = (66, 200),
    ):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.transform = transform
        self.augment = augment
        self.image_size = image_size

        # Load labels
        self.samples = self._load_labels()

        # Base transforms (always applied)
        self.base_transform = T.Compose(
            [
                T.Resize(self.image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _load_labels(self) -> list:
        """Load image paths and steering labels from CSV file."""
        labels_file = self.data_dir / "labels.csv"

        if not labels_file.exists():
            # Try alternative: labels.txt
            labels_file = self.data_dir / "labels.txt"

        if not labels_file.exists():
            raise FileNotFoundError(
                f"Labels file not found in {self.data_dir}. "
                "Expected 'labels.csv' or 'labels.txt'"
            )

        samples = []
        with open(labels_file, "r") as f:
            # Skip header if present
            first_line = f.readline().strip()
            if not first_line[0].isdigit() and "," in first_line:
                pass  # Header line, skip
            else:
                # First line is data
                parts = first_line.split(",")
                if len(parts) >= 2:
                    img_name = parts[0].strip()
                    steering = float(parts[1].strip())
                    samples.append((img_name, steering))

            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) >= 2:
                    img_name = parts[0].strip()
                    steering = float(parts[1].strip())
                    samples.append((img_name, steering))

        return samples

    def _apply_augmentation(
        self, image: Image.Image, steering: float
    ) -> Tuple[Image.Image, float]:
        """Apply data augmentation to image and steering angle."""
        # Random horizontal flip (with steering sign flip)
        if random.random() > 0.5:
            image = TF.hflip(image)
            steering = -steering

        # Random brightness adjustment
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.7, 1.3)
            image = TF.adjust_brightness(image, brightness_factor)

        # Random contrast adjustment
        if random.random() > 0.5:
            contrast_factor = random.uniform(0.8, 1.2)
            image = TF.adjust_contrast(image, contrast_factor)

        # Random saturation adjustment
        if random.random() > 0.5:
            saturation_factor = random.uniform(0.8, 1.2)
            image = TF.adjust_saturation(image, saturation_factor)

        # Random slight rotation (simulates camera angle variation)
        if random.random() > 0.7:
            angle = random.uniform(-5, 5)
            image = TF.rotate(image, angle)

        # Add random shadow (vertical shadow band)
        if random.random() > 0.7:
            image = self._add_random_shadow(image)

        return image, steering

    def _add_random_shadow(self, image: Image.Image) -> Image.Image:
        """Add a random vertical shadow band to simulate lighting conditions."""
        img_array = np.array(image, dtype=np.float32)
        h, w = img_array.shape[:2]

        # Random shadow parameters
        x1 = random.randint(0, w // 2)
        x2 = random.randint(w // 2, w)
        shadow_factor = random.uniform(0.4, 0.7)

        # Apply shadow
        img_array[:, x1:x2, :] = img_array[:, x1:x2, :] * shadow_factor
        img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        return Image.fromarray(img_array)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_name, steering = self.samples[idx]
        img_path = self.image_dir / img_name

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply augmentation if enabled
        if self.augment:
            image, steering = self._apply_augmentation(image, steering)

        # Apply custom transform or base transform
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = self.base_transform(image)

        steering_tensor = torch.tensor(steering, dtype=torch.float32)

        return image, steering_tensor


# =============================================================================
# Training Functions
# =============================================================================


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    logger: logging.Logger,
) -> float:
    """Train model for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = images.to(device)
        targets = targets.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)

        # Backward pass
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

        # Log progress every 10% of batches
        if (batch_idx + 1) % max(1, num_batches // 10) == 0:
            logger.info(
                f"  Batch [{batch_idx + 1}/{num_batches}] - Loss: {loss.item():.6f}"
            )

    return total_loss / num_batches


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Validate model on validation set."""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    num_batches = len(dataloader)

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)
            mae = torch.mean(torch.abs(outputs - targets))

            total_loss += loss.item()
            total_mae += mae.item()

    avg_loss = total_loss / num_batches
    avg_mae = total_mae / num_batches

    return avg_loss, avg_mae


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    epoch: int,
    loss: float,
    checkpoint_dir: Path,
    filename: str = "checkpoint.pth",
) -> Path:
    """Save training checkpoint."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / filename

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": loss,
    }

    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
) -> int:
    """Load training checkpoint."""
    checkpoint = torch.load(checkpoint_path, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint.get("epoch", 0)


# =============================================================================
# Main Training Script
# =============================================================================


def main(args=None):
    """Main entry point for training script."""
    logger = setup_logging()

    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Train E2E driving model (PilotNet-style)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to training data directory",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Training batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Initial learning rate",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Fraction of data to use for validation",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout rate in fully connected layers",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="L2 regularization weight decay",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Enable TensorBoard logging",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="runs",
        help="TensorBoard log directory",
    )

    parsed_args = parser.parse_args(args)

    # Set random seeds for reproducibility
    torch.manual_seed(parsed_args.seed)
    np.random.seed(parsed_args.seed)
    random.seed(parsed_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(parsed_args.seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Setup paths
    data_dir = Path(parsed_args.data_dir)
    checkpoint_dir = Path(parsed_args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Create dataset
    logger.info(f"Loading dataset from: {data_dir}")
    full_dataset = DrivingDataset(
        data_dir=str(data_dir),
        augment=False,  # Will be set per split
    )

    # Split into train/val
    num_samples = len(full_dataset)
    num_val = int(num_samples * parsed_args.val_split)
    num_train = num_samples - num_val

    train_dataset, val_dataset = random_split(
        full_dataset,
        [num_train, num_val],
        generator=torch.Generator().manual_seed(parsed_args.seed),
    )

    # Create augmented training dataset wrapper
    class AugmentedSubset(Dataset):
        """Wrapper to apply augmentation to training subset."""

        def __init__(self, subset, augment=True):
            self.subset = subset
            self.augment = augment
            self.base_dataset = subset.dataset

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            # Get the actual index from the subset
            actual_idx = self.subset.indices[idx]
            img_name, steering = self.base_dataset.samples[actual_idx]
            img_path = self.base_dataset.image_dir / img_name

            image = Image.open(img_path).convert("RGB")

            if self.augment:
                image, steering = self.base_dataset._apply_augmentation(image, steering)

            image = self.base_dataset.base_transform(image)
            steering_tensor = torch.tensor(steering, dtype=torch.float32)

            return image, steering_tensor

    train_dataset_aug = AugmentedSubset(train_dataset, augment=True)
    val_dataset_wrapper = AugmentedSubset(val_dataset, augment=False)

    logger.info(f"Training samples: {num_train}, Validation samples: {num_val}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset_aug,
        batch_size=parsed_args.batch_size,
        shuffle=True,
        num_workers=parsed_args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset_wrapper,
        batch_size=parsed_args.batch_size,
        shuffle=False,
        num_workers=parsed_args.num_workers,
        pin_memory=True if device.type == "cuda" else False,
    )

    # Create model
    model = PilotNet(dropout_rate=parsed_args.dropout).to(device)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss function (MSE for regression)
    criterion = nn.MSELoss()

    # Optimizer (Adam)
    optimizer = optim.Adam(
        model.parameters(),
        lr=parsed_args.lr,
        weight_decay=parsed_args.weight_decay,
    )

    # Learning rate scheduler (ReduceLROnPlateau)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        verbose=True,
        min_lr=1e-7,
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    if parsed_args.resume:
        resume_path = Path(parsed_args.resume)
        if resume_path.exists():
            logger.info(f"Resuming from checkpoint: {resume_path}")
            start_epoch = load_checkpoint(resume_path, model, optimizer, scheduler)
            start_epoch += 1  # Start from next epoch
            logger.info(f"Resumed at epoch {start_epoch}")
        else:
            logger.warning(f"Checkpoint not found: {resume_path}")

    # Setup TensorBoard
    writer = None
    if parsed_args.tensorboard:
        log_dir = Path(parsed_args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))
        logger.info(f"TensorBoard logging to: {log_dir}")

    # Training loop
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    early_stop_patience = 15

    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info(f"  Epochs: {parsed_args.epochs}")
    logger.info(f"  Batch size: {parsed_args.batch_size}")
    logger.info(f"  Learning rate: {parsed_args.lr}")
    logger.info(f"  Checkpoint dir: {checkpoint_dir}")
    logger.info("=" * 60)

    for epoch in range(start_epoch, parsed_args.epochs):
        logger.info(f"\nEpoch [{epoch + 1}/{parsed_args.epochs}]")
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"  Learning rate: {current_lr:.2e}")

        # Train
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, logger
        )

        # Validate
        val_loss, val_mae = validate(model, val_loader, criterion, device)

        # Update learning rate scheduler
        scheduler.step(val_loss)

        # Log metrics
        logger.info(f"  Train Loss: {train_loss:.6f}")
        logger.info(f"  Val Loss: {val_loss:.6f}, Val MAE: {val_mae:.6f}")

        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("MAE/val", val_mae, epoch)
            writer.add_scalar("LearningRate", current_lr, epoch)

        # Save checkpoint every epoch
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            val_loss,
            checkpoint_dir,
            filename="last_checkpoint.pth",
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best_path = save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                val_loss,
                checkpoint_dir,
                filename="best_model.pth",
            )
            logger.info(f"  New best model saved: {best_path}")
        else:
            epochs_without_improvement += 1
            logger.info(
                f"  No improvement for {epochs_without_improvement} epochs "
                f"(best: {best_val_loss:.6f})"
            )

        # Early stopping
        if epochs_without_improvement >= early_stop_patience:
            logger.info(f"Early stopping triggered after {epoch + 1} epochs")
            break

    # Training complete
    logger.info("=" * 60)
    logger.info("Training completed!")
    logger.info(f"  Best validation loss: {best_val_loss:.6f}")
    logger.info(f"  Best model saved at: {checkpoint_dir / 'best_model.pth'}")
    logger.info("=" * 60)

    if writer:
        writer.close()

    return best_val_loss


if __name__ == "__main__":
    main()
