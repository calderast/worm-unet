import json
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import tifffile
from scipy import ndimage
from skimage.segmentation import find_boundaries, watershed
from skimage.measure import label
from matplotlib.colors import ListedColormap

## Utils

"""Colormap for 3-class. background (0) = black, boundary (1) = red, interior (2) = green"""
CMAP_3CLASS = ListedColormap([[0, 0, 0], [1, 0, 0], [0, 1, 0]])

def make_instance_cmap(n):
    """Helper function to color each instance a different color"""
    # One random color per instance (labeled nucleus)
    colors = np.random.default_rng(28).random((max(n + 1, 2), 3))
    # Make color 0 always black (for the background)
    colors[0] = [0, 0, 0]
    return ListedColormap(colors)


def load_volumes(data_dir, split):
    """Load all TIF volumes for a given split."""
    img_dir = Path(data_dir) / split / "images"
    mask_dir = Path(data_dir) / split / "masks"
    volumes = []
    for img_path in sorted(img_dir.glob("*.tif")):
        img = tifffile.imread(str(img_path))    # (Y, X, Z) uint8
        mask = tifffile.imread(str(mask_dir / img_path.name))  # (Y, X, Z) uint32
        volumes.append((img, mask, img_path.stem))
    return volumes


def instance_to_semantic(mask_slice):
    """
    Convert instance mask (background is 0, each nucleus has a different number label)
    given in ground truth data to 3-class labels: 0=background, 1=boundary, 2=interior
    """
    # Start with 0 (background)
    target = np.zeros_like(mask_slice, dtype=np.uint8)
    # Anything that has a label != 0 is a nucleus, so call it 2 (interior)
    target[mask_slice > 0] = 2
    if mask_slice.max() > 0:
        # Boundaries are all pixels where the adjacent labels are not the same
        # Set the inner (nucleus) side as the boundary, vs the outer (background) side
        boundaries = find_boundaries(mask_slice, mode="inner")
        # Boundaries get label 1
        target[boundaries] = 1
    return target


def semantic_to_instances(pred_3class):
    """Convert 3-class labels (0=background, 1=boundary, 2=interior) to instance labels via watershed."""
    interior = (pred_3class == 2)
    foreground = (pred_3class >= 1)  # interior (2) + boundary (1)

    # Connected components on interior -> seeds
    seeds = label(interior)
    if seeds.max() == 0:
        return seeds

    # Expand seeds into boundary regions via watershed
    distance = ndimage.distance_transform_edt(interior)
    instances = watershed(-distance, seeds, mask=foreground)
    return instances


def normalize_slice(img_slice):
    """Percentile normalization to [0, 1]."""
    p1, p99 = np.percentile(img_slice, [1, 99])
    # If the difference between 1st and 99th pct is small enough, just return 0s
    if p99 - p1 < 1e-8:
        return np.zeros_like(img_slice, dtype=np.float32)
    return np.clip((img_slice.astype(np.float32) - p1) / (p99 - p1), 0, 1)


def pad_to(arr, size):
    """Reflect-pad a 2d array to (size, size)."""
    h, w = arr.shape[:2]
    pad_h = size - h
    pad_w = size - w
    top = pad_h // 2
    left = pad_w // 2
    return np.pad(arr, ((top, pad_h - top), (left, pad_w - left)), mode="reflect")


def augment(img, target, rng):
    """Random augmentation applied identically to image and target."""
    # Random horizontal flip
    # (nuclei look the same flipped horizontally)
    if rng.random() > 0.5:
        img = torch.flip(img, dims=[2])
        target = torch.flip(target, dims=[1])
    # Random vertical flip
    # (nuclei look the same flipped vertically)
    if rng.random() > 0.5:
        img = torch.flip(img, dims=[1])
        target = torch.flip(target, dims=[0])
    # Random 90-degree rotation
    # (nuclei look the same rotated 90 degrees)
    if rng.random() > 0.5:
        k = rng.integers(1, 4)
        img = torch.rot90(img, k, dims=[1, 2])
        target = torch.rot90(target, k, dims=[0, 1])
    # Intensity jitter (image only)
    # (different training volumes have different intensities)
    if rng.random() > 0.5:
        img = img * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
        img = torch.clamp(img, 0, 1)
    # Gaussian noise (image only)
    if rng.random() > 0.7:
        img = img + torch.randn_like(img) * 0.02
        img = torch.clamp(img, 0, 1)
    return img, target


## Dataset

class NucleiSliceDataset(Dataset):
    def __init__(self, volumes, stride=2, min_nuclei=3, pad_size=144,
                 max_slices=None, do_augment=False):
        self.do_augment = do_augment
        self.rng = np.random.default_rng(28)

        # Get (volume_idx, z_idx) pairs to use for training
        self.slices = []
        for volume_idx, (img, mask, name) in enumerate(volumes):
            z_pixels = img.shape[2]
            # Take every n (stride) z slices to reduce correlation and train faster
            for z_idx in range(0, z_pixels, stride):
                mask_slice = mask[:, :, z_idx]
                n_nuclei = len(np.unique(mask_slice)) - 1
                # Only include slices with at least min_nuclei
                if n_nuclei >= min_nuclei:
                    self.slices.append((volume_idx, z_idx))

        # Sub-sample if we set max_slices so it runs faster (for dev mode)
        if max_slices is not None and len(self.slices) > max_slices:
            idx = np.random.default_rng(28).choice(len(self.slices), max_slices, replace=False)
            self.slices = [self.slices[i] for i in sorted(idx)]

        self.volumes = volumes

        # Precompute all the normalized, padded, and converted slices
        # so __getitem__ doesn't redo it every epoch
        images = []
        targets = []
        for volume_idx, z_idx in self.slices:
            img, mask, _ = self.volumes[volume_idx]

            # Normalize slice btwn 0-1 using 1-99th pct to deal with differing brightness between volumes
            img_slice = normalize_slice(img[:, :, z_idx])
            # Go from instance mask to 3 class labels
            target = instance_to_semantic(mask[:, :, z_idx])

            # Pad to size divisible by 2^n for unet (144x144)
            img_slice = pad_to(img_slice, pad_size)
            target = pad_to(target, pad_size)

            # To tensors
            images.append(torch.from_numpy(img_slice.astype(np.float32)).unsqueeze(0))  # (1, H, W)
            targets.append(torch.from_numpy(target.astype(np.int64)))  # (H, W)

        # Stack into contiguous tensors for fast indexing
        self.images = torch.stack(images)    # (N, 1, H, W)
        self.targets = torch.stack(targets)  # (N, H, W)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        img_tensor = self.images[idx]
        target_tensor = self.targets[idx]

        # Optionally augment (has to stay in __getitem__ vs __init__ bc it's random each access)
        if self.do_augment:
            img_tensor, target_tensor = augment(img_tensor.clone(), target_tensor.clone(), self.rng)

        return img_tensor, target_tensor


## Model

class DoubleConv(nn.Module):
    """Two 3x3 convolutions back to back. Keeps spatial size the same (padding=1)"""

    # Each Conv2d slides a 3x3 filter across the image to detect features
    # padding=1 adds a 1 pixel border to keep the spatial size the same after each conv
    # (if we didn't pad, a 3x3 conv on a 144x144 image would give us 142x142 bc
    # the filter can't center on edge pixels, so we give it an extra pixel on the edge)

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=3, features=None):
        super().__init__()
        if features is None:
            # Number of features at each depth level (double each time)
            features = [32, 64, 128, 256]

        # Encoder
        # conv increases channels, pool halves spatial dims
        self.enc1 = DoubleConv(in_channels, features[0])   # 1 -> 32 channels
        self.enc2 = DoubleConv(features[0], features[1])   # 32 -> 64 channels
        self.enc3 = DoubleConv(features[1], features[2])   # 64 -> 128 channels
        self.pool = nn.MaxPool2d(2)  # halves spatial dims between each encoder

        # Bottleneck
        # most compressed representation (smallest spatial, most channels)
        self.bottleneck = DoubleConv(features[2], features[3]) # 128 -> 256 channels

        # Decoder:
        # ConvTranspose2d doubles spatial dims, then cat the encoder output (skip connection) and refine with DoubleConv
        self.up3  = nn.ConvTranspose2d(features[3], features[2], 2, stride=2)   # 256 -> 128 channels
        self.dec3 = DoubleConv(features[3], features[2])                        # 256 -> 128 channels (256 bc cat with e3)
        self.up2  = nn.ConvTranspose2d(features[2], features[1], 2, stride=2)   # 128 -> 64 channels
        self.dec2 = DoubleConv(features[2], features[1])                        # 128 -> 64 channels (128 bc cat with e2)
        self.up1  = nn.ConvTranspose2d(features[1], features[0], 2, stride=2)   # 64 -> 32 channels
        self.dec1 = DoubleConv(features[1], features[0])                        # 64 -> 32 channels (64 bc cat with e1)

        # Output
        # 1x1 conv to go from features to class (background/boundary/interior) logits (softmax happens in loss function)
        self.final = nn.Conv2d(features[0], out_channels, 1)

        # For mechinterp: stores activations from the last forward pass
        # Access after forward() via model.activations["enc1"] etc after calling enable_hooks()
        self.activations = {}
        self._hooks = []
        self._hooks_enabled = False

    def forward(self, x):
        # x: (B, 1, 144, 144)

        # Encoder
        e1 = self.enc1(x)   # (B, 1, 144, 144) -> (B, 32, 144, 144)
        x = self.pool(e1)   # (B, 32, 144, 144) -> (B, 32, 72, 72)
        e2 = self.enc2(x)   # (B, 32, 72, 72) -> (B, 64, 72, 72)
        x = self.pool(e2)   # (B, 64, 72, 72) -> (B, 64, 36, 36)
        e3 = self.enc3(x)   # (B, 64, 36, 36) -> (B, 128, 36, 36)

        # Bottleneck
        x = self.pool(e3)       # (B, 128, 36, 36) -> (B, 128, 18, 18)
        b = self.bottleneck(x)  # (B, 128, 18, 18) -> (B, 256, 18, 18)

        # Decoder
        d3 = self.up3(b)                 # (B, 256, 18, 18) -> (B, 128, 36, 36)
        d3 = torch.cat([d3, e3], dim=1)  # (B, 128+128, 36, 36) = (B, 256, 36, 36)
        d3 = self.dec3(d3)               # (B, 256, 36, 36) -> (B, 128, 36, 36)

        d2 = self.up2(d3)                # (B, 128, 36, 36) -> (B, 64, 72, 72)
        d2 = torch.cat([d2, e2], dim=1)  # (B, 64+64, 72, 72) = (B, 128, 72, 72)
        d2 = self.dec2(d2)               # (B, 128, 72, 72) -> (B, 64, 72, 72)

        d1 = self.up1(d2)                # (B, 64, 72, 72) -> (B, 32, 144, 144)
        d1 = torch.cat([d1, e1], dim=1)  # (B, 32+32, 144, 144) = (B, 64, 144, 144)
        d1 = self.dec1(d1)               # (B, 64, 144, 144) -> (B, 32, 144, 144)

        return self.final(d1)            # (B, 32, 144, 144) -> (B, 3, 144, 144)

    # hook stuff for mechinterp
    def enable_hooks(self):
        """Start recording activations (call before forward)"""
        if self._hooks_enabled:
            return
        layers = {
            "enc1": self.enc1, "enc2": self.enc2, "enc3": self.enc3,
            "bottleneck": self.bottleneck,
            "dec3": self.dec3, "dec2": self.dec2, "dec1": self.dec1,
        }
        for name, layer in layers.items():
            # hook = function PyTorch calls automatically after each forward pass
            # copy the output tensor into self.activations
            hook = layer.register_forward_hook(
                lambda mod, inp, out, n=name: self.activations.update({n: out.detach()})
            )
            self._hooks.append(hook)
        self._hooks_enabled = True

    def disable_hooks(self):
        """Stop recording activations (saves memory)"""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.activations.clear()
        self._hooks_enabled = False

    def get_activations(self, x):
        """
        Helper to run a forward pass and return all activations.
        enable hooks, run pass, disable again
        """
        self.enable_hooks()
        with torch.no_grad():
            self.forward(x)
        acts = dict(self.activations)  # snapshot of activations before disabling
        self.disable_hooks()
        return acts


## Loss

class DiceLoss(nn.Module):
    """
    Measures the overlap between prediction and ground truth:
    dice = 2 * |prediction AND ground_truth| / (|prediction| + |ground_truth|)
    dice of 1 is perfect, dice of 0 is completely wrong
    loss = 1 - dice

    the smooth parameter prevents division by zero when a class has no pixels in the batch
    """
    def __init__(self, num_classes=3, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):
        # Go from logits to probabilities for each class
        probs = F.softmax(logits, dim=1) # (B, C, H, W)
        # One-hot encoding of target class
        targets_one_hot = F.one_hot(targets, self.num_classes) # (B, H, W, C)
        # Go from (B, H, W, C) to (B, C, H, W) for pytorch
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        # Get Dice score for each class and average them
        dice = 0.0
        for c in range(self.num_classes):
            # Predicted probabilities for class c (flattened to a list)
            pred = probs[:, c].contiguous().view(-1)
            # Correct answers for class c (flattened to a list)
            gt = targets_one_hot[:, c].contiguous().view(-1)
            # Overlap between prediction and ground truth
            intersection = (pred * gt).sum()
            # Dice
            dice += (2.0 * intersection + self.smooth) / (pred.sum() + gt.sum() + self.smooth)

        # loss = 1 - dice
        return 1.0 - dice / self.num_classes


class CombinedLoss(nn.Module):
    # Use a combination of dice and cross entropy for loss!
    def __init__(self, class_weights, ce_weight=0.5, dice_weight=0.5):
        super().__init__()

        # Cross Entropy Loss
        # looks at each pixel individually and penalizes wrong predictions (standard for classification)
        # use class_weights to penalize interior and boundary more than background
        # (our data is ~97% background, otherwise the model could do great by predicting all background)
        self.ce = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))

        # Dice Loss
        # looks at the overall overlap between prediction and ground truth.
        # better at handling class imbalance bc it cares about the ratio of overlap vs absolute number of pixels
        self.dice = DiceLoss(num_classes=len(class_weights))

        # How much we care about each loss (50 / 50)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        # Final loss = weighted average of dice and cross entropy
        return self.ce_weight * self.ce(logits, targets) + self.dice_weight * self.dice(logits, targets)


## Training

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    return avg_loss


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    return avg_loss


## Checkpoint helpers

def load_checkpoint(checkpoint_dir, device="cpu"):
    """Load a model and its config from a checkpoint directory.

    Returns (model, config) with model in eval mode.
    """
    checkpoint_dir = Path(checkpoint_dir)
    with open(checkpoint_dir / "config.json") as f:
        config = json.load(f)
    config["data_dir"] = Path(config["data_dir"])

    features = config.get("features", [32, 64, 128, 256])
    model = UNet(in_channels=1, out_channels=3, features=features).to(device)
    state_dict = torch.load(checkpoint_dir / "unet_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, config


def load_history(checkpoint_dir):
    """Load training history from a checkpoint directory."""
    with open(Path(checkpoint_dir) / "history.json") as f:
        return json.load(f)
