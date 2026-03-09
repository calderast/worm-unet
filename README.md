# worm-unet


## Data 

We use a C. elegans 3D Nuclei Instance Segmentation Dataset from [https://zenodo.org/records/5942575](https://zenodo.org/records/5942575).


The data consists of 28 confocal microscopy volumes of C. elegans at L1 stage with dense nuclei instance
segmentation masks (~540 nuclei per worm). Originally from Long et al. (2009) *Nature Methods*,
masks curated by Dagmar Kainmueller (MDC Berlin), train/val/test split from Weigert et al. (2020) StarDist 3D.


Run `download_data.py` to get:

```
c_elegans_nuclei/
├── readme.md
├── train/
│   ├── images/    (18 .tif files, uint8)
│   └── masks/     (18 .tif files, uint32)
├── val/
│   ├── images/    (3 .tif files)
│   └── masks/     (3 .tif files)
└── test/
    ├── images/    (7 .tif files)
    └── masks/     (7 .tif files)
```

Each image file and its corresponding mask file have the same filename. The volumes are
3D tiff stacks with shape (Y, X, Z) = (140, 140, ~1050). The Z axis runs along the
anterior-posterior body axis of the worm, so the number of Z frames varies based on how long the worm is.

The dataset is already split into train/test/val as follows:

| Split | Volumes | Total Z-slices | Nuclei per volume |
|---|---|---|---|
| Train | 18 | ~21,000 | 512-566 |
| Validation | 3 | ~3,400 | 526-539 |
| Test | 7 | ~7,800 | 524-547 |

## Architecture

2D U-Net for 3-class semantic segmentation (background / boundary / interior).

Architecture (with features=[32, 64, 128, 256] and input 144x144):

```
    Input:  (B, 1, 144, 144)
        |
    enc1:   (B, 32, 144, 144) ----skip------.
    pool:   (B, 32, 72, 72)                 |
    enc2:   (B, 64, 72, 72)   ----skip----. |
    pool:   (B, 64, 36, 36)               | |
    enc3:   (B, 128, 36, 36)  ----skip-.  | |
    pool:   (B, 128, 18, 18)           |  | |
    bottleneck: (B, 256, 18, 18)       |  | |
    up3:    (B, 128, 36, 36)           |  | |
    cat e3: (B, 256, 36, 36)  <--------'  | |
    dec3:   (B, 128, 36, 36)              | |
    up2:    (B, 64, 72, 72)               | |
    cat e2: (B, 128, 72, 72)  <-----------' |
    dec2:   (B, 64, 72, 72)                 |
    up1:    (B, 32, 144, 144)               |
    cat e1: (B, 64, 144, 144) <-------------'
    dec1:   (B, 32, 144, 144)
        |
    Output: (B, 3, 144, 144)
```


### INPUT
2D grayscale image (1, 144, 144). 1 is the channel dimension (1 = grayscale),
144x144 are the number of pixels in X and Y

### ENCODER
Compresses the image spatially while building up feature channels.
Each encoder block uses DoubleConv to slide many 3x3 filters across the image,
detecting patterns (edges, textures, shapes). Each filter produces one output
channel, so more filters = more channels = richer feature representation.
Between blocks, MaxPool2d halves the spatial dimensions (144->72->36->18).
padding=1 on each 3x3 conv keeps the spatial size the same within a block
(without padding, a 3x3 conv on 144x144 would give 142x142 because the
filter can't center on edge pixels).

### BOTTLENECK
The most compressed representation. Smallest spatially (18x18),
most channels (256). This is where the network has the most abstract
understanding of the image but the least spatial detail.

### DECODER
Reconstructs full resolution using three operations per block:
1. ConvTranspose2d (up) — doubles spatial dims, halves channels (learned upsampling)
2. torch.cat (skip connection) — concatenates the encoder output from the same
spatial scale. This is what makes it a U-Net: the decoder gets both the
abstract features from the bottleneck AND the fine spatial detail from the
encoder.
3. DoubleConv (dec) — refines the combined features back down to the right number of channels.

### OUTPUT
A 1x1 conv maps the final 32 channels to 3 (one per class). So we end up with (3, 144, 144.)
These are raw logits (softmax to turn them to probabilities happens in the loss function).
