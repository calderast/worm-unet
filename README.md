# worm-unet


### Data 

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

The dataset is already split into train/test/val by Weigert et al. (2020) for StarDist 3D benchmarking:

| Split | Volumes | Total Z-slices | Nuclei per volume |
|---|---|---|---|
| Train | 18 | ~21,000 | 512-566 |
| Validation | 3 | ~3,400 | 526-539 |
| Test | 7 | ~7,800 | 524-547 |

