"""Fixed episode splits. Each architecture uses the same episode seeds."""

SPLITS = {
    "train": range(0, 128),
    "val": range(1000, 1024),
    "test": range(2000, 2100),
}
