"""Shared constants for cross-approach measurement scripts."""

# Keep this as the single source of truth for fair batch-size comparisons.
MEASUREMENT_BATCH_SIZE = 64

# Shared ID/OOD combinations for measured runs across approaches.
# Format: (id_dataset, ood_dataset)
MEASUREMENT_ID_OOD_PAIRS = [
	("ooddb_dtd_0", "ooddb_dtd_0"),
    ("imagenet1k", "ssb_hard")
]
# Format: (id_dataset, ood_dataset, lambda, omega)
TACO_MEASUREMENT_RUNS = [
    ("dtd", "dtd", 0.2, 200),
    ("imagenet1k", "ssb_hard", 0.1, 1000),
]

# Shared OOD split for approaches that require a split argument (e.g., MCM).
MEASUREMENT_OOD_SPLIT = "hard"

# TACO measurement defaults.
TACO_MEASUREMENT_ARCHS = [
    "vit_b16",
]


