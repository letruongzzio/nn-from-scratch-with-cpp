# Datasets

Keep raw and processed data in `datasets/raw/` and `datasets/processed/` (ignored by Git). Do not commit full datasets. Commit only small synthetic fixtures needed by tests after checking license and size.

MNIST reference: https://yann.lecun.com/exdb/mnist/ . Choose an accessible, approved source and document its URL, license/terms, expected checksums, file names and acquisition steps in this file. The starter does not download data. Use uncompressed IDX files; decompression can be a separate manual preparation step, not a C++ library dependency.

Record train/validation/test split, random seed, normalization and any preprocessing. Fit data-dependent transforms using training data only.
