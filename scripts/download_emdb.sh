#!/bin/bash

# Base URL and token
DT="def50200aab3a2880a40863199d09b96e98d1704a2ccbbfbe5882df5cd5f4dad62da08794922173a8bed11302c362c40c155a62552726c35d79c8c0c9d9dcedc92d5646c3b4601b78541252948b1e3702200758de90960c2162adbc7d4989ea2c90af52d28f4e4a717f447043f0c"
BASE_URL="https://emdb.ait.ethz.ch/download.php"

# Output directory
OUTDIR="data/test-images/EMDB"
mkdir -p "$OUTDIR"

# All files to download (both zip and text files)
FILES=(
    # ZIP files
    "P0.zip" "P1.zip" "P2.zip" "P3.zip" "P4.zip"
    "P5.zip" "P6.zip" "P7.zip" "P8.zip" "P9.zip"
    # Text files
    "README.txt" "_README.txt" "LICENSE.txt" "checksums.txt"
)

# Download loop
for file in "${FILES[@]}"; do
    echo "▶️  Downloading $file ..."
    wget "$BASE_URL?dt=$DT&file=/$file" \
        -O "$OUTDIR/$file" \
        --no-check-certificate \
        --continue
done

echo "✅ All downloads completed! Files saved in $OUTDIR/"