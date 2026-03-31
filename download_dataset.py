"""Download and explore the Doctors Handwritten Prescription BD Dataset."""
import kagglehub
import os
import sys

# Download latest version
print("Downloading dataset...")
path = kagglehub.dataset_download("mamun1113/doctors-handwritten-prescription-bd-dataset")
print(f"\nPath to dataset files: {path}")

# Explore directory structure
print("\n" + "="*60)
print("DATASET STRUCTURE")
print("="*60)

for root, dirs, files in os.walk(path):
    level = root.replace(path, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    if level < 3:  # Don't go too deep for image files
        subindent = ' ' * 2 * (level + 1)
        # Show files (limit to first 10)
        shown_files = files[:10]
        for f in shown_files:
            fpath = os.path.join(root, f)
            fsize = os.path.getsize(fpath) / 1024  # KB
            print(f'{subindent}{f} ({fsize:.1f} KB)')
        if len(files) > 10:
            print(f'{subindent}... and {len(files) - 10} more files')
    else:
        print(f'{" " * 2 * (level + 1)}[{len(files)} files]')

# Count images per split
print("\n" + "="*60)
print("IMAGE COUNTS")
print("="*60)

for split_dir in sorted(os.listdir(path)):
    split_path = os.path.join(path, split_dir)
    if os.path.isdir(split_path):
        # Count image files
        img_count = 0
        csv_files = []
        xlsx_files = []
        for f in os.listdir(split_path):
            fp = os.path.join(split_path, f)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_count += 1
            elif f.lower().endswith('.csv'):
                csv_files.append(f)
            elif f.lower().endswith('.xlsx'):
                xlsx_files.append(f)
            elif os.path.isdir(fp):
                # Check subdirectories for images
                for sf in os.listdir(fp):
                    if sf.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        img_count += 1
        print(f"\n{split_dir}: {img_count} images")
        if csv_files:
            print(f"  CSV files: {csv_files}")
        if xlsx_files:
            print(f"  Excel files: {xlsx_files}")

# Try to read label files
print("\n" + "="*60)
print("LABEL FILE CONTENTS (first 10 rows)")
print("="*60)

import pandas as pd
for root, dirs, files in os.walk(path):
    for f in files:
        if f.lower().endswith('.csv'):
            fp = os.path.join(root, f)
            try:
                df = pd.read_csv(fp)
                print(f"\n--- {os.path.relpath(fp, path)} ---")
                print(f"Shape: {df.shape}")
                print(f"Columns: {list(df.columns)}")
                print(df.head(10).to_string())
            except Exception as e:
                print(f"Error reading {f}: {e}")
        elif f.lower().endswith('.xlsx'):
            fp = os.path.join(root, f)
            try:
                df = pd.read_excel(fp)
                print(f"\n--- {os.path.relpath(fp, path)} ---")
                print(f"Shape: {df.shape}")
                print(f"Columns: {list(df.columns)}")
                print(df.head(10).to_string())
            except Exception as e:
                print(f"Error reading {f}: {e}")

# Get unique classes
print("\n" + "="*60)
print("UNIQUE CLASSES")
print("="*60)

all_labels = set()
for root, dirs, files in os.walk(path):
    for f in files:
        if f.lower().endswith(('.csv', '.xlsx')):
            fp = os.path.join(root, f)
            try:
                if f.lower().endswith('.csv'):
                    df = pd.read_csv(fp)
                else:
                    df = pd.read_excel(fp)
                # Try to find label column
                for col in df.columns:
                    if 'name' in col.lower() or 'label' in col.lower() or 'word' in col.lower() or 'class' in col.lower():
                        all_labels.update(df[col].dropna().unique())
            except:
                pass

if all_labels:
    print(f"Total unique classes: {len(all_labels)}")
    for i, label in enumerate(sorted(all_labels)):
        print(f"  {i+1}. {label}")
else:
    print("Could not auto-detect label columns. Will inspect manually.")

# Check a sample image
from PIL import Image
print("\n" + "="*60)
print("SAMPLE IMAGE INFO")
print("="*60)
for root, dirs, files in os.walk(path):
    for f in files:
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            fp = os.path.join(root, f)
            img = Image.open(fp)
            print(f"File: {os.path.relpath(fp, path)}")
            print(f"Size: {img.size}")
            print(f"Mode: {img.mode}")
            break
    else:
        continue
    break
