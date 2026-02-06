#!/bin/bash
# GazeFormer Quick Start Script
# Runs complete pipeline: preprocess → train → test

set -e  # Exit on error

echo "=========================================="
echo "GazeFormer - Complete Pipeline"
echo "=========================================="
echo ""

# Check arguments
if [ "$#" -lt 1 ]; then
    echo "Usage: ./quickstart.sh <input_pickle> [epochs]"
    echo "Example: ./quickstart.sh /path/to/eye_data.pickle 200"
    exit 1
fi

INPUT_PICKLE=$1
EPOCHS=${2:-200}

echo "Input: $INPUT_PICKLE"
echo "Epochs: $EPOCHS"
echo ""

# Check input file exists
if [ ! -f "$INPUT_PICKLE" ]; then
    echo "Error: File not found: $INPUT_PICKLE"
    exit 1
fi

# Step 1: Preprocessing
echo "=========================================="
echo "Step 1: Preprocessing"
echo "=========================================="
python run.py --mode preprocess --input "$INPUT_PICKLE"

if [ $? -ne 0 ]; then
    echo "Error: Preprocessing failed!"
    exit 1
fi

echo ""
echo "✓ Preprocessing complete"
echo ""

# Step 2: Training
echo "=========================================="
echo "Step 2: Training ($EPOCHS epochs)"
echo "=========================================="
python run.py --mode train --epochs $EPOCHS

if [ $? -ne 0 ]; then
    echo "Error: Training failed!"
    exit 1
fi

echo ""
echo "✓ Training complete"
echo ""

# Step 3: Find best model
echo "=========================================="
echo "Step 3: Finding Best Model"
echo "=========================================="

BEST_MODEL=$(ls -1 checkpoints/best_models/best_model_*.pt 2>/dev/null | head -n 1)

if [ -z "$BEST_MODEL" ]; then
    echo "Warning: No best model found, using latest checkpoint..."
    BEST_MODEL=$(ls -1 checkpoints/best_models/checkpoint_*.pt 2>/dev/null | tail -n 1)
fi

if [ -z "$BEST_MODEL" ]; then
    echo "Error: No trained models found!"
    exit 1
fi

echo "Best model: $BEST_MODEL"
echo ""

# Step 4: Testing
echo "=========================================="
echo "Step 4: Testing"
echo "=========================================="
python run.py --mode test --model "$BEST_MODEL"

if [ $? -ne 0 ]; then
    echo "Error: Testing failed!"
    exit 1
fi

echo ""
echo "=========================================="
echo "✓ Pipeline Complete!"
echo "=========================================="
echo ""
echo "Best model: $BEST_MODEL"
echo ""
echo "Next steps:"
echo "  - Review metrics above"
echo "  - Continue training: python run.py --mode continue --epochs $((EPOCHS+100)) --initepoch $EPOCHS --model $BEST_MODEL"
echo ""
