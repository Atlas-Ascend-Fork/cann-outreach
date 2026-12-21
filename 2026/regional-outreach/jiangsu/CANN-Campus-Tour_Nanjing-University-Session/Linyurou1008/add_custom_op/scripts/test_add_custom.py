#!/usr/bin/env python3
"""
Test script for add_custom operator
Generates random test data and verifies operator correctness
"""

import numpy as np
import os
import sys

def generate_test_data(shape=(1024, 512), dtype=np.float16):
    """Generate random test data"""
    x = np.random.randn(*shape).astype(dtype)
    y = np.random.randn(*shape).astype(dtype)
    return x, y

def verify_result(x, y, z, tolerance=1e-3):
    """Verify z = x + y"""
    expected = x + y
    diff = np.abs(z - expected)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"Max difference: {max_diff}")
    print(f"Mean difference: {mean_diff}")
    
    if max_diff < tolerance:
        print("✓ Test PASSED")
        return True
    else:
        print("✗ Test FAILED")
        return False

def main():
    """Main test function"""
    print("Generating test data...")
    x, y = generate_test_data()
    
    print(f"Input x shape: {x.shape}, dtype: {x.dtype}")
    print(f"Input y shape: {y.shape}, dtype: {y.dtype}")
    
    # Save test data for operator execution
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    x_path = os.path.join(data_dir, "input_x.bin")
    y_path = os.path.join(data_dir, "input_y.bin")
    z_path = os.path.join(data_dir, "output_z.bin")
    
    x.tofile(x_path)
    y.tofile(y_path)
    
    print(f"Test data saved to: {data_dir}")
    
    # Note: Actual operator execution requires Ascend runtime
    # This script prepares the test data for verification
    
    print("\n=== Test data preparation complete ===")
    print("To run full verification:")
    print("1. Execute operator on Ascend device")
    print("2. Run: python3 scripts/verify_result.py")

if __name__ == "__main__":
    main()