"""
Verification script to check project setup

Run this to verify all modules are importable and basic functionality works
"""

import sys
import os

def check_imports():
    """Check if all modules can be imported"""
    print("=" * 60)
    print("CHECKING MODULE IMPORTS")
    print("=" * 60)
    
    modules = [
        ('dataset.emnist_loader', 'EMNIST Dataset Loader'),
        ('model.cnn_classifier', 'CNN Classifier'),
        ('training.train', 'Training Module'),
        ('segmentation.segment', 'Character Segmentation'),
        ('inference.predict', 'Prediction Pipeline'),
        ('app.load_model', 'Model Loader'),
        ('app.api', 'FastAPI Backend'),
    ]
    
    all_ok = True
    for module_name, description in modules:
        try:
            __import__(module_name)
            print(f"✓ {description:30s} - OK")
        except Exception as e:
            print(f"✗ {description:30s} - FAILED: {e}")
            all_ok = False
    
    return all_ok


def check_directories():
    """Check if all required directories exist"""
    print("\n" + "=" * 60)
    print("CHECKING DIRECTORY STRUCTURE")
    print("=" * 60)
    
    directories = [
        'data/emnist',
        'dataset',
        'model',
        'training',
        'segmentation',
        'inference',
        'app',
        'frontend',
        'outputs/models',
    ]
    
    all_ok = True
    for directory in directories:
        if os.path.exists(directory):
            print(f"✓ {directory:30s} - EXISTS")
        else:
            print(f"✗ {directory:30s} - MISSING")
            all_ok = False
    
    return all_ok


def check_files():
    """Check if all required files exist"""
    print("\n" + "=" * 60)
    print("CHECKING REQUIRED FILES")
    print("=" * 60)
    
    files = [
        'main.py',
        'requirements.txt',
        'README.md',
        'dataset/emnist_loader.py',
        'model/cnn_classifier.py',
        'training/train.py',
        'segmentation/segment.py',
        'inference/predict.py',
        'app/api.py',
        'app/load_model.py',
        'frontend/ui.py',
    ]
    
    all_ok = True
    for file in files:
        if os.path.exists(file):
            print(f"✓ {file:40s} - EXISTS")
        else:
            print(f"✗ {file:40s} - MISSING")
            all_ok = False
    
    return all_ok


def check_dataset():
    """Check if dataset files are present"""
    print("\n" + "=" * 60)
    print("CHECKING DATASET FILES")
    print("=" * 60)
    
    train_csv = 'data/emnist/emnist-digits-train.csv'
    test_csv = 'data/emnist/emnist-digits-test.csv'
    
    dataset_ok = True
    
    if os.path.exists(train_csv):
        size = os.path.getsize(train_csv) / (1024 * 1024)  # MB
        print(f"✓ Training CSV - EXISTS ({size:.1f} MB)")
    else:
        print(f"✗ Training CSV - MISSING")
        dataset_ok = False
    
    if os.path.exists(test_csv):
        size = os.path.getsize(test_csv) / (1024 * 1024)  # MB
        print(f"✓ Test CSV - EXISTS ({size:.1f} MB)")
    else:
        print(f"✗ Test CSV - MISSING")
        dataset_ok = False
    
    if not dataset_ok:
        print("\n⚠️  Dataset files not found!")
        print("Please download EMNIST digits CSV files from:")
        print("https://www.nist.gov/itl/products-and-services/emnist-dataset")
        print("And place them in data/emnist/")
    
    return dataset_ok


def test_model_creation():
    """Test if model can be created"""
    print("\n" + "=" * 60)
    print("TESTING MODEL CREATION")
    print("=" * 60)
    
    try:
        import torch
        from model.cnn_classifier import create_model
        
        model = create_model(num_classes=10, device='cpu')
        
        # Test forward pass
        dummy_input = torch.randn(1, 1, 28, 28)
        output = model(dummy_input)
        
        print(f"✓ Model created successfully")
        print(f"✓ Input shape: {dummy_input.shape}")
        print(f"✓ Output shape: {output.shape}")
        print(f"✓ Model has {sum(p.numel() for p in model.parameters())} parameters")
        
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False


def main():
    """Run all verification checks"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "HCR OCR PROJECT VERIFICATION" + " " * 20 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    results = []
    
    # Run checks
    results.append(("Directory Structure", check_directories()))
    results.append(("Required Files", check_files()))
    results.append(("Module Imports", check_imports()))
    results.append(("Model Creation", test_model_creation()))
    results.append(("Dataset Files", check_dataset()))
    
    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    for check_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{check_name:30s} - {status}")
    
    all_passed = all(result for _, result in results[:-1])  # Exclude dataset check
    dataset_ok = results[-1][1]
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ PROJECT SETUP COMPLETE!")
        if not dataset_ok:
            print("\n⚠️  Note: Dataset files are missing.")
            print("Download them to start training.")
        else:
            print("\n🚀 Ready to train! Run: python main.py --train")
    else:
        print("❌ SOME CHECKS FAILED!")
        print("Please fix the issues above.")
    print("=" * 60)


if __name__ == "__main__":
    main()
