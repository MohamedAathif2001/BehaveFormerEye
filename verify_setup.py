"""
GazeFormer Setup Verification Script
Checks if everything is properly configured
"""

import os
import sys
import json

def check_file(path, description):
    """Check if a file exists"""
    if os.path.exists(path):
        print(f"  ✓ {description}")
        return True
    else:
        print(f"  ✗ {description} - NOT FOUND")
        return False

def check_directory(path, description):
    """Check if a directory exists"""
    if os.path.isdir(path):
        print(f"  ✓ {description}")
        return True
    else:
        print(f"  ✗ {description} - NOT FOUND")
        return False

def check_config():
    """Validate config.json"""
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
        
        required_keys = ['model', 'training', 'data', 'device']
        for key in required_keys:
            if key not in config:
                print(f"  ✗ Missing '{key}' in config.json")
                return False
        
        print(f"  ✓ config.json is valid")
        return True
    except Exception as e:
        print(f"  ✗ Error reading config.json: {e}")
        return False

def check_python_modules():
    """Check if required Python modules are installed"""
    modules = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'scikit-learn',
        'scipy': 'SciPy',
        'tqdm': 'tqdm'
    }
    
    all_good = True
    for module, name in modules.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT INSTALLED")
            all_good = False
    
    return all_good

def main():
    print("="*60)
    print("GazeFormer Setup Verification")
    print("="*60)
    
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    print(f"\nWorking directory: {os.getcwd()}")
    
    all_checks_passed = True
    
    # Check directory structure
    print("\n1. Checking Directory Structure:")
    all_checks_passed &= check_directory('data', 'data/')
    all_checks_passed &= check_directory('models', 'models/')
    all_checks_passed &= check_directory('training', 'training/')
    all_checks_passed &= check_directory('evaluation', 'evaluation/')
    all_checks_passed &= check_directory('checkpoints', 'checkpoints/')
    all_checks_passed &= check_directory('checkpoints/best_models', 'checkpoints/best_models/')
    
    # Check core files
    print("\n2. Checking Core Files:")
    all_checks_passed &= check_file('config.json', 'config.json')
    all_checks_passed &= check_file('run.py', 'run.py')
    all_checks_passed &= check_file('requirements.txt', 'requirements.txt')
    all_checks_passed &= check_file('README.md', 'README.md')
    all_checks_passed &= check_file('QUICKSTART.md', 'QUICKSTART.md')
    all_checks_passed &= check_file('quickstart.sh', 'quickstart.sh')
    
    # Check module files
    print("\n3. Checking Module Files:")
    all_checks_passed &= check_file('data/preprocess.py', 'data/preprocess.py')
    all_checks_passed &= check_file('models/model.py', 'models/model.py')
    all_checks_passed &= check_file('training/train.py', 'training/train.py')
    all_checks_passed &= check_file('evaluation/metrics.py', 'evaluation/metrics.py')
    all_checks_passed &= check_file('evaluation/test.py', 'evaluation/test.py')
    
    # Check config validity
    print("\n4. Checking Configuration:")
    all_checks_passed &= check_config()
    
    # Check Python dependencies
    print("\n5. Checking Python Dependencies:")
    all_checks_passed &= check_python_modules()
    
    # Check executable permissions
    print("\n6. Checking Permissions:")
    if os.name != 'nt':  # Not Windows
        if os.access('quickstart.sh', os.X_OK):
            print("  ✓ quickstart.sh is executable")
        else:
            print("  ⚠ quickstart.sh not executable (run: chmod +x quickstart.sh)")
            all_checks_passed &= False
    
    # Final result
    print("\n" + "="*60)
    if all_checks_passed:
        print("✓ All checks passed! GazeFormer is ready to use.")
        print("\nNext steps:")
        print("  1. Prepare your eye tracking data pickle file")
        print("  2. Run: python run.py --mode preprocess --input <your_data.pickle>")
        print("  3. Run: python run.py --mode train --epochs 200")
        print("  4. Run: python run.py --mode test --model <best_model.pt>")
        print("\nOr use the automated pipeline:")
        print("  ./quickstart.sh <your_data.pickle> 200")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        print("\nTo install missing dependencies:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    print("="*60)

if __name__ == '__main__':
    main()
