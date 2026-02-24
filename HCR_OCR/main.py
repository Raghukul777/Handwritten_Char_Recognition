"""
Main Entry Point for Handwritten Digit Recognition System

Usage:
    Training:
        python main.py --train
    
    Prediction:
        python main.py --predict <image_path>
"""

import argparse
import torch
import os
import sys

from dataset.emnist_loader import get_dataloaders
from model.cnn_classifier import create_model
from training.train import train_model, finetune_model
from inference.predict import predict_word, load_model


def train(args):
    """Train the model"""
    print("=" * 60)
    print("TRAINING MODE")
    print("=" * 60)
    
    # Check if dataset exists
    train_csv = "data/emnist/emnist-digits-train.csv"
    test_csv = "data/emnist/emnist-digits-test.csv"
    
    if not os.path.exists(train_csv) or not os.path.exists(test_csv):
        print("\n❌ ERROR: EMNIST dataset not found!")
        print("\nPlease download the EMNIST digits dataset CSV files:")
        print("  - emnist-digits-train.csv")
        print("  - emnist-digits-test.csv")
        print("\nAnd place them in: data/emnist/")
        print("\nDataset can be downloaded from:")
        print("  https://www.nist.gov/itl/products-and-services/emnist-dataset")
        sys.exit(1)
    
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"\nUsing device: {device}")
    
    # Load data
    print("\nLoading dataset...")
    train_loader, test_loader = get_dataloaders(
        train_csv, 
        test_csv, 
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    print("\nCreating model...")
    model = create_model(num_classes=10, device=device)
    
    # Train
    print("\nStarting training...")
    train_model(
        model,
        train_loader,
        test_loader,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        device=device,
        save_path=args.model_path
    )
    
    print("\n✅ Training completed successfully!")


def adapt(args):
    """Adapt the model to user handwriting data"""
    print("=" * 60)
    print("ADAPTATION MODE")
    print("=" * 60)
    
    from dataset.custom_loader import CustomDigitsDataset
    from torch.utils.data import DataLoader
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load custom data
    print("\nLoading user digits dataset...")
    custom_dataset = CustomDigitsDataset(root_dir='data/user_digits')
    if len(custom_dataset) == 0:
        print("\n❌ ERROR: User digits dataset is empty!")
        print("Please run prediction on some images first to collect character samples.")
        print("Samples are saved to 'data/user_digits/' automatically.")
        sys.exit(1)
        
    train_loader = DataLoader(custom_dataset, batch_size=min(len(custom_dataset), args.adapt_batch_size), shuffle=True)
    
    # Load base model
    print("\nLoading base model for adaptation...")
    try:
        model = load_model(model_path='outputs/models/digit_cnn.pth', device=device)
    except FileNotFoundError:
        print("\n❌ ERROR: Base model not found! Please train the base model first using --train.")
        sys.exit(1)
        
    # Adapt
    print("\nStarting adaptation...")
    adapt_model(
        model,
        train_loader,
        num_epochs=args.adapt_epochs,
        learning_rate=args.adapt_lr,
        device=device,
        save_path=args.adapted_model_path
    )
    
    print("\n✅ Adaptation completed successfully!")
    print(f"Adapted model saved as: {args.adapted_model_path}")


def predict(args):
    """Predict from image"""
    print("=" * 60)
    print("PREDICTION MODE")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"\n❌ ERROR: Model not found at {args.model_path}")
        print("\nPlease train the model first using:")
        print("  python main.py --train")
        sys.exit(1)
    
    # Check if image exists
    if not os.path.exists(args.image):
        print(f"\n❌ ERROR: Image not found at {args.image}")
        sys.exit(1)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Predict
    result = predict_word(args.image, model_path=args.model_path, device=device)
    
    print("\n" + "=" * 60)
    print(f"RECOGNIZED TEXT: {result}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Handwritten Digit Recognition System")
    
    # Mode
    parser.add_argument('--train', action='store_true', help='Train the model from scratch')
    parser.add_argument('--adapt', action='store_true', help='Adapt to user handwriting')
    parser.add_argument('--predict', type=str, metavar='IMAGE', help='Predict from image')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs (default: 10)')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate (default: 0.001)')
    parser.add_argument('--num-workers', type=int, default=2, help='Number of data loading workers (default: 2)')
    
    # Adaptation arguments
    parser.add_argument('--adapt-epochs', type=int, default=5, help='Number of adaptation epochs (default: 5)')
    parser.add_argument('--adapt-lr', type=float, default=0.0001, help='Adaptation learning rate (default: 0.0001)')
    parser.add_argument('--adapt-batch-size', type=int, default=16, help='Adaptation batch size (default: 16)')
    
    # Model path
    parser.add_argument('--model-path', type=str, default='outputs/models/digit_cnn.pth',
                        help='Path to save/load model (default: outputs/models/digit_cnn.pth)')
    parser.add_argument('--adapted-model-path', type=str, default='outputs/models/digit_cnn_adapted.pth',
                        help='Path to save adapted model')
    
    args = parser.parse_args()
    
    # Execute based on mode
    if args.train:
        train(args)
    elif args.adapt:
        adapt(args)
    elif args.predict:
        args.image = args.predict
        predict(args)
    else:
        parser.print_help()
        print("\n❌ ERROR: Please specify either --train, --adapt, or --predict")
        sys.exit(1)


if __name__ == "__main__":
    main()
