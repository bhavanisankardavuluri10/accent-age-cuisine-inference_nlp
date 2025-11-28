"""Test script to verify GPU availability and tensor placement."""
import torch

from .model import BiLSTMClassifier

def test_gpu_availability():
    """Test if CUDA is available."""
    print("=" * 60)
    print("GPU Availability Test")
    print("=" * 60)
    
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"Current device: {torch.cuda.current_device()}")
        
        # Test tensor operations
        print("\n" + "=" * 60)
        print("Tensor Placement Test")
        print("=" * 60)
        
        device = torch.device("cuda")
        
        # Create a test tensor on GPU
        x = torch.randn(100, 100).to(device)
        print(f"\nTest tensor created on: {x.device}")
        
        # Test matrix multiplication on GPU
        y = torch.mm(x, x)
        print(f"Matrix multiplication result on: {y.device}")
        
        # Test model placement
        print("\n" + "=" * 60)
        print("Model Placement Test")
        print("=" * 60)
        
        model = BiLSTMClassifier(input_dim=768, hidden_dim=256, num_layers=2, num_classes=6)
        model = model.to(device)
        
        print(f"\nModel placed on: {next(model.parameters()).device}")
        
        # Test forward pass
        test_input = torch.randn(2, 10, 768).to(device)  # batch_size=2, seq_len=10, input_dim=768
        lengths = torch.tensor([10, 8])
        
        with torch.no_grad():
            output = model(test_input, lengths)
        
        print(f"Model output shape: {output.shape}")
        print(f"Model output on: {output.device}")
        
        print("\n" + "=" * 60)
        print("✓ All GPU tests passed!")
        print("=" * 60)
        
    else:
        print("\n" + "=" * 60)
        print("⚠ CUDA is not available.")
        print("=" * 60)
        print("\nPossible reasons:")
        print("1. You don't have an NVIDIA GPU")
        print("2. NVIDIA drivers are not installed or outdated")
        print("3. PyTorch CPU version is installed instead of CUDA version")
        print("\nTo install PyTorch with CUDA support, run:")
        print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
        

if __name__ == "__main__":
    test_gpu_availability()
