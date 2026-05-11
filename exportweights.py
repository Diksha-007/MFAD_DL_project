import torch

# Load the true best model checkpoint
ckpt = torch.load('checkpoints/checkpoint_epoch_010.pt', map_location='cpu', weights_only=False)

# Export just the model weights (stripping optimizer state, etc.)
torch.save(ckpt['model_state'], 'models/efficientnet_b4_mfad_final.pth')

print("Best weights successfully exported to final checkpoint!")
