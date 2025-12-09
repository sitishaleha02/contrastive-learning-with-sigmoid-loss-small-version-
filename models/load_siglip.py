import torch
from transformers import AutoProcessor, SiglipModel

siglip_name = "google/siglip-base-patch16-224"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

processor = AutoProcessor.from_pretrained(siglip_name)
model = SiglipModel.from_pretrained(siglip_name).to(device)

model.requires_grad_(True)
