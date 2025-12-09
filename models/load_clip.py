from transformers import AutoProcessor, AutoModel

clip_name = "openai/clip-vit-base-patch32"
laion_name = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"

clip_model = AutoModel.from_pretrained(clip_name)
clip_processor = AutoProcessor.from_pretrained(clip_name)

laion_model = AutoModel.from_pretrained(laion_name)
laion_processor = AutoProcessor.from_pretrained(laion_name)
