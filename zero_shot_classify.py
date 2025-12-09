import torch
from PIL import Image

from transformers import ViTFeatureExtractor, AutoTokenizer

from train_vit_bert_coco_sigmoid import ViT_BERT_Sigmoid


# ---- Config ----
CKPT_PATH = "vit_bert_coco_sigmoid_bs32_ep3/epoch_3.pt"
VIT_NAME = "google/vit-base-patch16-224-in21k"
BERT_NAME = "bert-base-uncased"
PROJ_DIM = 256


def load_model(device="cpu"):
    model = ViT_BERT_Sigmoid(
        vit_name=VIT_NAME,
        bert_name=BERT_NAME,
        proj_dim=PROJ_DIM,
    ).to(device)

    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def zero_shot_classify_image(
    image_path,
    class_names,
    device="cpu",
):
    """
    image_path : path to image file
    class_names: list of label strings, e.g. ["dog", "cat", "car"]
    """
    # 1) load processors
    feature_extractor = ViTFeatureExtractor.from_pretrained(VIT_NAME)
    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)

    # 2) load model
    model = load_model(device)

    # 3) load and preprocess image
    img = Image.open(image_path).convert("RGB")
    img_batch = feature_extractor(images=[img], return_tensors="pt").to(device)

    # 4) build text prompts (optional: add template)
    prompts = [f"a photo of a {name}" for name in class_names]
    txt_batch = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        img_emb = model.encode_image(img_batch["pixel_values"])        # [1, D]
        txt_emb = model.encode_text(
            txt_batch["input_ids"],
            txt_batch["attention_mask"],
        )                                                              # [C, D]

        # cosine similarity (embeddings already normalized)
        scores = img_emb @ txt_emb.T                                   # [1, C]
        scores = scores.squeeze(0)                                     # [C]

        best_idx = scores.argmax().item()
        best_class = class_names[best_idx]

    return best_class, scores.cpu().tolist()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Example usage
    image_path = "example3.jpg"  # <-- put your image here
    class_names = ["dog", "cat", "car", "person", "bicycle"]

    pred_class, scores = zero_shot_classify_image(
        image_path=image_path,
        class_names=class_names,
        device=device,
    )

    print("Classes:", class_names)
    print("Scores:", scores)
    print("Predicted:", pred_class)
