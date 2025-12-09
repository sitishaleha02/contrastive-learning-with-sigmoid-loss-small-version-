# utils/dataloader.py

from torch.utils.data import DataLoader

class ImageTextDataset:
    def __init__(self, hf_dataset):
        self.ds = hf_dataset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        return item["image"], item["caption"]


def make_loader(dataset, processor, batch_size=32):
    wrapped = ImageTextDataset(dataset)

    def collate(batch):
        images, texts = list(zip(*batch))
        enc = processor(
            images=[img.convert("RGB") for img in images],
            text=list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        return enc, texts

    return DataLoader(
        wrapped,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # 0 is safest on Windows
        collate_fn=collate,
    )
