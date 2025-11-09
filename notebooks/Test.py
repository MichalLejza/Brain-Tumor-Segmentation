from tqdm import tqdm

from semantic_segmentation.src.dataset_handler.datahandler import DataHandler
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleSegmentationModel(nn.Module):
    def __init__(self, in_channels=4, num_classes=5):
        super(SimpleSegmentationModel, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),  # [B, 16, H, W]
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 16, H/2, W/2]
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # [B, 32, H/4, W/4]
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),  # [B, 16, H/2, W/2]
            nn.ReLU(),
            nn.ConvTranspose2d(16, num_classes, kernel_size=2, stride=2)  # [B, num_classes, H, W]
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x  # Nie ma softmax — zostawiamy to funkcji straty

if __name__ == '__main__':
    data_handler = DataHandler()
    data_loader = data_handler.get_loader("train")
    model = SimpleSegmentationModel(in_channels=4, num_classes=5)
    model.to("cuda")  # Jeśli używasz GPU

    for images, masks in tqdm(data_loader, total=len(data_loader), desc="Training"):
        images = images.to("cuda")
        masks = masks.squeeze(1).long().to("cuda")  # masks: [B, H, W] dla CrossEntropyLoss
        outputs = model(images)  # outputs: [B, 4, H, W]

        loss = F.cross_entropy(outputs, masks)  # tylko jeśli chcesz przetestować stratę
        loss.backward()  # lub opt.step() jeśli testujesz całą pętlę
