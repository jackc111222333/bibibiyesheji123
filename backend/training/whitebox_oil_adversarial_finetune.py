from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms, utils as vutils

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
THIRD_PARTY_ROOT = PROJECT_ROOT / 'third_party' / 'whitebox_pytorch'
for path in (PROJECT_ROOT, BACKEND_ROOT, THIRD_PARTY_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from generator_model import Generator  # type: ignore

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
DEFAULT_PRETRAINED_WEIGHT = THIRD_PARTY_ROOT / 'weights' / 'sceneryonly.pth.tar'


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.convert('RGB')
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path, image_size: int, training: bool = True, validate_images: bool = True) -> None:
        candidates = [path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if validate_images:
            self.files = [path for path in sorted(candidates) if is_valid_image(path)]
            self.invalid_files = [str(path) for path in sorted(candidates) if path not in self.files]
            if self.invalid_files:
                print(f'[dataset] skipped {len(self.invalid_files)} invalid files from {root}')
                for file in self.invalid_files[:10]:
                    print(f'  - {file}')
        else:
            self.files = sorted(candidates)
            self.invalid_files = []
            print(f'[dataset] validation skipped for {root}, using {len(self.files)} files directly')
        if not self.files:
            raise ValueError(f'No valid images found in {root}')

        transform_steps = [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        ]
        if training:
            transform_steps.append(transforms.RandomHorizontalFlip(p=0.5))
        transform_steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self.transform = transforms.Compose(transform_steps)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.files[index]).convert('RGB')
        return self.transform(image)


class VGGFeatureExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1
        features = models.vgg19(weights=weights).features.eval()
        for param in features.parameters():
            param.requires_grad = False
        self.blocks = nn.ModuleList([
            features[:4],
            features[4:9],
            features[9:18],
            features[18:27],
        ])
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x * 0.5 + 0.5).clamp(0.0, 1.0)
        x = (x - self.mean) / self.std
        outputs: list[torch.Tensor] = []
        for block in self.blocks:
            x = block(x)
            outputs.append(x)
        return outputs


class OilDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        in_ch = channels[0]
        for out_ch in channels[1:]:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                nn.GroupNorm(1, out_ch),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            in_ch = out_ch
        layers.extend([
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(1, in_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_ch, 1, kernel_size=3, stride=1, padding=1),
        ])
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def gram_matrix(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    features = x.view(b, c, h * w)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram / (c * h * w)


def total_variation_loss(x: torch.Tensor) -> torch.Tensor:
    loss_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    loss_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return loss_h + loss_w


def discriminator_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    loss_real = torch.relu(1.0 - real_logits).mean()
    loss_fake = torch.relu(1.0 + fake_logits).mean()
    return loss_real + loss_fake


def generator_hinge_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


@dataclass
class LossWeights:
    adv: float = 1.0
    content: float = 1.2
    style: float = 5.0
    tv: float = 1e-4


def append_log(log_path: Path, message: str) -> None:
    print(message, flush=True)
    with log_path.open('a', encoding='utf-8') as fp:
        fp.write(message + '\n')


def save_preview_grid(generator: Generator, photo_batch: torch.Tensor, epoch: int, output_dir: Path, device: torch.device) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        fake = torch.tanh(generator(photo_batch.to(device))).cpu()
    panel = torch.cat([photo_batch.cpu() * 0.5 + 0.5, fake * 0.5 + 0.5], dim=0)
    vutils.save_image(panel, output_dir / f'epoch_{epoch:03d}.jpg', nrow=photo_batch.size(0))


def load_generator(generator: Generator, pretrained_weight: Path, device: torch.device) -> None:
    checkpoint = torch.load(str(pretrained_weight), map_location=device, weights_only=False)
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    generator.load_state_dict(state_dict)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Adversarial White-box oil painting fine-tuning script')
    parser.add_argument('--photo-train', type=Path, default=Path('dataset/photo_content_hayao/train'))
    parser.add_argument('--photo-val', type=Path, default=Path('dataset/photo_content_hayao/val'))
    parser.add_argument('--oil-train', type=Path, default=Path('dataset/oil_painting_style/train'))
    parser.add_argument('--pretrained-weight', type=Path, default=DEFAULT_PRETRAINED_WEIGHT)
    parser.add_argument('--output-dir', type=Path, default=Path('backend/training_runs/whitebox_oil_adv_run1'))
    parser.add_argument('--resume-checkpoint', type=Path)
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--generator-lr', type=float, default=1e-4)
    parser.add_argument('--discriminator-lr', type=float, default=4e-4)
    parser.add_argument('--adv-weight', type=float, default=1.0)
    parser.add_argument('--content-weight', type=float, default=1.2)
    parser.add_argument('--style-weight', type=float, default=5.0)
    parser.add_argument('--tv-weight', type=float, default=1e-4)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--log-interval', type=int, default=20)
    parser.add_argument('--skip-image-validation', action='store_true')
    parser.add_argument('--seed', type=int, default=20260330)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    seed_everything(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = args.output_dir / 'checkpoints'
    previews_dir = args.output_dir / 'previews'
    log_path = args.output_dir / 'train.log'
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text('', encoding='utf-8')

    photo_train = ImageFolderDataset(args.photo_train, args.image_size, training=True, validate_images=not args.skip_image_validation)
    oil_train = ImageFolderDataset(args.oil_train, args.image_size, training=True, validate_images=not args.skip_image_validation)
    photo_val = ImageFolderDataset(args.photo_val, args.image_size, training=False, validate_images=not args.skip_image_validation)

    photo_loader = DataLoader(photo_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    oil_loader = DataLoader(oil_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
    val_loader = DataLoader(photo_val, batch_size=min(4, len(photo_val)), shuffle=False, num_workers=0)

    generator = Generator(img_channels=3).to(device)
    discriminator = OilDiscriminator().to(device)
    optimizer_g = Adam(generator.parameters(), lr=args.generator_lr, betas=(0.5, 0.999))
    optimizer_d = Adam(discriminator.parameters(), lr=args.discriminator_lr, betas=(0.5, 0.999))
    feature_extractor = VGGFeatureExtractor().to(device)
    loss_weights = LossWeights(
        adv=args.adv_weight,
        content=args.content_weight,
        style=args.style_weight,
        tv=args.tv_weight,
    )

    start_epoch = 1
    if args.resume_checkpoint and args.resume_checkpoint.exists():
        checkpoint = torch.load(str(args.resume_checkpoint), map_location=device, weights_only=False)
        generator.load_state_dict(checkpoint['generator'])
        discriminator.load_state_dict(checkpoint['discriminator'])
        optimizer_g.load_state_dict(checkpoint['optimizer_g'])
        optimizer_d.load_state_dict(checkpoint['optimizer_d'])
        start_epoch = int(checkpoint['epoch']) + 1
    else:
        load_generator(generator, args.pretrained_weight, device)

    append_log(log_path, f'[setup] device={device.type} image_size={args.image_size} batch_size={args.batch_size} epochs={args.epochs} generator_lr={args.generator_lr} discriminator_lr={args.discriminator_lr}')
    append_log(log_path, f'[dataset] photo_train={len(photo_train)} oil_train={len(oil_train)} photo_val={len(photo_val)}')

    preview_batch = next(iter(val_loader)).to(device)
    anime_iter = cycle(oil_loader)

    for epoch in range(start_epoch, args.epochs + 1):
        generator.train()
        discriminator.train()

        running_d = 0.0
        running_g = 0.0
        running_adv = 0.0
        running_content = 0.0
        running_style = 0.0
        running_tv = 0.0
        batch_count = 0
        epoch_start = time.time()

        for batch_idx, photo_batch in enumerate(photo_loader, start=1):
            photo_batch = photo_batch.to(device)
            oil_batch = next(anime_iter).to(device)

            with torch.no_grad():
                fake_batch = torch.tanh(generator(photo_batch))

            real_logits = discriminator(oil_batch)
            fake_logits = discriminator(fake_batch.detach())
            d_loss = discriminator_hinge_loss(real_logits, fake_logits)
            optimizer_d.zero_grad(set_to_none=True)
            d_loss.backward()
            optimizer_d.step()

            fake_batch = torch.tanh(generator(photo_batch))
            fake_logits = discriminator(fake_batch)
            adv_loss = generator_hinge_loss(fake_logits)

            fake_features = feature_extractor(fake_batch)
            photo_features = feature_extractor(photo_batch)
            oil_features = feature_extractor(oil_batch)

            content_loss = torch.nn.functional.l1_loss(fake_features[2], photo_features[2])
            style_loss = sum(
                torch.nn.functional.l1_loss(gram_matrix(fake_feature), gram_matrix(oil_feature))
                for fake_feature, oil_feature in zip(fake_features[:3], oil_features[:3])
            ) / 3.0
            tv_loss = total_variation_loss(fake_batch)

            g_loss = (
                loss_weights.adv * adv_loss
                + loss_weights.content * content_loss
                + loss_weights.style * style_loss
                + loss_weights.tv * tv_loss
            )

            optimizer_g.zero_grad(set_to_none=True)
            g_loss.backward()
            optimizer_g.step()

            running_d += d_loss.item()
            running_g += g_loss.item()
            running_adv += adv_loss.item()
            running_content += content_loss.item()
            running_style += style_loss.item()
            running_tv += tv_loss.item()
            batch_count += 1

            if batch_idx % args.log_interval == 0 or batch_idx == len(photo_loader):
                append_log(
                    log_path,
                    (
                        f'[train] epoch={epoch}/{args.epochs} batch={batch_idx}/{len(photo_loader)} '
                        f'd={running_d / batch_count:.4f} g={running_g / batch_count:.4f} '
                        f'adv={running_adv / batch_count:.4f} content={running_content / batch_count:.4f} '
                        f'style={running_style / batch_count:.4f} tv={running_tv / batch_count:.4f} '
                        f'elapsed={time.time() - epoch_start:.1f}s'
                    ),
                )

        epoch_time = time.time() - epoch_start
        append_log(
            log_path,
            (
                f'[epoch] epoch={epoch}/{args.epochs} d={running_d / batch_count:.4f} '
                f'g={running_g / batch_count:.4f} adv={running_adv / batch_count:.4f} '
                f'content={running_content / batch_count:.4f} style={running_style / batch_count:.4f} '
                f'tv={running_tv / batch_count:.4f} epoch_time={epoch_time:.1f}s'
            ),
        )

        save_preview_grid(generator, preview_batch, epoch, previews_dir, device)
        torch.save(
            {
                'epoch': epoch,
                'generator': generator.state_dict(),
                'discriminator': discriminator.state_dict(),
                'optimizer_g': optimizer_g.state_dict(),
                'optimizer_d': optimizer_d.state_dict(),
                'args': vars(args),
            },
            checkpoints_dir / f'whitebox_oil_adv_epoch_{epoch:03d}.pth',
        )


if __name__ == '__main__':
    main()
