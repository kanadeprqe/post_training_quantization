import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from tqdm import tqdm
import os
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple
from post_training_quantization.VWW.dataset import VWWDataset

matplotlib.use('Agg')


def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_training_curves(train_losses, train_accs, save_path):
    """Plot and save training curves (only training metrics)"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss curves
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    ax2.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to: {save_path}")


ImageShape = namedtuple('ImageShape', 'height width channels')

# Argument parser
parser = argparse.ArgumentParser(description="Train a model to predict whether an image contains a person")
parser.add_argument("--input-height", default=96, type=int, help="Height of input")
parser.add_argument("--input-width", default=96, type=int, help="Width of input")
parser.add_argument("--model-prefix", default="mobilenet", help="Prefix for model naming")

parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
parser.add_argument("--learning-rate", type=float, default=1e-2, help="Initial learning rate")
parser.add_argument("--augment-level", type=int, default=3, choices=[0, 1, 2, 3],
                    help="Data augmentation level")

parser.add_argument("--decay-rate", type=float, default=1., help="LR decay rate")
parser.add_argument("--lr-decay-start-epoch", type=int, default=90,
                    help="Start learning rate decay after this epoch")

parser.add_argument("--num-workers", type=int, default=0, help="Number of data workers")
parser.add_argument("--pin-memory", action='store_true', default=False, help="Pin memory")
parser.add_argument("--deploy", action='store_true', help="Skip training and export model")
# parser.add_argument("--alpha", type=float, default=0.25, help="Depth multiplier of MobilenetV2")
parser.add_argument("--verbose", type=int, default=2, help="Printing verbosity")

class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution: Core component of MobileNetV1"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()

        # Depthwise Convolution
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, stride=stride, padding=1,
            groups=in_channels, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU6(inplace=True)

        # Pointwise Convolution
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x


class TinyMobileNetV1(nn.Module):
    """Ultra-lightweight MobileNetV1 designed for microcontrollers like Arduino"""

    def __init__(self, num_classes=2, width_mult=0.05, num_layers=3):
        super(TinyMobileNetV1, self).__init__()

        # Calculate channel numbers (apply width_mult)
        def make_divisible(ch, divisor=8):
            return int(ch * width_mult)

        # First layer: Standard convolution
        self.first_conv = nn.Sequential(
            nn.Conv2d(3, make_divisible(32), kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(make_divisible(32)),
            nn.ReLU6(inplace=True)
        )

        layers = []
        in_ch = make_divisible(32)

        # Layer configurations: (out_channels, stride)
        configs = [
            (64, 1),  # Layer 1
            (128, 2),  # Layer 2 (downsample)
            (128, 1),  # Layer 3
            (256, 2),  # Layer 4 (downsample)
            (256, 1),  # Layer 5
            (512, 2),  # Layer 6 (downsample)
        ]

        for i in range(min(num_layers, len(configs))):
            out_ch, stride = configs[i]
            out_ch = make_divisible(out_ch)
            layers.append(DepthwiseSeparableConv(in_ch, out_ch, stride))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.final_channels = in_ch

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.final_channels, num_classes, bias=False),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)

    def forward(self, x):
        x = self.first_conv(x)
        x = self.features(x)
        x = self.classifier(x)
        return x


# Usage examples and different configurations
def build_model(config='mini'):
    """Create TinyMobileNetV1 with different complexity levels"""

    configs = {
        'ultra_tiny': {
            'width_mult': 0.1,
            'num_layers': 2,
            'description': 'Ultra lightweight for strictest memory constraints'
        },
        'tiny': {
            'width_mult': 0.1,
            'num_layers': 3,
            'description': 'Lightweight, balanced performance and size'
        },
        'small': {
            'width_mult': 0.1,
            'num_layers': 4,
            'description': 'Small size, better feature extraction capability'
        },
        'mini': {
            'width_mult': 0.1,
            'num_layers': 5,
            'description': 'Mini size, approaching practical performance'
        }
    }

    if config not in configs:
        raise ValueError(f"Available configs: {list(configs.keys())}")

    cfg = configs[config]
    print(f"Creating {config} model: {cfg['description']}")

    return TinyMobileNetV1(
        num_classes=2,
        width_mult=cfg['width_mult'],
        num_layers=cfg['num_layers']
    )


def get_transforms(input_shape, is_training=True, augment_level=1):
    """Get data transforms with different augmentation levels"""
    if not is_training:
        return transforms.Compose([
            transforms.Resize((input_shape.height, input_shape.width)),
            transforms.ToTensor(),
        ])

    transform_list = [transforms.Resize((input_shape.height, input_shape.width))]

    if augment_level >= 1:  # Basic augmentation
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

    if augment_level >= 2:  # Medium augmentation
        transform_list.extend([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.RandomRotation(degrees=10),
        ])

    if augment_level >= 3:  # Aggressive augmentation
        transform_list[0] = transforms.Resize((int(input_shape.height * 1.15),
                                               int(input_shape.width * 1.15)))
        transform_list.insert(1, transforms.RandomCrop((input_shape.height, input_shape.width)))
        transform_list.extend([
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
            transforms.RandomGrayscale(p=0.1),
        ])

    transform_list.append(transforms.ToTensor())

    if augment_level >= 3:
        transform_list.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.15),
                                                       ratio=(0.3, 3.3), value=0))

    return transforms.Compose(transform_list)


def get_model_name(args):
    """Generate model name"""
    return f"vww_{args.model_prefix}_{args.alpha}_{args.input_height}_{args.input_width}"


def get_model_dir(args):
    """Get model directory"""
    return r"D:\code\Quantization\DSG\post_training_quantization\VWW\models_new\0712"


def train_epoch(model, dataloader, criterion, optimizer, device, epoch_num=0):
    """Train one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch_num + 1} Training",
                ncols=120, leave=False, unit='batch')

    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()

        # Update progress bar
        current_acc = 100. * correct / total
        current_lr = optimizer.param_groups[0]['lr']
        avg_loss = running_loss / (batch_idx + 1)

        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'AvgLoss': f'{avg_loss:.4f}',
            'Acc': f'{current_acc:.2f}%',
            'LR': f'{current_lr:.2e}'
        })

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def main():
    set_seed(42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    input_shape = ImageShape(height=args.input_height, width=args.input_width, channels=3)
    model = build_model()
    model = model.to(device)

    print("\n" + "=" * 80)
    print("MODEL ARCHITECTURE:")
    print("=" * 80)
    print(model)
    print("=" * 80)

    model_dir = get_model_dir(args)
    os.makedirs(model_dir, exist_ok=True)

    best_loss = float('inf')  # 用于跟踪最佳训练损失

    if not args.deploy:
        # Data preparation - 只使用训练集
        train_transform = get_transforms(input_shape, is_training=True, augment_level=1)
        train_dataset = VWWDataset(split='train', transform=train_transform)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                  num_workers=min(2, os.cpu_count()), pin_memory=True,
                                  persistent_workers=False)

        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=args.decay_rate)

        print(f"Dataset: Train={len(train_dataset)}")
        print(f"Hardware: {device}")
        print(f"Training: {args.epochs} epochs, {len(train_loader)} steps/epoch")


        early_stopping_patience = 7
        early_stopping_counter = 20
        min_delta = 0.001


        train_losses, train_accs = [], []

        for epoch in range(args.epochs):
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch + 1}/{args.epochs}")
            print(f"{'=' * 60}")

            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer,
                                                device, epoch_num=epoch)

            if epoch + 1 >= args.lr_decay_start_epoch:
                scheduler.step()
                print(f"Learning rate decayed (started from epoch {args.lr_decay_start_epoch})")
            else:
                pass

            # Store metrics
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
            print(f"LR: {optimizer.param_groups[0]['lr']:.2e}")

            if train_loss < best_loss - min_delta:
                best_loss = train_loss
                early_stopping_counter = 0

                torch.save(model.state_dict(), os.path.join(model_dir, '0711_best_model_weights.pth'))

                torch.save(model, os.path.join(model_dir, '0711_best_model_complete.pth'))

                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_loss': best_loss,
                    'train_acc': train_acc,
                    'args': vars(args)
                }
                torch.save(checkpoint, os.path.join(model_dir, 'best_checkpoint.pth'))

                print(f"New best training loss: {best_loss:.4f}")
                print(f"Complete model saved to: best_model_complete.pth")
            else:
                early_stopping_counter += 1
                print(f"No improvement in training loss for {early_stopping_counter} epochs")

            # 早停检查
            if early_stopping_counter >= early_stopping_patience:
                print(f"Early stopping triggered! Training loss hasn't improved for {early_stopping_patience} epochs")
                print(f"Best training loss achieved: {best_loss:.4f}")
                break

        # Plot training curves
        plot_path = os.path.join(model_dir, 'training_curves.png')
        plot_training_curves(train_losses, train_accs, plot_path)

        # Save training history
        import json
        history = {
            'train_losses': train_losses,
            'train_accs': train_accs,
            'best_loss': best_loss,
            'total_epochs': len(train_losses)
        }
        with open(os.path.join(model_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)

        print(f"\nTraining completed! Best training loss: {best_loss:.4f}")
        print(f"Final training accuracy: {train_accs[-1]:.2f}%")

    # Save final models
    print(f"Model name: {get_model_name(args)}")
    print(f"Saving model to: {model_dir}")

    torch.save(model.state_dict(), os.path.join(model_dir, '0711_weights.pth'))
    torch.save(model, os.path.join(model_dir, '0711_complete.pth'))

    print("Model training and export completed!")


if __name__ == "__main__":
    main()