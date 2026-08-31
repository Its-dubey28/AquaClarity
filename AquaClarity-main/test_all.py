import os
import warnings

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.functional.regression import mean_absolute_error
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchvision.utils import save_image
from tqdm import tqdm

from config import Config
from data import get_test_data
from models import *
from utils import *

warnings.filterwarnings('ignore')

opt = Config('config.yml')

seed_everything(opt.OPTIM.SEED)

# ─────────────────────────────────────────────────────────────────────────────
# Configure which datasets to evaluate.
# Each entry: (dataset_name, test_dir_path)
# The model checkpoint comes from config.yml → TESTING.WEIGHT
# ─────────────────────────────────────────────────────────────────────────────
DATASETS = [
    ('UIEB',  'dataset/UW/test/uieb'),
    ('LSUI',  'dataset/UW/test/lsui'),
    ('EUVP',  'dataset/UW/test/euvp'),
]


def evaluate_dataset(model, dataset_name, test_dir, accelerator, criterion_lpips):
    """Run evaluation on a single dataset and return metrics."""
    print(f"\n{'='*60}")
    print(f"  Evaluating on: {dataset_name}  |  Path: {test_dir}")
    print(f"{'='*60}")

    val_dataset = get_test_data(
        test_dir,
        opt.MODEL.TARGET,
        {'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H}
    )
    testloader = DataLoader(
        dataset=val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,          # set to 0 for Windows compatibility
        drop_last=False,
        pin_memory=True
    )

    testloader = accelerator.prepare(testloader)

    # Create per-dataset output folder
    save_dir = os.path.join('result', dataset_name)
    os.makedirs(save_dir, exist_ok=True)

    size = len(testloader)
    stat_psnr  = 0.0
    stat_ssim  = 0.0
    stat_lpips = 0.0
    stat_mae   = 0.0

    model.eval()
    for _, test_data in enumerate(tqdm(testloader, desc=dataset_name)):
        inp = test_data[0].contiguous()
        tar = test_data[1]

        with torch.no_grad():
            res = model(inp).clamp(0, 1)

        save_image(res, os.path.join(os.getcwd(), save_dir, test_data[2][0]))

        stat_psnr  += peak_signal_noise_ratio(res, tar, data_range=1)
        stat_ssim  += structural_similarity_index_measure(res, tar, data_range=1)
        stat_mae   += mean_absolute_error(torch.mul(res, 255), torch.mul(tar, 255))
        stat_lpips += criterion_lpips(res, tar).item()

    stat_psnr  /= size
    stat_ssim  /= size
    stat_mae   /= size
    stat_lpips /= size

    return {
        'Dataset': dataset_name,
        'PSNR':    round(float(stat_psnr),  4),
        'SSIM':    round(float(stat_ssim),  4),
        'MAE':     round(float(stat_mae),   4),
        'LPIPS':   round(float(stat_lpips), 4),
    }


def test_all():
    accelerator = Accelerator()

    criterion_lpips = LearnedPerceptualImagePatchSimilarity(
        net_type='alex', normalize=True
    ).cuda()

    # Load model once — same checkpoint evaluated on all datasets
    model = Model()
    load_checkpoint(model, opt.TESTING.WEIGHT)
    model = accelerator.prepare(model)

    print(f"\nCheckpoint : {opt.TESTING.WEIGHT}")
    print(f"Datasets   : {[d[0] for d in DATASETS]}\n")

    results = []
    for dataset_name, test_dir in DATASETS:
        if not os.path.isdir(test_dir):
            print(f"[SKIP] '{test_dir}' not found — add test images to evaluate {dataset_name}.")
            continue
        metrics = evaluate_dataset(model, dataset_name, test_dir, accelerator, criterion_lpips)
        results.append(metrics)

    # ── Final Summary Table ────────────────────────────────────────────────
    print("\n\n" + "="*65)
    print(f"  {'Dataset':<10} {'PSNR':>9} {'SSIM':>9} {'MAE':>9} {'LPIPS':>9}")
    print("="*65)
    for r in results:
        print(f"  {r['Dataset']:<10} {r['PSNR']:>9.4f} {r['SSIM']:>9.4f} "
              f"{r['MAE']:>9.4f} {r['LPIPS']:>9.4f}")
    print("="*65)
    print(f"\nOutput images saved in:  result/UIEB/  result/LSUI/  result/EUVP/")


if __name__ == '__main__':
    test_all()
