import os
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.optim as optim
from accelerate import Accelerator
from torch.utils.data import DataLoader, random_split
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from tqdm import tqdm

from config import Config
from data import get_training_data, get_test_data
from models import model_registry
from utils import seed_everything, save_checkpoint

opt = Config('config.yml')

seed_everything(opt.OPTIM.SEED)

os.makedirs(opt.TRAINING.SAVE_DIR, exist_ok=True)

def train():
    # Accelerate
    accelerator = Accelerator(mixed_precision='fp16', log_with='wandb') if opt.OPTIM.WANDB else Accelerator(mixed_precision='fp16')

    config = {
        "dataset": opt.TRAINING.TRAIN_DIR,
        "model": opt.MODEL.SESSION
    }
    accelerator.init_trackers("halation", config=config)
    loss_mse = torch.nn.MSELoss()

    # Data Loader
    train_dir = os.path.join('dataset', opt.MODEL.SESSION, 'train')
    val_dir = os.path.join('dataset', opt.MODEL.SESSION, 'test')

    train_dataset = get_training_data(train_dir, opt.MODEL.TARGET, img_options={'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H})

    # ── Optional: use a fraction of the dataset to speed up training ──
    SUBSET_FRACTION = 0.3   # <- change this: 1.0 = full 5600, 0.3 = 1680
    if SUBSET_FRACTION < 1.0:
        subset_size = int(len(train_dataset) * SUBSET_FRACTION)
        train_dataset, _ = random_split(train_dataset, [subset_size, len(train_dataset) - subset_size])
        total_size = len(train_dataset) + (len(train_dataset) - subset_size) if SUBSET_FRACTION < 1.0 else len(train_dataset)
        print(f"[Dataset] Using {subset_size} / {subset_size + (len(train_dataset) - subset_size)} training pairs ({SUBSET_FRACTION*100:.0f}%)")

    trainloader = DataLoader(dataset=train_dataset, batch_size=opt.OPTIM.BATCH_SIZE, shuffle=True, num_workers=2, drop_last=False, pin_memory=True)
    val_dataset = get_test_data(val_dir, opt.MODEL.TARGET, img_options={'w': opt.TRAINING.PS_W, 'h': opt.TRAINING.PS_H})
    testloader = DataLoader(dataset=val_dataset, batch_size=1, shuffle=False, num_workers=2, drop_last=False, pin_memory=True)

    # Model
    model = model_registry.get(opt.MODEL.MODEL_NAME)()

    # Optimizer & Scheduler
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=opt.OPTIM.LR_INITIAL,
                            betas=(0.9, 0.999), eps=1e-8)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.OPTIM.NUM_EPOCHS, eta_min=opt.OPTIM.LR_MIN)

    trainloader, testloader = accelerator.prepare(trainloader, testloader)
    model = accelerator.prepare(model)
    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)

    start_epoch = 1
    best_psnr = 0
    best_epoch = 0

    # ── Resume Training ──────────────────────────────────────────────
    latest_ckpt = os.path.join(opt.TRAINING.SAVE_DIR, 'latest_checkpoint.pth')
    if opt.TRAINING.RESUME and os.path.exists(latest_ckpt):
        print(f"[Resume] Loading checkpoint from: {latest_ckpt}")
        ckpt = torch.load(latest_ckpt, map_location='cpu')
        accelerator.unwrap_model(model).load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0)
        best_epoch  = ckpt.get('best_epoch', 0)
        print(f"[Resume] Resuming from epoch {start_epoch}, best PSNR so far: {best_psnr:.4f}")
    elif opt.TRAINING.RESUME:
        print("[Resume] No checkpoint found, starting from scratch.")

    size = len(testloader)

    # training
    for epoch in range(start_epoch, opt.OPTIM.NUM_EPOCHS + 1):
        model.train()

        for batch_idx, data in enumerate(tqdm(trainloader)):
            inp = data[0].contiguous()
            tar = data[1]

            # forward
            optimizer.zero_grad()
            res = model(inp).clamp(0, 1)

            train_loss = loss_mse(res, tar) + 0.2 * (1 - structural_similarity_index_measure(res, tar, data_range=1))

            # backward
            accelerator.backward(train_loss)
            optimizer.step()

        scheduler.step()

        # ── Save Latest Checkpoint Every Epoch (for resuming) ─────────
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            torch.save({
                'epoch':      epoch,
                'state_dict': accelerator.unwrap_model(model).state_dict(),
                'optimizer':  optimizer.state_dict(),
                'scheduler':  scheduler.state_dict(),
                'best_psnr':  best_psnr,
                'best_epoch': best_epoch,
            }, latest_ckpt)


        # testing
        if epoch % opt.TRAINING.VAL_AFTER_EVERY == 0:
            model.eval()
            with torch.no_grad():
                psnr = 0
                ssim = 0
                for _, test_data in enumerate(tqdm(testloader)):
                    inp = test_data[0].contiguous()
                    tar = test_data[1]

                    res = model(inp).clamp(0, 1)
                    all_res, all_tar = accelerator.gather((res, tar))
                    psnr += peak_signal_noise_ratio(all_res, all_tar, data_range=1)
                    ssim += structural_similarity_index_measure(all_res, all_tar, data_range=1)

                psnr /= size
                ssim /= size

                if psnr > best_psnr:
                    # save best model
                    best_psnr  = psnr
                    best_epoch = epoch
                    save_checkpoint({
                        'epoch':      epoch,
                        'state_dict': accelerator.unwrap_model(model).state_dict(),
                        'optimizer':  optimizer.state_dict(),
                        'scheduler':  scheduler.state_dict(),
                        'best_psnr':  best_psnr,
                    }, epoch, opt.TRAINING.SAVE_DIR, opt.MODEL.SESSION)

                accelerator.log({
                    "PSNR": psnr,
                    "SSIM": ssim,
                }, step=epoch)

                print("epoch: {}, PSNR: {}, SSIM: {}, best PSNR: {}, best epoch: {}".format(epoch, psnr, ssim, best_psnr, best_epoch))

    accelerator.end_training()


if __name__ == '__main__':
    train()