import math
import os
import torch
import numpy as np
import argparse, sys, datetime
from contextlib import nullcontext
import csv
from pathlib import Path
from adaptation_baselines import DEFAULT_LR, TENT_ENTROPIES, VIDA_UNCERTAINTIES, build_adapter
from utils.config import Logger, set_seed
from torch.autograd import Variable
from utils.metrics import calculate_metrics
from networks.ResUnet import ResUnet
from torch.utils.data import DataLoader
from dataloaders.OPTIC_dataloader import OPTIC_dataset
from dataloaders.transform import collate_fn_wo_transform
from dataloaders.convert_csv_to_list import convert_labeled_list

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reproduction_metrics import load_target_stream, write_metrics
from utils.utils import save_code


TRACE_ID_FIELDS = ('official_stream_position', 'domain', 'image', 'disc_dice', 'cup_dice')
TRACE_COVERAGE_FIELDS = ('disc_foreground_pct', 'cup_foreground_pct', 'disc_gt_pct', 'cup_gt_pct')
TRACE_DIAGNOSTIC_FIELDS = {
    'tent': ('mean_entropy',),
    'sar': ('adaptation_status', 'selected_entropy', 'recovery_entropy_ema'),
    'vida': ('raw_uncertainty', 'uncertainty', 'low_scale', 'high_scale'),
}


class SourceOnly:
    def __init__(self, config):
        # Save Log
        time_now = datetime.datetime.now().__format__("%Y%m%d_%H%M%S_%f")
        log_root = os.path.join(config.path_save_log, config.exp_name, config.Source_Dataset)
        if not os.path.exists(log_root):
            os.makedirs(log_root)
        save_code(config.work_root,os.path.join(log_root, time_now, 'code'))
        log_path = os.path.join(log_root, time_now + '.log')
        self.metrics_path = Path(log_root, time_now, 'metrics.csv')
        self.method = config.method
        self.trace_fields = TRACE_DIAGNOSTIC_FIELDS.get(self.method)
        self.trace_path = self.metrics_path.with_name('foreground.csv') if self.trace_fields else None
        sys.stdout = Logger(log_path, sys.stdout)

        # Data Loading
        ts_img_list, ts_label_list, self.sample_domains = load_target_stream(
            config.dataset_root, config.Target_Dataset, convert_labeled_list
        )
        self.sample_images = ts_img_list
        target_test_dataset = OPTIC_dataset(config.dataset_root, ts_img_list, ts_label_list,
                                            config.image_size, img_normalize=True)
        self.target_test_loader = DataLoader(dataset=target_test_dataset,
                                             batch_size=config.batch_size,
                                             shuffle=False,
                                             pin_memory=True,
                                             drop_last=False,
                                             collate_fn=collate_fn_wo_transform,
                                             num_workers=config.num_workers)
        self.image_size = config.image_size

        # Model
        self.load_model = os.path.join(config.model_root, str(config.Source_Dataset))  # Pre-trained Source Model
        self.backbone = config.backbone
        self.in_ch = config.in_ch
        self.out_ch = config.out_ch
        
        # Optimizer
        self.optim = config.optimizer
        self.lr = config.lr
        self.weight_decay = config.weight_decay
        self.momentum = config.momentum
        self.betas = (config.beta1, config.beta2)

        # GPU
        self.device = config.device

        self.iters = config.iters

        # Initialize the pre-trained model and optimizer
        self.build_model()
        self.adapter = None
        if config.method != 'source-only':
            self.adapter = build_adapter(
                config.method, self.model, self.image_size, config.adapt_lr,
                tent_entropy=config.tent_entropy or 'binary',
                sar_reset_threshold=0.2 if config.sar_reset_threshold is None else config.sar_reset_threshold,
                vida_uncertainty=config.vida_uncertainty or 'logit_var',
            )

        # Print Information
        for arg, value in vars(config).items():
            if arg == 'lr' and self.adapter is not None:
                continue  # Adaptation uses the rate reported by its optimizer below.
            print(f"{arg}: {value}")
        if self.adapter is not None:
            print('Effective adaptation LR:', self.adapter.optimizer.param_groups[0]['lr'])
            print('Trainable parameters:', sum(p.numel() for group in self.adapter.optimizer.param_groups
                                                for p in group['params']))
        if config.method == 'tent':
            print('Effective TENT entropy:', config.tent_entropy or 'binary')
        if config.method == 'sar':
            print('Effective SAR reset threshold:', self.adapter.reset_threshold)
        if config.method == 'vida':
            print('Effective ViDA uncertainty:', self.adapter.uncertainty)
            print('ViDA insertion layers:', ', '.join(self.adapter.insertion_layers))
        print('***' * 20)

    def build_model(self):
        self.model = ResUnet(resnet=self.backbone, num_classes=self.out_ch, pretrained=False).to(self.device)
        checkpoint = torch.load(os.path.join(self.load_model, 'last-Res_Unet.pth'), map_location='cpu', weights_only=True)
        self.model.load_state_dict(checkpoint, strict=True)

    def run(self):
        metric_dict = ['Disc_Dice', 'Disc_ASD', 'Cup_Dice', 'Cup_ASD']
        trace_file = (self.trace_path.open('w', encoding='utf-8', newline='', buffering=1)
                      if self.trace_path else nullcontext())
        with trace_file as output:
            trace = csv.writer(output) if output is not None else None
            if trace is not None:
                trace.writerow((*TRACE_ID_FIELDS, *self.trace_fields, *TRACE_COVERAGE_FIELDS))
            metrics_test = self.evaluate(trace)

        write_metrics(self.metrics_path, self.sample_domains, metric_dict, metrics_test, 1)
        test_metrics_y = np.mean(metrics_test, axis=1)
        print_test_metric_mean = dict(zip(metric_dict, test_metrics_y))
        print('Test Metrics:', print_test_metric_mean)
        print('Mean Dice:', (print_test_metric_mean['Disc_Dice'] + print_test_metric_mean['Cup_Dice']) / 2)

    def evaluate(self, trace):
        metrics_test = [[], [], [], []]

        for batch, data in enumerate(self.target_test_loader):
            x, y = data['data'], data['mask']
            x = torch.from_numpy(x).to(dtype=torch.float32)
            y = torch.from_numpy(y).to(dtype=torch.float32)

            x, y = Variable(x).to(self.device), Variable(y).to(self.device)

            if batch == 0 or self.sample_domains[batch] != self.sample_domains[batch - 1]:
                print(f'Target domain: {self.sample_domains[batch]} (sample {batch + 1})')
            elif batch % 100 == 0:
                print(f'Processed {batch}/{len(self.sample_domains)} samples')
            if self.adapter is None:
                self.model.eval()
                with torch.no_grad():
                    seg_output = self.model(x)[0].sigmoid()
            else:
                seg_output = self.adapter(x)
                
            metrics = calculate_metrics(seg_output.detach().cpu(), y.detach().cpu(), return_coverage=trace is not None)
            if trace is not None:
                metrics, predicted_pct, reference_pct = metrics
                diagnostics = ((self.adapter.last_entropy.item(),) if self.method == 'tent'
                               else self.adapter.diagnostics)
                trace.writerow([
                    batch + 1, self.sample_domains[batch], self.sample_images[batch], metrics[0][0], metrics[2][0],
                    *diagnostics, *predicted_pct[0], *reference_pct[0],
                ])
            for scores, sample_scores in zip(metrics_test, metrics):
                scores.extend(sample_scores)
        return metrics_test


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Dataset
    parser.add_argument('--Source_Dataset', type=str, default='RIM_ONE_r3',
                        help='RIM_ONE_r3/REFUGE/ORIGA/REFUGE_Valid/Drishti_GS')
    parser.add_argument('--Target_Dataset', nargs='+')
    parser.add_argument('--exp_name', type=str, default='Baseline_Only_Source')
    parser.add_argument('--method', choices=['source-only', *DEFAULT_LR], default='source-only')
    parser.add_argument('--adapt-lr', type=float)
    parser.add_argument('--sar-reset-threshold', type=float)
    parser.add_argument('--vida-uncertainty', choices=VIDA_UNCERTAINTIES)
    parser.add_argument('--tent-entropy', choices=TENT_ENTROPIES, help='TENT loss (default: binary)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=1)

    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=512)

    # Model
    parser.add_argument('--backbone', type=str, default='resnet34', help='resnet34/resnet50')
    parser.add_argument('--in_ch', type=int, default=3)
    parser.add_argument('--out_ch', type=int, default=2)

    # Optimizer
    parser.add_argument('--optimizer', type=str, default='Adam', help='SGD/Adam')
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--momentum', type=float, default=0.99)  # momentum in SGD
    parser.add_argument('--beta1', type=float, default=0.9)      # beta1 in Adam
    parser.add_argument('--beta2', type=float, default=0.99)     # beta2 in Adam.
    parser.add_argument('--weight_decay', type=float, default=0.00)

    # Training
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--iters', type=int, default=1)

    # Path
    parser.add_argument('--path_save_log', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs', 'fundus'))
    parser.add_argument('--model_root', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'fundus'))
    parser.add_argument('--dataset_root', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'fundus'))
    parser.add_argument('--work_root', type=str, default=os.path.dirname(os.path.abspath(__file__)))

    # Cuda (default: the first available device)
    parser.add_argument('--device', type=str, default='cuda:0')

    config = parser.parse_args()
    if config.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    if config.tent_entropy is not None and config.method != 'tent':
        parser.error('--tent-entropy requires --method tent')
    if config.sar_reset_threshold is not None and (config.method != 'sar'
                                                  or not 0 <= config.sar_reset_threshold <= math.log(2)):
        parser.error('--sar-reset-threshold requires --method sar and a value in [0, ln(2)]')
    if config.vida_uncertainty is not None and config.method != 'vida':
        parser.error('--vida-uncertainty requires --method vida')
    if config.method != 'source-only' and (config.backbone != 'resnet34' or config.batch_size != 1
                                           or config.image_size < 64 or config.image_size % 32):
        parser.error('The five baselines require ResUNet-34, batch size 1 and a size >=64 divisible by 32')
    if config.adapt_lr is not None and (config.method == 'source-only'
                                        or not math.isfinite(config.adapt_lr) or config.adapt_lr <= 0):
        parser.error('--adapt-lr requires an adaptation method and a positive value')
    torch.set_num_threads(config.cpu_threads)
    set_seed(config.seed)

    domains = ['RIM_ONE_r3', 'REFUGE', 'ORIGA', 'REFUGE_Valid', 'Drishti_GS']
    if config.Source_Dataset not in domains:
        parser.error(f'Unknown source domain: {config.Source_Dataset}')
    eligible = [domain for domain in domains if domain != config.Source_Dataset]
    if config.Target_Dataset is None:
        config.Target_Dataset = eligible
    elif len(set(config.Target_Dataset)) != len(config.Target_Dataset) or not set(config.Target_Dataset) <= set(eligible):
        parser.error(f'Target domains must be unique and selected from {eligible}')

    TTA = SourceOnly(config)
    TTA.run()
