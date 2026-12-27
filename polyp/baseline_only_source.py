import os
import torch
import numpy as np
import argparse, sys, datetime
from utils.config import Logger, set_seed
from torch.autograd import Variable
from utils.metrics_polyp import calculate_metrics
from networks.ResUnet import ResUnet
from torch.utils.data import DataLoader
from dataloaders.POLYP_res_dataloader import POLYP_dataset
from dataloaders.transform import collate_fn_wo_transform
from dataloaders.convert_csv_to_list import convert_labeled_list

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reproduction_metrics import load_target_stream, write_metrics
from OPTIC.adaptation_baselines import add_binary_adapter_arguments, build_binary_adapter, configure_binary_adapter
from utils.emax import Emax
from utils.utils import save_code


class SourceOnly:
    def __init__(self, config):
        # Save Log
        time_now = datetime.datetime.now().__format__("%Y%m%d_%H%M%S_%f")
        log_root = os.path.join(config.path_save_log, config.exp_name, config.Source_Dataset)
        if not os.path.exists(log_root):
            os.makedirs(log_root)
        save_code(config.work_root,os.path.join(log_root, time_now, 'code'))
        log_path = os.path.join(log_root, time_now + '.log')
        self.metrics_path = os.path.join(log_root, time_now, 'metrics.csv')
        sys.stdout = Logger(log_path, sys.stdout)

        # Data Loading
        ts_img_list, ts_label_list, self.sample_domains = load_target_stream(
            config.dataset_root, config.Target_Dataset, convert_labeled_list
        )
        target_test_dataset = POLYP_dataset(config.dataset_root, ts_img_list, ts_label_list,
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
        self.adapter = build_binary_adapter(config, self.model)

        # Print Information
        for arg, value in vars(config).items():
            print(f"{arg}: {value}")
        if self.adapter is not None:
            print('Effective adaptation LR:', self.adapter.optimizer.param_groups[0]['lr'])
        print('***' * 20)

    def build_model(self):
        self.model = ResUnet(resnet=self.backbone, num_classes=self.out_ch, pretrained=False).to(self.device)
        checkpoint = torch.load(os.path.join(self.load_model, 'last-Res_Unet.pth'), map_location='cpu', weights_only=True)
        self.model.load_state_dict(checkpoint, strict=True)

    def run(self):
        metrics_test = [[], [], []]
        emax = Emax()


        metric_dict = ['Dice', 'Enhanced_Align', 'Structure_Measure']

        for batch, data in enumerate(self.target_test_loader):
            if batch == 0 or self.sample_domains[batch] != self.sample_domains[batch - 1]:
                print(f'Target domain: {self.sample_domains[batch]} (sample {batch + 1})')
            elif batch % 100 == 0:
                print(f'Processed {batch}/{len(self.sample_domains)} samples')
            x, y = data['data'], data['mask']
            x = torch.from_numpy(x).to(dtype=torch.float32)
            y = torch.from_numpy(y).to(dtype=torch.float32)

            x, y = Variable(x).to(self.device), Variable(y).to(self.device)

            # Inference
            if self.adapter is None:
                self.model.eval()
                with torch.no_grad():
                    seg_output = self.model(x)[0].sigmoid()
            else:
                seg_output = self.adapter(x)

            probabilities, reference = seg_output.detach().cpu(), y.detach().cpu()
            start = len(metrics_test[0])
            emax.update(probabilities, reference, self.sample_domains[start:start + len(probabilities)])
            metrics = calculate_metrics(probabilities, reference)
            for i in range(len(metrics)):
                assert isinstance(metrics[i], list), "The metrics value is not list type."
                metrics_test[i] += metrics[i]

        emax_scores = emax.scores()
        write_metrics(self.metrics_path, self.sample_domains, metric_dict, metrics_test, 1,
                      extra_metrics={'Emax': emax_scores})
        test_metrics_y = np.mean(metrics_test, axis=1)
        print_test_metric_mean = {}
        for i in range(len(test_metrics_y)):
            print_test_metric_mean[metric_dict[i]] = test_metrics_y[i]
        print_test_metric_mean['Emax'] = emax_scores['sample_mean']
        print("Test Metrics: ", print_test_metric_mean)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Dataset
    parser.add_argument('--Source_Dataset', type=str, default='BKAI',
                        help='BKAI/CVC-ClinicDB/ETIS-LaribPolypDB/Kvasir-SEG')
    parser.add_argument('--Target_Dataset', nargs='+')
    parser.add_argument('--exp_name', type=str, default='Baseline_Only_Source')

    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=352)

    # Model
    parser.add_argument('--backbone', type=str, default='resnet34', help='resnet34/resnet50')
    parser.add_argument('--in_ch', type=int, default=3)
    parser.add_argument('--out_ch', type=int, default=1)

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
    parser.add_argument('--path_save_log', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs', 'polyp'))
    parser.add_argument('--model_root', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'polyp'))
    parser.add_argument('--dataset_root', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'polyp'))
    parser.add_argument('--work_root', type=str, default=os.path.dirname(os.path.abspath(__file__)))
    
    # Cuda (default: the first available device)
    parser.add_argument('--device', type=str, default='cuda:0')
    add_binary_adapter_arguments(parser)

    config = parser.parse_args()
    configure_binary_adapter(parser, config)
    set_seed(config.seed)

    domains = ['BKAI', 'CVC-ClinicDB', 'ETIS-LaribPolypDB', 'Kvasir-SEG']
    if config.Source_Dataset not in domains:
        parser.error(f'Unknown source domain: {config.Source_Dataset}')
    eligible = [domain for domain in domains if domain != config.Source_Dataset]
    if config.Target_Dataset is None:
        config.Target_Dataset = eligible
    elif len(set(config.Target_Dataset)) != len(config.Target_Dataset) or not set(config.Target_Dataset) <= set(eligible):
        parser.error(f'Target domains must be unique and selected from {eligible}')

    TTA = SourceOnly(config)
    TTA.run()
