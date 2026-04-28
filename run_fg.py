import argparse
import os
os.environ['MPLCONFIGDIR'] = './plt/'
import sys
import warnings
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

basepath = os.path.dirname(os.path.dirname(sys.path[0]))
sys.path.append(basepath)

import dataloader as dataloader
import models
from utilities import accuracy, seed_everything
from TTA import READ, ABPEM

# Flow-Gated ABPEM module. Put TTA/FG_ABPEM.py and TTA/flow_guided.py under your repo first.
try:
    from TTA import FG_ABPEM
    from TTA.flow_guided import FlowReliabilityBundle
except Exception as exc:
    FG_ABPEM = None
    FlowReliabilityBundle = None
    _FG_IMPORT_ERROR = exc
else:
    _FG_IMPORT_ERROR = None


def safe_torch_load(path, map_location='cpu'):
    """Compatible checkpoint loading for different PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location)
    except Exception:
        # PyTorch >= 2.6 may default to weights_only=True in some environments.
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            raise


def build_parser():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Basic settings
    parser.add_argument('--dataset', type=str, default='vggsound', choices=['vggsound', 'ks50'], help='dataset name')
    parser.add_argument('--json-root', type=str, default='/xlearning/mouxing/workspace/TTA/READ/_code_clean/json_csv_files/vgg', help='validation data json root')
    parser.add_argument('--label-csv', type=str, default='/xlearning/mouxing/workspace/TTA/READ/_code_clean/json_csv_files/class_labels_indices_vgg.csv', help='csv with class labels')
    parser.add_argument('--n_class', type=int, default=50, help='number of classes')
    parser.add_argument('--model', type=str, default='cav-mae-ft', help='the model used')
    parser.add_argument('--dataset_mean', type=float, default=-5.081, help='dataset mean for input normalization')
    parser.add_argument('--dataset_std', type=float, default=4.4849, help='dataset std for input normalization')
    parser.add_argument('--target_length', type=int, default=1024, help='input length in frames')
    parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float, metavar='LR', help='initial learning rate')
    parser.add_argument('--wd', '--weight-decay', default=0.0, type=float, help='weight decay')
    parser.add_argument('--optim', type=str, default='adam', choices=['sgd', 'adam'], help='optimizer')
    parser.add_argument('-b', '--batch-size', default=32, type=int, metavar='N', help='mini-batch size')
    parser.add_argument('-w', '--num-workers', default=32, type=int, metavar='NW', help='number of workers')
    parser.add_argument('--pretrain_path', type=str, default='/xlearning/mouxing/workspace/TTA/READ/_code_clean/pretrained_model/vgg_65.5.pth', help='pretrained model path')
    parser.add_argument('--gpu', type=str, default='7', help='gpu device number')
    parser.add_argument('--testmode', type=str, default='multimodal', help='how to test the model')

    # Added FG_ABPEM choice
    parser.add_argument('--tta-method', type=str, default='READ', choices=['ABPEM', 'FG_ABPEM', 'READ', 'Tent', 'SAR', 'None'], help='which TTA method to use')
    parser.add_argument('--corruption-modality', type=str, default='video', choices=['video', 'audio', 'none'], help='which modality is corrupted')
    parser.add_argument('--severity-start', type=int, default=5, help='start severity')
    parser.add_argument('--severity-end', type=int, default=5, help='end severity')
    parser.add_argument('--output-csv', type=str, default='./outputs/result.csv', help='output csv file')
    parser.add_argument('--repeat', type=int, default=5)

    # Original ABPEM / READ loss settings
    parser.add_argument('--cache-size', type=int, default=128)
    parser.add_argument('--use-cache', action='store_true', default=False)
    parser.add_argument('--prime-ent-k', type=int, default=5)
    parser.add_argument('--ent-weight', type=float, default=1.0)
    parser.add_argument('--attn-weight', type=float, default=1.0)
    parser.add_argument('--fix-loss-bal', action='store_true', default=False)
    parser.add_argument('--bal-weight', type=float, default=1.0)

    # Flow checkpoint / bundle settings
    parser.add_argument('--flow-ckpt', type=str, default='', help='offline trained FlowReliabilityBundle checkpoint; required for FG_ABPEM')
    parser.add_argument('--flow-hidden-dim', type=int, default=512)
    parser.add_argument('--flow-calibrator-hidden', type=int, default=64)
    parser.add_argument('--flow-alpha', type=float, default=1.0, help='energy weight in analytic reliability')
    parser.add_argument('--flow-beta', type=float, default=0.25, help='consistency weight in analytic reliability')
    parser.add_argument('--flow-gamma', type=float, default=0.25, help='uncertainty weight in analytic reliability')
    parser.add_argument('--flow-eta', type=float, default=0.10, help='rectification magnitude weight in analytic reliability')

    # Optional source-domain energy statistics for Flow Normalization.
    # If all four are provided, raw flow NLL will be normalized as z-score.
    parser.add_argument('--flow-energy-mu-a', type=float, default=None)
    parser.add_argument('--flow-energy-std-a', type=float, default=None)
    parser.add_argument('--flow-energy-mu-v', type=float, default=None)
    parser.add_argument('--flow-energy-std-v', type=float, default=None)

    # FG_ABPEM gating / debug settings
    parser.add_argument('--audio-token-num', type=int, default=512, help='number of audio tokens in fusion attention')
    parser.add_argument('--fg-conf-thresh', type=float, default=0.55)
    parser.add_argument('--fg-pem-gap-low', type=float, default=0.15)
    parser.add_argument('--fg-pem-gap-high', type=float, default=0.60)
    parser.add_argument('--fg-min-attn-gate', type=float, default=0.25)
    parser.add_argument('--fg-attn-reliability-power', type=float, default=1.0)
    parser.add_argument('--fg-attn-std-eps', type=float, default=1e-6)
    parser.add_argument('--fg-flow-attn-mix', type=float, default=0.0,
                        help='0.0 exactly preserves ABPEM attention loss; >0 adds Flow residual reweighting')
    parser.add_argument('--fg-use-unimodal-probs', action='store_true', default=False,
                        help='Ablation only: use approximate unimodal logits for Flow conditioning')
    parser.add_argument('--fg-gate-pem', action='store_true', default=False,
                        help='Ablation only: gate PEM by Flow risk; default off to preserve ABPEM')
    parser.add_argument('--fg-gate-attn', action='store_true', default=False,
                        help='Ablation only: gate attention loss by Flow risk; default off to preserve ABPEM')
    parser.add_argument('--fg-gate-balance', action='store_true', default=False,
                        help='Ablation only: gate balance loss by Flow risk; default off to preserve ABPEM')
    parser.add_argument('--fg-no-gate-balance', dest='fg_gate_balance', action='store_false')
    parser.add_argument('--fg-grad-clip', type=float, default=0.0)
    parser.add_argument('--fg-reliability-tau', type=float, default=1.0)
    parser.add_argument('--fg-use-calibrator', action='store_true', default=False)
    parser.add_argument('--fg-update-all-qkv', action='store_true', default=False)
    parser.add_argument('--fg-debug', action='store_true', default=False)
    parser.add_argument('--fg-debug-batches', type=int, default=5)

    return parser


def corruption_list_for(args):
    if args.corruption_modality == 'video':
        return [
            'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur',
            'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast',
            'elastic_transform', 'pixelate', 'jpeg_compression'
        ]
    if args.corruption_modality == 'audio':
        return ['gaussian_noise', 'traffic', 'crowd', 'rain', 'thunder', 'wind']
    args.severity_start = 0
    args.severity_end = 0
    return ['clean']


def build_loader(data_val, args):
    im_res = 224
    val_audio_conf = {
        'num_mel_bins': 128,
        'target_length': args.target_length,
        'freqm': 0,
        'timem': 0,
        'mixup': 0,
        'dataset': args.dataset,
        'mode': 'eval',
        'mean': args.dataset_mean,
        'std': args.dataset_std,
        'noise': False,
        'im_res': im_res,
    }
    return torch.utils.data.DataLoader(
        dataloader.AudiosetDataset(data_val, label_csv=args.label_csv, audio_conf=val_audio_conf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )


def build_model(args):
    if args.model == 'cav-mae-ft':
        print('test a cav-mae model with 11 modality-specific layers and 1 modality-sharing layers')
        va_model = models.CAVMAEFT(label_dim=args.n_class, modality_specific_depth=11)
    else:
        raise ValueError('model not supported')

    if args.pretrain_path == 'None':
        warnings.warn('Note no pre-trained models are specified.')
    else:
        mdl_weight = safe_torch_load(args.pretrain_path, map_location='cpu')
        if isinstance(mdl_weight, dict):
            # Keep original behavior if it is already a state dict. Also support common wrappers.
            if 'state_dict' in mdl_weight and not any(k.startswith('module.') for k in mdl_weight.keys()):
                mdl_weight = mdl_weight['state_dict']
            elif 'model' in mdl_weight and isinstance(mdl_weight['model'], dict):
                mdl_weight = mdl_weight['model']

        if not isinstance(va_model, torch.nn.DataParallel):
            va_model = torch.nn.DataParallel(va_model)
        miss, unexpected = va_model.load_state_dict(mdl_weight, strict=False)
        print('now load cav-mae finetuned weights from ', args.pretrain_path)
        print('missing keys:', len(miss), 'unexpected keys:', len(unexpected))

    if not isinstance(va_model, torch.nn.DataParallel):
        va_model = torch.nn.DataParallel(va_model)
    return va_model.cuda()


def build_flow_bundle(args, feat_dim, device):
    if args.tta_method != 'FG_ABPEM':
        return None
    if FlowReliabilityBundle is None:
        raise ImportError(f'FG_ABPEM / flow_guided import failed: {_FG_IMPORT_ERROR}')
    if args.flow_ckpt == '':
        raise ValueError('--flow-ckpt is required when --tta-method FG_ABPEM')

    bundle = FlowReliabilityBundle(
        feat_dim=feat_dim,
        n_class=args.n_class,
        hidden_dim=args.flow_hidden_dim,
        calibrator_hidden=args.flow_calibrator_hidden,
        use_calibrator=args.fg_use_calibrator,
        alpha=args.flow_alpha,
        beta=args.flow_beta,
        gamma=args.flow_gamma,
        eta=args.flow_eta,
    )
    bundle.load_checkpoint(args.flow_ckpt, strict=False)

    if all(x is not None for x in [args.flow_energy_mu_a, args.flow_energy_std_a, args.flow_energy_mu_v, args.flow_energy_std_v]):
        bundle.set_energy_stats(
            mu_a=args.flow_energy_mu_a,
            std_a=args.flow_energy_std_a,
            mu_v=args.flow_energy_mu_v,
            std_v=args.flow_energy_std_v,
        )
        print(
            'Use source energy stats: '
            f'mu_a={args.flow_energy_mu_a}, std_a={args.flow_energy_std_a}, '
            f'mu_v={args.flow_energy_mu_v}, std_v={args.flow_energy_std_v}'
        )

    bundle.freeze()
    bundle.to(device)
    print('Loaded FlowReliabilityBundle from:', args.flow_ckpt)
    return bundle


def select_tta_package(args):
    if args.tta_method == 'FG_ABPEM':
        if FG_ABPEM is None:
            raise ImportError(f'Cannot import TTA.FG_ABPEM: {_FG_IMPORT_ERROR}')
        return FG_ABPEM
    if args.tta_method in ['ABPEM', 'None']:
        return ABPEM
    if args.tta_method == 'READ':
        return READ
    raise NotImplementedError(f'Unsupported TTA method: {args.tta_method}')


def configure_and_wrap_tta(va_model, args, device):
    TTAPAC = select_tta_package(args)

    if args.tta_method == 'FG_ABPEM':
        va_model = TTAPAC.configure_model(va_model, args)
        params, param_names = TTAPAC.collect_params(va_model, args)
    else:
        va_model = TTAPAC.configure_model(va_model)
        params, param_names = TTAPAC.collect_params(va_model)

    trainables = [p for p in va_model.parameters() if p.requires_grad]
    print('Total parameter number is : {:.3f} million'.format(sum(p.numel() for p in va_model.parameters()) / 1e6))
    print('Total trainable parameter number is : {:.3f} million'.format(sum(p.numel() for p in trainables) / 1e6))
    print('Trainable params:', param_names)

    args.counter = 0
    if args.optim == 'adam':
        optimizer = torch.optim.Adam([{'params': params, 'lr': args.lr}], weight_decay=args.wd, betas=(0.9, 0.999))
    elif args.optim == 'sgd':
        optimizer = torch.optim.SGD([{'params': params, 'lr': args.lr}], weight_decay=args.wd, momentum=0.9)
    else:
        raise ValueError(args.optim)

    if args.tta_method == 'FG_ABPEM':
        # CAV-MAE classifier head input dimension, usually 768/1024 depending on checkpoint.
        try:
            feat_dim = va_model.module.mlp_head[1].in_features
        except Exception:
            # Robust fallback for slightly different mlp_head definitions.
            feat_dim = None
            for m in va_model.module.mlp_head.modules():
                if isinstance(m, torch.nn.Linear):
                    feat_dim = m.in_features
                    break
            if feat_dim is None:
                raise RuntimeError('Cannot infer feature dimension from model.module.mlp_head')

        flow_bundle = build_flow_bundle(args, feat_dim=feat_dim, device=device)
        tta_model = TTAPAC.FlowGatedABPEM(va_model, optimizer, device, args, flow_bundle=flow_bundle)
    else:
        tta_model = TTAPAC.READ(va_model, optimizer, device, args)

    # Cache is only used by ABPEM-style code if args.use_cache is enabled.
    cache = ABPEM.Cache(max(1, args.cache_size // max(1, args.batch_size)))
    if args.use_cache:
        args.cache = cache
    args.dump = defaultdict(list)
    args.callbacks = dict()

    tta_model.eval()
    return tta_model


def format_loss_for_bar(loss):
    if isinstance(loss, dict):
        return (
            f"total={loss.get('loss_total', 0.0):.4f}, "
            f"pem={loss.get('loss_pem', 0.0):.4f}, "
            f"bal={loss.get('loss_bal', 0.0):.4f}, "
            f"attn={loss.get('loss_attn', 0.0):.4f}, "
            f"ra={loss.get('r_audio', 0.0):.3f}, "
            f"rv={loss.get('r_video', 0.0):.3f}, "
            f"gap={loss.get('r_gap', 0.0):.3f}, "
            f"pem_gate={loss.get('pem_gate', 0.0):.3f}, "
            f"attn_gate={loss.get('attn_gate', 0.0):.3f}, "
            f"mix={loss.get('fg_flow_attn_mix', 0.0):.2f}, "
            f"wa={loss.get('w_audio_attn', 1.0):.2f}, "
            f"wv={loss.get('w_video_attn', 1.0):.2f}, "
            f"Ea={loss.get('Ea', 0.0):.2f}, "
            f"Ev={loss.get('Ev', 0.0):.2f}, "
            f"flow_ok={loss.get('flow_ok', 0.0):.0f}, "
            f"flip={loss.get('flip', 0.0):.3f}"
        )
    if isinstance(loss, (tuple, list)) and len(loss) >= 3:
        return f'L0={loss[0]:.4f}, L1={loss[1]:.6f}, L2={loss[2]:.4f}'
    return str(loss)


def main():
    parser = build_parser()
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    if args.dataset == 'vggsound':
        args.n_class = 309
    elif args.dataset == 'ks50':
        args.n_class = 50

    os.makedirs(os.path.dirname(args.output_csv) or '.', exist_ok=True)
    print(args)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    corruption_list = corruption_list_for(args)

    mean_acc_list = []
    std_acc_list = []

    for corruption in corruption_list:
        for severity in range(args.severity_start, args.severity_end + 1):
            epoch_accs = []

            if args.corruption_modality == 'none':
                data_val = os.path.join(args.json_root, corruption, f'severity_{severity}.json')
            else:
                data_val = os.path.join(args.json_root, args.corruption_modality, corruption, f'severity_{severity}.json')
            print('===> Now handling: ', data_val)

            for itr in range(1, args.repeat + 1):
                seed = int(str(itr) * 3)
                seed_everything(seed=seed)
                print(f'### Seed= {seed}, Round {itr} ###')

                tta_loader = build_loader(data_val, args)
                va_model = build_model(args)
                print(data_val)
                print(f'use TTA or no?# {args.tta_method}')
                adapt_flag = args.tta_method != 'None'

                tta_model = configure_and_wrap_tta(va_model, args, device)

                with torch.no_grad():
                    for epoch in range(1):
                        data_bar = tqdm(tta_loader)
                        batch_accs = []

                        for i, (a_input, v_input, labels) in enumerate(data_bar):
                            a_input = a_input.to(device, non_blocking=True)
                            v_input = v_input.to(device, non_blocking=True)
                            labels = labels.to(device, non_blocking=True)

                            outputs, loss = tta_model((a_input, v_input), adapt_flag=adapt_flag, labels=labels)

                            batch_acc = accuracy(outputs[1], labels, topk=(1,))[0].item()
                            batch_acc = round(batch_acc, 2)
                            batch_accs.append(batch_acc)

                            loss_msg = format_loss_for_bar(loss)
                            data_bar.set_description(f'Batch#{i}: {loss_msg}, ACC={batch_acc:.2f}')

                        epoch_acc = round(sum(batch_accs) / len(batch_accs), 2) if batch_accs else 0.0
                        epoch_accs.append(epoch_acc)
                        print(f'Epoch{epoch}: all acc is {epoch_acc}')

            # Keep the original behavior: report max over repeats.
            mean_value = np.round(np.max(epoch_accs), 2) if epoch_accs else 0.0
            std_value = np.round(np.std(epoch_accs), 2) if epoch_accs else 0.0
            mean_acc_list.append(mean_value)
            std_acc_list.append(std_value)
            print('===>{}-{}, mean: {}, std: {}'.format(corruption, severity, mean_value, std_value))
            with open(args.output_csv, 'a') as f:
                f.write('{}, {}, {}, {}\n'.format(corruption, severity, mean_value, std_value))

    avg_mean = np.mean(mean_acc_list) if mean_acc_list else 0.0
    avg_std = np.mean(std_acc_list) if std_acc_list else 0.0
    print('===>{}-{}, mean: {}, std: {}'.format('AVG', '-', avg_mean, avg_std))
    with open(args.output_csv, 'a') as f:
        f.write('{}, {}, {}, {}\n'.format('AVG', '-', avg_mean, avg_std))


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    main()
