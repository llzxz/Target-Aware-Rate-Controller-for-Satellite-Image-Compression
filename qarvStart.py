from pathlib import Path
import sys
import argparse
import os

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lvae
import matplotlib.pyplot as plt
import numpy as np
from skimage import metrics
import warnings

warnings.filterwarnings('ignore')
SHOW_FIGURE = False


def parse_modify_indices(text):
    if text is None:
        return [7, 8]
    items = [s.strip() for s in str(text).split(',') if s.strip()]
    indices = sorted({int(s) for s in items})
    for idx in indices:
        if not (0 <= idx <= 8):
            raise argparse.ArgumentTypeError(f'modify index {idx} out of range, expected 0..8')
    return indices


parser = argparse.ArgumentParser(description='QARV compression test runner')
parser.add_argument('--modify-indices', type=parse_modify_indices, default=[7, 8],
                    help='Comma-separated 0-based latent indices to modify, e.g. 6,7 or 7,8')
parser.add_argument('--strategy', type=str, default='global_target',
                    choices=['rd_score', 'reversible_threshold', 'external_topk', 'external_rd',
                             'global_target', 'spatial_modulation'],
                    help='Latent modification strategy')
parser.add_argument('--target-ratio', type=float, default=0.2, help='Target modified ratio')
parser.add_argument('--lambda-rd', type=float, default=0.005, help='Base RD lambda for external_rd/rd_score')
parser.add_argument('--min-symbol', type=int, default=1, help='Minimum |symbol| eligible for modification')
parser.add_argument('--global-alpha', type=float, default=1.0, help='Weight for delta_rate in global_target priority')
parser.add_argument('--global-beta', type=float, default=0.0, help='Weight for delta_pixel proxy in global_target priority')
parser.add_argument('--global-gamma', type=float, default=0.0, help='Weight for symbol sensitivity proxy in global_target priority')
parser.add_argument('--global-min-gain-bits', type=float, default=1e-6,
                    help='Minimum recomputed bit saving required to keep a global_target rewrite')
parser.add_argument('--global-score-mode', type=str, default='efficiency', choices=['linear', 'efficiency'],
                    help='global_target priority mode: linear score or distortion-per-bit efficiency')
parser.add_argument('--spatial-alpha', type=float, default=0.02,
                    help='Spatial modulation strength; 0.02 means up to 2 percent residual shrinkage')
parser.add_argument('--spatial-min-scale', type=float, default=0.90,
                    help='Minimum spatial modulation scale')
parser.add_argument('--spatial-topk-ratio', type=float, default=1.0,
                    help='Fraction of spatial positions allowed to receive nonzero modulation')
parser.add_argument('--lmb', type=float, default=85.0, help='Compression lambda')
parser.add_argument('--input', type=str, default='./images/Dam_705_crop.jpg', help='Input image path')
parser.add_argument('--output', type=str, default='./result/Dam_705_crop_o.bin', help='Output bitstream path')
parser.add_argument('--recon', type=str, default='./result/Dam_705_crop_decompressed_o.png', help='Reconstructed image path')
parser.add_argument('--target-compression-ratio', type=float, default=0.0,
                    help='If >0, search latent target_ratio until the real bitstream CR reaches this value')
parser.add_argument('--ratio-tolerance', type=float, default=0.0,
                    help='Optional CR slack for target-compression-ratio mode')
parser.add_argument('--servo-max-ratio', type=float, default=0.12,
                    help='Maximum latent target_ratio explored by the closed-loop controller')
parser.add_argument('--servo-iters', type=int, default=8,
                    help='Binary-search iterations for target-compression-ratio mode')
parser.add_argument('--servo-workdir', type=str, default='./result/servo_trials',
                    help='Directory for temporary closed-loop trial bitstreams')
args = parser.parse_args()


model = lvae.get_model('qarv_base', pretrained=True)
model.eval()
model.compress_mode(True)
if hasattr(model, '_stego_verbose'):
    model._stego_verbose = True
if hasattr(model, '_stego_debug_compare'):
    model._stego_debug_compare = True

model.compress_latent_modify_indices = list(args.modify_indices)
model.compress_latent_modify_strategy = args.strategy
model.compress_latent_modify_target_ratio = float(args.target_ratio)
model.compress_latent_modify_min_symbol = int(args.min_symbol)
model.compress_latent_sideinfo_external = args.strategy not in ('global_target', 'spatial_modulation')
model.compress_latent_modify_log = True
model.compress_latent_modify_lambda_rd = float(args.lambda_rd)
model.compress_latent_global_alpha = float(args.global_alpha)
model.compress_latent_global_beta = float(args.global_beta)
model.compress_latent_global_gamma = float(args.global_gamma)
model.compress_latent_global_min_gain_bits = float(args.global_min_gain_bits)
model.compress_latent_global_score_mode = args.global_score_mode
model.compress_latent_spatial_alpha = float(args.spatial_alpha)
model.compress_latent_spatial_min_scale = float(args.spatial_min_scale)
model.compress_latent_spatial_topk_ratio = float(args.spatial_topk_ratio)

lmb = float(args.lmb)
oriImg_file = args.input
compress_file = args.output
save_file = args.recon
Path(compress_file).parent.mkdir(parents=True, exist_ok=True)
Path(save_file).parent.mkdir(parents=True, exist_ok=True)
oriImg = plt.imread(oriImg_file)


def apply_control(control_ratio):
    model.compress_latent_modify_strategy = args.strategy
    model.compress_latent_modify_target_ratio = float(control_ratio)
    model.compress_latent_sideinfo_external = args.strategy not in ('global_target', 'spatial_modulation')


def tensor_to_uint8_image(im):
    tmpimA = im.detach().cpu().numpy()
    tmpimB = np.squeeze(tmpimA, 0)
    show_im = tmpimB.transpose(1, 2, 0)
    is_float = np.issubdtype(show_im.dtype, np.floating)
    is_0_to_1 = (show_im.min() >= -0.001) and (show_im.max() <= 1.001)
    if is_float and is_0_to_1:
        show_im = (show_im * 255).clip(0, 255).astype(np.uint8)
    return show_im


def save_reconstruction(show_im, path):
    plt.imshow(show_im)
    plt.axis('off')
    plt.savefig(path, bbox_inches='tight', pad_inches=0)
    if SHOW_FIGURE:
        plt.show()
    plt.close()


def evaluate_trial(control_ratio, bit_path, save_recon_path=None, verbose=True):
    apply_control(control_ratio)
    bit_path = Path(bit_path)
    bit_path.parent.mkdir(parents=True, exist_ok=True)

    model.compress_file(oriImg_file, bit_path, lmb=lmb)
    im_tensor = model.decompress_file(bit_path)
    show_im = tensor_to_uint8_image(im_tensor)

    deal_size = os.path.getsize(bit_path)
    ori_size = oriImg.shape[1] * oriImg.shape[0]
    bpp = deal_size * 8 / ori_size
    comp_ratio = 8 / bpp if len(oriImg.shape) == 2 else 24 / bpp
    data_range = oriImg.max() - oriImg.min()
    ssim = metrics.structural_similarity(oriImg, show_im, channel_axis=2, data_range=data_range)
    psnr = metrics.peak_signal_noise_ratio(oriImg, show_im)
    result = {
        'control_ratio': float(control_ratio),
        'bit_path': str(bit_path),
        'bytes': int(deal_size),
        'bpp_main': float(bpp),
        'compRatio_main': float(comp_ratio),
        'ssim': float(ssim),
        'psnr': float(psnr),
        'show_im': show_im,
    }
    if verbose:
        print(
            '[servo-trial] control_ratio={:.6f}, bytes={}, bpp_main={:.6f}, '
            'compRatio_main={:.6f}, ssim={:.6f}, psnr={:.6f}'.format(
                result['control_ratio'], result['bytes'], result['bpp_main'],
                result['compRatio_main'], result['ssim'], result['psnr']
            )
        )
    if save_recon_path is not None:
        save_reconstruction(show_im, save_recon_path)
    return result


def run_target_cr_servo():
    target_cr = float(args.target_compression_ratio)
    required_cr = max(target_cr - float(args.ratio_tolerance), 1e-9)
    trial_dir = Path(args.servo_workdir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(compress_file).stem

    base_trial = evaluate_trial(0.0, trial_dir / f'{stem}_servo_000.bin', verbose=True)
    trials = [base_trial]
    if base_trial['compRatio_main'] >= required_cr:
        print(
            f'[servo] baseline already satisfies target: '
            f'{base_trial["compRatio_main"]:.6f} >= {required_cr:.6f}'
        )
        best = base_trial
    else:
        current_bpp = base_trial['bpp_main']
        target_bpp = (8.0 if len(oriImg.shape) == 2 else 24.0) / required_cr
        estimated_need = max((current_bpp - target_bpp) / max(current_bpp, 1e-9), 0.0)
        high = min(max(float(args.servo_max_ratio), estimated_need * 4.0, 0.01), 0.50)
        low = 0.0
        feasible = []
        print(
            f'[servo] target_cr={target_cr:.6f}, required_cr={required_cr:.6f}, '
            f'target_bpp={target_bpp:.6f}, estimated_needed_ratio={estimated_need:.6f}, '
            f'search_high={high:.6f}'
        )
        for i in range(max(int(args.servo_iters), 1)):
            mid = (low + high) * 0.5
            trial = evaluate_trial(mid, trial_dir / f'{stem}_servo_{i+1:03d}.bin', verbose=True)
            trials.append(trial)
            if trial['compRatio_main'] >= required_cr:
                feasible.append(trial)
                high = mid
            else:
                low = mid
        if feasible:
            best = max(feasible, key=lambda r: (r['psnr'], -r['control_ratio']))
        else:
            best = max(trials, key=lambda r: (r['compRatio_main'], r['psnr']))
            print('[servo] warning: no trial satisfied target CR; using closest high-CR trial.')

    final = evaluate_trial(best['control_ratio'], compress_file, save_recon_path=save_file, verbose=False)
    print(
        '[servo-selected] control_ratio={:.6f}, bpp_main={:.6f}, '
        'compRatio_main={:.6f}, ssim={:.6f}, psnr={:.6f}, target_cr={:.6f}'.format(
            final['control_ratio'], final['bpp_main'], final['compRatio_main'],
            final['ssim'], final['psnr'], target_cr
        )
    )
    return final


if float(args.target_compression_ratio) > 0:
    final_result = run_target_cr_servo()
else:
    final_result = evaluate_trial(float(args.target_ratio), compress_file, save_recon_path=save_file, verbose=False)

bpp_main = final_result['bpp_main']
bpp_mask = 0.0
bpp_total = bpp_main
compRatio_main = final_result['compRatio_main']
compRatio_total = compRatio_main
ssim_score = final_result['ssim']
psnr_score = final_result['psnr']

print(
    'bpp_main: {:.4f}, bpp_mask: {:.4f}, bpp_total: {:.4f}, '
    'compRatio_main: {:.4f}, compRatio_total: {:.4f}, ssim: {:.4f}, psnr: {:.4f}'.format(
        bpp_main, bpp_mask, bpp_total, compRatio_main, compRatio_total, ssim_score, psnr_score
    )
)
