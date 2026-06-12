from pathlib import Path
import argparse
import csv
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import lvae
import numpy as np
import pandas as pd
import torch
from PIL import Image
from PIL import ImageDraw

from batchQarv import compute_single_metrics
from eval_metrics import compute_mse, compute_ms_ssim


IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
DEFAULT_QUALITATIVE_IMAGES = [
    '00085.jpg',
    '01426.jpg',
    '02051.jpg',
    '03203.jpg',
    '05563.jpg',
    '06402.jpg',
    '09971.jpg',
    '11520.jpg',
]
COMPARE_COLUMN_ALIASES = {
    'algorithm': ['algorithm', 'alg', 'method', 'model'],
    'file': ['file', 'filename', 'image', 'image_name', 'img', 'name'],
    'image_id': ['image_id', 'imageid', 'id'],
    'target_bpp': ['target_bpp', 'target bpp', 'targetBpp', 'target'],
    'bpp': ['bpp', 'actual_bpp'],
    'comp_ratio': ['compRatio', 'comp_ratio', 'compression_ratio', 'cr', 'ratio'],
    'psnr': ['psnr', 'PSNR'],
    'reconstruction': ['reconstruction', 'recon', 'rec', 'decoded', 'decoded_image', 'path'],
}
DEFAULT_ABLATIONS = [
    {
        'name': 'lambda_only',
        'strategy': 'global_target',
        'modify_indices': [8],
        'min_symbol': 2,
        'score_mode': 'efficiency',
        'servo': False,
    },
    {
        'name': 'rclm_l8_min2_eff',
        'strategy': 'global_target',
        'modify_indices': [8],
        'min_symbol': 2,
        'score_mode': 'efficiency',
        'servo': True,
    },
    {
        'name': 'rclm_l8_min1_eff',
        'strategy': 'global_target',
        'modify_indices': [8],
        'min_symbol': 1,
        'score_mode': 'efficiency',
        'servo': True,
    },
    {
        'name': 'rclm_l78_min2_eff',
        'strategy': 'global_target',
        'modify_indices': [7, 8],
        'min_symbol': 2,
        'score_mode': 'efficiency',
        'servo': True,
    },
    {
        'name': 'rclm_l8_min2_linear',
        'strategy': 'global_target',
        'modify_indices': [8],
        'min_symbol': 2,
        'score_mode': 'linear',
        'servo': True,
    },
]


def collect_images(path):
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted([p for p in path.rglob('*') if p.suffix.lower() in IMG_EXTS])


def load_rgb(path):
    return np.array(Image.open(path).convert('RGB'))


def tensor_to_uint8(im):
    arr = im.detach().cpu().numpy()
    arr = np.squeeze(arr, 0).transpose(1, 2, 0)
    return (arr * 255).clip(0, 255).astype(np.uint8)


def image_id(path):
    return Path(path).stem


def normalize_name(name):
    return str(name).strip().lower().replace(' ', '_').replace('-', '_')


def first_existing_column(df, names):
    normalized = {normalize_name(c): c for c in df.columns}
    for name in names:
        key = normalize_name(name)
        if key in normalized:
            return normalized[key]
    return None


def standardize_compare_csv(csv_path):
    df = pd.read_csv(csv_path)
    out = pd.DataFrame()
    for dst, aliases in COMPARE_COLUMN_ALIASES.items():
        col = first_existing_column(df, aliases)
        if col is not None:
            out[dst] = df[col]
    if 'algorithm' not in out.columns:
        out['algorithm'] = Path(csv_path).stem
    if 'file' not in out.columns and 'image_id' in out.columns:
        out['file'] = out['image_id']
    if 'image_id' not in out.columns and 'file' in out.columns:
        out['image_id'] = out['file'].map(lambda x: image_id(str(x)))
    out['source_csv'] = str(csv_path)
    return out


def find_reconstruction(compare_dir, alg, file_name, explicit_path=''):
    if explicit_path and not pd.isna(explicit_path):
        p = Path(str(explicit_path))
        if p.exists():
            return p
        p2 = Path(compare_dir) / str(explicit_path)
        if p2.exists():
            return p2

    stem = image_id(str(file_name))
    alg_key = normalize_name(alg)
    all_images = [p for p in Path(compare_dir).rglob('*') if p.suffix.lower() in IMG_EXTS]
    exact = [p for p in all_images if p.stem == stem]
    containing = [p for p in all_images if stem in p.stem]
    candidates = exact + [p for p in containing if p not in exact]
    if not candidates:
        return None

    def score(p):
        parts = normalize_name(' '.join(p.parts))
        return (1 if alg_key in parts else 0, -len(str(p)))

    return sorted(candidates, key=score, reverse=True)[0]


def compression_ratio_from_bpp(bpp, channels=3):
    return (channels * 8.0) / bpp


def compute_quality(ref_np, rec_np, bitstream_path):
    if ref_np.shape != rec_np.shape:
        rec_np = np.array(Image.fromarray(rec_np).resize((ref_np.shape[1], ref_np.shape[0]), Image.BILINEAR))
    ref_batch = np.expand_dims(ref_np, axis=0)
    rec_batch = np.expand_dims(rec_np, axis=0)
    bpp = os.path.getsize(bitstream_path) * 8.0 / (ref_np.shape[0] * ref_np.shape[1])
    metrics = compute_single_metrics(ref_np, rec_np)
    return {
        'bytes': int(os.path.getsize(bitstream_path)),
        'bpp': float(bpp),
        'comp_ratio': float(compression_ratio_from_bpp(bpp, ref_np.shape[2] if ref_np.ndim == 3 else 1)),
        'psnr': float(metrics['psnr']),
        'ssim': float(metrics['ssim']),
        'ms_ssim': float(compute_ms_ssim(ref_batch, rec_batch)),
        'mse': float(compute_mse(ref_batch, rec_batch)[0]),
        'lpips_alex': float(metrics['lpips_alex']),
        'lpips_vgg': float(metrics['lpips_vgg']),
        'nlpd': float(metrics['nlpd']),
        'vif': float(metrics['vif']),
        'dists': float(metrics['dists']),
    }


def compute_image_metrics_without_bitstream(ref_np, rec_np):
    if ref_np.shape != rec_np.shape:
        rec_np = np.array(Image.fromarray(rec_np).resize((ref_np.shape[1], ref_np.shape[0]), Image.BILINEAR))
    ref_batch = np.expand_dims(ref_np, axis=0)
    rec_batch = np.expand_dims(rec_np, axis=0)
    metrics = compute_single_metrics(ref_np, rec_np)
    return {
        'psnr_recomputed': float(metrics['psnr']),
        'ssim': float(metrics['ssim']),
        'ms_ssim': float(compute_ms_ssim(ref_batch, rec_batch)),
        'mse': float(compute_mse(ref_batch, rec_batch)[0]),
        'lpips_alex': float(metrics['lpips_alex']),
        'lpips_vgg': float(metrics['lpips_vgg']),
        'nlpd': float(metrics['nlpd']),
        'vif': float(metrics['vif']),
        'dists': float(metrics['dists']),
    }


def configure_model(model, variant, control_ratio):
    model.compress_latent_modify_strategy = variant.get('strategy', 'global_target')
    model.compress_latent_modify_indices = list(variant.get('modify_indices', [8]))
    model.compress_latent_modify_target_ratio = float(control_ratio)
    model.compress_latent_modify_min_symbol = int(variant.get('min_symbol', 2))
    model.compress_latent_sideinfo_external = False
    model.compress_latent_modify_log = bool(variant.get('verbose_model', False))
    model.compress_latent_global_score_mode = variant.get('score_mode', 'efficiency')
    model.compress_latent_global_alpha = float(variant.get('global_alpha', 1.0))
    model.compress_latent_global_beta = float(variant.get('global_beta', 0.0))
    model.compress_latent_global_gamma = float(variant.get('global_gamma', 0.0))
    model.compress_latent_global_min_gain_bits = float(variant.get('min_gain_bits', 1e-6))


@torch.no_grad()
def evaluate_qarv_trial(model, img_path, ref_np, bit_path, rec_path, lmb, variant, control_ratio):
    configure_model(model, variant, control_ratio)
    model.compress_file(str(img_path), str(bit_path), lmb=float(lmb))
    rec_tensor = model.decompress_file(str(bit_path))
    rec_np = tensor_to_uint8(rec_tensor)
    if rec_np.shape != ref_np.shape:
        rec_np = np.array(Image.fromarray(rec_np).resize((ref_np.shape[1], ref_np.shape[0]), Image.BILINEAR))
    Image.fromarray(rec_np).save(rec_path)
    row = compute_quality(ref_np, rec_np, bit_path)
    row['control_ratio'] = float(control_ratio)
    row['bitstream'] = str(bit_path)
    row['reconstruction'] = str(rec_path)
    return row


@torch.no_grad()
def run_servo_for_variant(model, img_path, ref_np, work_dir, lmb, target_cr, variant, servo_max_ratio, servo_iters):
    name = variant['name']
    img_name = image_id(img_path)
    variant_dir = work_dir / name / img_name
    variant_dir.mkdir(parents=True, exist_ok=True)

    base = evaluate_qarv_trial(
        model, img_path, ref_np,
        variant_dir / 'trial_000.bin',
        variant_dir / 'trial_000.png',
        lmb, variant, 0.0,
    )
    trials = [base]
    if (not variant.get('servo', True)) or base['comp_ratio'] >= target_cr:
        best = base
    else:
        target_bpp = (ref_np.shape[2] * 8.0 if ref_np.ndim == 3 else 8.0) / target_cr
        estimated_need = max((base['bpp'] - target_bpp) / max(base['bpp'], 1e-9), 0.0)
        high = min(max(float(servo_max_ratio), estimated_need * 4.0, 0.01), 0.50)
        low = 0.0
        feasible = []
        for i in range(max(int(servo_iters), 1)):
            mid = (low + high) * 0.5
            trial = evaluate_qarv_trial(
                model, img_path, ref_np,
                variant_dir / f'trial_{i+1:03d}.bin',
                variant_dir / f'trial_{i+1:03d}.png',
                lmb, variant, mid,
            )
            trials.append(trial)
            if trial['comp_ratio'] >= target_cr:
                feasible.append(trial)
                high = mid
            else:
                low = mid
        best = max(feasible, key=lambda r: (r['psnr'], -r['control_ratio'])) if feasible else max(
            trials, key=lambda r: (r['comp_ratio'], r['psnr'])
        )

    final_bin = work_dir / name / f'{img_name}.bin'
    final_rec = work_dir / name / f'{img_name}.png'
    shutil.copyfile(best['bitstream'], final_bin)
    shutil.copyfile(best['reconstruction'], final_rec)
    best['bitstream'] = str(final_bin)
    best['reconstruction'] = str(final_rec)
    best['target_cr'] = float(target_cr)
    best['target_satisfied'] = bool(best['comp_ratio'] >= target_cr)
    return best, trials


def summarize(df, group_cols, out_csv):
    metric_cols = [
        'bytes', 'bpp', 'comp_ratio', 'psnr', 'ssim', 'ms_ssim', 'mse',
        'lpips_alex', 'lpips_vgg', 'nlpd', 'vif', 'dists',
        'control_ratio', 'target_satisfied'
    ]
    agg = {}
    for col in metric_cols:
        if col in df.columns:
            agg[col] = ['mean', 'std'] if col != 'target_satisfied' else ['mean']
    summary = df.groupby(group_cols).agg(agg)
    summary.columns = ['_'.join([c for c in col if c]) for col in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    summary.to_csv(out_csv, index=False)
    return summary


def run_ablation(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = collect_images(args.images)
    if args.max_images > 0:
        images = images[:args.max_images]
    variants = json.loads(Path(args.ablation_json).read_text(encoding='utf-8')) if args.ablation_json else DEFAULT_ABLATIONS
    target_crs = [float(x) for x in args.target_crs.split(',') if x.strip()]

    model = lvae.get_model('qarv_base', pretrained=True)
    model.eval()
    model.compress_mode(True)

    rows = []
    trials_rows = []
    for img_path in images:
        ref_np = load_rgb(img_path)
        for target_cr in target_crs:
            for variant in variants:
                print(f'[ablation] image={img_path.name}, target_cr={target_cr}, variant={variant["name"]}')
                best, trials = run_servo_for_variant(
                    model, img_path, ref_np, out_dir / 'qarv_ablation_artifacts',
                    args.lmb, target_cr, variant, args.servo_max_ratio, args.servo_iters
                )
                best.update({
                    'algorithm': 'ours',
                    'variant': variant['name'],
                    'image': img_path.name,
                    'image_id': image_id(img_path),
                })
                rows.append(best)
                for idx, trial in enumerate(trials):
                    t = dict(trial)
                    t.update({
                        'algorithm': 'ours',
                        'variant': variant['name'],
                        'image': img_path.name,
                        'image_id': image_id(img_path),
                        'target_cr': target_cr,
                        'trial_idx': idx,
                    })
                    trials_rows.append(t)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'control_cr_ablation.csv', index=False)
    pd.DataFrame(trials_rows).to_csv(out_dir / 'control_cr_ablation_trials.csv', index=False)
    summarize(df, ['variant', 'target_cr'], out_dir / 'control_cr_ablation_summary.csv')
    print(f'[done] ablation rows={len(df)} saved to {out_dir}')


def run_external(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = {image_id(p): p for p in collect_images(args.images)}
    manifest = pd.read_csv(args.external_manifest)
    rows = []
    for _, item in manifest.iterrows():
        alg = str(item['algorithm'])
        img_key = str(item['image_id']) if 'image_id' in item else image_id(item['reconstruction'])
        if img_key not in images:
            print(f'[external][skip] no reference for image_id={img_key}')
            continue
        ref_path = images[img_key]
        ref_np = load_rgb(ref_path)
        rec_path = Path(item['reconstruction'])
        bit_path = Path(item['bitstream'])
        if not rec_path.exists() or not bit_path.exists():
            print(f'[external][skip] missing files alg={alg}, image_id={img_key}')
            continue
        rec_np = load_rgb(rec_path)
        row = compute_quality(ref_np, rec_np, bit_path)
        row.update({
            'algorithm': alg,
            'variant': str(item['variant']) if 'variant' in item and not pd.isna(item['variant']) else alg,
            'image': ref_path.name,
            'image_id': img_key,
            'target_cr': float(item['target_cr']) if 'target_cr' in item and not pd.isna(item['target_cr']) else np.nan,
            'bitstream': str(bit_path),
            'reconstruction': str(rec_path),
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'external_codec_metrics.csv', index=False)
    group_cols = ['algorithm', 'variant']
    if 'target_cr' in df.columns and df['target_cr'].notna().any():
        group_cols.append('target_cr')
    summarize(df, group_cols, out_dir / 'external_codec_summary.csv')
    print(f'[done] external rows={len(df)} saved to {out_dir}')


def write_manifest_template(args):
    out_path = Path(args.out_dir) / 'external_manifest_template.csv'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['algorithm', 'variant', 'target_cr', 'image_id', 'bitstream', 'reconstruction'])
        writer.writerow(['JPEG2000', 'jp2k_cr60', '60', 'Dam_705_crop', 'path/to/Dam_705_crop.jp2', 'path/to/Dam_705_crop.png'])
        writer.writerow(['BPG', 'bpg_cr60', '60', 'Dam_705_crop', 'path/to/Dam_705_crop.bpg', 'path/to/Dam_705_crop.png'])
    print(f'[done] template saved to {out_path}')


def select_qualitative_images(args):
    images = {p.name: p for p in collect_images(args.images)}
    requested = [x.strip() for x in args.qualitative_images.split(',') if x.strip()]
    names = requested if requested else DEFAULT_QUALITATIVE_IMAGES
    selected = []
    for name in names:
        p = images.get(name) or images.get(Path(name).name)
        if p is not None:
            selected.append(p)
        else:
            print(f'[qualitative][warn] image not found: {name}')
    return selected


def draw_montage_row(images, labels, crop_box=None, tile_w=220, label_h=34):
    tiles = []
    for im in images:
        if crop_box:
            im = im.crop(crop_box)
        im = im.resize((tile_w, tile_w), Image.BICUBIC)
        tiles.append(im)
    canvas = Image.new('RGB', (tile_w * len(tiles), tile_w + label_h), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x = i * tile_w
        canvas.paste(tile, (x, label_h))
        draw.text((x + 6, 8), str(label)[:34], fill=(0, 0, 0))
    return canvas


def make_qualitative_montages(compare_df, selected_images, out_dir, max_methods=7):
    montage_dir = Path(out_dir) / 'qualitative_montages'
    montage_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ref_path in selected_images:
        img_key = image_id(ref_path)
        ref = Image.open(ref_path).convert('RGB')
        subset = compare_df[compare_df['image_id'].astype(str).map(image_id) == img_key].copy()
        if subset.empty:
            print(f'[qualitative][skip] no reconstructions for {ref_path.name}')
            continue
        subset = subset.sort_values(['algorithm', 'bpp'], na_position='last').head(max_methods)
        ims = [ref]
        labels = ['Original']
        for _, row in subset.iterrows():
            rec_path = Path(row['reconstruction'])
            if rec_path.exists():
                ims.append(Image.open(rec_path).convert('RGB'))
                label = f'{row["algorithm"]}'
                if 'bpp' in row and not pd.isna(row['bpp']):
                    label += f' {float(row["bpp"]):.3f}bpp'
                if 'psnr' in row and not pd.isna(row['psnr']):
                    label += f' {float(row["psnr"]):.2f}dB'
                labels.append(label)

        full = draw_montage_row(ims, labels)
        full_path = montage_dir / f'{img_key}_full.png'
        full.save(full_path)

        w, h = ref.size
        crop_size = min(256, w, h)
        crop_box = ((w - crop_size) // 2, (h - crop_size) // 2,
                    (w + crop_size) // 2, (h + crop_size) // 2)
        crop = draw_montage_row(ims, labels, crop_box=crop_box)
        crop_path = montage_dir / f'{img_key}_crop.png'
        crop.save(crop_path)
        rows.append({
            'image': ref_path.name,
            'image_id': img_key,
            'full_montage': str(full_path),
            'crop_montage': str(crop_path),
            'methods': ';'.join([str(x) for x in subset['algorithm'].tolist()]),
        })
    pd.DataFrame(rows).to_csv(Path(out_dir) / 'qualitative_montage_log.csv', index=False)


def run_compare(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    compare_dir = Path(args.compare_dir)
    csv_paths = sorted(compare_dir.rglob('*.csv'))
    if not csv_paths:
        selected = select_qualitative_images(args)
        pd.DataFrame([{'image': p.name, 'image_id': image_id(p)} for p in selected]).to_csv(
            out_dir / 'qualitative_selected_images.csv', index=False
        )
        print(f'[compare][warn] no CSV files found under {compare_dir}; wrote selected-image log only')
        return

    frames = [standardize_compare_csv(p) for p in csv_paths]
    table = pd.concat(frames, ignore_index=True)
    if args.target_cr > 0 and 'comp_ratio' in table.columns:
        lo = args.target_cr * (1.0 - args.target_cr_tolerance)
        hi = args.target_cr * (1.0 + args.target_cr_tolerance)
        table = table[(table['comp_ratio'].astype(float) >= lo) & (table['comp_ratio'].astype(float) <= hi)]

    images = {image_id(p): p for p in collect_images(args.images)}
    rows = []
    missing = []
    for _, item in table.iterrows():
        alg = str(item['algorithm'])
        file_name = str(item['file']) if 'file' in item and not pd.isna(item['file']) else str(item['image_id'])
        img_key = image_id(str(item['image_id'])) if 'image_id' in item else image_id(file_name)
        if img_key not in images:
            missing.append({'algorithm': alg, 'image_id': img_key, 'reason': 'missing_reference'})
            continue
        rec_path = find_reconstruction(
            compare_dir, alg, file_name,
            str(item['reconstruction']) if 'reconstruction' in item else ''
        )
        if rec_path is None or not rec_path.exists():
            missing.append({'algorithm': alg, 'image_id': img_key, 'reason': 'missing_reconstruction'})
            continue

        ref_np = load_rgb(images[img_key])
        rec_np = load_rgb(rec_path)
        row = compute_image_metrics_without_bitstream(ref_np, rec_np)
        row.update({
            'algorithm': alg,
            'variant': alg,
            'image': images[img_key].name,
            'image_id': img_key,
            'target_bpp': float(item['target_bpp']) if 'target_bpp' in item and not pd.isna(item['target_bpp']) else np.nan,
            'bpp': float(item['bpp']) if 'bpp' in item and not pd.isna(item['bpp']) else np.nan,
            'comp_ratio': float(item['comp_ratio']) if 'comp_ratio' in item and not pd.isna(item['comp_ratio']) else np.nan,
            'psnr': float(item['psnr']) if 'psnr' in item and not pd.isna(item['psnr']) else row['psnr_recomputed'],
            'reconstruction': str(rec_path),
            'source_csv': str(item['source_csv']),
        })
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'compare_model_metrics.csv', index=False)
    if not df.empty:
        summarize(df, ['algorithm'], out_dir / 'compare_model_summary.csv')
    pd.DataFrame(missing).to_csv(out_dir / 'compare_model_missing.csv', index=False)

    selected = select_qualitative_images(args)
    pd.DataFrame([{'image': p.name, 'image_id': image_id(p)} for p in selected]).to_csv(
        out_dir / 'qualitative_selected_images.csv', index=False
    )
    if args.make_montage and not df.empty:
        make_qualitative_montages(df, selected, out_dir, args.max_methods)
    print(f'[done] compare rows={len(df)} missing={len(missing)} saved to {out_dir}')


def main():
    parser = argparse.ArgumentParser(description='Experiments for target-compression-ratio learned satellite image compression')
    parser.add_argument('--mode', choices=['ablation', 'external', 'template', 'compare'], required=True)
    parser.add_argument('--images', type=str, default='./images/Dam_705_crop.jpg',
                        help='Reference image file or directory')
    parser.add_argument('--out-dir', type=str, default='./result/control_cr_experiments')
    parser.add_argument('--lmb', type=float, default=85.0)
    parser.add_argument('--target-crs', type=str, default='60',
                        help='Comma-separated target compression ratios for ablation')
    parser.add_argument('--servo-max-ratio', type=float, default=0.05)
    parser.add_argument('--servo-iters', type=int, default=6)
    parser.add_argument('--max-images', type=int, default=0)
    parser.add_argument('--ablation-json', type=str, default='',
                        help='Optional JSON file defining ablation variants')
    parser.add_argument('--external-manifest', type=str, default='',
                        help='CSV with columns: algorithm,variant,target_cr,image_id,bitstream,reconstruction')
    parser.add_argument('--compare-dir', type=str, default='./compare_model',
                        help='Directory containing external comparison CSV files and decoded images')
    parser.add_argument('--target-cr', type=float, default=16.0,
                        help='Target compression ratio used to filter comparison CSV rows')
    parser.add_argument('--target-cr-tolerance', type=float, default=0.08,
                        help='Relative tolerance for comparison rows around --target-cr')
    parser.add_argument('--qualitative-images', type=str, default='',
                        help='Comma-separated image names for qualitative comparison')
    parser.add_argument('--make-montage', action='store_true',
                        help='Create full-image and center-crop qualitative montages')
    parser.add_argument('--max-methods', type=int, default=7,
                        help='Maximum compared methods per qualitative montage, excluding the original')
    args = parser.parse_args()

    if args.mode == 'ablation':
        run_ablation(args)
    elif args.mode == 'external':
        if not args.external_manifest:
            raise ValueError('--external-manifest is required in external mode')
        run_external(args)
    elif args.mode == 'compare':
        run_compare(args)
    else:
        write_manifest_template(args)


if __name__ == '__main__':
    main()
