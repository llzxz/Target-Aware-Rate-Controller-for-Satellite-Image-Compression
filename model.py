from PIL import Image
from tqdm import tqdm
from pathlib import Path
from collections import OrderedDict, defaultdict
import math
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tnf
import torchvision as tv
import torchvision.transforms.functional as tvf
from timm.utils import AverageMeter

import lvae.utils.coding as coding
import lvae.models.common as common
import lvae.models.entropy_coding as entropy_coding
from lvae.models.entropy_coding import gaussian_log_prob_mass


class VRLVBlockBase(nn.Module):
    """ Vriable-Rate Latent Variable Block
    """
    default_embedding_dim = 256
    def __init__(self, width, zdim, enc_key, enc_width, embed_dim=None, kernel_size=7, mlp_ratio=2):
        super().__init__()
        self.in_channels  = width
        self.out_channels = width
        self.enc_key = enc_key

        block = common.ConvNeXtBlockAdaLN
        embed_dim = embed_dim or self.default_embedding_dim
        self.resnet_front = block(width,   embed_dim, kernel_size=kernel_size, mlp_ratio=mlp_ratio)
        self.resnet_end   = block(width,   embed_dim, kernel_size=kernel_size, mlp_ratio=mlp_ratio)
        self.posterior0 = block(enc_width, embed_dim, kernel_size=kernel_size)
        self.posterior1 = block(width,     embed_dim, kernel_size=kernel_size)
        self.posterior2 = block(width,     embed_dim, kernel_size=kernel_size)
        self.post_merge = common.conv_k1s1(width + enc_width, width)
        self.posterior  = common.conv_k3s1(width, zdim)
        self.z_proj     = common.conv_k1s1(zdim, width)
        self.prior      = common.conv_k1s1(width, zdim*2)

        self.discrete_gaussian = entropy_coding.DiscretizedGaussian()
        self.is_latent_block = True

    def transform_prior(self, feature, lmb_embedding):
        """ prior p(z_i | z_<i)

        Args:
            feature (torch.Tensor): feature map
        """
        feature = self.resnet_front(feature, lmb_embedding)
        pm, plogv = self.prior(feature).chunk(2, dim=1)
        plogv = tnf.softplus(plogv + 2.3) - 2.3 # make logscale > -2.3
        pv = torch.exp(plogv)
        return feature, pm, pv

    def transform_posterior(self, feature, enc_feature, lmb_embedding):
        """ posterior q(z_i | z_<i, x)

        Args:
            feature     (torch.Tensor): feature map
            enc_feature (torch.Tensor): feature map
        """
        assert feature.shape[2:4] == enc_feature.shape[2:4]
        enc_feature = self.posterior0(enc_feature, lmb_embedding)
        feature = self.posterior1(feature, lmb_embedding)
        merged = torch.cat([feature, enc_feature], dim=1)
        merged = self.post_merge(merged)
        merged = self.posterior2(merged, lmb_embedding)
        qm = self.posterior(merged)
        return qm

    def fuse_feature_and_z(self, feature, z):
        # add the new information carried by z to the feature
        feature = feature + self.z_proj(z)
        return feature

    def _should_modify_for_compress(self, latent_idx, total_latents, modify_flag, tail_modify_layers, modify_indices=None):
        if modify_indices is not None:
            if latent_idx is None or total_latents is None:
                return False
            return int(latent_idx) in self._normalize_modify_indices(modify_indices, total_latents)
        if modify_flag == 0:
            return False
        if modify_flag == 1:
            return True
        if modify_flag == 2:
            if latent_idx is None or total_latents is None:
                return False
            tail_modify_layers = max(int(tail_modify_layers), 0)
            start_idx = max(int(total_latents) - tail_modify_layers, 0)
            return int(latent_idx) >= start_idx
        raise ValueError(f'Unknown modify_flag={modify_flag}')

    @staticmethod
    def _normalize_modify_indices(indices, total_latents):
        if indices is None:
            return tuple()
        if isinstance(indices, int):
            indices = [indices]
        norm = sorted({int(idx) for idx in indices})
        for idx in norm:
            if not (0 <= idx < int(total_latents)):
                raise ValueError(f'Invalid latent index {idx}, expected in [0, {int(total_latents)-1}]')
        return tuple(norm)

    @staticmethod
    def _entropy_cost(symbol, pv):
        return (symbol ** 2) / (2 * pv + 1e-9)

    @staticmethod
    def _pack_reversible_sideinfo(threshold, boundary_mask):
        if isinstance(boundary_mask, torch.Tensor):
            boundary_mask = boundary_mask.detach().to(device='cpu', dtype=torch.bool).reshape(-1).numpy()
        return struct.pack('<H', int(threshold)) + coding.pack_bool_mask(boundary_mask, compress=True)

    @staticmethod
    def _unpack_reversible_sideinfo(sideinfo):
        if sideinfo is None or len(sideinfo) == 0:
            return 0, None
        header_len = struct.calcsize('<H')
        threshold = struct.unpack('<H', sideinfo[:header_len])[0]
        boundary_mask = coding.unpack_bool_mask(sideinfo[header_len:])
        return threshold, boundary_mask

    def _apply_rd_score_modify(self, symbol, pm, pv, rd_lambda, latent_idx, enable_log):
        sign = torch.sign(symbol)
        sign[sign == 0] = 1
        symbol_shift = symbol - sign
        c_keep = self._entropy_cost(symbol, pv)
        c_shift = self._entropy_cost(symbol_shift, pv)
        d_shift = (symbol_shift - symbol) ** 2
        lambda_rd = float(rd_lambda)
        score = (c_keep - c_shift) - lambda_rd * d_shift
        use_shift = score > 0
        symbol_best = symbol.clone()
        symbol_best[use_shift] = symbol_shift[use_shift]
        shift_count = int(use_shift.sum().item())
        total_count = use_shift.numel()
        shift_ratio = shift_count / total_count if total_count else 0.0
        avg_abs_shift = (symbol_best - symbol).abs().float().mean().item()
        stats = {
            'latent_idx': latent_idx,
            'modified': shift_count > 0,
            'shift_count': shift_count,
            'total_count': total_count,
            'shift_ratio': shift_ratio,
            'avg_abs_shift': avg_abs_shift,
            'lambda_rd': lambda_rd,
            'strategy': 'rd_score',
            'threshold': 0,
            'boundary_mask_bits': 0,
            'sideinfo_bytes': 0,
        }
        return symbol_best, b'', stats, c_keep, c_shift

    def _choose_reversible_threshold(self, abs_symbol, target_ratio, min_symbol):
        flat_abs = abs_symbol.reshape(-1)
        min_symbol = max(int(min_symbol), 2)
        eligible = flat_abs[flat_abs >= min_symbol]
        if eligible.numel() == 0:
            return 0
        if target_ratio is None or float(target_ratio) <= 0:
            return min_symbol
        target_count = int(round(flat_abs.numel() * float(target_ratio)))
        target_count = max(1, min(target_count, int(eligible.numel())))
        topk_vals = torch.topk(eligible, k=target_count, largest=True, sorted=True).values
        threshold = int(topk_vals[-1].item())
        return max(threshold, min_symbol)

    def _apply_reversible_threshold_modify(
        self, symbol, pm, pv, target_ratio, min_symbol, latent_idx, enable_log
    ):
        abs_symbol = symbol.abs()
        threshold = self._choose_reversible_threshold(abs_symbol, target_ratio, min_symbol)
        if threshold <= 0:
            stats = {
                'latent_idx': latent_idx,
                'modified': False,
                'shift_count': 0,
                'total_count': symbol.numel(),
                'shift_ratio': 0.0,
                'avg_abs_shift': 0.0,
                'lambda_rd': 0.0,
                'strategy': 'reversible_threshold',
                'threshold': 0,
                'boundary_mask_bits': 0,
                'sideinfo_bytes': 0,
            }
            return symbol, b'', stats

        sign = torch.sign(symbol)
        sign[sign == 0] = 1
        use_shift = abs_symbol >= threshold
        symbol_best = symbol.clone()
        symbol_best[use_shift] = symbol_best[use_shift] - sign[use_shift]

        flat_abs = abs_symbol.reshape(-1)
        flat_best_abs = symbol_best.abs().reshape(-1)
        flat_use = use_shift.reshape(-1)
        boundary_candidates = flat_best_abs == (threshold - 1)
        boundary_modified = (flat_use & (flat_abs == threshold))[boundary_candidates]
        sideinfo = self._pack_reversible_sideinfo(threshold, boundary_modified)

        shift_count = int(use_shift.sum().item())
        total_count = use_shift.numel()
        shift_ratio = shift_count / total_count if total_count else 0.0
        avg_abs_shift = (symbol_best - symbol).abs().float().mean().item()
        sideinfo_bytes = len(sideinfo)
        stats = {
            'latent_idx': latent_idx,
            'modified': shift_count > 0,
            'shift_count': shift_count,
            'total_count': total_count,
            'shift_ratio': shift_ratio,
            'avg_abs_shift': avg_abs_shift,
            'lambda_rd': 0.0,
            'strategy': 'reversible_threshold',
            'threshold': int(threshold),
            'boundary_mask_bits': int(boundary_modified.numel()),
            'sideinfo_bytes': sideinfo_bytes,
        }
        if enable_log:
            print(
                f'[compress][latent {latent_idx}] reversible_threshold={threshold}, '
                f'boundary_mask_bits={boundary_modified.numel()}, sideinfo_bytes={sideinfo_bytes}'
            )
        return symbol_best, sideinfo, stats

    @staticmethod
    def _pack_external_topk_sideinfo(modify_mask, original_symbol):
        modify_mask_np = modify_mask.detach().to(device='cpu', dtype=torch.bool).reshape(-1).numpy()
        original_flat = original_symbol.detach().to(device='cpu').reshape(-1)
        modify_indices = np.flatnonzero(modify_mask_np).astype(np.int64, copy=False)
        original_values = original_flat[modify_mask.detach().reshape(-1)].to(dtype=torch.int32).numpy()
        return coding.pack_sparse_indices_values(
            num_total=modify_mask_np.size,
            indices=modify_indices,
            values=original_values,
        )

    @staticmethod
    def _unpack_external_topk_sideinfo(sideinfo):
        num_total, modify_indices, original_values = coding.unpack_sparse_indices_values(sideinfo)
        return num_total, modify_indices, original_values

    @staticmethod
    def _pack_external_rd_sideinfo(modify_mask, original_symbol):
        modify_mask_np = modify_mask.detach().to(device='cpu', dtype=torch.bool).reshape(-1).numpy()
        original_flat = original_symbol.detach().to(device='cpu').reshape(-1).to(dtype=torch.int32).numpy()
        modify_indices = np.flatnonzero(modify_mask_np).astype(np.int64, copy=False)
        if modify_indices.size == 0:
            return coding.pack_one_step_sparse_restore(
                num_total=modify_mask_np.size,
                indices=modify_indices,
                zero_rel_indices=np.empty((0,), dtype=np.int64),
                zero_signs=np.empty((0,), dtype=np.bool_),
            )

        selected_original = original_flat[modify_indices]
        zero_rel_indices = np.flatnonzero(np.abs(selected_original) == 1).astype(np.int64, copy=False)
        zero_signs = (selected_original[zero_rel_indices] > 0).astype(np.bool_, copy=False)
        return coding.pack_one_step_sparse_restore(
            num_total=modify_mask_np.size,
            indices=modify_indices,
            zero_rel_indices=zero_rel_indices,
            zero_signs=zero_signs,
        )

    @staticmethod
    def _unpack_external_rd_sideinfo(sideinfo):
        return coding.unpack_one_step_sparse_restore(sideinfo)

    def _apply_external_topk_modify(self, symbol, target_ratio, min_symbol, latent_idx, enable_log):
        flat_symbol = symbol.reshape(-1)
        flat_abs = flat_symbol.abs().to(dtype=torch.int64)
        total_count = flat_symbol.numel()
        min_symbol = max(int(min_symbol), 1)
        eligible_mask = flat_abs >= min_symbol
        eligible_idx = torch.nonzero(eligible_mask, as_tuple=False).reshape(-1)
        target_budget = int(round(total_count * float(target_ratio)))
        target_budget = max(0, target_budget)
        if (target_budget <= 0) or (eligible_idx.numel() == 0):
            stats = {
                'latent_idx': latent_idx,
                'modified': False,
                'shift_count': 0,
                'total_count': total_count,
                'shift_ratio': 0.0,
                'avg_abs_shift': 0.0,
                'lambda_rd': 0.0,
                'strategy': 'external_topk',
                'threshold': 0,
                'boundary_mask_bits': 0,
                'sideinfo_bytes': 0,
                'eligible_count': int(eligible_idx.numel()),
                'unit_shift_count': 0,
            }
            return symbol, b'', stats

        eligible_abs = flat_abs[eligible_idx]
        sorted_abs, order = torch.sort(eligible_abs, descending=True)
        sorted_idx = eligible_idx[order]
        shift_steps_flat = torch.zeros_like(flat_abs, dtype=torch.int64)
        remaining_budget = int(target_budget)
        for pos, capacity in zip(sorted_idx.tolist(), sorted_abs.tolist()):
            if remaining_budget <= 0:
                break
            use_steps = min(int(capacity), remaining_budget)
            shift_steps_flat[pos] = use_steps
            remaining_budget -= use_steps

        modify_mask_flat = shift_steps_flat > 0
        sign_flat = torch.sign(flat_symbol)
        sign_flat[sign_flat == 0] = 1
        symbol_best_flat = flat_symbol.clone()
        symbol_best_flat[modify_mask_flat] = (
            symbol_best_flat[modify_mask_flat] -
            sign_flat[modify_mask_flat] * shift_steps_flat[modify_mask_flat].to(dtype=flat_symbol.dtype)
        )

        modify_mask = modify_mask_flat.reshape_as(symbol)
        symbol_best = symbol_best_flat.reshape_as(symbol)
        sideinfo = self._pack_external_topk_sideinfo(modify_mask, symbol)
        sideinfo_bytes = len(sideinfo)
        shift_count = int(modify_mask_flat.sum().item())
        unit_shift_count = int(shift_steps_flat.sum().item())
        shift_ratio = shift_count / total_count if total_count else 0.0
        avg_abs_shift = (symbol_best - symbol).abs().float().mean().item()
        stats = {
            'latent_idx': latent_idx,
            'modified': shift_count > 0,
            'shift_count': shift_count,
            'total_count': total_count,
            'shift_ratio': shift_ratio,
            'avg_abs_shift': avg_abs_shift,
            'lambda_rd': 0.0,
            'strategy': 'external_topk',
            'threshold': int(min_symbol),
            'boundary_mask_bits': shift_count,
            'sideinfo_bytes': sideinfo_bytes,
            'eligible_count': int(eligible_idx.numel()),
            'unit_shift_count': unit_shift_count,
        }
        if enable_log:
            print(
                f'[compress][latent {latent_idx}] external_topk '
                f'eligible_count={eligible_idx.numel()}, selected={shift_count}, '
                f'unit_shift_count={unit_shift_count}, '
                f'sideinfo_bytes={sideinfo_bytes}'
            )
        return symbol_best, sideinfo, stats

    def _apply_external_rd_modify(self, symbol, pv, target_ratio, min_symbol, rd_lambda, latent_idx, enable_log):
        flat_symbol = symbol.reshape(-1)
        flat_abs = flat_symbol.abs().to(dtype=torch.int64)
        flat_pv = pv.reshape(-1)
        total_count = flat_symbol.numel()
        min_symbol = max(int(min_symbol), 1)
        eligible_mask = flat_abs >= min_symbol
        eligible_idx = torch.nonzero(eligible_mask, as_tuple=False).reshape(-1)
        target_count = int(round(total_count * float(target_ratio)))
        target_count = max(0, min(target_count, int(eligible_idx.numel())))
        if (target_count <= 0) or (eligible_idx.numel() == 0):
            stats = {
                'latent_idx': latent_idx,
                'modified': False,
                'shift_count': 0,
                'total_count': total_count,
                'shift_ratio': 0.0,
                'avg_abs_shift': 0.0,
                'lambda_rd': float(rd_lambda),
                'strategy': 'external_rd',
                'threshold': 0,
                'boundary_mask_bits': 0,
                'sideinfo_bytes': 0,
                'eligible_count': int(eligible_idx.numel()),
                'unit_shift_count': 0,
                'natural_positive_count': 0,
            }
            return symbol, b'', stats

        sign_flat = torch.sign(flat_symbol)
        sign_flat[sign_flat == 0] = 1
        symbol_shift_flat = flat_symbol - sign_flat

        pv_mean = flat_pv.mean().clamp_min(1e-9)
        lambda_map = float(rd_lambda) + 0.05 * (flat_pv / pv_mean)
        c_keep = self._entropy_cost(flat_symbol.float(), flat_pv.float())
        c_shift = self._entropy_cost(symbol_shift_flat.float(), flat_pv.float())
        d_shift = (symbol_shift_flat.float() - flat_symbol.float()) ** 2
        score_flat = (c_keep - c_shift) - lambda_map * d_shift

        eligible_scores = score_flat[eligible_idx]
        eligible_order = torch.argsort(eligible_scores, descending=True)
        selected_idx = eligible_idx[eligible_order[:target_count]]

        modify_mask_flat = torch.zeros_like(flat_symbol, dtype=torch.bool)
        modify_mask_flat[selected_idx] = True
        symbol_best_flat = flat_symbol.clone()
        symbol_best_flat[modify_mask_flat] = symbol_shift_flat[modify_mask_flat]

        modify_mask = modify_mask_flat.reshape_as(symbol)
        symbol_best = symbol_best_flat.reshape_as(symbol)
        sideinfo = self._pack_external_rd_sideinfo(modify_mask, symbol)
        sideinfo_bytes = len(sideinfo)
        shift_count = int(modify_mask_flat.sum().item())
        shift_ratio = shift_count / total_count if total_count else 0.0
        avg_abs_shift = (symbol_best - symbol).abs().float().mean().item()
        natural_positive_count = int((eligible_scores > 0).sum().item())
        zero_cross_count = int((flat_abs[selected_idx] == 1).sum().item()) if shift_count > 0 else 0
        stats = {
            'latent_idx': latent_idx,
            'modified': shift_count > 0,
            'shift_count': shift_count,
            'total_count': total_count,
            'shift_ratio': shift_ratio,
            'avg_abs_shift': avg_abs_shift,
            'lambda_rd': float(rd_lambda),
            'strategy': 'external_rd',
            'threshold': int(min_symbol),
            'boundary_mask_bits': shift_count,
            'sideinfo_bytes': sideinfo_bytes,
            'eligible_count': int(eligible_idx.numel()),
            'unit_shift_count': shift_count,
            'natural_positive_count': natural_positive_count,
            'zero_cross_count': zero_cross_count,
        }
        if enable_log:
            print(
                f'[compress][latent {latent_idx}] external_rd '
                f'eligible_count={eligible_idx.numel()}, natural_positive_count={natural_positive_count}, '
                f'selected={shift_count}, zero_cross_count={zero_cross_count}, '
                f'sideinfo_bytes={sideinfo_bytes}'
            )
        return symbol_best, sideinfo, stats

    def _restore_external_topk_symbol(self, z, pm, sideinfo, latent_idx, enable_log):
        num_total, modify_indices, original_values = self._unpack_external_topk_sideinfo(sideinfo)
        symbol_mod = torch.round(z - pm).reshape(-1)
        if int(num_total) != int(symbol_mod.numel()):
            raise ValueError(
                f'External topk total length mismatch for latent {latent_idx}: '
                f'{int(num_total)} != {int(symbol_mod.numel())}'
            )
        if int(modify_indices.shape[0]) != int(original_values.shape[0]):
            raise ValueError(
                f'External topk sideinfo mismatch for latent {latent_idx}: '
                f'{int(modify_indices.shape[0])} != {int(original_values.shape[0])}'
            )
        restored = symbol_mod.clone()
        modify_indices_t = torch.from_numpy(modify_indices).to(device=symbol_mod.device, dtype=torch.long)
        original_values_t = torch.from_numpy(original_values).to(device=symbol_mod.device, dtype=restored.dtype)
        restored[modify_indices_t] = original_values_t
        z_restored = restored.reshape_as(z) + pm
        stats = {
            'latent_idx': latent_idx,
            'threshold': 0,
            'restored_count': int(modify_indices.shape[0]),
            'sideinfo_bytes': len(sideinfo or b''),
        }
        if enable_log:
            print(
                f'[decompress][latent {latent_idx}] external_topk '
                f'restored_count={stats["restored_count"]}, sideinfo_bytes={stats["sideinfo_bytes"]}'
            )
        return z_restored, stats

    def _restore_external_rd_symbol(self, z, pm, sideinfo, latent_idx, enable_log):
        num_total, modify_indices, zero_rel_indices, zero_signs = self._unpack_external_rd_sideinfo(sideinfo)
        symbol_mod = torch.round(z - pm).reshape(-1)
        if int(num_total) != int(symbol_mod.numel()):
            raise ValueError(
                f'External RD total length mismatch for latent {latent_idx}: '
                f'{int(num_total)} != {int(symbol_mod.numel())}'
            )
        mod_count = int(modify_indices.shape[0])
        if mod_count == 0:
            return z, {
                'latent_idx': latent_idx,
                'threshold': 0,
                'restored_count': 0,
                'zero_cross_count': 0,
                'sideinfo_bytes': len(sideinfo or b''),
            }

        modify_indices_t = torch.from_numpy(modify_indices).to(device=symbol_mod.device, dtype=torch.long)
        restored = symbol_mod.clone()
        restored_sel = restored[modify_indices_t].clone()
        nonzero_mask = restored_sel != 0
        restored_sel[nonzero_mask] = restored_sel[nonzero_mask] + torch.sign(restored_sel[nonzero_mask])

        zero_count = int(zero_rel_indices.shape[0])
        if zero_count > 0:
            zero_rel_t = torch.from_numpy(zero_rel_indices).to(device=symbol_mod.device, dtype=torch.long)
            zero_sign_t = torch.from_numpy(zero_signs.astype(np.bool_, copy=False)).to(device=symbol_mod.device)
            restored_sel[zero_rel_t] = torch.where(
                zero_sign_t,
                torch.ones_like(restored_sel[zero_rel_t]),
                -torch.ones_like(restored_sel[zero_rel_t]),
            )

        restored[modify_indices_t] = restored_sel
        z_restored = restored.reshape_as(z) + pm
        stats = {
            'latent_idx': latent_idx,
            'threshold': 0,
            'restored_count': mod_count,
            'zero_cross_count': zero_count,
            'sideinfo_bytes': len(sideinfo or b''),
        }
        if enable_log:
            print(
                f'[decompress][latent {latent_idx}] external_rd '
                f'restored_count={mod_count}, zero_cross_count={zero_count}, '
                f'sideinfo_bytes={stats["sideinfo_bytes"]}'
            )
        return z_restored, stats

    def _restore_reversible_symbol(self, z, pm, sideinfo, latent_idx, enable_log):
        threshold, boundary_mask = self._unpack_reversible_sideinfo(sideinfo)
        if threshold <= 0:
            return z, {
                'latent_idx': latent_idx,
                'threshold': 0,
                'restored_count': 0,
                'sideinfo_bytes': len(sideinfo or b''),
            }

        symbol_mod = torch.round(z - pm)
        flat_mod = symbol_mod.reshape(-1)
        flat_abs = flat_mod.abs()
        flat_sign = torch.sign(flat_mod)
        flat_sign[flat_sign == 0] = 1

        restore_mask = flat_abs >= threshold
        boundary_candidates = flat_abs == (threshold - 1)
        boundary_idx = torch.nonzero(boundary_candidates, as_tuple=False).reshape(-1)
        if int(boundary_idx.numel()) != int(boundary_mask.size):
            raise ValueError(
                f'Boundary mask size mismatch for latent {latent_idx}: '
                f'{boundary_idx.numel()} != {boundary_mask.size}'
            )
        if boundary_mask.size > 0:
            boundary_mask_t = torch.from_numpy(boundary_mask).to(device=flat_mod.device, dtype=torch.bool)
            restore_mask[boundary_idx[boundary_mask_t]] = True

        restored = flat_mod.clone()
        restored[restore_mask] = restored[restore_mask] + flat_sign[restore_mask]
        z_restored = restored.reshape_as(symbol_mod) + pm
        stats = {
            'latent_idx': latent_idx,
            'threshold': int(threshold),
            'restored_count': int(restore_mask.sum().item()),
            'sideinfo_bytes': len(sideinfo or b''),
        }
        if enable_log:
            print(
                f'[decompress][latent {latent_idx}] reversible_threshold={threshold}, '
                f'restored_count={stats["restored_count"]}, sideinfo_bytes={stats["sideinfo_bytes"]}'
            )
        return z_restored, stats

    def forward(self, feature, lmb_embedding, enc_feature=None, mode='trainval',
                get_latent=False, latent=None, t=1.0, strings=None,
                latent_idx=None, total_latents=None, modify_flag=2,
                tail_modify_layers=2, rd_lambda=0.02, enable_log=False,
                modify_strategy='rd_score', modify_target_ratio=0.0,
                modify_min_symbol=2, sideinfo=None, defer_restore=False,
                modify_indices=None):
        """ a complicated forward function

        Args:
            feature     (torch.Tensor): feature map
            enc_feature (torch.Tensor): feature map
        """
        feature, pm, pv = self.transform_prior(feature, lmb_embedding)

        additional = dict() # used to pack all returned values
        if mode == 'trainval': # training or validation
            qm = self.transform_posterior(feature, enc_feature, lmb_embedding)
            if self.training: # if training, use additive uniform noise
                z = qm + torch.empty_like(qm).uniform_(-0.5, 0.5)
                log_prob = entropy_coding.gaussian_log_prob_mass(pm, pv, x=z, bin_size=1.0, prob_clamp=1e-6)
                kl = -1.0 * log_prob
            else: # if evaluation, use residual quantization
                z, probs = self.discrete_gaussian(qm, scales=pv, means=pm)
                kl = -1.0 * torch.log(probs)
            additional['kl'] = kl
        elif mode == 'sampling':
            if latent is None: # if z is not provided, sample it from the prior
                z = pm + pv * torch.randn_like(pm) * t + torch.empty_like(pm).uniform_(-0.5, 0.5) * t
            else: # if `z` is provided, directly use it.
                assert pm.shape == latent.shape
                z = latent
        # elif mode == 'compress': # encode z into bits
        #     qm = self.transform_posterior(feature, enc_feature, lmb_embedding)   # 后验均值
        #     indexes = self.discrete_gaussian.build_indexes(pv)                   # 离散高斯索引表
        #     strings = self.discrete_gaussian.compress(qm, indexes, means=pm)     # 核心压缩
        #     z = self.discrete_gaussian.quantize(qm, mode='dequantize', means=pm) # 量化后的z_post
        #     additional['strings'] = strings
        elif mode == 'compress':  # encode z into bits
            qm = self.transform_posterior(feature, enc_feature, lmb_embedding)
            qm_context = qm
            indexes = self.discrete_gaussian.build_indexes(pv)
            apply_modify = self._should_modify_for_compress(
                latent_idx=latent_idx,
                total_latents=total_latents,
                modify_flag=modify_flag,
                tail_modify_layers=tail_modify_layers,
                modify_indices=modify_indices,
            )
            layer_tag = '?' if latent_idx is None else int(latent_idx)
            if enable_log:
                print(
                    f'[compress][latent {layer_tag}] '
                    f'qm_shape={tuple(qm.shape)}, pm_shape={tuple(pm.shape)}, '
                    f'modify={apply_modify}, flag={modify_flag}, strategy={modify_strategy}'
                )
            if apply_modify and (modify_strategy == 'reversible_threshold'):
                res = qm - pm
                symbol = torch.round(res)
                symbol_best, sideinfo_string, layer_stats = self._apply_reversible_threshold_modify(
                    symbol=symbol,
                    pm=pm,
                    pv=pv,
                    target_ratio=modify_target_ratio,
                    min_symbol=modify_min_symbol,
                    latent_idx=latent_idx,
                    enable_log=enable_log,
                )
                qm = symbol_best + pm
                qm_context = self.discrete_gaussian.quantize(qm_context, mode='dequantize', means=pm)
                additional['compress_layer_stats'] = layer_stats
                additional['sideinfo_string'] = sideinfo_string
                if enable_log:
                    print(
                        f'[compress][latent {layer_tag}] '
                        f'shift_count={layer_stats["shift_count"]}/{layer_stats["total_count"]} '
                        f'({layer_stats["shift_ratio"]:.4%}), '
                        f'avg_abs_shift={layer_stats["avg_abs_shift"]:.6f}, '
                        f'threshold={layer_stats["threshold"]}, '
                        f'sideinfo_bytes={layer_stats["sideinfo_bytes"]}'
                    )
            elif apply_modify and (modify_strategy == 'external_topk'):
                res = qm - pm
                symbol = torch.round(res)
                symbol_best, sideinfo_string, layer_stats = self._apply_external_topk_modify(
                    symbol=symbol,
                    target_ratio=modify_target_ratio,
                    min_symbol=modify_min_symbol,
                    latent_idx=latent_idx,
                    enable_log=enable_log,
                )
                qm = symbol_best + pm
                qm_context = self.discrete_gaussian.quantize(qm_context, mode='dequantize', means=pm)
                additional['compress_layer_stats'] = layer_stats
                additional['sideinfo_string'] = sideinfo_string
                if enable_log:
                    print(
                        f'[compress][latent {layer_tag}] '
                        f'shift_count={layer_stats["shift_count"]}/{layer_stats["total_count"]} '
                        f'({layer_stats["shift_ratio"]:.4%}), '
                        f'avg_abs_shift={layer_stats["avg_abs_shift"]:.6f}, '
                        f'eligible_count={layer_stats["eligible_count"]}, '
                        f'unit_shift_count={layer_stats["unit_shift_count"]}, '
                        f'sideinfo_bytes={layer_stats["sideinfo_bytes"]}'
                    )
            elif apply_modify and (modify_strategy == 'external_rd'):
                res = qm - pm
                symbol = torch.round(res)
                symbol_best, sideinfo_string, layer_stats = self._apply_external_rd_modify(
                    symbol=symbol,
                    pv=pv,
                    target_ratio=modify_target_ratio,
                    min_symbol=modify_min_symbol,
                    rd_lambda=rd_lambda,
                    latent_idx=latent_idx,
                    enable_log=enable_log,
                )
                qm = symbol_best + pm
                qm_context = self.discrete_gaussian.quantize(qm_context, mode='dequantize', means=pm)
                additional['compress_layer_stats'] = layer_stats
                additional['sideinfo_string'] = sideinfo_string
                if enable_log:
                    print(
                        f'[compress][latent {layer_tag}] '
                        f'shift_count={layer_stats["shift_count"]}/{layer_stats["total_count"]} '
                        f'({layer_stats["shift_ratio"]:.4%}), '
                        f'avg_abs_shift={layer_stats["avg_abs_shift"]:.6f}, '
                        f'eligible_count={layer_stats["eligible_count"]}, '
                        f'natural_positive_count={layer_stats["natural_positive_count"]}, '
                        f'sideinfo_bytes={layer_stats["sideinfo_bytes"]}'
                    )
            elif apply_modify:
                # ===== RD 优化（关键）=====
                res = qm - pm
                symbol = torch.round(res)

                # 方向（往0）
                sign = torch.sign(symbol)
                sign[sign == 0] = 1

                symbol_shift = symbol - sign  # 往0移动一步

                # ===== entropy cost =====
                def entropy_cost(s):
                    return (s ** 2) / (2 * pv + 1e-9)

                c_keep = entropy_cost(symbol)
                c_shift = entropy_cost(symbol_shift)

                # ===== distortion =====
                d_shift = (symbol_shift - symbol) ** 2

                # ===== λ（你可以调这个）=====
                lambda_rd = 0.02  # 🔥 推荐从 0.005 ~ 0.05 调
                # lambda_rd = 0.01 + 0.05 * (pv / pv.mean())
                lambda_rd = float(rd_lambda)
                score = (c_keep - c_shift) - lambda_rd * d_shift

                use_shift = score > 0

                symbol_best = symbol.clone()
                symbol_best[use_shift] = symbol_shift[use_shift]

                # ===== 写回 qm（关键！！！）=====
                qm = symbol_best + pm
                shift_count = int(use_shift.sum().item())
                total_count = use_shift.numel()
                shift_ratio = shift_count / total_count if total_count else 0.0
                avg_abs_shift = (symbol_best - symbol).abs().float().mean().item()
                additional['compress_layer_stats'] = {
                    'latent_idx': latent_idx,
                    'modified': True,
                    'shift_count': shift_count,
                    'total_count': total_count,
                    'shift_ratio': shift_ratio,
                    'avg_abs_shift': avg_abs_shift,
                    'lambda_rd': float(lambda_rd),
                    'strategy': 'rd_score',
                    'threshold': 0,
                    'boundary_mask_bits': 0,
                    'sideinfo_bytes': 0,
                }
                additional['sideinfo_string'] = b''
                if enable_log:
                    print(
                        f'[compress][latent {layer_tag}] '
                        f'shift_count={shift_count}/{total_count} ({shift_ratio:.4%}), '
                        f'avg_abs_shift={avg_abs_shift:.6f}, lambda_rd={lambda_rd:.6f}, '
                        f'cost_keep_mean={c_keep.mean().item():.6f}, '
                        f'cost_shift_mean={c_shift.mean().item():.6f}'
                    )

            # ===== 编码 =====
            else:
                additional['compress_layer_stats'] = {
                    'latent_idx': latent_idx,
                    'modified': False,
                    'shift_count': 0,
                    'total_count': 0,
                    'shift_ratio': 0.0,
                    'avg_abs_shift': 0.0,
                    'lambda_rd': float(rd_lambda),
                    'strategy': modify_strategy,
                    'threshold': 0,
                    'boundary_mask_bits': 0,
                    'sideinfo_bytes': 0,
                }
                additional['sideinfo_string'] = b''
                if enable_log:
                    print(f'[compress][latent {layer_tag}] skip latent modification.')

            strings = self.discrete_gaussian.compress(qm, indexes, means=pm)
            if apply_modify and (modify_strategy in ('reversible_threshold', 'external_topk', 'external_rd')):
                z = qm_context
            else:
                z = self.discrete_gaussian.quantize(qm, mode='dequantize', means=pm)

            additional['strings'] = strings
        elif mode == 'decompress': # decode z from bits
            assert strings is not None
            indexes = self.discrete_gaussian.build_indexes(pv)
            z = self.discrete_gaussian.decompress(strings, indexes, means=pm)
            if sideinfo is not None and len(sideinfo) > 0:
                if modify_strategy in ('external_rd', 'global_target'):
                    z_restored, restore_stats = self._restore_external_rd_symbol(
                        z=z,
                        pm=pm,
                        sideinfo=sideinfo,
                        latent_idx=latent_idx,
                        enable_log=enable_log,
                    )
                elif modify_strategy == 'external_topk':
                    z_restored, restore_stats = self._restore_external_topk_symbol(
                        z=z,
                        pm=pm,
                        sideinfo=sideinfo,
                        latent_idx=latent_idx,
                        enable_log=enable_log,
                    )
                else:
                    z_restored, restore_stats = self._restore_reversible_symbol(
                        z=z,
                        pm=pm,
                        sideinfo=sideinfo,
                        latent_idx=latent_idx,
                        enable_log=enable_log,
                    )
                additional['restore_stats'] = restore_stats
                additional['z_restored'] = z_restored.detach()
                if not defer_restore:
                    z = z_restored
        else:
            raise ValueError(f'Unknown mode={mode}')

        feature = self.fuse_feature_and_z(feature, z)
        feature = self.resnet_end(feature, lmb_embedding)
        if get_latent:
            additional['z'] = z.detach()
        return feature, additional

    def update(self):
        self.discrete_gaussian.update()


class VRLVBlockSmall(VRLVBlockBase):
    default_embedding_dim = 256
    def __init__(self, width, zdim, enc_key, enc_width, embed_dim=None, **kwargs):
        super(VRLVBlockBase, self).__init__()
        self.in_channels  = width
        self.out_channels = width
        self.enc_key = enc_key

        block = common.ConvNeXtBlockAdaLN
        enc_width = enc_width or width
        concat_ch = (width * 2) if (enc_width is None) else (width + enc_width)
        self.resnet_front = block(width, embed_dim, **kwargs)
        self.resnet_end   = block(width, embed_dim, **kwargs)
        self.posterior2   = block(width, embed_dim, **kwargs)
        self.post_merge = common.conv_k1s1(concat_ch, width)
        self.posterior  = common.conv_k3s1(width, zdim)
        self.z_proj     = common.conv_k1s1(zdim, width)
        self.prior      = common.conv_k1s1(width, zdim*2)

        self.discrete_gaussian = entropy_coding.DiscretizedGaussian()
        self.is_latent_block = True

    def transform_posterior(self, feature, enc_feature, lmb_embedding):
        """ posterior q(z_i | z_<i, x)

        Args:
            feature     (torch.Tensor): feature map
            enc_feature (torch.Tensor): feature map
        """
        assert feature.shape[2:4] == enc_feature.shape[2:4]
        merged = torch.cat([feature, enc_feature], dim=1)
        merged = self.post_merge(merged)
        merged = self.posterior2(merged, lmb_embedding)
        qm = self.posterior(merged)
        return qm


def mse_loss(fake, real):
    assert fake.shape == real.shape
    return tnf.mse_loss(fake, real, reduction='none').mean(dim=(1,2,3))


class VariableRateLossyVAE(nn.Module):
    log2_e = math.log2(math.e)
    MAX_LMB = 8192

    def __init__(self, config: dict):
        super().__init__()
        # feature extractor (bottom-up path)
        self.encoder = common.FeatureExtractorWithEmbedding(config.pop('enc_blocks'))
        # latent variable blocks (top-down path)
        self.dec_blocks = nn.ModuleList(config.pop('dec_blocks'))
        width = self.dec_blocks[0].in_channels
        self.bias = nn.Parameter(torch.zeros(1, width, 1, 1))

        self.num_latents = len([b for b in self.dec_blocks if getattr(b, 'is_latent_block', False)])
        # loss function, for computing reconstruction loss
        self.distortion_name = 'mse'
        self.distortion_func = mse_loss

        self._setup_lmb_embedding(config)

        self.im_shift = float(config['im_shift'])
        self.im_scale = float(config['im_scale'])
        self.max_stride = config['max_stride']

        self.register_buffer('_dummy', torch.zeros(1), persistent=False)
        self._dummy: torch.Tensor

        self.compressing = False
        # self._stats_log = dict()
        self._logging_images = config.get('log_images', [])
        self._flops_mode = False
        self.compress_latent_modify_flag = int(config.get('compress_latent_modify_flag', 2))
        self.compress_latent_modify_tail_layers = int(config.get('compress_latent_modify_tail_layers', 2))
        self.compress_latent_modify_lambda_rd = float(config.get('compress_latent_modify_lambda_rd', 0.02))
        self.compress_latent_modify_log = bool(config.get('compress_latent_modify_log', True))
        self.compress_latent_modify_strategy = str(config.get('compress_latent_modify_strategy', 'reversible_threshold'))
        self.compress_latent_modify_target_ratio = float(config.get('compress_latent_modify_target_ratio', 0.0))
        self.compress_latent_modify_min_symbol = int(config.get('compress_latent_modify_min_symbol', 2))
        self.compress_latent_sideinfo_external = bool(config.get('compress_latent_sideinfo_external', True))
        self.compress_latent_global_alpha = float(config.get('compress_latent_global_alpha', 1.0))
        self.compress_latent_global_beta = float(config.get('compress_latent_global_beta', 0.0))
        self.compress_latent_global_gamma = float(config.get('compress_latent_global_gamma', 0.0))
        self.compress_latent_global_min_gain_bits = float(config.get('compress_latent_global_min_gain_bits', 1e-6))
        self.compress_latent_global_score_mode = str(config.get('compress_latent_global_score_mode', 'efficiency'))
        self.compress_latent_spatial_alpha = float(config.get('compress_latent_spatial_alpha', 0.02))
        self.compress_latent_spatial_eps = float(config.get('compress_latent_spatial_eps', 1e-6))
        self.compress_latent_spatial_min_scale = float(config.get('compress_latent_spatial_min_scale', 0.90))
        self.compress_latent_spatial_topk_ratio = float(config.get('compress_latent_spatial_topk_ratio', 1.0))
        cfg_indices = config.get('compress_latent_modify_indices', None)
        self.compress_latent_modify_indices = None if cfg_indices is None else list(cfg_indices)

    def _setup_lmb_embedding(self, config):
        _low, _high = config['lmb_range']
        self.lmb_range = (float(_low), float(_high))
        self.default_lmb = self.lmb_range[1]
        self.lmb_embed_dim = config['lmb_embed_dim']
        self.lmb_embedding = nn.Sequential(
            nn.Linear(self.lmb_embed_dim[0], self.lmb_embed_dim[1]),
            nn.GELU(),
            nn.Linear(self.lmb_embed_dim[1], self.lmb_embed_dim[1]),
        )
        self._sin_period = config['sin_period']

    def preprocess_input(self, im: torch.Tensor):
        """ Shift and scale the input image

        Args:
            im (torch.Tensor): a batch of images, values should be between (0, 1)
        """
        assert (im.shape[2] % self.max_stride == 0) and (im.shape[3] % self.max_stride == 0)
        assert (im.dim() == 4) and (0 <= im.min() <= im.max() <= 1) and not im.requires_grad
        x = im.clone().add_(self.im_shift).mul_(self.im_scale)
        return x

    def process_output(self, x: torch.Tensor):
        """ scale the decoder output from range (-1, 1) to (0, 1)

        Args:
            x (torch.Tensor): network decoder output, values should be between (-1, 1)
        """
        assert not x.requires_grad
        im_hat = x.clone().clamp_(min=-1.0, max=1.0).mul_(0.5).add_(0.5)
        return im_hat

    def preprocess_target(self, im: torch.Tensor):
        """ Shift and scale the image to make it reconstruction target

        Args:
            im (torch.Tensor): a batch of images, values should be between (0, 1)
        """
        assert (im.dim() == 4) and (0 <= im.min() <= im.max() <= 1) and not im.requires_grad
        x = im.clone().add_(-0.5).mul_(2.0)
        return x

    @torch.no_grad()
    def _forward_flops(self, im, lmb):
        im = im.uniform_(0, 1)
        if self._flops_mode == 'compress':
            compressed_obj = self.compress(im)
        elif self._flops_mode == 'decompress':
            n, h, w = im.shape[0], im.shape[2]//self.max_stride, im.shape[3]//self.max_stride
            samples = self.unconditional_sample(bhw_repeat=(n,h,w))
        elif self._flops_mode == 'end-to-end':
            x_hat, stats_all = self.forward_end2end(im, lmb=lmb)
        else:
            raise ValueError(f'Unknown self._flops_mode: {self._flops_mode}')
        return

    def sample_lmb(self, n):
        low, high = self.lmb_range # original lmb space, 16 to 1024
        p = 3.0
        low, high = math.pow(low, 1/p), math.pow(high, 1/p) # transformed space
        transformed_lmb = low + (high-low) * torch.rand(n, device=self._dummy.device)
        lmb = torch.pow(transformed_lmb, exponent=p)
        return lmb

    def expand_to_tensor(self, input_, n):
        assert isinstance(input_, (torch.Tensor, float, int)), f'{type(input_)=}'
        if isinstance(input_, torch.Tensor) and (input_.numel() == 1):
            input_ = input_.item()
        if isinstance(input_, (float, int)):
            input_ = torch.full(size=(n,), fill_value=float(input_), device=self._dummy.device)
        assert input_.shape == (n,), f'{input_=}, {input_.shape=}'
        return input_

    def _lmb_scaling(self, lmb: torch.Tensor):
        # p = 3.0
        # lmb_input = torch.pow(lmb / self.MAX_LMB, 1/p) * self._sin_period
        lmb_input = torch.log(lmb) * self._sin_period / math.log(self.MAX_LMB)
        return lmb_input

    def _get_lmb_embedding(self, lmb, n):
        lmb = self.expand_to_tensor(lmb, n=n)
        scaled = self._lmb_scaling(lmb)
        embedding = common.sinusoidal_embedding(scaled, dim=self.lmb_embed_dim[0],
                                                max_period=self._sin_period)
        embedding = self.lmb_embedding(embedding)
        return embedding

    def get_bias(self, bhw_repeat=(1,1,1)):
        nB, nH, nW = bhw_repeat
        feature = self.bias.expand(nB, -1, nH, nW)
        return feature

    def _get_tail_modify_indices(self):
        tail_layers = max(int(self.compress_latent_modify_tail_layers), 0)
        start_idx = max(self.num_latents - tail_layers, 0)
        return tuple(range(start_idx, self.num_latents))

    @staticmethod
    def _normalize_modify_indices(indices, total_latents):
        if indices is None:
            return tuple()
        if isinstance(indices, int):
            indices = [indices]
        norm = sorted({int(idx) for idx in indices})
        for idx in norm:
            if not (0 <= idx < int(total_latents)):
                raise ValueError(f'Invalid latent index {idx}, expected in [0, {int(total_latents)-1}]')
        return tuple(norm)

    def _get_compress_modify_indices(self):
        explicit_indices = getattr(self, 'compress_latent_modify_indices', None)
        if explicit_indices is not None:
            return self._normalize_modify_indices(explicit_indices, self.num_latents)
        if self.compress_latent_modify_flag == 0:
            return tuple()
        if self.compress_latent_modify_flag == 1:
            return tuple(range(self.num_latents))
        if self.compress_latent_modify_flag == 2:
            return self._get_tail_modify_indices()
        raise ValueError(f'Unknown compress_latent_modify_flag={self.compress_latent_modify_flag}')

    @staticmethod
    def _estimate_symbol_log2_prob(symbol, pm, pv):
        x = symbol + pm
        log_prob = gaussian_log_prob_mass(pm, pv, x=x, bin_size=1.0, prob_clamp=1e-9)
        return log_prob / math.log(2.0)

    def _estimate_block_symbol_sensitivity(self, block, symbol):
        # A cheap decoder-entry sensitivity proxy: one unit of z first passes through z_proj.
        # It is used for every candidate so the global pool remains tractable.
        weight = block.z_proj.weight.detach().abs()
        if weight.dim() == 4:
            channel_sensitivity = weight.mean(dim=(0, 2, 3))
        else:
            channel_sensitivity = weight.mean(dim=0)
        if channel_sensitivity.numel() != symbol.shape[1]:
            return torch.zeros_like(symbol, dtype=torch.float32)
        view_shape = (1, symbol.shape[1]) + (1,) * (symbol.dim() - 2)
        return channel_sensitivity.to(device=symbol.device, dtype=torch.float32).view(view_shape).expand_as(symbol)

    def _make_global_target_empty_stats(self, latent_idx, total_count, eligible_count=0):
        return {
            'latent_idx': latent_idx,
            'modified': False,
            'shift_count': 0,
            'total_count': int(total_count),
            'shift_ratio': 0.0,
            'avg_abs_shift': 0.0,
            'lambda_rd': 0.0,
            'strategy': 'global_target',
            'threshold': int(self.compress_latent_modify_min_symbol),
            'boundary_mask_bits': 0,
            'sideinfo_bytes': 0,
            'eligible_count': int(eligible_count),
            'unit_shift_count': 0,
            'natural_positive_count': 0,
            'zero_cross_count': 0,
            'selected_rate_reduction_bits': 0.0,
            'selected_priority_mean': 0.0,
            'selected_delta_mse_mean': 0.0,
            'selected_sensitivity_mean': 0.0,
            'actual_est_reduction_bits': 0.0,
            'rejected_count': 0,
        }

    def _build_global_priority(self, delta_rate, delta_mse, sensitivity):
        if self.compress_latent_global_score_mode == 'random':
            return torch.rand_like(delta_rate.float())
        if self.compress_latent_global_score_mode == 'linear':
            return (
                float(self.compress_latent_global_alpha) * delta_rate.float() +
                float(self.compress_latent_global_beta) * delta_mse.float() +
                float(self.compress_latent_global_gamma) * sensitivity.float()
            )
        if self.compress_latent_global_score_mode == 'efficiency':
            rate_saving = (-delta_rate.float()).clamp_min(0.0)
            distortion_proxy = (
                float(self.compress_latent_global_beta) * delta_mse.float() +
                float(self.compress_latent_global_gamma) * sensitivity.float()
            )
            return distortion_proxy / (rate_saving + 1e-9)
        raise ValueError(f'Unknown compress_latent_global_score_mode={self.compress_latent_global_score_mode}')

    @staticmethod
    def _pack_latent_and_sideinfo_strings(latent_strings, sideinfo_strings):
        latent_payload = coding.pack_byte_strings(latent_strings)
        if any(len(s) > 0 for s in sideinfo_strings):
            sideinfo_payload = coding.pack_byte_strings(sideinfo_strings)
            header = struct.pack('<BI', 255, len(latent_payload))
            return header + latent_payload + sideinfo_payload
        return latent_payload

    @staticmethod
    def _unpack_latent_and_sideinfo_strings(string, num_latents):
        if len(string) > 0 and string[0] == 255:
            header_len = struct.calcsize('<BI')
            _, latent_payload_len = struct.unpack('<BI', string[:header_len])
            latent_payload = string[header_len:header_len+latent_payload_len]
            sideinfo_payload = string[header_len+latent_payload_len:]
            latent_strings = coding.unpack_byte_string(latent_payload)
            sideinfo_strings = coding.unpack_byte_string(sideinfo_payload)
        else:
            latent_strings = coding.unpack_byte_string(string)
            sideinfo_strings = [b''] * len(latent_strings)
        if len(latent_strings) != num_latents:
            raise ValueError(f'Expected {num_latents} latent strings, got {len(latent_strings)}')
        if len(sideinfo_strings) != len(latent_strings):
            raise ValueError(f'Sideinfo count mismatch: {len(sideinfo_strings)} vs {len(latent_strings)}')
        return latent_strings, sideinfo_strings

    @staticmethod
    def _default_mask_output_path(output_path):
        output_path = Path(output_path)
        return output_path.with_suffix(output_path.suffix + '.mask')

    @staticmethod
    def _save_sideinfo_file(mask_output_path, sideinfo_strings):
        mask_output_path = Path(mask_output_path)
        payload = coding.pack_byte_strings(sideinfo_strings)
        with open(mask_output_path, 'wb') as f:
            f.write(payload)
        return mask_output_path

    @staticmethod
    def _load_sideinfo_file(mask_input_path, expected_num_latents):
        mask_input_path = Path(mask_input_path)
        with open(mask_input_path, 'rb') as f:
            payload = f.read()
        sideinfo_strings = coding.unpack_byte_string(payload)
        if len(sideinfo_strings) != expected_num_latents:
            raise ValueError(
                f'Expected {expected_num_latents} sideinfo strings, got {len(sideinfo_strings)}'
            )
        return sideinfo_strings

    def forward_end2end(self, im: torch.Tensor, lmb: torch.Tensor, mode='trainval', get_latent=False):
        x = self.preprocess_input(im)
        # ================ get lambda embedding ================
        emb = self._get_lmb_embedding(lmb, n=im.shape[0])
        # ================ Forward pass ================
        _, enc_features = self.encoder(x, emb)
        nB, _, xH, xW = x.shape
        feature = self.get_bias(bhw_repeat=(nB, xH//self.max_stride, xW//self.max_stride))
        lv_block_results = [] # all latent variable block results
        latent_idx = 0
        modify_indices = self._get_compress_modify_indices() if mode == 'compress' else None
        for i, block in enumerate(self.dec_blocks):
            if getattr(block, 'is_latent_block', False):
                f_enc = enc_features[block.enc_key]
                feature, stats = block(
                    feature,
                    emb,
                    enc_feature=f_enc,
                    mode=mode,
                    get_latent=get_latent,
                    latent_idx=latent_idx,
                    total_latents=self.num_latents,
                    modify_flag=self.compress_latent_modify_flag,
                    tail_modify_layers=self.compress_latent_modify_tail_layers,
                    rd_lambda=self.compress_latent_modify_lambda_rd,
                    modify_strategy=self.compress_latent_modify_strategy,
                    modify_target_ratio=self.compress_latent_modify_target_ratio,
                    modify_min_symbol=self.compress_latent_modify_min_symbol,
                    enable_log=self.compress_latent_modify_log and (mode == 'compress'),
                    modify_indices=modify_indices,
                )
                lv_block_results.append(stats)
                latent_idx += 1
            elif getattr(block, 'requires_embedding', False):
                feature = block(feature, emb)
            elif isinstance(block, common.CompresionStopFlag) and (mode == 'compress'):
                # no need to execute remaining blocks when compressing
                return lv_block_results
            else:
                feature = block(feature)
        return feature, lv_block_results

    @torch.no_grad()
    def _forward_end2end_compress_global_target(self, im: torch.Tensor, lmb: torch.Tensor):
        x = self.preprocess_input(im)
        emb = self._get_lmb_embedding(lmb, n=im.shape[0])
        _, enc_features = self.encoder(x, emb)
        nB, _, xH, xW = x.shape
        feature = self.get_bias(bhw_repeat=(nB, xH//self.max_stride, xW//self.max_stride))

        latent_records = []
        candidate_chunks = []
        latent_idx = 0
        min_symbol = max(int(self.compress_latent_modify_min_symbol), 1)
        target_indices = set(self._get_compress_modify_indices())
        total_original_bits = 0.0

        for block in self.dec_blocks:
            if getattr(block, 'is_latent_block', False):
                f_enc = enc_features[block.enc_key]
                feature_prior, pm, pv = block.transform_prior(feature, emb)
                qm = block.transform_posterior(feature_prior, f_enc, emb)
                indexes = block.discrete_gaussian.build_indexes(pv)
                symbol = torch.round(qm - pm)
                z_context = block.discrete_gaussian.quantize(qm, mode='dequantize', means=pm)

                log2_old = self._estimate_symbol_log2_prob(symbol, pm, pv)
                total_original_bits += float((-log2_old).sum().item())
                sign = torch.sign(symbol)
                sign[sign == 0] = 1
                symbol_shift = symbol - sign
                log2_new = self._estimate_symbol_log2_prob(symbol_shift, pm, pv)
                delta_rate = -log2_new + log2_old
                reduction_bits = -delta_rate
                delta_mse = (symbol_shift - symbol).float().pow(2) / float(max(1, im.shape[-2] * im.shape[-1]))
                sensitivity = self._estimate_block_symbol_sensitivity(block, symbol)
                priority = self._build_global_priority(delta_rate, delta_mse, sensitivity)

                flat_symbol = symbol.reshape(-1)
                flat_abs = flat_symbol.abs().to(dtype=torch.int64)
                eligible_mask = (flat_abs >= min_symbol) & (reduction_bits.reshape(-1) > 0)
                if latent_idx not in target_indices:
                    eligible_mask = torch.zeros_like(eligible_mask, dtype=torch.bool)
                eligible_idx = torch.nonzero(eligible_mask, as_tuple=False).reshape(-1)
                if eligible_idx.numel() > 0:
                    candidate_chunks.append({
                        'latent_idx': int(latent_idx),
                        'flat_idx': eligible_idx.detach().cpu(),
                        'old_symbol': flat_symbol[eligible_idx].detach().cpu().to(dtype=torch.int32),
                        'new_symbol': symbol_shift.reshape(-1)[eligible_idx].detach().cpu().to(dtype=torch.int32),
                        'delta_rate': delta_rate.reshape(-1)[eligible_idx].detach().cpu().float(),
                        'delta_mse': delta_mse.reshape(-1)[eligible_idx].detach().cpu().float(),
                        'sensitivity': sensitivity.reshape(-1)[eligible_idx].detach().cpu().float(),
                        'priority': priority.reshape(-1)[eligible_idx].detach().cpu().float(),
                    })

                latent_records.append({
                    'block': block,
                    'pm': pm,
                    'pv': pv,
                    'indexes': indexes,
                    'symbol': symbol,
                    'z_context': z_context,
                    'feature_prior': feature_prior,
                    'total_count': int(symbol.numel()),
                    'eligible_count': int(eligible_idx.numel()),
                })

                feature = block.fuse_feature_and_z(feature_prior, z_context)
                feature = block.resnet_end(feature, emb)
                latent_idx += 1
            elif getattr(block, 'requires_embedding', False):
                feature = block(feature, emb)
            elif isinstance(block, common.CompresionStopFlag):
                break
            else:
                feature = block(feature)

        target_ratio = max(float(self.compress_latent_modify_target_ratio), 0.0)
        target_bits = total_original_bits * (1.0 - target_ratio)
        current_bits = total_original_bits
        selected_by_layer = [torch.zeros(rec['total_count'], dtype=torch.bool) for rec in latent_records]
        selected_stats = defaultdict(lambda: {
            'rate_reduction_bits': 0.0,
            'priority_sum': 0.0,
            'delta_mse_sum': 0.0,
            'sensitivity_sum': 0.0,
            'count': 0,
        })
        candidate_count = sum(int(chunk['flat_idx'].numel()) for chunk in candidate_chunks)
        achieved_reduction_bits = 0.0
        self._last_global_candidate_list = candidate_chunks

        if target_ratio > 0 and candidate_count > 0:
            priorities = torch.cat([chunk['priority'] for chunk in candidate_chunks])
            order = torch.argsort(priorities, descending=False)
            layer_ids = torch.cat([
                torch.full((chunk['flat_idx'].numel(),), int(chunk['latent_idx']), dtype=torch.long)
                for chunk in candidate_chunks
            ])
            flat_ids = torch.cat([chunk['flat_idx'].to(dtype=torch.long) for chunk in candidate_chunks])
            delta_rates = torch.cat([chunk['delta_rate'] for chunk in candidate_chunks])
            delta_mses = torch.cat([chunk['delta_mse'] for chunk in candidate_chunks])
            sensitivities = torch.cat([chunk['sensitivity'] for chunk in candidate_chunks])
            ordered_priority = priorities[order]
            ordered_layer = layer_ids[order]
            ordered_flat = flat_ids[order]
            ordered_delta_rate = delta_rates[order]
            ordered_delta_mse = delta_mses[order]
            ordered_sensitivity = sensitivities[order]

            for pos in range(order.numel()):
                delta_rate_value = float(ordered_delta_rate[pos].item())
                reduction = -delta_rate_value
                if reduction <= 0:
                    continue
                layer_i = int(ordered_layer[pos].item())
                flat_i = int(ordered_flat[pos].item())
                selected_by_layer[layer_i][flat_i] = True
                current_bits += delta_rate_value
                achieved_reduction_bits += reduction
                layer_stat = selected_stats[layer_i]
                layer_stat['rate_reduction_bits'] += reduction
                layer_stat['priority_sum'] += float(ordered_priority[pos].item())
                layer_stat['delta_mse_sum'] += float(ordered_delta_mse[pos].item())
                layer_stat['sensitivity_sum'] += float(ordered_sensitivity[pos].item())
                layer_stat['count'] += 1
                if current_bits <= target_bits:
                    break

        if self.compress_latent_modify_log:
            print(
                f'[compress][global_target] candidate_count={candidate_count}, '
                f'original_est_bits={total_original_bits:.2f}, '
                f'target_bits={target_bits:.2f}, '
                f'current_bits={current_bits:.2f}, '
                f'achieved_reduction_bits={achieved_reduction_bits:.2f}, '
                f'achieved_ratio={(achieved_reduction_bits / total_original_bits if total_original_bits > 0 else 0.0):.4%}, '
                f'alpha={self.compress_latent_global_alpha:.4f}, '
                f'beta={self.compress_latent_global_beta:.4f}, '
                f'gamma={self.compress_latent_global_gamma:.4f}, '
                f'score_mode={self.compress_latent_global_score_mode}, '
                f'sensitivity=decoder_entry_proxy'
            )

        x = self.preprocess_input(im)
        emb = self._get_lmb_embedding(lmb, n=im.shape[0])
        _, enc_features = self.encoder(x, emb)
        nB, _, xH, xW = x.shape
        feature = self.get_bias(bhw_repeat=(nB, xH//self.max_stride, xW//self.max_stride))
        lv_block_results = []
        latent_idx = 0
        for block in self.dec_blocks:
            if getattr(block, 'is_latent_block', False):
                f_enc = enc_features[block.enc_key]
                feature_prior, pm, pv = block.transform_prior(feature, emb)
                qm = block.transform_posterior(feature_prior, f_enc, emb)
                indexes = block.discrete_gaussian.build_indexes(pv)
                symbol = torch.round(qm - pm)
                modify_mask_flat = selected_by_layer[latent_idx].to(device=symbol.device)
                sign = torch.sign(symbol)
                sign[sign == 0] = 1
                symbol_shift = symbol - sign
                log2_old_pass = self._estimate_symbol_log2_prob(symbol, pm, pv)
                log2_new_pass = self._estimate_symbol_log2_prob(symbol_shift, pm, pv)
                actual_delta_rate = -log2_new_pass + log2_old_pass
                valid_rewrite = (
                    modify_mask_flat.reshape_as(symbol) &
                    (symbol.abs() >= min_symbol) &
                    (actual_delta_rate < -float(self.compress_latent_global_min_gain_bits))
                )
                modify_mask = valid_rewrite
                symbol_best = symbol.clone()
                symbol_best[modify_mask] = symbol_shift[modify_mask]
                qm_mod = symbol_best + pm
                strings = block.discrete_gaussian.compress(qm_mod, indexes, means=pm)
                z = block.discrete_gaussian.quantize(qm_mod, mode='dequantize', means=pm)

                selected_count = int(modify_mask_flat.sum().item())
                actual_count = int(modify_mask.sum().item())
                rejected_count = selected_count - actual_count
                layer_sel = selected_stats[latent_idx]
                actual_est_reduction_bits = float((-actual_delta_rate[modify_mask]).sum().item()) if actual_count else 0.0
                zero_cross_count = int((symbol.reshape(-1).abs()[modify_mask.reshape(-1)] == 1).sum().item()) if actual_count else 0
                avg_abs_shift = (symbol_best - symbol).abs().float().mean().item()
                rec = latent_records[latent_idx]
                stats = self._make_global_target_empty_stats(
                    latent_idx=latent_idx,
                    total_count=rec['total_count'],
                    eligible_count=rec['eligible_count'],
                )
                if actual_count > 0:
                    stats.update({
                        'modified': True,
                        'shift_count': actual_count,
                        'shift_ratio': actual_count / float(max(1, rec['total_count'])),
                        'avg_abs_shift': avg_abs_shift,
                        'boundary_mask_bits': 0,
                        'sideinfo_bytes': 0,
                        'unit_shift_count': actual_count,
                        'natural_positive_count': rec['eligible_count'],
                        'zero_cross_count': zero_cross_count,
                        'selected_rate_reduction_bits': layer_sel['rate_reduction_bits'],
                        'selected_priority_mean': layer_sel['priority_sum'] / max(1, layer_sel['count']),
                        'selected_delta_mse_mean': layer_sel['delta_mse_sum'] / max(1, layer_sel['count']),
                        'selected_sensitivity_mean': layer_sel['sensitivity_sum'] / max(1, layer_sel['count']),
                        'actual_est_reduction_bits': actual_est_reduction_bits,
                        'rejected_count': rejected_count,
                    })
                else:
                    stats['rejected_count'] = rejected_count
                if self.compress_latent_modify_log:
                    print(
                        f'[compress][latent {latent_idx}][global_target] '
                        f'eligible={rec["eligible_count"]}, selected={selected_count}, '
                        f'actual={actual_count}, rejected={rejected_count}, '
                        f'reduction_bits={stats["selected_rate_reduction_bits"]:.2f}, '
                        f'actual_est_reduction_bits={stats["actual_est_reduction_bits"]:.2f}, '
                        f'priority_mean={stats["selected_priority_mean"]:.6f}, '
                        f'delta_mse_mean={stats["selected_delta_mse_mean"]:.8f}, '
                        f'sensitivity_mean={stats["selected_sensitivity_mean"]:.8f}, '
                        f'zero_cross_count={zero_cross_count}, sideinfo_bytes=0'
                    )
                lv_block_results.append({
                    'strings': strings,
                    'sideinfo_string': b'',
                    'compress_layer_stats': stats,
                })
                feature = block.fuse_feature_and_z(feature_prior, z)
                feature = block.resnet_end(feature, emb)
                latent_idx += 1
            elif getattr(block, 'requires_embedding', False):
                feature = block(feature, emb)
            elif isinstance(block, common.CompresionStopFlag):
                break
            else:
                feature = block(feature)

        return lv_block_results

    @torch.no_grad()
    def _forward_end2end_compress_spatial_modulation(self, im: torch.Tensor, lmb: torch.Tensor):
        x = self.preprocess_input(im)
        emb = self._get_lmb_embedding(lmb, n=im.shape[0])
        _, enc_features = self.encoder(x, emb)
        nB, _, xH, xW = x.shape
        feature = self.get_bias(bhw_repeat=(nB, xH//self.max_stride, xW//self.max_stride))
        target_indices = set(self._get_compress_modify_indices())
        alpha = max(float(self.compress_latent_spatial_alpha), 0.0)
        eps = max(float(self.compress_latent_spatial_eps), 1e-12)
        min_scale = min(max(float(self.compress_latent_spatial_min_scale), 0.0), 1.0)
        topk_ratio = min(max(float(self.compress_latent_spatial_topk_ratio), 0.0), 1.0)

        lv_block_results = []
        latent_idx = 0
        for block in self.dec_blocks:
            if getattr(block, 'is_latent_block', False):
                f_enc = enc_features[block.enc_key]
                feature_prior, pm, pv = block.transform_prior(feature, emb)
                qm = block.transform_posterior(feature_prior, f_enc, emb)
                indexes = block.discrete_gaussian.build_indexes(pv)
                symbol = torch.round(qm - pm)

                log2_prob = self._estimate_symbol_log2_prob(symbol, pm, pv)
                rate_map = (-log2_prob).sum(dim=1, keepdim=True)
                channel_sensitivity = self._estimate_block_symbol_sensitivity(block, symbol)
                sensitivity_map = (symbol.float().abs() * channel_sensitivity).mean(dim=1, keepdim=True)
                priority = rate_map / (sensitivity_map + eps)
                abs_sum_map = symbol.float().abs().sum(dim=1, keepdim=True)
                flat_priority = priority.reshape(-1)
                flat_active = (abs_sum_map.reshape(-1) > 0)
                if int(flat_active.sum().item()) > 1:
                    active_priority = flat_priority[flat_active]
                    p_min = active_priority.min()
                    p_max = active_priority.max()
                    priority_norm = ((priority - p_min) / (p_max - p_min + eps)).clamp_(0.0, 1.0)
                    priority_norm = torch.where(abs_sum_map > 0, priority_norm, torch.zeros_like(priority_norm))
                else:
                    priority_norm = torch.zeros_like(priority)

                if topk_ratio < 1.0:
                    keep_count = int(round(flat_priority.numel() * topk_ratio))
                    keep_count = max(1, min(keep_count, flat_priority.numel()))
                    threshold = torch.topk(flat_priority, k=keep_count, largest=True).values[-1]
                    priority_norm = torch.where(priority >= threshold, priority_norm, torch.zeros_like(priority_norm))

                if latent_idx not in target_indices:
                    mod_map = torch.ones_like(priority_norm)
                else:
                    mod_map = (1.0 - alpha * priority_norm).clamp_(min=min_scale, max=1.0)

                fractional_budget = abs_sum_map * (1.0 - mod_map)
                symbol_mod = symbol.clone()
                total_budget = int(round(float(fractional_budget.sum().item())))
                if latent_idx in target_indices and total_budget > 0:
                    flat_symbol = symbol.reshape(symbol.shape[1], -1)
                    flat_mod = symbol_mod.reshape(symbol.shape[1], -1)
                    flat_budget_score = (fractional_budget * priority_norm).reshape(-1)
                    flat_priority_norm = priority_norm.reshape(-1)
                    valid_pos = torch.nonzero(flat_budget_score > 0, as_tuple=False).reshape(-1)
                    if valid_pos.numel() > 0:
                        total_budget = min(total_budget, int(valid_pos.numel()))
                        chosen_pos = valid_pos[torch.topk(flat_budget_score[valid_pos], k=total_budget, largest=True).indices]
                    else:
                        chosen_pos = torch.empty((0,), device=symbol.device, dtype=torch.long)
                    for pos in chosen_pos.tolist():
                        if float(flat_priority_norm[pos].item()) <= 0.0:
                            continue
                        abs_values = flat_symbol[:, pos].abs()
                        nonzero = torch.nonzero(abs_values > 0, as_tuple=False).reshape(-1)
                        if nonzero.numel() == 0:
                            continue
                        selected_channels = nonzero[torch.topk(abs_values[nonzero], k=1, largest=True).indices]
                        selected = flat_mod[selected_channels, pos]
                        flat_mod[selected_channels, pos] = selected - torch.sign(selected)
                qm_mod = symbol_mod + pm
                log2_new = self._estimate_symbol_log2_prob(symbol_mod, pm, pv)
                est_delta_bits = float(((-log2_new) - (-log2_prob)).sum().item())
                changed_mask = symbol_mod != symbol
                changed_count = int(changed_mask.sum().item())
                total_count = int(symbol.numel())
                strings = block.discrete_gaussian.compress(qm_mod, indexes, means=pm)
                z = block.discrete_gaussian.quantize(qm_mod, mode='dequantize', means=pm)

                stats = {
                    'latent_idx': latent_idx,
                    'modified': changed_count > 0,
                    'shift_count': changed_count,
                    'total_count': total_count,
                    'shift_ratio': changed_count / float(max(1, total_count)),
                    'avg_abs_shift': (symbol_mod - symbol).abs().float().mean().item(),
                    'lambda_rd': 0.0,
                    'strategy': 'spatial_modulation',
                    'threshold': 0,
                    'boundary_mask_bits': 0,
                    'sideinfo_bytes': 0,
                    'eligible_count': total_count if latent_idx in target_indices else 0,
                    'unit_shift_count': int((symbol_mod - symbol).abs().sum().item()),
                    'rate_map_mean': float(rate_map.mean().item()),
                    'rate_map_max': float(rate_map.max().item()),
                    'sensitivity_map_mean': float(sensitivity_map.mean().item()),
                    'sensitivity_map_max': float(sensitivity_map.max().item()),
                    'priority_mean': float(priority.mean().item()),
                    'priority_max': float(priority.max().item()),
                    'mod_map_mean': float(mod_map.mean().item()),
                    'mod_map_min': float(mod_map.min().item()),
                    'fractional_budget_sum': float(fractional_budget.sum().item()),
                    'total_budget': int(total_budget),
                    'est_delta_bits': est_delta_bits,
                }
                if self.compress_latent_modify_log:
                    print(
                        f'[compress][latent {latent_idx}][spatial_modulation] '
                        f'changed={changed_count}/{total_count} ({stats["shift_ratio"]:.4%}), '
                        f'est_delta_bits={est_delta_bits:.2f}, '
                        f'rate_mean={stats["rate_map_mean"]:.6f}, '
                        f'sens_mean={stats["sensitivity_map_mean"]:.8f}, '
                        f'priority_mean={stats["priority_mean"]:.6f}, '
                        f'mod_mean={stats["mod_map_mean"]:.6f}, mod_min={stats["mod_map_min"]:.6f}'
                        f', budget={stats["total_budget"]}'
                    )
                lv_block_results.append({
                    'strings': strings,
                    'sideinfo_string': b'',
                    'compress_layer_stats': stats,
                })
                feature = block.fuse_feature_and_z(feature_prior, z)
                feature = block.resnet_end(feature, emb)
                latent_idx += 1
            elif getattr(block, 'requires_embedding', False):
                feature = block(feature, emb)
            elif isinstance(block, common.CompresionStopFlag):
                break
            else:
                feature = block(feature)
        return lv_block_results

    def forward(self, batch, lmb=None, return_rec=False):
        if isinstance(batch, (tuple, list)):
            im, label = batch
        else:
            im = batch
        im = im.to(self._dummy.device)
        nB, imC, imH, imW = im.shape # batch, channel, height, width

        # ================ computing flops ================
        if self._flops_mode:
            lmb = self.sample_lmb(n=im.shape[0])
            return self._forward_flops(im, lmb)

        # ================ Forward pass ================
        if (lmb is None): # training
            lmb = self.sample_lmb(n=im.shape[0])
        assert isinstance(lmb, torch.Tensor) and lmb.shape == (nB,)
        x_hat, stats_all = self.forward_end2end(im, lmb)

        # ================ Compute Loss ================
        # rate
        kl_divergences = [stat['kl'].sum(dim=(1, 2, 3)) for stat in stats_all]
        ndims = float(imC * imH * imW)
        kl = sum(kl_divergences) / ndims # nats per dimension
        # distortion
        x_target = self.preprocess_target(im)
        distortion = self.distortion_func(x_hat, x_target)
        # rate + distortion
        loss = kl + lmb * distortion
        loss = loss.mean(0)

        stats = OrderedDict()
        stats['loss'] = loss

        # ================ Logging ================
        with torch.no_grad():
            # for training print
            stats['bppix'] = kl.mean(0).item() * self.log2_e * imC
            stats[self.distortion_name] = distortion.mean(0).item()
            im_hat = self.process_output(x_hat.detach())
            im_mse = tnf.mse_loss(im_hat, im, reduction='mean')
            psnr = -10 * math.log10(im_mse.item())
            stats['psnr'] = psnr

        if return_rec:
            stats['im_hat'] = im_hat
        return stats

    def conditional_sample(self, lmb, latents, emb=None, bhw_repeat=None, t=1.0):
        """ sampling, conditioned on a list of latents variables

        Args:
            latents (torch.Tensor): latent variables. If None, do unconditional sampling
            bhw_repeat (tuple): the constant bias will be repeated (batch, height, width) times
            t (float): temprature
        """
        if latents[0] is None:
            assert bhw_repeat is not None, f'bhw_repeat should be provided'
            nB, nH, nW = bhw_repeat
        else: # conditional sampling
            assert (len(latents) == self.num_latents)
            nB, _, nH, nW = latents[0].shape
        # initialize lmb and embedding
        lmb = self.expand_to_tensor(lmb, n=nB)
        if emb is None:
            emb = self._get_lmb_embedding(lmb, n=nB)
        feature = self.get_bias(bhw_repeat=(nB, nH, nW))
        idx = 0
        for i, block in enumerate(self.dec_blocks):
            if getattr(block, 'is_latent_block', False):
                feature, _ = block(feature, emb, mode='sampling', latent=latents[idx], t=t)
                idx += 1
            elif getattr(block, 'requires_embedding', False):
                feature = block(feature, emb)
            else:
                feature = block(feature)
        assert idx == len(latents)
        im_samples = self.process_output(feature)
        return im_samples

    def unconditional_sample(self, lmb, bhw_repeat, t=1.0):
        """ unconditionally sample, ie, generate new images

        Args:
            bhw_repeat (tuple): repeat the initial constant feature n,h,w times
            t (float): temprature
        """
        return self.conditional_sample(lmb, [None]*self.num_latents, bhw_repeat=bhw_repeat, t=t)

    @torch.no_grad()
    def study(self, save_dir, **kwargs):
        save_dir = Path(save_dir)
        if not save_dir.is_dir():
            save_dir.mkdir(parents=False)

        lmb = self.expand_to_tensor(self.default_lmb, n=1)
        # unconditional samples
        for k in [1, 2]:
            num = 6
            im_samples = self.unconditional_sample(lmb, bhw_repeat=(num,k,k))
            save_path = save_dir / f'samples_k{k}_hw{im_samples.shape[2]}.png'
            tv.utils.save_image(im_samples, fp=save_path, nrow=math.ceil(num**0.5))
        # reconstructions
        for imname in self._logging_images:
            impath = f'images/{imname}'
            im = tvf.to_tensor(Image.open(impath)).unsqueeze_(0).to(device=self._dummy.device)
            x_hat, _ = self.forward_end2end(im, lmb=lmb)
            im_hat = self.process_output(x_hat)
            tv.utils.save_image(torch.cat([im, im_hat], dim=0), fp=save_dir / imname)

    @torch.no_grad()
    def _self_evaluate(self, img_paths, lmb: float, pbar=False, log_dir=None):
        pbar = tqdm(img_paths) if pbar else img_paths
        all_image_stats = defaultdict(float)
        # self._stats_log = dict()
        if log_dir is not None:
            log_dir = Path(log_dir)
            channel_bpp_stats = defaultdict(AverageMeter)
        for impath in pbar:
            img = Image.open(impath)
            imgh, imgw = img.height, img.width
            # img = coding.crop_divisible_by(img, div=self.max_stride)
            img_padded = coding.pad_divisible_by(img, div=self.max_stride)
            im = tvf.to_tensor(img_padded).unsqueeze_(0).to(device=self._dummy.device)
            x_hat, stats_all = self.forward_end2end(im, lmb=self.expand_to_tensor(lmb,n=1))
            x_hat = x_hat[:, :, :imgh, :imgw]
            # compute bpp
            _, imC, imH, imW = im.shape
            kl = sum([stat['kl'].sum(dim=(1, 2, 3)) for stat in stats_all]).mean(0) / (imC*imgh*imgw)
            bpp_estimated = kl.item() * self.log2_e * imC
            # compute psnr
            im = tvf.to_tensor(img).unsqueeze_(0).to(device=self._dummy.device)
            x_target = self.preprocess_target(im)
            distortion = self.distortion_func(x_hat, x_target).item()
            real = tvf.to_tensor(img)
            fake = self.process_output(x_hat).cpu().squeeze(0)
            mse = tnf.mse_loss(real, fake, reduction='mean').item()
            psnr = float(-10 * math.log10(mse))
            # accumulate results
            all_image_stats['count'] += 1
            all_image_stats['loss'] += float(kl.item() + lmb * distortion)
            all_image_stats['bpp']  += bpp_estimated
            all_image_stats['psnr'] += psnr
            # debugging
            if log_dir is not None:
                _to_bpp = lambda kl: kl.sum(dim=(2,3)).mean(0).cpu() / (imH*imW) * self.log2_e
                channel_bpps = [_to_bpp(stat['kl']) for stat in stats_all]
                for i, ch_bpp in enumerate(channel_bpps):
                    channel_bpp_stats[i].update(ch_bpp)
        # average over all images
        count = all_image_stats.pop('count')
        avg_stats = {k: v/count for k,v in all_image_stats.items()}
        avg_stats['lambda'] = lmb
        if log_dir is not None:
            self._log_channel_stats(channel_bpp_stats, log_dir, lmb)

        return avg_stats

    @staticmethod
    def _log_channel_stats(channel_bpp_stats, log_dir, lmb):
        msg = '=' * 64 + '\n'
        msg += '---- row: latent blocks, colums: channels, avg over images ----\n'
        keys = sorted(channel_bpp_stats.keys())
        for k in keys:
            assert isinstance(channel_bpp_stats[k], AverageMeter)
            msg += ''.join([f'{a:<7.4f} ' for a in channel_bpp_stats[k].avg.tolist()]) + '\n'
        msg += '---- colums: latent blocks, avg over images ----\n'
        block_bpps = [channel_bpp_stats[k].avg.sum().item() for k in keys]
        msg += ''.join([f'{a:<7.4f} ' for a in block_bpps]) + '\n'
        with open(log_dir / f'channel-bppix-lmb{round(lmb)}.txt', mode='a') as f:
            print(msg, file=f)
        with open(log_dir / f'all_lmb_channel_stats.txt', mode='a') as f:
            print(msg, file=f)

    @torch.no_grad()
    def self_evaluate(self, img_dir, lmb_range=None, steps=8, log_dir=None):
        img_paths = list(Path(img_dir).rglob('*.*'))
        start, end = self.lmb_range if (lmb_range is None) else lmb_range
        # uniform in cube root space
        lambdas = torch.linspace(math.log(start), math.log(end), steps=steps).exp()
        pbar = tqdm(lambdas.tolist(), position=0, ascii=True)
        all_lmb_stats = defaultdict(list)
        if log_dir is not None:
            (Path(log_dir) / 'all_lmb_channel_stats.txt').unlink(missing_ok=True)
        for lmb in pbar:
            assert isinstance(lmb, float)
            results = self._self_evaluate(img_paths, lmb, log_dir=log_dir)
            pbar.set_description(f'{lmb=:.3f}, {results=}')
            for k,v in results.items():
                all_lmb_stats[k].append(v)
        return all_lmb_stats

    def compress_mode(self, mode=True):
        if mode:
            for block in self.dec_blocks:
                if hasattr(block, 'update'):
                    block.update()
        self.compressing = mode

    @torch.no_grad()
    def compress(self, im, lmb=None, return_sideinfos=False, embed_sideinfo=True):
        lmb = lmb or self.default_lmb # if no lmb is provided, use the default one
        if self.compress_latent_modify_log:
            lmb_value = float(self.expand_to_tensor(lmb, n=1)[0].item())
            print(
                f'[compress] lmb={lmb_value:.6f}, '
                f'modify_flag={self.compress_latent_modify_flag}, '
                f'tail_modify_layers={self.compress_latent_modify_tail_layers}, '
                f'target_latents={list(self._get_compress_modify_indices())}, '
                f'strategy={self.compress_latent_modify_strategy}, '
                f'target_ratio={self.compress_latent_modify_target_ratio:.4f}, '
                f'min_symbol={self.compress_latent_modify_min_symbol}, '
                f'global_weights=({self.compress_latent_global_alpha:.4f},'
                f'{self.compress_latent_global_beta:.4f},'
                f'{self.compress_latent_global_gamma:.4f}), '
                f'score_mode={self.compress_latent_global_score_mode}, '
                f'min_gain_bits={self.compress_latent_global_min_gain_bits:.6g}, '
                f'spatial_alpha={self.compress_latent_spatial_alpha:.6f}'
            )
            if (self.compress_latent_modify_strategy == 'rd_score') and (self.compress_latent_modify_target_ratio > 0):
                print('[compress] note: target_ratio is ignored when strategy=rd_score.')
        if self.compress_latent_modify_strategy == 'global_target':
            lv_block_results = self._forward_end2end_compress_global_target(
                im,
                lmb=self.expand_to_tensor(lmb, n=im.shape[0]),
            )
        elif self.compress_latent_modify_strategy == 'spatial_modulation':
            lv_block_results = self._forward_end2end_compress_spatial_modulation(
                im,
                lmb=self.expand_to_tensor(lmb, n=im.shape[0]),
            )
        else:
            lv_block_results = self.forward_end2end(im, lmb=lmb, mode='compress')
        assert len(lv_block_results) == self.num_latents
        assert im.shape[0] == 1, f'Right now only support a single image, got {im.shape=}'
        all_lv_strings = [res['strings'][0] for res in lv_block_results]
        all_sideinfo_strings = [res.get('sideinfo_string', b'') for res in lv_block_results]
        if self.compress_latent_modify_log:
            layer_bytes = [len(s) for s in all_lv_strings]
            sideinfo_bytes = [len(s) for s in all_sideinfo_strings]
            modified_layers = [
                stat['latent_idx']
                for stat in (res.get('compress_layer_stats', {}) for res in lv_block_results)
                if stat.get('modified')
            ]
            print(
                f'[compress-summary] layer_bytes={layer_bytes}, '
                f'sideinfo_bytes={sideinfo_bytes}, '
                f'modified_layers={modified_layers}, '
                f'total_latent_bytes={sum(layer_bytes)}, total_sideinfo_bytes={sum(sideinfo_bytes)}'
            )
        if embed_sideinfo:
            string = self._pack_latent_and_sideinfo_strings(all_lv_strings, all_sideinfo_strings)
        else:
            string = coding.pack_byte_strings(all_lv_strings)
        # encode lambda and image shape in the header
        nB, _, imH, imW = im.shape
        header1 = struct.pack('f', lmb)
        header2 = struct.pack('3H', nB, imH//self.max_stride, imW//self.max_stride)
        string = header1 + header2 + string
        if return_sideinfos:
            return string, all_sideinfo_strings
        return string

    @torch.no_grad()
    def decompress(self, string, sideinfo_strings=None):
        # extract lambda
        _len = 4
        lmb, string = struct.unpack('f', string[:_len])[0], string[_len:]
        # extract shape
        _len = 2 * 3
        (nB, nH, nW), string = struct.unpack('3H', string[:_len]), string[_len:]
        if sideinfo_strings is None:
            all_lv_strings, all_sideinfo_strings = self._unpack_latent_and_sideinfo_strings(string, self.num_latents)
        else:
            all_lv_strings = coding.unpack_byte_string(string)
            all_sideinfo_strings = sideinfo_strings
            if len(all_lv_strings) != self.num_latents:
                raise ValueError(f'Expected {self.num_latents} latent strings, got {len(all_lv_strings)}')
            if len(all_sideinfo_strings) != self.num_latents:
                raise ValueError(f'Expected {self.num_latents} sideinfo strings, got {len(all_sideinfo_strings)}')

        lmb = self.expand_to_tensor(lmb, n=nB)
        lmb_embedding = self._get_lmb_embedding(lmb, n=nB)

        feature = self.get_bias(bhw_repeat=(nB, nH, nW))
        str_i = 0
        tail_restore_indices = set()
        tail_restore_checkpoint = None
        tail_restore_records = []

        def replay_restored_tail(feature_in):
            feature_out = feature_in
            for block_, restored_latent in tail_restore_records:
                feature_out, _ = block_(feature_out, lmb_embedding, mode='sampling', latent=restored_latent)
            return feature_out

        for bi, block in enumerate(self.dec_blocks):
            if getattr(block, 'is_latent_block', False):
                strs_batch = [all_lv_strings[str_i],]
                use_deferred_restore = str_i in tail_restore_indices
                if use_deferred_restore and (tail_restore_checkpoint is None):
                    tail_restore_checkpoint = feature.clone()
                feature, stats = block(
                    feature,
                    lmb_embedding,
                    mode='decompress',
                    strings=strs_batch,
                    sideinfo=all_sideinfo_strings[str_i],
                    latent_idx=str_i,
                    enable_log=self.compress_latent_modify_log,
                    modify_strategy=self.compress_latent_modify_strategy,
                    get_latent=use_deferred_restore,
                    defer_restore=use_deferred_restore,
                )
                if use_deferred_restore:
                    tail_restore_records.append((block, stats['z_restored']))
                str_i += 1
            elif getattr(block, 'requires_embedding', False):
                if tail_restore_records:
                    feature = replay_restored_tail(tail_restore_checkpoint)
                    tail_restore_checkpoint = None
                    tail_restore_records = []
                feature = block(feature, lmb_embedding)
            else:
                if tail_restore_records:
                    feature = replay_restored_tail(tail_restore_checkpoint)
                    tail_restore_checkpoint = None
                    tail_restore_records = []
                feature = block(feature)
        if tail_restore_records:
            feature = replay_restored_tail(tail_restore_checkpoint)
        assert str_i == len(all_lv_strings), f'str_i={str_i}, len={len(all_lv_strings)}'
        im_hat = self.process_output(feature)
        return im_hat

    @torch.no_grad()
    def compress_file(self, img_path, output_path, lmb=None, mask_output_path=None):
        # read image
        img = Image.open(img_path)
        if img.mode == 'RGBA':
            img = img.convert('RGB')
        elif img.mode == 'L':  # 灰度图像模式
            img = img.convert('RGB')
        img_padded = coding.pad_divisible_by(img, div=self.max_stride)
        im = tvf.to_tensor(img_padded).unsqueeze_(0).to(device=self._dummy.device)
        # compress by model
        use_external_sideinfo = (
            self.compress_latent_sideinfo_external and
            (self.compress_latent_modify_strategy in ('reversible_threshold', 'external_topk', 'external_rd'))
        )
        if use_external_sideinfo:
            body_str, sideinfo_strings = self.compress(
                im, lmb=lmb, return_sideinfos=True, embed_sideinfo=False
            )
        else:
            body_str, sideinfo_strings = self.compress(
                im, lmb=lmb, return_sideinfos=True, embed_sideinfo=True
            )
        header_str = struct.pack('2H', img.height, img.width)
        # save bits to file
        with open(output_path, 'wb') as f:
            f.write(header_str + body_str)
        if use_external_sideinfo:
            mask_output_path = self._default_mask_output_path(output_path) if mask_output_path is None else Path(mask_output_path)
            saved_mask_path = self._save_sideinfo_file(mask_output_path, sideinfo_strings)
            if self.compress_latent_modify_log:
                print(f'[compress-file] external mask saved to {saved_mask_path}')

    @torch.no_grad()
    def decompress_file(self, bits_path, mask_input_path=None):
        # read from file
        with open(bits_path, 'rb') as f:
            header_str = f.read(4)
            body_str = f.read()
        img_h, img_w = struct.unpack('2H', header_str)
        allow_external_sideinfo = self.compress_latent_modify_strategy in (
            'reversible_threshold', 'external_topk', 'external_rd'
        )
        if not allow_external_sideinfo:
            mask_input_path = None
        if (mask_input_path is None) and allow_external_sideinfo:
            default_mask_path = self._default_mask_output_path(bits_path)
            mask_input_path = default_mask_path if default_mask_path.exists() else None
        if mask_input_path is not None and Path(mask_input_path).exists():
            sideinfo_strings = self._load_sideinfo_file(mask_input_path, self.num_latents)
            if self.compress_latent_modify_log:
                print(f'[decompress-file] external mask loaded from {Path(mask_input_path)}')
        else:
            sideinfo_strings = None
        # decompress by model
        im_hat = self.decompress(body_str, sideinfo_strings=sideinfo_strings)
        return im_hat[:, :, :img_h, :img_w]
