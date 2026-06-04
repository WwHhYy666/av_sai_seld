from __future__ import annotations
import argparse
import torch
from av_seld.data.dataset import SAISELDSequenceDataset
from av_seld.models import build_model
from av_seld.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--split', default='train'); p.add_argument('--index', type=int, default=0); p.add_argument('--checkpoint', default=None); args = p.parse_args()
    cfg = load_config(args.config); ds = SAISELDSequenceDataset(cfg, args.split, training=False); item = ds[args.index]
    print('sequence:', item['split_dir'], item['sequence'], 'start:', item['start_frame'])
    print('audio:', tuple(item['audio'].shape), 'std:', float(item['audio'].std()))
    print('visual:', tuple(item['visual'].shape), 'mask_valid:', int(item['visual_mask'].sum()))
    print('heatmap_embedding:', tuple(item['heatmap_embedding'].shape), 'std:', float(item['heatmap_embedding'].std()))
    if item['heatmap_embedding'].shape[-1] >= 192:
        coord = item['heatmap_embedding'].reshape(item['heatmap_embedding'].shape[0], -1, 8)[..., 4:8]
        print('visual coord stats mean/std:', float(coord.mean()), float(coord.std()))
    print('energy:', tuple(item['energy'].shape), 'max:', float(item['energy'].max()), 'positive>0.03:', int((item['energy'] > 0.03).sum()))
    print('peak positives:', int((item['peak'] > 0.5).sum()))
    print('activity classes:', torch.where(item['activity'].sum(dim=0) > 0)[0].tolist())
    print('centroid:', tuple(item['centroid'].shape), 'mask_count:', int(item['centroid_mask'].sum()))
    if item['centroid_mask'].sum() > 0:
        cm = item['centroid'][item['centroid_mask'] > 0]
        print('centroid x std/y std:', float(cm[:, 0].std()), float(cm[:, 1].std()))
    model = build_model(cfg).eval()
    if args.checkpoint:
        obj = torch.load(args.checkpoint, map_location='cpu'); sd = obj.get('model', obj.get('state_dict', obj)); model.load_state_dict(sd, strict=False)
    with torch.no_grad():
        out = model(item['audio'].unsqueeze(0), item['visual'].unsqueeze(0), item['visual_mask'].unsqueeze(0), item['visual_tokens'].unsqueeze(0), item['visual_token_mask'].unsqueeze(0), item['heatmap_embedding'].unsqueeze(0))
    e = torch.sigmoid(out['energy_logits'])[0]; t, c, h, w = e.shape; flat = e.flatten(2); top_class = flat.max(dim=-1).values.mean(dim=0).argmax().item(); arg = flat[:, top_class].argmax(dim=-1); ys = (arg // w).float(); xs = (arg % w).float()
    print('raw top_class:', top_class); print('raw argmax unique:', int(torch.unique(arg).numel()), 'x_std:', float(xs.std()), 'y_std:', float(ys.std()))

if __name__ == '__main__': main()

