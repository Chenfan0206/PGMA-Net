"""Load current and legacy PGMA-Net checkpoints with explicit key migration."""
import argparse
from pathlib import Path

import torch


LEGACY_PREFIXES = {
    'decoder.v_proj.': 'prior_adapter.value_projection.',
    'decoder.c_proj.': 'prior_adapter.text_projection.',
    'decoder.affinity_blocks.0.': 'mask_assembly.support_query_attention.',
    'decoder.affinity_blocks.1.': 'mask_assembly.query_query_attention.',
    'decoder.conv_stage4.': 'decoder.stage4_encoder.',
    'decoder.conv_stage3.': 'decoder.stage3_encoder.',
    'decoder.conv4_3.': 'decoder.deep_fusion.',
    'decoder.mixer1.': 'decoder.stage2_fusion.',
    'decoder.mixer2.': 'decoder.stage1_fusion.',
    'decoder.mixer3.': 'decoder.classifier.',
}
FROZEN_PREFIXES = ('backbone.', 'prior_adapter.')


def migrate_state_dict(state):
    """Convert the original DataParallel layout to the current module names."""
    migrated = {}
    for original_key, value in state.items():
        key = original_key.removeprefix('module.')
        if key.startswith(('decoder.q_proj.', 'decoder.k_proj.')):
            # The original dense CLIP prior only used the value and output projections.
            continue
        if key == 'decoder.text_embeddings':
            key = 'prior_adapter.text_embeddings'
        else:
            for source, destination in LEGACY_PREFIXES.items():
                if key.startswith(source):
                    key = destination + key[len(source):]
                    break
        if key in migrated:
            raise ValueError(f'Duplicate checkpoint key after migration: {key}')
        migrated[key] = value
    return migrated


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    return migrate_state_dict(checkpoint.get('state_dict', checkpoint))


def load_checkpoint(model, path):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    return model.load_state_dict(read_checkpoint(path), strict=True)


def load_frozen_weights(model, path):
    state = read_checkpoint(path)
    expected = {name for name in model.state_dict() if name.startswith(FROZEN_PREFIXES)}
    if set(state) != expected:
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        raise ValueError(f'Invalid frozen weights: missing={missing}, unexpected={unexpected}')
    model.load_state_dict(state, strict=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--frozen-only', action='store_true', help='Extract the CLIP encoder and text priors for training')
    args = parser.parse_args()
    state = read_checkpoint(args.source)
    if args.frozen_only:
        state = {name: value for name, value in state.items() if name.startswith(FROZEN_PREFIXES)}
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.destination)


if __name__ == '__main__':
    main()
