"""CPU parity with the decoder, objective and attention from commit 76627df."""

import ast
import functools
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import einops
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.checkpoint import migrate_state_dict
from model.decoder import HierarchicalDecoder
from model.losses import segmentation_loss
from model.mask_assembly import CrossAttention

LEGACY_PATH = '76627df:model/seghead.py'


def load_legacy():
    """Execute the original self-contained declarations and decoder statements."""
    source = subprocess.check_output(['git', 'show', LEGACY_PATH], cwd=ROOT, text=True)
    tree = ast.parse(source)
    names = {
        'get_class_weight', 'reduce_loss', 'weight_reduce_loss', 'weighted_loss',
        'dice_loss', 'binary_dice_loss', 'DiceLoss', 'py_sigmoid_focal_loss',
        'FocalLoss', 'exists', 'default', 'CrossAttention',
    }
    declarations = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    head = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'seghead')
    methods = {node.name: node for node in head.body if isinstance(node, ast.FunctionDef)}
    constructor = methods['__init__']
    decoder_init = next(
        node for node in ast.walk(constructor)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "self.decode_mode == 'clip_context_affinity_v17'"
    )
    forward = methods['forward']
    decoder_forward = next(
        node for node in ast.walk(forward)
        if isinstance(node, ast.If) and any(
            isinstance(statement, ast.Assign)
            and ast.unparse(statement.targets[0]) == 'p_mask_with_query_without_affinity'
            for statement in node.body
        )
    )
    init_end = assignment_index(decoder_init.body, 'self.affinity_blocks')
    forward_start = assignment_index(decoder_forward.body, 'p_mask_with_query_without_affinity')

    wrapper = ast.parse(
        "fl = FocalLoss()\n"
        "class LegacyDecoder(nn.Module):\n"
        "    def __init__(self, stage_depths):\n"
        "        super().__init__()\n"
        "        self.other_args = {'nlayers': stage_depths, 'use_dropout': True}\n"
        "    def forward(self, coarse_masks, coarse_masks_affinity, batch):\n"
        "        pass\n"
    )
    wrapper.body[1].body[0].body.extend(decoder_init.body[:init_end])
    wrapper.body[1].body[1].body = decoder_forward.body[forward_start:]
    wrapper.body[1].body.append(methods['build_conv_block'])
    module = ast.Module(body=[*declarations, *wrapper.body], type_ignores=[])
    namespace = {
        'torch': torch, 'nn': nn, 'F': F, 'einops': einops, 'rearrange': einops.rearrange,
        'einsum': torch.einsum, 'random': random, 'functools': functools,
    }
    exec(compile(ast.fix_missing_locations(module), LEGACY_PATH, 'exec'), namespace)
    return namespace['LegacyDecoder'], namespace['CrossAttention']


def assignment_index(statements, target):
    return next(
        index for index, statement in enumerate(statements)
        if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == target
    )


def assert_parity(current, legacy, label):
    torch.testing.assert_close(current, legacy, rtol=1e-5, atol=1e-7, msg=lambda msg: f'{label}: {msg}')


def check_decoder(legacy_decoder, stage_depths):
    original = legacy_decoder(stage_depths)
    current = HierarchicalDecoder(stage_depths)
    legacy_weights = migrate_state_dict({f'decoder.{name}': value for name, value in original.state_dict().items()})
    current.load_state_dict({name.removeprefix('decoder.'): value for name, value in legacy_weights.items()}, strict=True)
    legacy_params = migrate_state_dict({f'decoder.{name}': value for name, value in original.named_parameters()})
    current_params = {f'decoder.{name}': value for name, value in current.named_parameters()}

    stage1, stage2, stage3, stage4 = stage_depths
    masks = [torch.randn(2, 9, 4, 6, requires_grad=True) for _ in range(stage3)]
    masks.extend(torch.randn(2, 9, 2, 3, requires_grad=True) for _ in range(stage4))
    refined = [torch.randn(2, 9, 2, 3, requires_grad=True) for _ in range(stage4)]
    query1 = torch.randn(2, 256, 16, 24, requires_grad=True)
    query2 = torch.randn(2, 512, 7, 11, requires_grad=True)
    queries = [None] * (stage1 + stage2)
    queries[stage1 - 1] = query1
    queries[stage1 + stage2 - 1] = query2
    target = torch.randint(2, (2, 19, 25))
    target[0, ::3, ::5] = 255
    batch = {'query_feat': queries, 'query_mask': target}
    inputs = [*masks, *refined, query1, query2]
    for state in [None, *range(11)]:
        original.train(state is not None)
        current.train(state is not None)
        label = f'{stage_depths}, {"eval" if state is None else f"train state {state}"}'
        with patch.object(random, 'choices', side_effect=lambda population, weights: [population[state or 0]]):
            random.seed(31)
            old = original(masks, refined, batch)
            random.seed(31)
            logits = current(masks, refined, queries, target.shape[-2:])
        assert_parity(logits, old['pred_logits'], f'{label} logits')
        torch.testing.assert_close(logits.argmax(dim=1), old['pred_mask_01'], rtol=0, atol=0)
        loss = segmentation_loss(logits, target)
        assert_parity(loss, old['loss'], f'{label} loss')
        old_grads = torch.autograd.grad(old['loss'], [*inputs, *legacy_params.values()])
        new_grads = torch.autograd.grad(loss, [*inputs, *(current_params[name] for name in legacy_params)])
        for name, new_grad, old_grad in zip([*map(str, range(len(inputs))), *legacy_params], new_grads, old_grads):
            assert_parity(new_grad, old_grad, f'{label} gradient {name}')
    print(f'{stage_depths}: logits, predictions, loss and input/parameter gradients match in eval and all 11 training states')


def check_attention(legacy_attention):
    old = legacy_attention(dim=144, heads=8, dim_head=144, dropout=0.1)
    new = CrossAttention()
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(2, 7, 144, requires_grad=True)
    context = torch.randn(2, 11, 144, requires_grad=True)
    for training in (False, True):
        old.train(training)
        new.train(training)
        torch.manual_seed(59)
        expected = old(x, context)
        torch.manual_seed(59)
        actual = new(x, context)
        assert_parity(actual, expected, f'attention training={training} output')
        old_grads = torch.autograd.grad(expected.square().mean(), (x, context, *old.parameters()))
        new_grads = torch.autograd.grad(actual.square().mean(), (x, context, *new.parameters()))
        for index, (new_grad, old_grad) in enumerate(zip(new_grads, old_grads)):
            assert_parity(new_grad, old_grad, f'attention training={training} gradient {index}')
    print('Attention: outputs and input/parameter gradients match in eval and train')


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    legacy_decoder, legacy_attention = load_legacy()
    check_decoder(legacy_decoder, (3, 4, 6, 3))
    check_decoder(legacy_decoder, (3, 4, 23, 3))
    check_attention(legacy_attention)


if __name__ == '__main__':
    main()
