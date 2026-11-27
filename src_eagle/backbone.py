"""BiomedCLIP attention KEYS from blocks 10, 11, 12; CLS excluded.

EAGLE expects concatenated raw keys, not the existing final-output token cache.
Frozen full forward uses the existing strict local loader and interpolation.
"""
import torch
from src2.backbone import load_backbone


class KeyExtractor:
    def __init__(self, cfg, device='cpu'):
        self.model = load_backbone(cfg).to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.captured = {}
        self.hooks = []
        trunk = self.model.visual.trunk
        for index in (9, 10, 11):
            block = trunk.blocks[index]
            if not isinstance(block.attn.k_norm, torch.nn.Identity):
                raise ValueError('Non-identity attention key normalization needs an explicit adapter')
            self.hooks.append(block.attn.qkv.register_forward_hook(self._hook(index)))

    def _hook(self, index):
        def capture(module, inputs, output):
            # timm qkv is [B, N, 3*C], ordered Q,K,V; concatenating heads
            # recovers the 768-channel K slice without any spatial permutation.
            self.captured[index] = output.chunk(3, dim=-1)[1][:, 1:].detach()
        return capture

    @torch.no_grad()
    def __call__(self, images):
        self.model.eval()
        self.captured.clear()
        self.model.visual.trunk.forward_features(images.to(self.device))
        if any(self.captured[i].shape[1:] != (784, 768) for i in (9,10,11)):
            raise ValueError('Expected 784 patch keys per block')
        return torch.cat([self.captured[i] for i in (9,10,11)], dim=-1).transpose(1,2).reshape(-1,2304,28,28).contiguous()

    def close(self):
        for hook in self.hooks:
            hook.remove()
