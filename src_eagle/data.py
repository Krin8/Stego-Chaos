"""Image-only CT input with the inherited native/crop/normalization contract."""
import torch
from torchvision.transforms import functional as TF
from src2.data import records
from src2.preprocessing import load_image, crop_image, image_tensor
from src2.utils import resolve_path


class CTImages:
    def __init__(self, cfg):
        self.cfg = cfg
        self.records = records(cfg)

    def indices(self, split):
        return [i for i,r in enumerate(self.records) if r['split'] == split]

    def batch(self, indices, augment=False):
        images = []
        for i in indices:
            r = self.records[int(i)]
            im = load_image(resolve_path(self.cfg,r['image']), self.cfg)
            # Photometric-only augmentation: no geometric misalignment.
            # Upstream uses RandomApply(GaussianBlur(3), p=.5).
            t = image_tensor(crop_image(im,r['box']), self.cfg)
            if augment and torch.rand(()) < self.cfg['eagle']['photo_blur_probability']:
                lo, hi = self.cfg['eagle']['photo_blur_sigma']
                sigma = float(torch.empty(()).uniform_(lo, hi))
                t = TF.gaussian_blur(t, [3,3], [sigma,sigma])
            images.append(t)
        return torch.stack(images)
