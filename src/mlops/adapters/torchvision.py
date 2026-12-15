"""Helpers for torchvision-style detectors (Faster R-CNN, RetinaNet, SSD, FCOS) and for models
you write yourself in PyTorch.

    from src.mlops.adapters import torchvision as tv

    loader = tv.loader(data, "train", batch_size=4, shuffle=True)     # images + targets
    ... your own training loop, run.log_epoch(...) ...
    detector = tv.Detector(model, label_offset=1)                    # model(images) -> [dict]
    evaluate.detection(detector, data, run=run)

Torchvision detectors use class 0 as background, so dataset.torch(..., label_offset=1) shifts
the labels by one and Detector shifts them back.
"""


def loader(dataset, split, batch_size=4, shuffle=False, transform=None, label_offset=1, seed=0, num_workers=0):
    """DataLoader over dataset.torch(split) with the list-collate detection models expect."""
    import torch
    from torch.utils.data import DataLoader

    torch_data = dataset.torch(split, transform=transform, label_offset=label_offset)
    return DataLoader(torch_data, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=torch_data.collate, generator=torch.Generator().manual_seed(seed))


class Detector:
    """Wrap a model that maps a list of image tensors to a list of dicts with boxes, scores and
    labels (the torchvision detection interface). Works for your own model if it follows it;
    otherwise pass `postprocess(output, image_size) -> (boxes, scores, labels)`."""

    def __init__(self, model, device=None, label_offset=1, preprocess=None, postprocess=None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.label_offset, self.preprocess, self.postprocess = label_offset, preprocess, postprocess

    def __call__(self, image_path):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        image = Image.open(image_path).convert("RGB")
        tensor = self.preprocess(image) if self.preprocess else pil_to_tensor(image).float() / 255
        with torch.no_grad():
            output = self.model([tensor.to(self.device)])
        if self.postprocess:
            return self.postprocess(output, image.size)
        output = output[0]
        labels = output["labels"].cpu() - self.label_offset
        keep = labels >= 0
        return output["boxes"].cpu()[keep], output["scores"].cpu()[keep], labels[keep]
