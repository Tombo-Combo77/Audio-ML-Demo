import torch
from torch import Tensor
from torch.utils.data import DataLoader

from audio_ml.classifier.crnn import CRNN


def evaluate(
    model: CRNN,
    data_loader: DataLoader,
    device: str | torch.device = "cpu",
) -> dict:
    """Compute accuracy and per-class precision / recall / F1 over a dataset.

    Args:
        model:       Trained CRNN (or any compatible nn.Module).
        data_loader: DataLoader for the evaluation split.
        device:      Torch device.

    Returns:
        Dict with keys:
          ``"accuracy"``   — float in [0, 1]
          ``"per_class"``  — list of ``{precision, recall, f1}`` dicts, indexed
                             by class label.
    """
    device = torch.device(device)
    model.eval().to(device)

    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for x, y in data_loader:
            preds = model(x.to(device)).argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(y.tolist())

    return _compute_metrics(all_preds, all_labels)


def predict(
    model: CRNN,
    features: Tensor,
    device: str | torch.device = "cpu",
) -> tuple[int, float]:
    """Run inference on a single feature tensor.

    Args:
        model:    Trained CRNN.
        features: ``(1, n_mels, T)`` or ``(B, 1, n_mels, T)`` log-mel tensor.
        device:   Torch device.

    Returns:
        ``(class_index, confidence)`` where confidence is the softmax probability
        of the top-1 prediction.
    """
    device = torch.device(device)
    model.eval().to(device)

    x = features.to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)  # add batch dim

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]

    class_idx = int(probs.argmax())
    return class_idx, float(probs[class_idx])


def _compute_metrics(preds: list[int], labels: list[int]) -> dict:
    n_classes = max(max(preds), max(labels)) + 1
    tp = [0] * n_classes
    fp = [0] * n_classes
    fn = [0] * n_classes

    for p, l in zip(preds, labels):
        if p == l:
            tp[p] += 1
        else:
            fp[p] += 1
            fn[l] += 1

    per_class = []
    for c in range(n_classes):
        precision = tp[c] / max(tp[c] + fp[c], 1)
        recall = tp[c] / max(tp[c] + fn[c], 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        per_class.append({"precision": precision, "recall": recall, "f1": f1})

    return {"accuracy": sum(tp) / max(len(preds), 1), "per_class": per_class}
