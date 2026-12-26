"""Stream candidate features into the two FP32 inference networks."""

from itertools import islice

import numpy as np
import torch

from .network import AliciaB, AliciaP
from .vcf import output_with
from .weights import verify


def load_model(directory, info, device):
    path = directory / info["file"]
    verify(path, info)
    data = torch.load(path, weights_only=True, map_location="cpu")
    for key in ("mode", "platform", "normalization"):
        if info[key] != data[key]:
            raise ValueError(f"{path}: unexpected value for {key}")
    model = AliciaB() if info["mode"] == "b" else AliciaP()
    model.load_state_dict(data["model_state_dict"], strict=True)
    return model.eval().to(device)


def normalize(groups, params):
    """Use all-read center depth for every group, including H1 and H2."""
    parent = groups[0][:, 32, :].astype(np.float32)
    cov = (
        np.abs(parent[:, :4]).sum(axis=1)
        + np.abs(parent[:, 7:11]).sum(axis=1)
        + parent[:, 5]
        + parent[:, 12]
        + parent[:, 6]
        + parent[:, 13]
    )
    # Match the threshold type used by the two inference paths.
    t = np.float64(params["C_T"]) if len(groups) == 1 else float(params["C_T"])
    high = cov > t
    scales = t / cov[high] if len(groups) == 1 else np.float32(t) / cov[high]
    for raw in groups:
        x = raw.astype(np.float32)
        x[high, :, :14] *= scales[:, None, None]
        x[:, :, 14:16] *= t / params["MQ_MAX"]
        x[:, :, 16:18] *= t / params["BQ_MAX"]
        x[:, :, 18] *= t / 15.0
        yield torch.from_numpy(x)


def parse(row, phased):
    fields = row.rstrip("\r\n").split("\t")
    if len(fields) != (7 if phased else 5):
        raise ValueError("Unexpected number of pileup columns")
    chrom, pos, seq, raw, alt, *haplotypes = fields
    groups = [
        np.fromstring(part, dtype=np.int32, sep=" ").reshape(65, 19) for part in (raw, *haplotypes)
    ]
    return f"{chrom}:{pos}:{seq}", alt, groups


@torch.no_grad()
def predict(rows, model, params, device, phased, batch_size, emit):
    stream = (parse(row, phased) for row in rows)
    while batch := list(islice(stream, batch_size)):
        groups = [np.stack(g) for g in zip(*(r[2] for r in batch))]

        inputs = [x.to(device) for x in normalize(groups, params)]
        scores = model(*inputs).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite model output")
        for (site, alt, _), values in zip(batch, scores):
            output_with(site, alt, values[:21], values[21:], emit)
