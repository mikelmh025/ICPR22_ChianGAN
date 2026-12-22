"""Inference adapters and optional BRISQUE scorer. See docs/ZOO.md for sources and terms."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

SCI = "https://raw.githubusercontent.com/vis-opt-group/SCI/f6f88fd73cd614dbeee17d61a0dbde3678b7e183/CVPR/weights/"
DCE = "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code/snapshots/"
CV = "https://raw.githubusercontent.com/opencv/opencv_contrib/4.10.0/modules/quality/samples/"
CIDNET = "https://huggingface.co/Fediory/HVI-CIDNet-LOLv1-wperc/resolve/1fa9b6993413a8fe7df1ba433682ccf525349c88/"
ASSETS = {
    "cidnet-v1/model.safetensors": (CIDNET, "1163da200c800681dcf5723c92cb9010a0d8e02da32510a10d115d2188104b69"),
    "medium.pt": (SCI, "4ff1e7e66e8f18114f790e5085ca4c936f0858e329e7ad1cb65b8aa09a9c6916"),
    "difficult.pt": (SCI, "657fa1f280cae1035df0d5cbe628e91f2d0f28660df608a3fa3f7e9a71da5a13"),
    "easy.pt": (SCI, "b17326a26a93bf187ecbab217f9d3c57467a8b56020d4d9ff600ba257bbffb36"),
    "Epoch99.pth": (DCE, "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"),
    "brisque_model_live.yml": (CV, "4c44c7eec9e5139830c0bb0e4a044c9cd351ba5bbc9e3798beca3243e2782ff4"),
    "brisque_range_live.yml": (CV, "a18427f4f7ad087524bd0d63389649a3899b51ca6d44a4d5f8d8171f1f914a9c"),
}


def asset(name, cache):
    base, digest = ASSETS[name]
    path = Path(cache) / name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(base + Path(name).name, timeout=60) as stream:
            raw = stream.read()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}. Check the source or remove the bad cache entry.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return path


def sci(name, device, cache):
    raw = asset(name + ".pt", cache).read_bytes()
    state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    params = {k.removeprefix("enhance."): v.to(device)
              for k, v in state.items() if k.startswith("enhance.")}

    def conv(x, layer):
        return F.conv2d(x, params[layer + ".weight"], params[layer + ".bias"], padding=1)

    def forward(x):
        features = conv(x, "in_conv.0").relu()
        stats = [params["conv.1." + k] for k in ("running_mean", "running_var", "weight", "bias")]
        skip = F.batch_norm(conv(features, "conv.0"), *stats).relu()
        light = x + conv(features + skip, "out_conv.0").sigmoid()
        return x / light.clamp(1e-4, 1)

    return forward


def zero_dce(device, cache):
    # This exact legacy file predates zipped torch checkpoints. Read its 14 known
    # float32 buffers after SHA-256 verification, without deserializing pickle.
    blob = asset("Epoch99.pth", cache).read_bytes()

    def floats(offset, shape):
        values = np.frombuffer(blob, dtype="<f4", count=int(np.prod(shape)), offset=offset)
        return torch.from_numpy(values.reshape(shape).astype(np.float32)).to(device)

    layers = []
    for cin, cout, w, b in [(3, 32, 2521, 42993), (32, 32, 80273, 80001),
                            (32, 32, 5985, 2385), (32, 32, 43129, 2249),
                            (64, 32, 246185, 80137), (64, 32, 117145, 42857),
                            (64, 24, 190881, 319921)]:
        layers.append((floats(w, (cout, cin, 3, 3)), floats(b, (cout,))))

    def forward(x):
        feature = x
        skips = []
        for params in layers[:4]:
            feature = F.conv2d(feature, *params, padding=1).relu()
            skips.append(feature)
        for i, (skip, params) in enumerate(zip(reversed(skips[:3]), layers[4:])):
            feature = F.conv2d(torch.cat((skip, feature), dim=1), *params, padding=1)
            if i < 2:
                feature = feature.relu()
        for curve in feature.tanh().chunk(8, dim=1):
            x = x + curve * (x.square() - x)
        return x

    return forward


def cidnet(device, cache):
    from chaingan.cidnet import CIDNet
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("Install safetensors for HVI-CIDNet") from exc
    path = asset("cidnet-v1/model.safetensors", cache)
    model = CIDNet()
    model.load_state_dict(load_file(str(path)))
    model.trans.alpha_s = model.trans.alpha = 1.0
    model.trans.gated = model.trans.gated2 = True
    model.eval().to(device)

    def forward(x):
        h, w = x.shape[-2:]
        if min(h, w) < 8:
            raise ValueError("HVI-CIDNet requires at least 8 pixels per side")
        padded = F.pad(x, (0, -w % 8, 0, -h % 8), "reflect")
        return model(padded)[:, :, :h, :w]

    return forward


def peer(name, device, cache):
    if name == "cidnet":
        net = cidnet(device, cache)
    elif name == "zero-dce":
        net = zero_dce(device, cache)
    else:
        net = sci(name.removeprefix("sci-"), device, cache)

    @torch.inference_mode()
    def predict(image):
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
        rgb = net(x)[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte()
        return Image.fromarray(rgb.cpu().numpy())

    return predict


def brisque(cache):
    try:
        import cv2
        create = cv2.quality.QualityBRISQUE_create
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("For unpaired scores install opencv-contrib-python-headless in a clean venv") from exc
    model = create(str(asset("brisque_model_live.yml", cache)), str(asset("brisque_range_live.yml", cache)))

    def score(rgb):
        return float(model.compute(np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1]))[0])

    return score
