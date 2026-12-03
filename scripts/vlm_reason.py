"""Zero-shot probing of NVIDIA NV-Reason-CT on cine cardiac data.

Two input encodings (both written as NIfTI because the processor reads .nii.gz paths):
  phase : one 3D volume per cardiac phase (ED and ES), x-y-z
  xyt   : "cine-as-volume" -- the mid-ventricular slice stacked over time, x-y-t,
          so the 3D ViT sees wall motion as a spatial dimension.

ACDC is cine MRI; NV-Reason-CT expects CT in Hounsfield units. We map MRI intensities to a
pseudo-HU range (blood pool bright ~ contrast-enhanced blood, myocardium ~ soft tissue).
This is a deliberate out-of-distribution probe -- report it as such.

Check the processor call against the README in github.com/NVIDIA-Medtech/NV-Reason-CT if
the remote code's signature changes.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import nibabel as nib
import torch, yaml
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor
from common import load, norm01, patients, read_info

MODEL_ID = "nvidia/NV-Reason-CT"


def to_pseudo_hu(a, lo=-100.0, hi=450.0, air_q=0.15):
    """MRI -> CT-like HU. Darkest ~15% (lungs/background) -> air (-1000..lo); rest linear lo..hi."""
    n = norm01(a, 0.5, 99.5)
    air = -1000.0 + (n / air_q) * (lo + 1000.0)
    tis = lo + (n - air_q) / (1 - air_q) * (hi - lo)
    return np.where(n < air_q, air, tis).astype(np.float32)


def write_inputs(pdir, tmp: Path):
    cine, gt, sp, info = load(pdir)
    tmp.mkdir(parents=True, exist_ok=True)
    out = {}
    for ph in ("ED", "ES"):
        vol = to_pseudo_hu(cine[..., info[ph] - 1])
        f = tmp / f"{pdir.name}_{ph}.nii.gz"
        nib.save(nib.Nifti1Image(vol, np.diag([sp[0], sp[1], sp[2], 1.0])), f)
        out[ph] = f
    if gt["ED"] is not None:
        zs = [k for k in range(gt["ED"].shape[2]) if (gt["ED"][..., k] == 3).sum() > 20]
        mid = zs[len(zs) // 2] if zs else cine.shape[2] // 2
    else:
        mid = cine.shape[2] // 2
    xyt = to_pseudo_hu(cine[:, :, mid, :])
    if xyt.shape[-1] < 8:  # ED/ES-only data: linearly interpolate ED->ES to 24 pseudo-frames
        w = np.linspace(0, 1, 24, dtype=np.float32)
        xyt = ((1 - w) * xyt[..., :1] + w * xyt[..., -1:]).astype(np.float32)
    T = xyt.shape[-1]
    t_sp = 180.0 / T  # stretch time so it fills ~90 tokens' worth after 2 mm resampling
    f = tmp / f"{pdir.name}_xyt.nii.gz"
    nib.save(nib.Nifti1Image(xyt, np.diag([sp[0], sp[1], t_sp, 1.0])), f)
    out["xyt"] = f
    return out, info


class Reasoner:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().to("cuda")

    @torch.inference_mode()
    def ask(self, nii, question, think, max_new_tokens):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=think)
        inp = self.proc(text=prompt, images3d=[str(nii)], anatomy_region=None, return_tensors="pt")
        inp = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inp.items()}
        out = self.model.generate(**inp, do_sample=False, use_cache=True, max_new_tokens=max_new_tokens)
        new = out[0, inp["input_ids"].shape[1]:]
        return self.proc.batch_decode([new], skip_special_tokens=True)[0].strip()


def parse_yes(ans):
    tail = re.sub(r"(?s)<think>.*?</think>", "", ans).lower()
    if re.search(r"\byes\b", tail): return 1
    if re.search(r"\bno\b", tail): return 0
    return -1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ACDC/database/training")
    ap.add_argument("--out", default="outputs/vlm")
    ap.add_argument("--groups", default="MINF,NOR")
    ap.add_argument("--modes", default="ED,ES,xyt")
    ap.add_argument("--reason", action="store_true", help="also collect long chain-of-thought reports")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    prompts = yaml.safe_load(open("configs/prompts.yaml"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res_f = out / "responses.jsonl"
    done = set()
    if res_f.exists():
        done = {(j["pid"], j["mode"], j["task"]) for j in map(json.loads, res_f.open())}
    R = Reasoner()
    pts = [p for p in patients(Path(a.data)) if read_info(p)["Group"] in a.groups.split(",")]
    if a.limit: pts = pts[: a.limit]
    with res_f.open("a") as fh:
        for p in tqdm(pts):
            files, info = write_inputs(p, Path("data/derived") / p.name)
            for mode in a.modes.split(","):
                tasks = [("yesno", False, 64)] + ([("reason", True, 2048)] if a.reason else [])
                for task, think, mx in tasks:
                    if (p.name, mode, task) in done: continue
                    ans = R.ask(files[mode], prompts[task], think, mx)
                    rec = dict(pid=p.name, group=info["Group"], label=int(info["Group"] == "MINF"),
                               mode=mode, task=task, answer=ans,
                               pred=parse_yes(ans) if task == "yesno" else None)
                    fh.write(json.dumps(rec) + "\n"); fh.flush()
