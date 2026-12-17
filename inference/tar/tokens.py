"""TAR generation and final visual IDs."""

import re
from pathlib import Path

import numpy as np
import torch


def save_grid(path, ids):
    if torch.is_tensor(ids):
        ids = ids.detach().cpu().numpy()
    grid = np.asarray(ids)
    if grid.ndim != 2 or grid.dtype.kind not in "iu":
        raise ValueError("Expected one integer visual token grid")
    with Path(path).open("xb") as stream:
        np.save(stream, grid.astype(np.int64), allow_pickle=False)


@torch.inference_mode()
def tar_codes(model, tokenizer, prompt, scale=0, length=729):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text + f"<im_start><S{scale}>", return_tensors="pt")
    output = model.generate(
        inputs.input_ids.to(model.device),
        max_new_tokens=length,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        top_k=1200,
    )
    text = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1] :])[0]
    codes = [int(i) for i in re.findall(r"<I(\d+)>", text)]
    if len(codes) != length:
        raise ValueError(f"Expected {length} TA-Tok codes, got {len(codes)}")
    return torch.tensor([codes], device=model.device)
