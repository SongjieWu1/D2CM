"""D2CM on SD 1.5. Keep the unlocked U-Net output path used for D2CM-LlamaGen."""

import torch
import torch.nn.functional as F
from torch import nn
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from tokenizer.llamagen import SPECS, VisualTokenizer, read_state

SCALE = 0.18215
OUTPUTS = ("up_blocks.", "conv_norm_out.", "conv_out.")


class Fusion(nn.Module):
    def __init__(self, kind, channels):
        super().__init__()
        d = SPECS[kind][1]
        a, b = 32, 96
        self.zq_hint_block = nn.Sequential(
            nn.Conv2d(d, a, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(a, b, 3, padding=1),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(b, 256, 3, padding=1),
            nn.SiLU(),
        )
        self.zd_hint_block = nn.Sequential(
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(256, 256, 3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.fusion_conv = nn.Sequential(nn.Conv2d(512, channels, 3, padding=1))
        nn.init.zeros_(self.fusion_conv[0].weight)
        nn.init.zeros_(self.fusion_conv[0].bias)

    def forward(self, zq, feat):
        q = self.zq_hint_block(zq)
        d = self.zd_hint_block(feat)
        return self.fusion_conv(torch.cat((q, d), dim=1))


class D2CM(nn.Module):
    def __init__(self, kind, unet):
        super().__init__()
        self.kind = kind
        self.unet = unet.requires_grad_(False)
        for name, p in unet.named_parameters():
            p.requires_grad_(name.startswith(OUTPUTS))
        self.control = ControlNetModel.from_unet(unet).requires_grad_(True)
        self.control.controlnet_cond_embedding = nn.Identity()
        self.fusion = Fusion(kind, unet.config.block_out_channels[0])

    def forward(self, x, t, context, zq=None, feat=None, hint=None):
        if hint is None:
            hint = self.fusion(zq, feat)
        down, mid = self.control(x, t, context, controlnet_cond=hint, return_dict=False)
        return self.unet(
            x,
            t,
            context,
            down_block_additional_residuals=down,
            mid_block_additional_residual=mid,
        ).sample

    def trainable_state(self):
        return {k: p.detach() for k, p in self.named_parameters() if p.requires_grad}

    def restore(self, state):
        expected = self.trainable_state()
        if state.keys() != expected.keys():
            raise ValueError(
                f"Missing/extra learned keys: {state.keys() ^ expected.keys()}"
            )
        for k, value in expected.items():
            if state[k].shape != value.shape:
                raise ValueError(f"Shape mismatch: {k}")
            value.copy_(state[k])


def scheduler():
    schedule = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        steps_offset=1,
        clip_sample=False,
        prediction_type="epsilon",
        set_alpha_to_one=False,
    )
    # LDM computes the cumulative product in float64 before registering fp32 buffers.
    beta = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float64).square()
    schedule.alphas_cumprod = (1 - beta).cumprod(0).float()
    schedule.final_alpha_cumprod = schedule.alphas_cumprod[0]
    return schedule


def objective(net, vae, vq, context, schedule, rgb):
    with torch.no_grad():
        zc = vae.encode(rgb).latent_dist.sample() * SCALE
        _, q, feat = vq.decode(vq.encode(rgb))
        t = torch.randint(1000, (len(rgb),), device=rgb.device)
        noise = torch.randn_like(zc) + 0.1 * torch.randn(
            *zc.shape[:2], 1, 1, device=rgb.device
        )
        xt = schedule.add_noise(zc, noise, t)
    pred = net(xt, t, context.expand(len(rgb), -1, -1), q, feat)
    return F.mse_loss(pred, noise)


@torch.no_grad()
def sample(net, vae, context, q, feat, steps=50, seed=42, initial=None):
    if steps < 2 or 1000 % steps or steps > 500:
        raise ValueError(
            "Use a divisor of 1000 between 2 and 500 for the original DDIM grid"
        )
    hint = net.fusion(q, feat)
    gen = torch.Generator(device=q.device).manual_seed(seed)
    shape = (len(q), 4, *hint.shape[-2:])
    if initial is not None and tuple(initial.shape) != shape:
        raise ValueError("Initial diffusion noise does not match token grid")
    x = (
        initial
        if initial is not None
        else torch.randn(shape, generator=gen, device=q.device)
    )
    schedule = scheduler()
    schedule.set_timesteps(steps, device=q.device)
    for t in schedule.timesteps:
        eps = net(x, t, context.expand(len(q), -1, -1), hint=hint)
        x = schedule.step(eps, t, x, eta=0.0).prev_sample
    return vae.decode(x / SCALE).sample


def legacy(net, state, vae=None, text=None):
    """Import both trainable paths, without silently dropping an unlocked decoder."""
    from diffusers.loaders.single_file_utils import (
        convert_controlnet_checkpoint,
        convert_ldm_unet_checkpoint,
        convert_ldm_vae_checkpoint,
    )

    state = {k.removeprefix("module."): v for k, v in state.items()}
    control = {
        k.removeprefix("control_model."): v
        for k, v in state.items()
        if k.startswith("control_model.")
    }
    if (
        "time_embed.0.weight" not in control
        or "model.diffusion_model.out.2.weight" not in state
    ):
        raise ValueError(
            "Expected full ControlLDM state_dict including unlocked model.diffusion_model.out"
        )
    net.fusion.load_state_dict(
        {k: control[k] for k in net.fusion.state_dict()}, assign=True
    )
    trunk = {
        k: v
        for k, v in control.items()
        if k.startswith(
            (
                "time_embed.",
                "input_blocks.",
                "zero_convs.",
                "middle_block.",
                "middle_block_out.",
            )
        )
    }
    net.control.load_state_dict(
        convert_controlnet_checkpoint(trunk, net.control.config), assign=True
    )
    net.unet.load_state_dict(
        convert_ldm_unet_checkpoint(state, net.unet.config), assign=True
    )
    if vae is not None and "first_stage_model.encoder.conv_in.weight" in state:
        vae.load_state_dict(convert_ldm_vae_checkpoint(state, vae.config), assign=True)
    prefix = "cond_stage_model.transformer."
    clip = {
        k[len(prefix) :]: v
        for k, v in state.items()
        if k.startswith(prefix) and not k.endswith(".position_ids")
    }
    if text is not None and clip:
        text.load_state_dict(clip, assign=True)


def from_full_checkpoint(path, kind, device, vq_path=None):
    """Full Lightning checkpoints already contain SD, CLIP and both VQ subgraphs."""
    state = {k.removeprefix("module."): v for k, v in read_state(path).items()}
    if "first_stage_model.encoder.conv_in.weight" not in state or not any(
        k.startswith("cond_stage_model.transformer.text_model.") for k in state
    ):
        raise ValueError("Incomplete D2CM checkpoint. Provide --sd and --vq.")
    with torch.device("meta"):
        net = D2CM(kind, UNet2DConditionModel(sample_size=64, cross_attention_dim=768))
        vae = AutoencoderKL(
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            sample_size=512,
        )
        vq = VisualTokenizer(kind)
    # CLIP has a non-persistent position_ids buffer, so initialize it on CPU.
    text = CLIPTextModel(
        CLIPTextConfig(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
        )
    ).eval()
    legacy(net, state, vae, text)
    prefix = "control_model.vqvae_model."
    embedded = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    if vq_path:
        vq.load(vq_path)
        check_codebook(state, vq)
    elif embedded:
        vq.load_weights(embedded)
    else:
        raise ValueError("No embedded VQ. Supply --vq")
    with torch.no_grad():
        # OpenAI CLIP BOS followed by EOS and EOS padding for the empty prompt.
        context = text.float()(torch.tensor([[49406] + [49407] * 76])).last_hidden_state
    return (
        net.float().to(device),
        vae.float().eval().requires_grad_(False).to(device),
        vq.float().to(device),
        context.to(device),
    )


def check_codebook(state, vq):
    key = "control_model.vqvae_model.quantize.embedding.weight"
    if key in state and not torch.allclose(
        state[key].float(), vq.quantize.embedding.weight.float()
    ):
        raise ValueError("The supplied VQ codebook differs from the D2CM checkpoint")


def build(args, device):
    if not args.sd:
        if not args.legacy:
            raise ValueError("Provide --sd and --vq or a full D2CM model via --checkpoint")
        components = from_full_checkpoint(args.legacy, args.kind, device, args.vq)
        if args.weights:
            components[0].restore(read_state(args.weights))
        return components
    if not args.vq:
        raise ValueError("--sd requires --vq")
    local = dict(local_files_only=True)
    unet = UNet2DConditionModel.from_pretrained(args.sd, subfolder="unet", **local)
    if (
        tuple(unet.config.block_out_channels) != (320, 640, 1280, 1280)
        or unet.config.cross_attention_dim != 768
    ):
        raise ValueError("Expected SD 1.5 U-Net")
    net = D2CM(args.kind, unet)
    vae = (
        AutoencoderKL.from_pretrained(args.sd, subfolder="vae", **local)
        .eval()
        .requires_grad_(False)
    )
    text = CLIPTextModel.from_pretrained(
        args.sd, subfolder="text_encoder", **local
    ).eval()
    tokenizer = CLIPTokenizer.from_pretrained(args.sd, subfolder="tokenizer", **local)
    vq = VisualTokenizer(args.kind).load(args.vq)
    if args.legacy:
        state = read_state(args.legacy)
        legacy(net, state, vae, text)
        check_codebook(state, vq)
        del state
    if args.weights:
        net.restore(read_state(args.weights))
    tokens = tokenizer([""], padding="max_length", max_length=77, return_tensors="pt")
    with torch.no_grad():
        context = text(tokens.input_ids).last_hidden_state
    return (
        net.float().to(device),
        vae.float().to(device),
        vq.float().to(device),
        context.float().to(device),
    )
