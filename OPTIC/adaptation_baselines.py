from collections import deque
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F


# One update per test image. These defaults belong to this port.
DEFAULT_LR = {'tent': 1e-4, 'cotta': 7.5e-6, 'sar': 2.5e-4, 'vida': 3e-4, 'vptta': 0.05}
FLIPS = ((), (-1,), (-2,), (-2, -1))


def bernoulli_entropy(logits):
    prob = logits.sigmoid()
    return -(prob * F.logsigmoid(logits) + (1 - prob) * F.logsigmoid(-logits)).mean(dim=1)


def nested_softmax_entropy(logits):
    disc, cup = logits.unbind(dim=1)
    # Condition independent Bernoulli scores on the three valid nested states:
    # background (0, 0), rim (1, 0), and cup (1, 1).
    class_logits = torch.stack((torch.zeros_like(disc), disc, disc + cup), dim=1)
    log_probs = F.log_softmax(class_logits, dim=1)
    return -(log_probs.exp() * log_probs).sum(dim=1)


TENT_ENTROPIES = {'binary': bernoulli_entropy, 'softmax3': nested_softmax_entropy}
VIDA_UNCERTAINTIES = ('logit_var', 'probability_rms')


def configure_batch_norm(model, exclude_prefix=None):
    model.eval().requires_grad_(False)
    params = []
    for name, layer in model.named_modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.track_running_stats = False
            layer.running_mean = layer.running_var = None
            if exclude_prefix is None or not name.startswith(exclude_prefix):
                layer.requires_grad_(True)
                params.extend(layer.parameters())
    return params


class Tent:
    def __init__(self, model, lr, entropy='binary'):
        self.model = model
        self.entropy = TENT_ENTROPIES[entropy]
        self.params = configure_batch_norm(model)
        self.optimizer = torch.optim.Adam(self.params, lr=lr)

    def __call__(self, image):
        logits, _ = self.model(image)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.entropy(logits).mean()
        loss.backward()
        self.optimizer.step()
        self.last_entropy = loss.detach()
        return logits.detach().sigmoid()


class SAR:
    def __init__(self, model, lr, reset_threshold=0.2):
        self.model = model
        self.params = configure_batch_norm(model, exclude_prefix='res.layer4.')
        self.source = [param.detach().clone() for param in self.params]
        self.optimizer = torch.optim.SGD(self.params, lr=lr, momentum=0.9)
        self.entropy_ema = None
        self.margin = 0.4 * math.log(2)
        self.reset_threshold = reset_threshold

    def __call__(self, image):
        self.diagnostics = ('skipped', None, self.entropy_ema)
        self.optimizer.zero_grad(set_to_none=True)
        logits, _ = self.model(image)
        prediction = logits.detach().sigmoid()
        entropy = bernoulli_entropy(logits)
        reliable = entropy.detach() < self.margin
        if not reliable.any():
            return prediction

        entropy[reliable].mean().backward()
        with torch.no_grad():
            grad_norm = torch.stack([param.grad.norm() for param in self.params]).norm()
            original = [param.clone() for param in self.params]
            for param in self.params:
                param.add_(param.grad * (0.05 / grad_norm.clamp_min(1e-12)))

        self.optimizer.zero_grad(set_to_none=True)
        try:
            perturbed_logits, _ = self.model(image)
            perturbed_entropy = bernoulli_entropy(perturbed_logits)
            reliable &= perturbed_entropy.detach() < self.margin
            if not reliable.any():
                return prediction
            loss = perturbed_entropy[reliable].mean()
            loss.backward()
        finally:
            with torch.no_grad():
                for param, value in zip(self.params, original):
                    param.copy_(value)

        self.optimizer.step()
        value = loss.item()
        self.entropy_ema = value if self.entropy_ema is None else 0.9 * self.entropy_ema + 0.1 * value
        restore = self.entropy_ema < self.reset_threshold
        self.diagnostics = ('reset' if restore else 'retained', value, self.entropy_ema)
        if restore:
            with torch.no_grad():
                for param, source in zip(self.params, self.source):
                    param.copy_(source)
            self.optimizer.state.clear()
            self.entropy_ema = None
        return prediction


def aligned_logits(model, image, views):
    """Generate aligned predictions with deterministic spatial augmentations."""
    height, width = image.shape[-2:]
    for scale, axes in views:
        view = image.flip(axes) if axes else image
        if scale != 1:
            size = tuple(max(32, round(length * scale / 32) * 32) for length in (height, width))
            view = F.interpolate(view, size=size, mode='bilinear', align_corners=False)
        logits, _ = model(view)
        if axes:
            logits = logits.flip(axes)
        if logits.shape[-2:] != (height, width):
            logits = F.interpolate(logits, size=(height, width), mode='bilinear', align_corners=False)
        yield logits


class CoTTA:
    augmented_views = [(1, axes) for axes in FLIPS[1:]] + [(0.75, ()), (1.25, (-1,))]

    def __init__(self, model, lr):
        self.model = model.eval().requires_grad_(True)
        self.teacher = deepcopy(model).requires_grad_(False)
        self.anchor = deepcopy(model).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def __call__(self, image):
        with torch.no_grad():
            anchor_prob = self.anchor(image)[0].sigmoid()
            uncertain = torch.maximum(anchor_prob, 1 - anchor_prob) <= 0.69
            teacher_prob = self.teacher(image)[0].sigmoid()
            if uncertain.any():
                views = aligned_logits(self.teacher, image, self.augmented_views)
                augmented_prob = torch.stack([teacher_prob, *(logits.sigmoid() for logits in views)]).mean(0)
                teacher_prob = torch.where(uncertain, augmented_prob, teacher_prob)

        logits, _ = self.model(image)
        self.optimizer.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(logits, (teacher_prob >= 0.5).to(logits.dtype)).backward()
        self.optimizer.step()
        with torch.no_grad():
            for param, teacher, source in zip(self.model.parameters(), self.teacher.parameters(),
                                              self.anchor.parameters()):
                if param.grad is not None:
                    teacher.lerp_(param, 0.001)
                    param.copy_(torch.where(torch.rand_like(param) < 0.01, source, param))
        return teacher_prob


class ViDAProjection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.source = projection
        in_channels, out_channels = projection.in_channels, projection.out_channels
        high_rank = max(in_channels, out_channels)
        kwargs = {'bias': False, 'device': projection.weight.device, 'dtype': projection.weight.dtype}
        self.low = nn.Sequential(nn.Conv2d(in_channels, 1, 1, **kwargs),
                                 nn.Conv2d(1, out_channels, 1, **kwargs))
        self.high = nn.Sequential(nn.Conv2d(in_channels, high_rank, 1, **kwargs),
                                  nn.Conv2d(high_rank, out_channels, 1, **kwargs))
        for branch in (self.low, self.high):
            nn.init.kaiming_uniform_(branch[0].weight, a=math.sqrt(5))
            nn.init.zeros_(branch[1].weight)
        self.low_scale = self.high_scale = 1.0

    def forward(self, features):
        return self.source(features) + self.low_scale * self.low(features) + self.high_scale * self.high(features)


class ViDA:
    insertion_layers = ('up1.x_conv', 'up2.x_conv', 'up3.x_conv', 'up4.x_conv')
    augmented_views = [(scale, axes) for scale in (1, 0.75) for axes in FLIPS] + [(1.25, ()), (1.25, (-1,))]

    def __init__(self, model, lr, uncertainty='logit_var'):
        self.uncertainty = uncertainty
        self.model = model.eval().requires_grad_(False)
        for path in self.insertion_layers:
            parent, name = path.split('.')
            block = getattr(model, parent)
            setattr(block, name, ViDAProjection(getattr(block, name)))
        self.teacher = deepcopy(model).requires_grad_(False)
        self.student_adapters = [model.get_submodule(path) for path in self.insertion_layers]
        self.teacher_adapters = [self.teacher.get_submodule(path) for path in self.insertion_layers]
        self.params = [param for param in model.parameters() if param.requires_grad]
        self.teacher_params = [self.teacher.get_parameter(name) for name, param in model.named_parameters()
                               if param.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=lr)

    def __call__(self, image):
        with torch.no_grad():
            views = torch.stack(list(aligned_logits(self.teacher, image, self.augmented_views)))
            if self.uncertainty == 'probability_rms':
                # Average squared probability distance over views and pixels.
                # Averaging the two Bernoulli class vectors yields the sum of
                # variances of the positive disc and cup probabilities.
                variance = views.sigmoid().var(dim=0, correction=0).sum(dim=1).mean()
                raw = (variance * (2 / views.shape[2])).sqrt().item()
            else:
                raw = (0.1 * views.var(dim=0).mean()).item()
            uncertainty = min(raw, 1.0)
            direction = 1 if uncertainty >= 0.2 else -1
            low_scale = 1 - direction * uncertainty
            high_scale = 1 + direction * uncertainty
            self.diagnostics = (raw, uncertainty, low_scale, high_scale)
            for adapter in self.student_adapters + self.teacher_adapters:
                adapter.low_scale = low_scale
                adapter.high_scale = high_scale
            teacher_logits, _ = self.teacher(image)

        logits, _ = self.model(image)
        self.optimizer.zero_grad(set_to_none=True)
        loss = 0.5 * (F.binary_cross_entropy_with_logits(logits, teacher_logits.sigmoid())
                      + F.binary_cross_entropy_with_logits(teacher_logits, logits.sigmoid()))
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            for teacher, student in zip(self.teacher_params, self.params):
                teacher.lerp_(student, 0.2)
        return teacher_logits.sigmoid()


class PromptBatchNorm(nn.BatchNorm2d):
    def __init__(self, source):
        super().__init__(source.num_features, eps=source.eps, device=source.weight.device,
                         dtype=source.weight.dtype)
        self.load_state_dict(source.state_dict())
        self.sample = 0
        self.collect_loss = False
        self.requires_grad_(False)

    def forward(self, features):
        moment = 1 / (math.sqrt(self.sample) / 5 + 1)
        with torch.no_grad():
            dims = (0, 2, 3)
            mean = features.mean(dims).lerp(self.running_mean, 1 - moment)
            correction = int(features.numel() > features.shape[1])
            var = features.var(dims, correction=correction).lerp(self.running_var, 1 - moment)
        if self.collect_loss:
            current_mean = features.mean((2, 3))
            current_std = features.std((2, 3), correction=correction)
            self.loss = (mean - current_mean).abs().mean() + (var.sqrt() - current_std).abs().mean()
        return F.batch_norm(features, mean, var, self.weight, self.bias, training=False, eps=self.eps)


class VPTTA:
    def __init__(self, model, lr, image_size):
        self.model = model.eval().requires_grad_(False)
        self.norms = []
        for name, layer in list(model.named_modules()):
            if isinstance(layer, nn.BatchNorm2d):
                path, attr = name.rsplit('.', 1) if '.' in name else ('', name)
                norm = PromptBatchNorm(layer)
                setattr(model.get_submodule(path), attr, norm)
                self.norms.append(norm)
        size = max(1, int(image_size * 0.01))
        start = (image_size - size) // 2
        self.patch = slice(start, start + size)
        weight = next(model.parameters())
        channels = next(layer.in_channels for layer in model.modules() if isinstance(layer, nn.Conv2d))
        self.prompt = nn.Parameter(weight.new_ones(1, channels, size, size))
        self.optimizer = torch.optim.Adam([self.prompt], lr=lr, betas=(0.9, 0.99))
        self.memory = deque(maxlen=40)

    def apply_prompt(self, spectrum):
        prompted = spectrum.clone()
        prompted[..., self.patch, self.patch] = spectrum[..., self.patch, self.patch] * self.prompt
        return torch.fft.ifft2(torch.fft.ifftshift(prompted, dim=(-2, -1))).real

    def __call__(self, image):
        spectrum = torch.fft.fftshift(torch.fft.fft2(image), dim=(-2, -1))
        key = spectrum[..., self.patch, self.patch].abs().flatten()
        with torch.no_grad():
            if len(self.memory) >= 16:
                keys, prompts = zip(*self.memory)
                similarities = F.cosine_similarity(torch.stack(keys), key.unsqueeze(0))
                scores, indices = similarities.topk(16)
                weights = (scores / 0.2).softmax(0).view(-1, 1, 1, 1, 1)
                self.prompt.copy_((weights * torch.stack(prompts)[indices]).sum(0))
            else:
                self.prompt.fill_(1.0)

        for layer in self.norms:
            layer.sample += 1
            layer.collect_loss = True
        self.optimizer.zero_grad(set_to_none=True)
        self.model(self.apply_prompt(spectrum))
        torch.stack([layer.loss for layer in self.norms]).mean().backward()
        self.optimizer.step()
        for layer in self.norms:
            layer.collect_loss = False
            del layer.loss
        with torch.no_grad():
            prediction = self.model(self.apply_prompt(spectrum))[0].sigmoid()
            self.memory.append((key, self.prompt.detach().clone()))
        return prediction


def build_adapter(method, model, image_size, lr=None, tent_entropy='binary', *,
                  sar_reset_threshold=0.2, vida_uncertainty='logit_var'):
    lr = DEFAULT_LR[method] if lr is None else lr
    if method == 'tent':
        return Tent(model, lr, entropy=tent_entropy)
    if method == 'vptta':
        return VPTTA(model, lr, image_size)
    if method == 'sar':
        return SAR(model, lr, reset_threshold=sar_reset_threshold)
    if method == 'vida':
        return ViDA(model, lr, uncertainty=vida_uncertainty)
    if method == 'cotta':
        return CoTTA(model, lr)
    raise KeyError(method)


def add_binary_adapter_arguments(parser):
    parser.add_argument('--method', choices=['source-only', *DEFAULT_LR], default='source-only')
    parser.add_argument('--adapt-lr', type=float)
    parser.add_argument('--sar-reset-threshold', type=float)
    parser.add_argument('--vida-uncertainty', choices=VIDA_UNCERTAINTIES)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)


def configure_binary_adapter(parser, config):
    if config.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    if config.method != 'source-only' and (config.backbone != 'resnet34' or config.batch_size != 1
                                           or config.out_ch != 1 or config.image_size < 64
                                           or config.image_size % 32):
        parser.error('Comparison adapters require binary ResUNet-34, batch size 1 and size divisible by 32 (>=64)')
    if config.adapt_lr is not None and (config.method == 'source-only'
                                        or not math.isfinite(config.adapt_lr) or config.adapt_lr <= 0):
        parser.error('--adapt-lr requires an adaptation method and a positive value')
    if config.sar_reset_threshold is not None and (config.method != 'sar'
                                                  or not 0 <= config.sar_reset_threshold <= math.log(2)):
        parser.error('--sar-reset-threshold requires --method sar and a value in [0, ln(2)]')
    if config.vida_uncertainty is not None and config.method != 'vida':
        parser.error('--vida-uncertainty requires --method vida')
    torch.set_num_threads(config.cpu_threads)


def build_binary_adapter(config, model):
    if config.method == 'source-only':
        return None
    options = {}
    if config.sar_reset_threshold is not None:
        options['sar_reset_threshold'] = config.sar_reset_threshold
    if config.vida_uncertainty is not None:
        options['vida_uncertainty'] = config.vida_uncertainty
    return build_adapter(config.method, model, config.image_size, config.adapt_lr, **options)
