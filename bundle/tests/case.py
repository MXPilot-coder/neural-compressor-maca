import importlib.util
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_versions():
    root = Path(__file__).resolve().parent / 'src' / 'neural_compressor'
    version_file = root / 'version.py'
    for package in ('common', 'torch'):
        name = 'neural_compressor.' + package + '.version'
        if name in sys.modules or (root / package / 'version.py').is_file():
            continue
        spec = importlib.util.spec_from_file_location(name, version_file)
        if spec is None or spec.loader is None:
            raise ImportError(str(version_file))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise


def _data(seed):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    x = torch.randn((5, 8), generator=g, device='cpu')
    w1 = torch.randn((16, 8), generator=g, device='cpu') * 0.2
    b1 = torch.randn((16,), generator=g, device='cpu') * 0.1
    w2 = torch.randn((8, 16), generator=g, device='cpu') * 0.2
    b2 = torch.randn((8,), generator=g, device='cpu') * 0.1
    return x, w1, b1, w2, b2


def _model(seed):
    _, w1, b1, w2, b2 = _data(seed)
    model = nn.Sequential(
        nn.Linear(8, 16, device='cuda'),
        nn.GELU(),
        nn.Linear(16, 8, device='cuda'),
    )
    with torch.no_grad():
        model[0].weight.copy_(w1)
        model[0].bias.copy_(b1)
        model[2].weight.copy_(w2)
        model[2].bias.copy_(b2)
    return model.train(False)


def _half_value(tensor):
    return tensor.to(torch.float16).to(torch.float64)


def _cpu_rtn(weight):
    groups = weight.float().reshape(weight.shape[0], -1, 4)
    peak = groups.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak) / 7.0
    codes = torch.round(groups / scale).clamp(-8, 7).to(torch.int32)
    stored_scale = _half_value(scale)
    recovered = _half_value(codes.double() * stored_scale)
    return recovered.reshape(weight.shape)


def _cpu_linear(x, weight, bias):
    operands = _half_value(x)
    recovered = _cpu_rtn(weight)
    products = operands.unsqueeze(1) * recovered.unsqueeze(0)
    accumulated = products.sum(dim=-1) + _half_value(bias)
    return _half_value(accumulated.float())


def reference(seed):
    x, w1, b1, w2, b2 = _data(seed)
    h = _cpu_linear(x, w1, b1)
    h = (0.5 * h * (1.0 + torch.erf(h / (2.0 ** 0.5)))).float()
    result = _cpu_linear(h, w2, b2)
    if result.shape != (5, 8) or result.is_cuda or not torch.isfinite(result).all():
        raise AssertionError('CPU 参考输出异常')
    return result.double()


def _packed_state(model, linear_type):
    result = {}
    for index in (0, 2):
        layer = model[index]
        if not isinstance(layer, linear_type):
            raise AssertionError(f'第 {index} 层未转换为 INCWeightOnlyLinear')
        if layer.bits != 4 or layer.group_size != 4:
            raise AssertionError(f'第 {index} 层量化配置不符')
        if not layer.use_optimum_format:
            raise AssertionError(f'第 {index} 层未使用预期的 Optimum 格式')
        for key in ('qweight', 'scales', 'qzeros', 'bias'):
            tensor = getattr(layer, key, None)
            if tensor is None:
                if key == 'qzeros':
                    continue
                raise AssertionError(f'第 {index} 层缺少 {key}')
            if not tensor.is_cuda:
                raise AssertionError(f'第 {index} 层的 {key} 未驻留 GPU')
            if key == 'qweight':
                if tensor.is_floating_point():
                    raise AssertionError('压缩权重必须使用整数存储')
                if tensor.numel() * tensor.element_size() * 8 != layer.in_features * layer.out_features * 4:
                    raise AssertionError('INT4 权重压缩尺寸异常')
            if key in ('scales', 'bias') and tensor.dtype != torch.float16:
                raise AssertionError(f'第 {index} 层的 {key} 实际精度为 {tensor.dtype}，与参考格式不符')
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise AssertionError(f'第 {index} 层的 {key} 含非有限值')
            result[(index, key)] = tensor.detach().clone()
    return result


def candidate(seed):
    _load_versions()
    from neural_compressor.torch.quantization.quantize import quantize
    from neural_compressor.torch.quantization.config import RTNConfig
    from neural_compressor.torch.algorithms.weight_only.modules import INCWeightOnlyLinear
    from neural_compressor.torch.algorithms.weight_only.save_load import load

    x = _data(seed)[0].to('cuda')
    model = _model(seed)
    config = RTNConfig(
        dtype='int', bits=4, use_sym=True, group_size=4, group_dim=1,
        use_full_range=False, use_mse_search=False, use_double_quant=False,
        use_layer_wise=False, white_list=[nn.Linear],
    )
    with torch.no_grad():
        quantized = quantize(model, config, inplace=False)
        if not getattr(quantized, 'is_quantized', False):
            raise AssertionError('量化入口未返回量化模型')
        if not isinstance(model[0], nn.Linear) or not isinstance(model[2], nn.Linear):
            raise AssertionError('非原地量化改变了原模型')
        before = _packed_state(quantized, INCWeightOnlyLinear)
        with tempfile.TemporaryDirectory(prefix='rtn_roundtrip_', dir='temp') as output_dir:
            quantized.save(output_dir=output_dir)
            for filename in ('quantized_weight.pt', 'qconfig.json'):
                artifact = Path(output_dir) / filename
                if not artifact.is_file() or artifact.stat().st_size == 0:
                    raise AssertionError(f'保存产物缺失或为空 {filename}')
            restored = load(
                output_dir,
                original_model=_model(seed),
                format='default',
                device='cuda',
            ).train(False)
            after = _packed_state(restored, INCWeightOnlyLinear)
            if before.keys() != after.keys():
                raise AssertionError('重载前后量化状态字段不同')
            for key, tensor in before.items():
                other = after[key]
                if tensor.dtype != other.dtype or not torch.equal(tensor, other):
                    raise AssertionError(f'重载改变了量化状态 {key}')
            y = restored(x)
            if y.shape != (5, 8) or not y.is_cuda or not torch.isfinite(y).all():
                raise AssertionError('候选输出必须是形状为 (5, 8) 的有限 GPU Tensor')
            if y.dtype != x.dtype:
                raise AssertionError('推理输出未恢复输入精度')
            original_y = quantized(x)
            if not torch.equal(y, original_y):
                raise AssertionError('保存重载前后的批量推理结果不一致')
            for index in (0, 2):
                if not restored[index].weight.is_cuda:
                    raise AssertionError('解包后的推理权重未驻留 GPU')
                if restored[index].weight.dtype != torch.float16:
                    raise AssertionError(f'第 {index} 层解包权重精度与参考格式不符')
            try:
                restored(torch.zeros((1, 7), device='cuda'))
            except RuntimeError:
                pass
            else:
                raise AssertionError('错误输入形状应触发 RuntimeError')
            torch.cuda.synchronize()
    return y.detach().double()
