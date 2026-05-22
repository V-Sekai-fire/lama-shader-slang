import sys
sys.path.insert(0, '/Users/ernest.lee/Desktop/lama/tinygrad')

from tinygrad import Tensor, nn
import numpy as np

class Identity:
    def __call__(self, x):
        return x

class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class AvgPool2d:
    def __init__(self, kernel_size, stride=None):
        if isinstance(kernel_size, int):
            self.kernel_size = (kernel_size, kernel_size)
        else:
            self.kernel_size = kernel_size
        if stride is None:
            self.stride = self.kernel_size
        elif isinstance(stride, int):
            self.stride = (stride, stride)
        else:
            self.stride = stride
    def __call__(self, x):
        return x.avg_pool2d(self.kernel_size, self.stride)

class ReflectionPad2d:
    def __init__(self, padding):
        self.padding = padding
    def __call__(self, x):
        p = self.padding
        x = x.pad((p, p, 0, 0), mode='reflect')
        x = x.pad((0, 0, p, p), mode='reflect')
        return x

class FourierUnit:
    def __init__(self, in_channels, out_channels, groups=1, fft_norm='ortho'):
        self.groups = groups
        self.fft_norm = fft_norm
        self.conv_layer = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1,
                                      stride=1, padding=0, groups=self.groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = Tensor.relu

    def __call__(self, x):
        batch = x.shape[0]
        c, h, w = x.shape[1], x.shape[2], x.shape[3]

        # Numpy fallback for FFT
        np_x = x.numpy()
        ffted = np.fft.rfftn(np_x, axes=(-2, -1), norm=self.fft_norm)
        real = ffted.real
        imag = ffted.imag
        # Stack to (batch, c, 2, h, w/2+1)
        stacked = np.stack([real, imag], axis=2)
        # Reshape to (batch, c*2, h, w/2+1)
        stacked = stacked.reshape(batch, -1, stacked.shape[-2], stacked.shape[-1])
        # Convert back to tinygrad Tensor
        ffted_t = Tensor(stacked)

        # Apply conv + bn + relu in frequency domain
        ffted_t = self.conv_layer(ffted_t)
        ffted_t = self.relu(self.bn(ffted_t))

        # Reshape back to (batch, c, 2, h, w/2+1)
        out_c = ffted_t.shape[1] // 2
        ffted_np = ffted_t.numpy()
        ffted_np = ffted_np.reshape(batch, out_c, 2, ffted_np.shape[-2], ffted_np.shape[-1])
        # Move axis back: (batch, c, h, w/2+1, 2)
        ffted_np = np.moveaxis(ffted_np, 2, -1)
        # Reconstruct complex
        complex_ffted = ffted_np[..., 0] + 1j * ffted_np[..., 1]
        # IFFT
        output = np.fft.irfftn(complex_ffted, s=(h, w), axes=(-2, -1), norm=self.fft_norm)
        return Tensor(output)

class SpectralTransform:
    def __init__(self, in_channels, out_channels, stride=1, groups=1, enable_lfu=False, **fu_kwargs):
        self.enable_lfu = enable_lfu
        if stride == 2:
            self.downsample = AvgPool2d(kernel_size=(2, 2), stride=2)
        else:
            self.downsample = Identity()
        self.stride = stride
        # Direct attributes to match PyTorch nn.Sequential state-dict naming
        self.conv1_0 = nn.Conv2d(in_channels, out_channels // 2, kernel_size=1, groups=groups, bias=False)
        self.conv1_1 = nn.BatchNorm2d(out_channels // 2)
        self.fu = FourierUnit(out_channels // 2, out_channels // 2, groups, **fu_kwargs)
        if self.enable_lfu:
            self.lfu = FourierUnit(out_channels // 2, out_channels // 2, groups)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=1, groups=groups, bias=False)

    def __call__(self, x):
        x = self.downsample(x)
        x = Tensor.relu(self.conv1_1(self.conv1_0(x)))
        output = self.fu(x)

        if self.enable_lfu:
            n, c, h, w = x.shape
            split_no = 2
            split_s = h // split_no
            xs = x[:, :c // 4]
            xs_pieces = [xs[:, :, i*split_s:(i+1)*split_s, :] for i in range(split_no)]
            xs = Tensor.cat(*xs_pieces, dim=1)
            xs_pieces = [xs[:, :, :, i*split_s:(i+1)*split_s] for i in range(split_no)]
            xs = Tensor.cat(*xs_pieces, dim=1)
            xs = self.lfu(xs)
            xs = xs.repeat(1, 1, split_no, split_no)
        else:
            xs = 0

        output = self.conv2(x + output + xs)
        return output

class ConcatTupleLayer:
    def __call__(self, x):
        if not isinstance(x, tuple):
            return x
        x_l, x_g = x
        if x_g is None or (isinstance(x_g, int) and x_g == 0):
            return x_l
        return x_l.cat(x_g, dim=1)

class FFC:
    def __init__(self, in_channels, out_channels, kernel_size,
                 ratio_gin, ratio_gout, stride=1, padding=0,
                 dilation=1, groups=1, bias=False, enable_lfu=True,
                 padding_type='reflect', **spectral_kwargs):
        assert stride == 1 or stride == 2
        self.stride = stride

        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout
        self.global_in_num = in_cg

        if in_cl == 0 or out_cl == 0:
            self.convl2l = Identity()
        else:
            self.convl2l = nn.Conv2d(in_cl, out_cl, kernel_size, stride, padding, dilation, groups, bias)

        if in_cl == 0 or out_cg == 0:
            self.convl2g = Identity()
        else:
            self.convl2g = nn.Conv2d(in_cl, out_cg, kernel_size, stride, padding, dilation, groups, bias)

        if in_cg == 0 or out_cl == 0:
            self.convg2l = Identity()
        else:
            self.convg2l = nn.Conv2d(in_cg, out_cl, kernel_size, stride, padding, dilation, groups, bias)

        if in_cg == 0 or out_cg == 0:
            self.convg2g = Identity()
        else:
            self.convg2g = SpectralTransform(in_cg, out_cg, stride, 1 if groups == 1 else groups // 2, enable_lfu, **spectral_kwargs)

    def __call__(self, x):
        if isinstance(x, tuple):
            x_l, x_g = x
        else:
            x_l = x
            x_g = None

        out_xl = 0
        out_xg = 0

        if self.ratio_gout != 1:
            g2l = self.convg2l(x_g) if x_g is not None else 0
            out_xl = self.convl2l(x_l) + g2l

        if self.ratio_gout != 0:
            l2g = self.convl2g(x_l)
            g2g = self.convg2g(x_g) if x_g is not None else 0
            out_xg = l2g + g2g

        return (out_xl, out_xg)

class FFC_BN_ACT:
    def __init__(self, in_channels, out_channels,
                 kernel_size, ratio_gin, ratio_gout,
                 stride=1, padding=0, dilation=1, groups=1, bias=False,
                 norm_layer=nn.BatchNorm2d,
                 activation_layer=Tensor.relu,
                 padding_type='reflect',
                 enable_lfu=True, **kwargs):
        self.ffc = FFC(in_channels, out_channels, kernel_size,
                       ratio_gin, ratio_gout, stride, padding, dilation,
                       groups, bias, enable_lfu, padding_type=padding_type, **kwargs)
        global_channels = int(out_channels * ratio_gout)

        if ratio_gout == 1:
            self.bn_l = Identity()
            self.act_l = Identity()
        else:
            self.bn_l = norm_layer(out_channels - global_channels)
            self.act_l = activation_layer

        if ratio_gout == 0:
            self.bn_g = Identity()
            self.act_g = Identity()
        else:
            self.bn_g = norm_layer(global_channels)
            self.act_g = activation_layer

    def __call__(self, x):
        x_l, x_g = self.ffc(x)
        if not isinstance(self.act_l, Identity):
            x_l = self.act_l(self.bn_l(x_l))
        if not isinstance(self.act_g, Identity):
            x_g = self.act_g(self.bn_g(x_g))
        return (x_l, x_g)

class FFCResnetBlock:
    def __init__(self, dim, padding_type='reflect',
                 ratio_gin=0.5, ratio_gout=0.5,
                 activation_layer=Tensor.relu,
                 dilation=1, enable_lfu=True, **kwargs):
        self.conv1 = FFC_BN_ACT(dim, dim, kernel_size=3, padding=dilation, dilation=dilation,
                                ratio_gin=ratio_gin, ratio_gout=ratio_gout,
                                activation_layer=activation_layer,
                                padding_type=padding_type,
                                enable_lfu=enable_lfu, **kwargs)
        self.conv2 = FFC_BN_ACT(dim, dim, kernel_size=3, padding=dilation, dilation=dilation,
                                ratio_gin=ratio_gout, ratio_gout=ratio_gout,
                                activation_layer=activation_layer,
                                padding_type=padding_type,
                                enable_lfu=enable_lfu, **kwargs)

    def __call__(self, x):
        if isinstance(x, tuple):
            x_l, x_g = x
            id_l, id_g = x_l, x_g
        else:
            x_l = x
            x_g = None
            id_l, id_g = x_l, x_g

        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))

        x_l = id_l + x_l
        if id_g is not None and not (isinstance(id_g, int) and id_g == 0):
            x_g = id_g + x_g
        else:
            x_g = None if id_g is None else id_g

        return (x_l, x_g)

class FFCResNetGenerator:
    def __init__(self, input_nc=4, output_nc=3,
                 ngf=64, n_downsampling=3, n_blocks=9,
                 max_features=1024,
                 ratio_in=0.5, ratio_out=0.5,
                 init_conv_kwargs=None,
                 downsample_conv_kwargs=None,
                 resnet_conv_kwargs=None,
                 add_out_act='sigmoid'):
        if init_conv_kwargs is None:
            init_conv_kwargs = {}
        if downsample_conv_kwargs is None:
            downsample_conv_kwargs = {}
        if resnet_conv_kwargs is None:
            resnet_conv_kwargs = {}

        # Match checkpoint: first layer has no global branch
        init_conv_kwargs = dict(init_conv_kwargs)
        init_conv_kwargs.setdefault('ratio_gout', 0.0)

        model = []

        # Initial conv
        model.append(ReflectionPad2d(3))
        model.append(FFC_BN_ACT(input_nc, ngf, kernel_size=7, padding=0,
                                ratio_gin=0,
                                **init_conv_kwargs))

        # Downsample
        for i in range(n_downsampling):
            mult = 2 ** i
            in_ch = min(max_features, ngf * mult)
            out_ch = min(max_features, ngf * mult * 2)
            if i == n_downsampling - 1:
                # Last downsample transitions to global branch
                cur_conv_kwargs = dict(downsample_conv_kwargs)
                cur_conv_kwargs['ratio_gout'] = resnet_conv_kwargs.get('ratio_gin', ratio_in)
            else:
                cur_conv_kwargs = dict(downsample_conv_kwargs)
                cur_conv_kwargs.setdefault('ratio_gout', 0.0)

            cur_conv_kwargs.setdefault('ratio_gin', 0.0)
            model.append(FFC_BN_ACT(in_ch, out_ch, kernel_size=3, stride=2, padding=1,
                                      **cur_conv_kwargs))

        # ResNet blocks
        mult = 2 ** n_downsampling
        feats_num = min(max_features, ngf * mult)
        for i in range(n_blocks):
            block_kwargs = dict(resnet_conv_kwargs)
            block_kwargs.setdefault('enable_lfu', False)
            model.append(FFCResnetBlock(feats_num, ratio_gin=ratio_in, ratio_gout=ratio_out,
                                        **block_kwargs))

        # Merge local/global paths before upsampling
        model.append(ConcatTupleLayer())

        # Upsample
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            in_ch = min(max_features, ngf * mult)
            out_ch = min(max_features, int(ngf * mult / 2))
            model.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, output_padding=1))
            model.append(nn.BatchNorm2d(out_ch))
            model.append(Tensor.relu)

        # Final conv
        model.append(ReflectionPad2d(3))
        model.append(nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0))
        if add_out_act == 'sigmoid':
            model.append(Tensor.sigmoid)
        elif add_out_act == 'tanh' or add_out_act is True:
            model.append(Tensor.tanh)

        self.model = model
        self.add_out_act = add_out_act

    def __call__(self, x):
        for layer in self.model:
            x = layer(x)
        return x


def load_lama_weights(model, checkpoint_path):
    """Load big-lama safetensors checkpoint into tinygrad model."""
    state_dict = nn.state.safe_load(checkpoint_path)

    # Strip generator. prefix and remap PyTorch Sequential naming
    remapped = {}
    for k, v in state_dict.items():
        k = k.replace('generator.', '')
        # PyTorch nn.Sequential uses .0., .1. but our model uses conv1_0, conv1_1
        k = k.replace('.conv1.0.', '.conv1_0.')
        k = k.replace('.conv1.1.', '.conv1_1.')
        k = k.replace('.conv2.0.', '.conv2_0.')
        k = k.replace('.conv2.1.', '.conv2_1.')
        remapped[k] = v

    nn.state.load_state_dict(model, remapped, strict=True)
    return model

if __name__ == "__main__":
    # Create model matching checkpoint architecture
    model = FFCResNetGenerator(input_nc=4, output_nc=3, ngf=64,
                               n_downsampling=3, n_blocks=18,
                               ratio_in=0.75, ratio_out=0.75,
                               init_conv_kwargs={'ratio_gout': 0.0},
                               downsample_conv_kwargs={'ratio_gout': 0.0},
                               resnet_conv_kwargs={'enable_lfu': False},
                               add_out_act='sigmoid')

    # Load pretrained weights
    load_lama_weights(model, '/Users/ernest.lee/Desktop/lama/big-lama.safetensors')
    print("Weights loaded successfully!")

    # Test with random input: (N=1, C=4, H=256, W=256)
    x = Tensor.randn(1, 4, 256, 256)
    print(f"Input shape: {x.shape}")

    # Forward pass
    out = model(x)
    print(f"Output shape: {out.shape}")

    # Verify output range (sigmoid should be [0, 1])
    out_min = out.min().item()
    out_max = out.max().item()
    print(f"Output min: {out_min:.4f}, max: {out_max:.4f}")
    print("SUCCESS: LaMa model with pretrained weights runs on tinygrad CPU backend")
