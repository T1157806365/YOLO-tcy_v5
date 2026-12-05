"""Linear, zero-padded, per-ROI multichannel correlation (FP32).
Equivalent to grouped F.conv2d(..., padding=radius), not phase correlation.
"""
import torch


def _fast_length(n):
    # Smallest >= n with only 2, 3, 5 factors; no SciPy dependency.
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


def prepare_fft(image, radius):
    """image: [N,C,H,W]; cache the search feature spectrum across scales."""
    h, w = image.shape[-2:]
    shape = (_fast_length(h + 2 * radius), _fast_length(w + 2 * radius))
    with torch.autocast(device_type=image.device.type, enabled=False):
        spectrum = torch.fft.rfft2(image.float(), s=shape)
    return spectrum, shape, (h, w), radius


def correlate_fft(cache, kernel):
    """kernel: [N,C,2r+1,2r+1]; result: [N,H,W]."""
    spectrum, shape, (h, w), radius = cache
    if kernel.shape[:2] != spectrum.shape[:2] or kernel.shape[-2:] != (2*radius+1, 2*radius+1):
        raise ValueError('FFT correlation shape mismatch')
    with torch.autocast(device_type=kernel.device.type, enabled=False):
        kernel_fft = torch.fft.rfft2(kernel.float(), s=shape)
        # Reduce channels before the inverse transform; preserve autograd.
        corr = torch.fft.irfft2((spectrum * kernel_fft.conj()).sum(1), s=shape)
        # FFT returns lag zero at index zero. Move it to the conv2d center.
        return torch.roll(corr, shifts=(radius, radius), dims=(-2, -1))[..., :h, :w].contiguous()


def selftest(device='cpu'):
    import torch.nn.functional as F
    from copy import deepcopy
    # Include non-square shapes, boundary impulses, valid-mask normalization,
    # forward parity and input/kernel gradient parity for 7x7 and 15x15.
    torch.manual_seed(7)
    if device == 'cpu':
        torch.set_num_threads(2)
    for r in (3, 7):
        n,c,h,w = 2,4,19,23
        x = torch.randn(n,c,h,w,device=device,requires_grad=True)
        k = torch.randn(n,c,2*r+1,2*r+1,device=device,requires_grad=True)
        direct = F.conv2d(x.reshape(1,n*c,h,w),k,padding=r,groups=n).reshape(n,h,w)
        fft = correlate_fft(prepare_fft(x,r),k)
        torch.testing.assert_close(fft,direct,rtol=3e-4,atol=2e-4)
        probe = torch.randn_like(direct)
        gd = torch.autograd.grad((direct*probe).sum(),(x,k),retain_graph=True)
        gf = torch.autograd.grad((fft*probe).sum(),(x,k))
        for a,b in zip(gd,gf):
            torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-4)
        valid = torch.zeros(n,1,h,w,device=device); valid[...,2:8,1:7]=1
        weight = torch.rand(n,1,2*r+1,2*r+1,device=device)
        norm = F.conv2d(valid.reshape(1,n,h,w),weight,padding=r,groups=n).reshape(n,h,w)
        norm_fft = correlate_fft(prepare_fft(valid,r),weight)
        torch.testing.assert_close(norm_fft,norm,rtol=3e-4,atol=2e-4)
        impulse = torch.zeros(1,1,h,w,device=device); impulse[...,0,0]=1
        kern = torch.zeros(1,1,2*r+1,2*r+1,device=device);kern[...,r,r]=1
        torch.testing.assert_close(correlate_fft(prepare_fft(impulse,r),kern),impulse[:,0],rtol=0,atol=1e-6)
        print(f'[PASS] {2*r+1}x{2*r+1} FFT vs conv forward/gradient/mask/boundary; max abs error={(fft-direct).abs().max().item():.3g}',flush=True)

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');args=p.parse_args();selftest(args.device)
