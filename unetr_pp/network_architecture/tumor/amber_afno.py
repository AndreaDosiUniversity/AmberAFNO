import torch
from torch import nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_, to_3tuple
import math
import numpy as np
import torch.nn.functional as F
from unetr_pp.network_architecture.neural_network import SegmentationNetwork


class OverlapPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=1, embed_dim=768):
        super().__init__()
        if isinstance(img_size, int) :
            img_size = to_3tuple(img_size)
        if isinstance(patch_size, int) :
            patch_size = to_3tuple(patch_size)
        #img_size = to_3tuple(img_size)
        #patch_size = to_3tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.D, self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1], img_size[2]//patch_size[2]
        self.num_patches = self.D * self.H * self.W
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2))
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        #print("THE INITIAL X SHAPE IS: ", x.shape)
        # = x.permute(0, 4, 1, 2, 3) 
        x = self.proj(x)
        #print("THE X AFTER THE PROJ IS: ", x.shape)
        _, _, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.norm(x)
        return x, D, H, W
    

# class Attention(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
#         super().__init__()
#         assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

#         self.dim = dim
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = qk_scale or head_dim ** -0.5

#         self.q = nn.Linear(dim, dim, bias=qkv_bias)
#         self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#         self.sr_ratio = sr_ratio
#         if sr_ratio > 1:
#             self.sr = nn.Conv3d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
#             self.norm = nn.LayerNorm(dim)

#         self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             trunc_normal_(m.weight, std=.02)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
#         elif isinstance(m, nn.Conv3d):
#             fan_out = m.kernel_size[0] * m.kernel_size[1] *  m.kernel_size[2] * m.out_channels
#             fan_out //= m.groups
#             m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
#             if m.bias is not None:
#                 m.bias.data.zero_()

#     def forward(self, x, D, H, W ):
#         #print("THE X SHAPE IS ", x.shape)
#         B, N, C = x.shape
#         q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()

#         if self.sr_ratio > 1:
#             x_ = x.permute(0, 2, 1).contiguous().reshape(B, C, D, H, W).contiguous()
#             x_ = self.sr(x_).reshape(B, C, -1).contiguous().permute(0, 2, 1).contiguous()
#             x_ = self.norm(x_)
#             kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
#         else:
#             kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
#         k, v = kv[0], kv[1]

#         attn = (q @ k.transpose(-2, -1).contiguous()) * self.scale
#         attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)

#         x = (attn @ v).transpose(1, 2).contiguous().reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)

#         return x
  
class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, D, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).contiguous().view(B, C, D, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()

        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] *  m.kernel_size[2] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, D, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, D, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class AFNO3D(nn.Module):
    """
    A simple 3D extension of AFNO2D, operating over a 3D volume (D, H, W).
    
    Args:
      hidden_size:         channel dimension size (C).
      num_blocks:          how many blocks to use in the block-diagonal weight matrices
      sparsity_threshold:  lambda for softshrink
      hard_thresholding_fraction: fraction of highest frequencies to keep in the last dimension
      hidden_size_factor:  multiplier on the bottleneck dimension used in the two linear layers
    """
    def __init__(self,
                 hidden_size,
                 num_blocks=8,
                 sparsity_threshold=0.01,
                 hard_thresholding_fraction=1.0,
                 hidden_size_factor=1):
        super().__init__()
        assert hidden_size % num_blocks == 0, \
            f"hidden_size {hidden_size} should be divisble by num_blocks {num_blocks}"

        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.block_size = hidden_size // num_blocks
        self.sparsity_threshold = sparsity_threshold
        self.hard_thresholding_fraction = hard_thresholding_fraction
        self.hidden_size_factor = hidden_size_factor
        self.scale = 0.02

        # Two linear layers w1/b1 and w2/b2, each split over num_blocks
        # We'll apply these in the frequency domain, just like the 2D version.
        self.w1 = nn.Parameter(
            self.scale * torch.randn(2, num_blocks, self.block_size, self.block_size * hidden_size_factor)
        )
        self.b1 = nn.Parameter(
            self.scale * torch.randn(2, num_blocks, self.block_size * hidden_size_factor)
        )
        self.w2 = nn.Parameter(
            self.scale * torch.randn(2, num_blocks, self.block_size * hidden_size_factor, self.block_size)
        )
        self.b2 = nn.Parameter(
            self.scale * torch.randn(2, num_blocks, self.block_size)
        )

    def forward(self, x, spatial_size=None):
        """
        Expects x with shape: (B, N, C).
          - B is batch size
          - N = D*H*W (total number of voxels)
          - C = hidden_size (channels)

        If spatial_size is None, we assume a cube of size D=H=W = round(N^(1/3)).
        Otherwise, spatial_size = (D, H, W).
        """
        bias = x  # We'll do a residual connection at the end.

        # Save input dtype so we can restore it
        in_dtype = x.dtype
        x = x.float()

        B, N, C = x.shape
        if spatial_size is None:
            # Try to deduce a cubic dimension (for simplicity)
            D = int(round(N ** (1 / 3)))
            if D * D * D != N:
                raise ValueError(
                    f"N={N} not a perfect cube, please provide spatial_size=(D,H,W)."
                )
            H, W = D, D
        else:
            D, H, W = spatial_size
            if D * H * W != N:
                raise ValueError(
                    f"Product of spatial_size={spatial_size} does not match N={N}."
                )

        # Reshape input to 5D: (B, D, H, W, C)
        x = x.reshape(B, D, H, W, C)

        # Forward FFT in 3D (real-to-half-complex), norm="ortho" for normalizing
        x = torch.fft.rfftn(x, dim=(1, 2, 3), norm="ortho")  # => (B, D, H, W//2+1, C) as a complex tensor

        # Now split the channel dimension into (num_blocks, block_size)
        # so the shape becomes: (B, D, H, W//2+1, num_blocks, block_size)
        x = x.reshape(B, x.shape[1], x.shape[2], x.shape[3], self.num_blocks, self.block_size)

        # We'll only apply transforms on the last freq dimension (like the 2D case).
        # The dimension for the last freq is x.shape[3], i.e. W//2+1.
        total_modes = x.shape[3]
        kept_modes = int(total_modes * self.hard_thresholding_fraction)

        # We'll create placeholders for o1_real/imag and o2_real/imag with the updated shape
        # after the linear expansions along the channel dimension.
        o1_shape = (B, x.shape[1], x.shape[2], x.shape[3], self.num_blocks, self.block_size * self.hidden_size_factor)
        o2_shape = (B, x.shape[1], x.shape[2], x.shape[3], self.num_blocks, self.block_size)

        o1_real = torch.zeros(o1_shape, device=x.device)
        o1_imag = torch.zeros(o1_shape, device=x.device)
        o2_real = torch.zeros(o2_shape, device=x.device)
        o2_imag = torch.zeros(o2_shape, device=x.device)

        # Real/imag parts of x
        x_real = x.real
        x_imag = x.imag

        # -- 1st linear transform + ReLU --
        #   o1_real = ReLU( x_real * W1_real - x_imag * W1_imag + b1_real )
        #   o1_imag = ReLU( x_imag * W1_real + x_real * W1_imag + b1_imag )
        # We apply this only on frequencies up to kept_modes in the last dimension
        # (same pattern as the 2D version).
        o1_real[:, :, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x_real[:, :, :, :kept_modes], self.w1[0])
            - torch.einsum("...bi,bio->...bo", x_imag[:, :, :, :kept_modes], self.w1[1])
            + self.b1[0]
        )
        o1_imag[:, :, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x_imag[:, :, :, :kept_modes], self.w1[0])
            + torch.einsum("...bi,bio->...bo", x_real[:, :, :, :kept_modes], self.w1[1])
            + self.b1[1]
        )

        # -- 2nd linear transform (no ReLU, just add bias) --
        #   o2_real =  o1_real * W2_real - o1_imag * W2_imag + b2_real
        #   o2_imag =  o1_imag * W2_real + o1_real * W2_imag + b2_imag
        o2_real[:, :, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_real[:, :, :, :kept_modes], self.w2[0])
            - torch.einsum("...bi,bio->...bo", o1_imag[:, :, :, :kept_modes], self.w2[1])
            + self.b2[0]
        )
        o2_imag[:, :, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_imag[:, :, :, :kept_modes], self.w2[0])
            + torch.einsum("...bi,bio->...bo", o1_real[:, :, :, :kept_modes], self.w2[1])
            + self.b2[1]
        )

        # Merge real and imaginary parts back. Shape is still 6D, so stack along last dim=...
        x = torch.stack([o2_real, o2_imag], dim=-1)

        # Soft-shrink across the real/imag dimension
        x = F.softshrink(x, lambd=self.sparsity_threshold)

        # Convert back to a complex tensor
        x = torch.view_as_complex(x)  # shape: (B, D, H, W//2+1, num_blocks, block_size)

        # Reshape back to (B, D, H, W//2+1, C) for the inverse FFT
        x = x.reshape(B, D, H, x.shape[3], C)

        # Inverse FFT to get back to real space
        x = torch.fft.irfftn(x, s=(D, H, W), dim=(1, 2, 3), norm="ortho")  # => (B, D, H, W, C) real

        # Finally, reshape to (B, N, C)
        x = x.reshape(B, N, C).to(in_dtype)

        # Residual connection
        return x + bias


    
class AFNOBlock(nn.Module):
    """ Replaces self-attention in the original Block with AFNO3D. """

    def __init__(
        self, 
        dim: int,
        # The rest of these are leftover from the original attention-based code:
        # Below are other hyperparams for the AFNO
        sparsity_threshold=0.01,
        hard_thresholding_fraction=1.0,
        hidden_size_factor=1
    ):
        super().__init__()
        self.dim = dim

        # Create the AFNO3D module in place of multi-head attention
        self.afno = AFNO3D(
            hidden_size=dim,             # must match the embedding dimension
            num_blocks=8,                # or however many frequency blocks you want
            sparsity_threshold=sparsity_threshold,
            hard_thresholding_fraction=hard_thresholding_fraction,
            hidden_size_factor=hidden_size_factor
        )

    def forward(self, x, D, H, W):
        # x is shape (B, N, C)
        # Just pass it through AFNO3D
        # AFNO3D will do x -> frequency domain -> x plus the residual inside
        # BUT if you want a "clean" replacement, you can do a manual residual
        # the same way 'Attention' does:
        
        return self.afno(x, spatial_size=(D, H, W))

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, 
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, 
                 norm_layer=nn.LayerNorm, sr_ratio=1):

        super().__init__()
        self.norm1 = norm_layer(dim)
        
        # Instead of self.attn = Attention(...):
        # we do self.attn = AFNOBlock(...) 
        self.afno_block = AFNOBlock(
            dim=dim, 
            sparsity_threshold=0.01,
            hard_thresholding_fraction=1.0,
            hidden_size_factor=1,
            # optional: pass anything else 
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = Mlp(
            in_features=dim, 
            hidden_features=mlp_hidden_dim, 
            act_layer=act_layer, 
            drop=drop
        )

    def forward(self, x, D, H, W):
        # typical Transformer block structure:
        x = self.drop_path(self.afno_block(self.norm1(x), D, H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), D, H, W))
        return x


class MixVisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=1, num_classes=1000, embed_dims=[64, 128, 256, 512],
                 num_heads=[1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1]):
        super().__init__()
        assert isinstance(img_size, int) or (isinstance(img_size, tuple) and len(img_size) == 3), f"the image {img_size} is the type of {type(img_size)}. It has to be int or tuple of 3 int"
        self.num_classes = num_classes
        self.depths = depths

        # patch_embed
        if isinstance(img_size, int):
            #the original was patch 7 and stride 4
            self.patch_embed1 = OverlapPatchEmbed(img_size=img_size, patch_size=3, stride=1, in_chans=in_chans,
                                              embed_dim=embed_dims[0])
            self.patch_embed2 = OverlapPatchEmbed(img_size=img_size // 2, patch_size=3, stride=1, in_chans=embed_dims[0],
                                              embed_dim=embed_dims[1])
            self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 2, patch_size=2, stride=2, in_chans=embed_dims[1],
                                              embed_dim=embed_dims[2])
            self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=2, stride=1, in_chans=embed_dims[2],
                                              embed_dim=embed_dims[3])
            
        elif isinstance(img_size, tuple):
            self.patch_embed1 = OverlapPatchEmbed(img_size=(img_size[0]//2, img_size[1]//2, img_size[2]//2), patch_size=(3, 5, 5), stride=2, in_chans=in_chans,
                                              embed_dim=embed_dims[0])
            self.patch_embed2 = OverlapPatchEmbed(img_size=(img_size[0] // 4, img_size[1] //4, img_size[2]//4), patch_size=3, stride=2, in_chans=embed_dims[0],
                                              embed_dim=embed_dims[1])
            self.patch_embed3 = OverlapPatchEmbed(img_size=(img_size[0] // 8, img_size[1]//8, img_size[2]//8), patch_size=3, stride=2, in_chans=embed_dims[1],
                                              embed_dim=embed_dims[2])
            self.patch_embed4 = OverlapPatchEmbed(img_size=(img_size[0] // 16, img_size[1]//16, img_size[2]//16), patch_size=3, stride=2, in_chans=embed_dims[2],
                                              embed_dim=embed_dims[3])

        # transformer encoder
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        cur = 0
        self.block1 = nn.ModuleList([Block(
            dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0], qkv_bias=qkv_bias, qk_scale=qk_scale,

            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])
            for i in range(depths[0])])
        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]
        self.block2 = nn.ModuleList([Block(
            dim=embed_dims[1], num_heads=num_heads[1], mlp_ratio=mlp_ratios[1], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[1])
            for i in range(depths[1])])
        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]
        self.block3 = nn.ModuleList([Block(
            dim=embed_dims[2], num_heads=num_heads[2], mlp_ratio=mlp_ratios[2], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[2])
            for i in range(depths[2])])
        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]
        self.block4 = nn.ModuleList([Block(
            dim=embed_dims[3], num_heads=num_heads[3], mlp_ratio=mlp_ratios[3], qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[cur + i], norm_layer=norm_layer,
            sr_ratio=sr_ratios[3])
            for i in range(depths[3])])
        self.norm4 = norm_layer(embed_dims[3])

        # classification head
        # self.head = nn.Linear(embed_dims[3], num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv3d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    # def init_weights(self, pretrained=None):
    #     if isinstance(pretrained, str):
    #         logger = get_root_logger()
    #         load_checkpoint(self, pretrained, map_location='cpu', strict=False, logger=logger)

    def reset_drop_path(self, drop_path_rate):
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        cur = 0
        for i in range(self.depths[0]):
            self.block1[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[0]
        for i in range(self.depths[1]):
            self.block2[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[1]
        for i in range(self.depths[2]):
            self.block3[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[2]
        for i in range(self.depths[3]):
            self.block4[i].drop_path.drop_prob = dpr[cur + i]

    def freeze_patch_emb(self):
        self.patch_embed1.requires_grad = False

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}  # has pos_embed may be better

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x):
        B = x.shape[0]
        outs = []

        # stage 1
        x, D, H, W = self.patch_embed1(x)
        for i, blk in enumerate(self.block1):
            x = blk(x, D, H, W)
        x = self.norm1(x)
        x = x.reshape(B, D, H, W, -1).contiguous().permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)

        # stage 2
        x, D, H, W = self.patch_embed2(x)
        for i, blk in enumerate(self.block2):
            x = blk(x, D, H, W)
        x = self.norm2(x)
        x = x.reshape(B, D, H, W, -1).contiguous().permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)

        # stage 3
        x, D, H, W = self.patch_embed3(x)
        for i, blk in enumerate(self.block3):
            x = blk(x, D, H, W)
        x = self.norm3(x)
        x = x.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)

        # stage 4
        x, D, H, W = self.patch_embed4(x)
        for i, blk in enumerate(self.block4):
            x = blk(x, D, H, W)
        x = self.norm4(x)
        x = x.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3).contiguous()
        outs.append(x)

        return outs

    def forward(self, x):
        x = self.forward_features(x)
        # x = self.head(x)

        return x

class MLP(nn.Module):
    """
    Linear Embedding
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.proj(x)
        return x
    
class SegFormerHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """
    def __init__(self, feature_strides, img_size, in_channels=[64, 128, 320, 512] ,embedding_dim = 768, num_classes=19, dropout_ratio=0.1):
        super().__init__()
        self.in_channels = in_channels
        assert len(feature_strides) == len(self.in_channels)
        assert min(feature_strides) == feature_strides[0]
        self.feature_strides = feature_strides
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.dropout_ratio = dropout_ratio
        self.dropout = nn.Dropout(self.dropout_ratio)
        self.image_size = img_size


        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = self.in_channels

        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_fuse = nn.Sequential(
            nn.Conv3d(embedding_dim*4, embedding_dim, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm3d(embedding_dim)
        )
        #self.reduce_dim = 
        #self.proj = nn.Linear((self.image_size[0]//2+1)*(self.image_size[1]//2 +1)**2, (self.image_size[1]//2 +1)**2)
        # self.dense_conv = nn.Sequential(
        #     nn.Conv3d(embedding_dim, self.num_classes, kernel_size = 1),
        #     nn.ReLU(),
        #     nn.BatchNorm3d(self.num_classes)
        # )
        self.dense_deconv =  nn.Sequential(
             nn.ConvTranspose3d(embedding_dim, self.num_classes, kernel_size = 2, stride = 2, padding = 0, output_padding=0, bias=False),
             nn.BatchNorm3d(self.num_classes),
             nn.ReLU(),
        )
        self.linear_pred = nn.Conv3d(self.num_classes, self.num_classes, kernel_size = 1 , bias=False)
        #self.linear_pred = nn.Conv3d(embedding_dim, self.num_classes, kernel_size = 1 , bias=False)

    def resize(self, input, size=None, scale_factor=None, mode='nearest', align_corners=None):
            return F.interpolate(input, size, scale_factor, mode, align_corners)

    def forward(self, x):
        
        c1, c2, c3, c4 = x
        ############## MLP decoder on C1-C4 ###########
        n, _, d, h, w = c4.shape
        _c4 = self.linear_c4(c4).permute(0,2,1).contiguous().reshape(n, -1, c4.shape[2], c4.shape[3], c4.shape[4])
        _c4 = self.resize(_c4, size=c1.size()[2:],mode='trilinear',align_corners=False)

        _c3 = self.linear_c3(c3).permute(0,2,1).contiguous().reshape(n, -1, c3.shape[2], c3.shape[3], c3.shape[4])
        _c3 = self.resize(_c3, size=c1.size()[2:],mode='trilinear',align_corners=False)

        _c2 = self.linear_c2(c2).permute(0,2,1).contiguous().reshape(n, -1, c2.shape[2], c2.shape[3], c2.shape[4])
        _c2 = self.resize(_c2, size=c1.size()[2:],mode='trilinear',align_corners=False)

        _c1 = self.linear_c1(c1).permute(0,2,1).contiguous().reshape(n, -1, c1.shape[2], c1.shape[3], c1.shape[4])

        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        x = self.dropout(_c)
        #print("THE SIZE BEFORE THE REDUCE DIM IS ", x.shape)
        #this last layer reduce the spectral dimension and perform a dense prediction at the same time
        #x = self.linear_pred(x)
        #x = torch.mean(x, dim=2)
        #x = self.resize(x, size=self.image_size, mode='trilinear',align_corners=False)
        x = self.dense_deconv(x)
        x = self.linear_pred(x)
        return x
    

class AmberThreeDimAFNO(SegmentationNetwork):
    def __init__(self, img_size=(200,224,224), patch_size=4, in_chans=1, num_classes=1000, 
                 embed_dims=[64, 128, 256, 512],
                 num_heads=[1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=True, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm,
                 depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1]):
        super().__init__()
        self.num_classes = num_classes
        # self.reduce_input = nn.Sequential(nn.Conv3d(in_chans, in_chans, kernel_size = 6, stride = 3, bias=True),
        #                                   nn.ReLU()
        # )
        self.encoder = MixVisionTransformer(img_size=img_size, patch_size=patch_size, in_chans=in_chans, num_classes=num_classes, embed_dims=embed_dims,
                 num_heads=num_heads, mlp_ratios=mlp_ratios, qkv_bias=qkv_bias, qk_scale=qk_scale, drop_rate=drop_rate,
                 attn_drop_rate=attn_drop_rate, drop_path_rate=drop_path_rate, norm_layer=norm_layer,
                 depths=depths, sr_ratios=sr_ratios)
        self.decoder = SegFormerHead(feature_strides=[2,4, 8, 16],img_size=img_size, in_channels=embed_dims ,embedding_dim = embed_dims[-1], num_classes=num_classes)
        #self.linear_pred = nn.Conv3d(self.num_classes, self.num_classes, kernel_size = 1 , bias=False)
        # self.deconv = nn.Sequential(nn.ConvTranspose3d(
        #     in_channels=num_classes,
        #     out_channels=num_classes,
        #     kernel_size=(2, 2, 2),  # or (2, 2, 2), etc. depends on how much you need to upscale
        #     stride=(2, 2, 2),
        #     padding=(0, 0, 0),
        #     output_padding=(0, 0, 0),
        #     bias=False
        # ),
        #     nn.BatchNorm3d(num_classes),
        #     nn.ReLU()    
        # )

    def resize(self, input, size=None, scale_factor=None, mode='nearest', align_corners=None):
        return F.interpolate(input, size, scale_factor, mode, align_corners)
    # def reduce_input(self, input):
    #     return F.interpolate( input,  scale_factor=(0.4, 0.3, 0.3),  mode='trilinear', align_corners=False)

    def forward(self, input):
        #x = self.reduce_input(input)
        x = self.encoder(input)
        x = self.decoder(x)
        ## this is as 4th experiment ##
        #x = self.deconv(x)
        #x = self.deconv(x)
        #x = self.resize(x, size=input.size()[2:],mode='trilinear',align_corners=False)
        #this klayer is added in the third experiment
        #x = self.linear_pred(x)
        return x
     