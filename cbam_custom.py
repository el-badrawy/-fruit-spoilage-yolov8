# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Attention block (CBAM) added to the YOLOv8-cls backbone - our project modification.

الملف ده هو التعديل الأساسي في المشروع: بنكتب بلوك انتباه (CBAM) من الصفر،
وبنركّبه في هيكل الـ YOLOv8n-cls عن طريق ملف الـ yaml اللي جانبه.

CBAM = Convolutional Block Attention Module
  - Channel attention: بتقول للموديل "أي قنوات (features) أهم؟"
  - Spatial attention: بتقول للموديل "أي جزء من الصورة أهم؟"
"""

import torch
import torch.nn as nn

__all__ = ("CBAMCustom",)


class ChannelAttention(nn.Module):
    """Channel attention: يضغط كل قناة لرقم واحد، ويتعلم يوزن أهمية كل قناة."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)  # نقلل القنوات مؤقتًا لتوفير الحساب
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))   # متوسط كل قناة
        max_out = self.mlp(self.max_pool(x))   # أقصى قيمة في كل قناة
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial attention: يتعلم أي منطقة في الصورة تستاهل تركيز أكتر."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)      # متوسط على مستوى القنوات
        max_out = torch.max(x, dim=1, keepdim=True)[0]    # أقصى قيمة على مستوى القنوات
        scale = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class CBAMCustom(nn.Module):
    """CBAM: channel attention ثم spatial attention، وبيرجّع نفس عدد القنوات.

    Args:
        c1 (int): عدد قنوات الدخل.
        reduction (int): نسبة تقليل القنوات في channel attention.
        kernel_size (int): حجم الكيرنل في spatial attention.
    """

    def __init__(self, c1: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(c1, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        return self.spatial_attention(x)
