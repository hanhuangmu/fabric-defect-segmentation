# attention_unet.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=1):
        super().__init__()
        filters = [64, 128, 256, 512, 1024]

        self.down1 = DoubleConv(in_channels, filters[0])
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(filters[0], filters[1])
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = DoubleConv(filters[1], filters[2])
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = DoubleConv(filters[2], filters[3])
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(filters[3], filters[4])

        self.up4 = nn.ConvTranspose2d(filters[4], filters[3], 2, stride=2)
        self.att4 = AttentionBlock(F_g=filters[3], F_l=filters[3], F_int=filters[2])
        self.up_conv4 = DoubleConv(filters[4], filters[3])

        self.up3 = nn.ConvTranspose2d(filters[3], filters[2], 2, stride=2)
        self.att3 = AttentionBlock(F_g=filters[2], F_l=filters[2], F_int=filters[1])
        self.up_conv3 = DoubleConv(filters[3], filters[2])

        self.up2 = nn.ConvTranspose2d(filters[2], filters[1], 2, stride=2)
        self.att2 = AttentionBlock(F_g=filters[1], F_l=filters[1], F_int=filters[0])
        self.up_conv2 = DoubleConv(filters[2], filters[1])

        self.up1 = nn.ConvTranspose2d(filters[1], filters[0], 2, stride=2)
        self.att1 = AttentionBlock(F_g=filters[0], F_l=filters[0], F_int=filters[0]//2)
        self.up_conv1 = DoubleConv(filters[1], filters[0])

        self.final = nn.Conv2d(filters[0], num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool1(x1))
        x3 = self.down3(self.pool2(x2))
        x4 = self.down4(self.pool3(x3))
        b = self.bottleneck(self.pool4(x4))

        d4 = self.up4(b)
        a4 = self.att4(g=d4, x=x4)
        d4 = torch.cat([a4, d4], dim=1)
        d4 = self.up_conv4(d4)

        d3 = self.up3(d4)
        a3 = self.att3(g=d3, x=x3)
        d3 = torch.cat([a3, d3], dim=1)
        d3 = self.up_conv3(d3)

        d2 = self.up2(d3)
        a2 = self.att2(g=d2, x=x2)
        d2 = torch.cat([a2, d2], dim=1)
        d2 = self.up_conv2(d2)

        d1 = self.up1(d2)
        a1 = self.att1(g=d1, x=x1)
        d1 = torch.cat([a1, d1], dim=1)
        d1 = self.up_conv1(d1)

        return self.final(d1)