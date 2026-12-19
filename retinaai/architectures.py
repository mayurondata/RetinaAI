"""Original RetinaAI architectures extracted from training notebook Cells 13 and 48."""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.conv(x)


class UNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        out_channels=2,
        features=(32, 64, 128, 256)
    ):

        super().__init__()

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Encoder
        for feature in features:

            self.encoder.append(
                DoubleConv(in_channels, feature)
            )

            in_channels = feature

        # Bottleneck
        self.bottleneck = DoubleConv(
            features[-1],
            features[-1] * 2
        )

        # Decoder
        for feature in reversed(features):

            self.decoder.append(

                nn.ConvTranspose2d(
                    feature * 2,
                    feature,
                    kernel_size=2,
                    stride=2
                )
            )

            self.decoder.append(
                DoubleConv(feature * 2, feature)
            )

        # Final segmentation layer
        self.final_conv = nn.Conv2d(
            features[0],
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        skip_connections = []

        # Encoder forward pass
        for layer in self.encoder:

            x = layer(x)

            skip_connections.append(x)

            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]

        # Decoder forward pass
        for i in range(0, len(self.decoder), 2):

            x = self.decoder[i](x)

            skip = skip_connections[i // 2]

            # Concatenate along channel dimension
            x = torch.cat([skip, x], dim=1)

            x = self.decoder[i + 1](x)

        return self.final_conv(x)


class AttentionGate(nn.Module):

    def __init__(self, x_channels, g_channels, inter_channels):

        super().__init__()

        # Project encoder features
        self.W_x = nn.Conv2d(
            x_channels,
            inter_channels,
            kernel_size=1
        )

        # Project decoder features
        self.W_g = nn.Conv2d(
            g_channels,
            inter_channels,
            kernel_size=1
        )

        self.relu = nn.ReLU(inplace=True)

        # Generate spatial attention coefficients
        self.psi = nn.Sequential(

            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1
            ),

            nn.Sigmoid()
        )

    def forward(self, x, g):

        x_projection = self.W_x(x)

        g_projection = self.W_g(g)

        attention = self.relu(
            x_projection + g_projection
        )

        alpha = self.psi(attention)

        # Multiply encoder features by attention map
        return x * alpha


class AttentionUNet(UNet):

    def __init__(
        self,
        in_channels=3,
        out_channels=2,
        features=(32, 64, 128, 256)
    ):

        # Reuse vanilla U-Net components
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            features=features
        )

        self.attention_gates = nn.ModuleList([

            AttentionGate(
                x_channels=feature,
                g_channels=feature,
                inter_channels=max(feature // 2, 1)
            )

            for feature in reversed(features)

        ])

    def forward(self, x):

        skip_connections = []

        # Encoder
        for layer in self.encoder:

            x = layer(x)

            skip_connections.append(x)

            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        skip_connections = skip_connections[::-1]

        # Decoder with attention gates
        for i in range(0, len(self.decoder), 2):

            x = self.decoder[i](x)

            skip = skip_connections[i // 2]

            # Filter encoder features
            attended_skip = self.attention_gates[i // 2](
                x=skip,
                g=x
            )

            # Concatenate attended skip and decoder
            x = torch.cat(
                [attended_skip, x],
                dim=1
            )

            x = self.decoder[i + 1](x)

        return self.final_conv(x)
