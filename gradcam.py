
import torch
import torch.nn.functional as F
import numpy as np

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.feature_maps = None
        self.gradients = None

        # Forward hook
        self.forward_hook = target_layer.register_forward_hook(
            self.save_feature_maps
        )

        # Backward hook
        self.backward_hook = target_layer.register_full_backward_hook(
            self.save_gradients
        )

    def save_feature_maps(self, module, input, output):

        self.feature_maps = output

    def save_gradients(self, module, grad_input, grad_output):

        self.gradients = grad_output[0]


    
    def generate_heatmap(self, input_tensor, target_class=None):

        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        # Select target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Clear old gradients
        self.model.zero_grad()

        # Backward pass for selected class
        score = output[:, target_class]

        score.backward()

        # Extract feature maps and gradients
        activations = self.feature_maps
        gradients = self.gradients

        # Global average pooling of gradients
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of feature maps
        cam = (weights * activations).sum(dim=1)

        # ReLU removes negative contributions
        cam = F.relu(cam)

        # Normalize heatmap
        cam = cam - cam.min()

        cam = cam / (cam.max() + 1e-8)

        # Resize to input image dimensions
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(200, 200),
            mode="bilinear",
            align_corners=False
        )

        return cam.squeeze().detach().cpu().numpy(), target_class


