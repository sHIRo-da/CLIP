import torch
import open_clip
import numpy as np
from PIL import Image

class ClipService:
    def __init__(self, model_name, pretrained, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def image_encoder(self, pil_image):
        x = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        feature = self.model.encode_image(x)
        feature = feature / feature.norm(dim=-1, keepdim=True)
        return feature.squeeze(0).detach().cpu().numpy().astype(np.float32)
    
    @torch.no_grad()
    def text_encoder(self, text):
        token = self.tokenizer([text]).to(self.device)
        feature = self.model.encode_text(token)
        feature = feature / feature.norm(dim=-1, keepdim=True)
        return feature.squeeze(0).detach().cpu().numpy().astype(np.float32)