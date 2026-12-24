import timm
import torch
from PIL import Image
from transformers import AutoModelForImageClassification

from lantern import data

pack = Image.open(data.photos()[6]["path"]).convert("RGB")  # P-07
mid = "timm/mobilenetv4_conv_small.e2400_r224_in1k"
wrapped = AutoModelForImageClassification.from_pretrained(mid)
net = timm.create_model("hf-hub:" + mid, pretrained=True)
print(type(wrapped).__name__, "| training:", net.training)
net.eval()                                  # timm does not do it
cfg = timm.data.resolve_model_data_config(net)
x = timm.data.create_transform(**cfg)(pack).unsqueeze(0)
with torch.no_grad():
    a, b = wrapped(pixel_values=x).logits, net(x)
    fmap = net.forward_features(x)          # before pooling
print(wrapped.config.id2label[b.argmax().item()].split(",")[0],
      f"{(a - b).abs().max():.4f}", tuple(fmap.shape))
net.reset_classifier(num_classes=8)         # new, untrained head
print(net.get_classifier())
