from transformers.quantizers.auto import AUTO_QUANTIZER_MAPPING

from lantern import show

loading, prequantized = [], []
for method, quantizer in AUTO_QUANTIZER_MAPPING.items():
    if quantizer.requires_calibration:    # cannot quantize itself
        prequantized.append(method)
    else:
        loading.append(method)
show.say(f"while loading ({len(loading)}): " + ", ".join(loading))
show.say(f"pre-quantized only ({len(prequantized)}): "
         + ", ".join(prequantized))
