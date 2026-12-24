from sentence_transformers import SentenceTransformer

for model_id in ["sentence-transformers/all-MiniLM-L6-v2",
                 "BAAI/bge-small-en-v1.5"]:
    model = SentenceTransformer(model_id)
    steps = [type(module).__name__ for module in model]
    steps[0] += f"({type(model[0].auto_model).__name__})"
    steps[1] += f"({model[1].get_config_dict()['pooling_mode']})"
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(model_id)
    print("  " + " -> ".join(steps))
    print(f"  {model.get_embedding_dimension()} dimensions,",
          f"at most {model.max_seq_length} tokens,",
          f"{params:.1f}M parameters")
