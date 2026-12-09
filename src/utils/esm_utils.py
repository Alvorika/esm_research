import torch
import esm
from argparse import Namespace

from tqdm import auto

def load_esm(model_path, device):
    with torch.serialization.safe_globals([Namespace]):
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(model_path)

    model.eval().to(device)
    return model, alphabet

def esm_batch(model, alphabet, device, sequence, batch_size=32, mean_pooling=False):
    batch_converter = alphabet.get_batch_converter()
    embeddings = []

    for start in auto.tqdm(range(0, len(sequence), batch_size), desc="Processing batches"):
        batch = sequence[start:start + batch_size]
        labels, strs, tokens = batch_converter(batch)
        tokens = tokens.to(device)

        with torch.no_grad():
            output = model(
                tokens,
                repr_layers=[33],
                return_contacts=False
            )

        representations = output["representations"][33] 

        for i in range(len(batch)):
            protein_tensor = representations[i]
            embedding = protein_tensor[1:len(strs[i])+1]

            if mean_pooling:
                embedding = embedding.mean(dim=0)

            embeddings.append((labels[i], embedding.cpu()))

    return embeddings