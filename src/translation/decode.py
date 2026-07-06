import torch


def create_causal_mask(size, device):
    """
    Create a causal mask that prevents the decoder from seeing future tokens.
    """
    return torch.triu(
        torch.full((size, size), float("-inf"), device=device),
        diagonal=1,
    )


@torch.no_grad()
def greedy_decode(
    model,
    source_ids,
    source_pad_id,
    target_tokenizer,
    max_length=200,
):
    """
    Greedy autoregressive decoding for translation.
    source_ids shape: [batch, source_length]
    Returns a list of predicted target token ID lists.
    """
    device = source_ids.device
    batch_size = source_ids.size(0)

    source_padding_mask = source_ids.eq(source_pad_id)

    generated = torch.full(
        (batch_size, 1),
        target_tokenizer.bos_id,
        dtype=torch.long,
        device=device,
    )

    finished = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=device,
    )

    for _ in range(max_length):
        target_padding_mask = generated.eq(target_tokenizer.pad_id)
        causal_mask = create_causal_mask(generated.size(1), device)

        logits = model(
            source_ids=source_ids,
            target_input_ids=generated,
            source_padding_mask=source_padding_mask,
            target_padding_mask=target_padding_mask,
            target_causal_mask=causal_mask,
        )

        next_token = logits[:, -1, :].argmax(dim=-1)

        generated = torch.cat(
            [generated, next_token.unsqueeze(1)],
            dim=1,
        )

        finished = finished | next_token.eq(target_tokenizer.eos_id)

        if finished.all():
            break

    return generated.tolist()
