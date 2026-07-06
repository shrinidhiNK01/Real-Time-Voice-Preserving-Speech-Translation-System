import torch


def ctc_greedy_decode(logits, tokenizer):
    """
    CTC greedy decoding: take argmax, collapse repeats, remove blanks.
    Returns a list of decoded text strings.
    """
    predicted_ids = logits.argmax(dim=-1).cpu().tolist()
    decoded_texts = []

    for sequence in predicted_ids:
        output_ids = []
        previous_id = None

        for token_id in sequence:
            if token_id != tokenizer.blank_id and token_id != previous_id:
                output_ids.append(token_id)

            previous_id = token_id

        decoded_texts.append(tokenizer.decode(output_ids))

    return decoded_texts
