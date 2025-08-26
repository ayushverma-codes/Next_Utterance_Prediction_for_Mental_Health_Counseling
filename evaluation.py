import os
import torch

from datasets import load_from_disk
from nltk.translate.bleu_score import corpus_bleu
from bert_score import score as bert_score
from tqdm import tqdm


def compute_bert_score(references, candidates):
    """Compute the BERT score between a list of reference sentences and candidate sentences."""
    P, R, F1 = bert_score(candidates, references, lang="en")
    avg_precision = P.mean().item()
    avg_recall = R.mean().item()
    avg_f1 = F1.mean().item()
    return avg_precision, avg_recall, avg_f1


@torch.inference_mode()
def evaluate(
    model,
    tokenizer,
    ds_path: str,
    preprocessor,
    postprocessor = None,
    generate_kwargs: dict = {}
) -> tuple:
    """
    Evaluate `model` on the dataset at `ds_path`.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    data = load_from_disk(ds_path)

    ref_tokens, ref_text = [], []
    cand_tokens, cand_text = [], []
    for idx in tqdm(range(len(data)), "Collecting predictions"):
        target = data[idx]["target_text"]
        target_tokens = tokenizer.convert_ids_to_tokens(
            preprocessor([target])["input_ids"][0],
            skip_special_tokens=True,
        )
        text = data[idx]["input_text"]
        inp = preprocessor([text])
        inp = {k: v.to(device) for k, v in inp.items()}

        try:
            out = model.generate(**inp, **generate_kwargs)
            assert out.shape[0] == 1, out.shape
            out_tokens = tokenizer.convert_ids_to_tokens(out[0], skip_special_tokens=True)
            out_text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
            if postprocessor is not None:
                out_text = postprocessor(out_text, text)
        except Exception as e:
            print(f"Error generating output for index {idx}: {e}")
            raise e

        ref_tokens.append(target_tokens)
        ref_text.append(target)
        cand_tokens.append(out_tokens)
        cand_text.append(out_text)

    model.cpu()
    ref_tokens = list(map(lambda x: [x], ref_tokens))
    bleu_score = corpus_bleu(ref_tokens, cand_tokens)
    bert_scores = compute_bert_score(ref_text, cand_text)
    model.to(device)
    return bleu_score, bert_scores
