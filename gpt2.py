import sys
import os

import torch
from transformers import GPT2TokenizerFast, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import load_from_disk


def create_preprocessor(tokenizer, training=False):
    def preprocess_train(items):
        if isinstance(items["input_text"], str):
            raise ValueError("Inputs must always be list of strings")

        items["input_text"] = [x.replace(" [SEP]", "") for x in items["input_text"]]
        items["target_text"] = [x.replace(" [SEP]", "") for x in items["target_text"]]
        text = [f"{inp} {tar}" for inp, tar in zip(items["input_text"], items["target_text"])]

        inputs = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        inputs["labels"] = inputs["input_ids"].clone()
        return inputs

    def preprocess_inf(text: list[str] | str):
        if isinstance(text, str):
            raise ValueError("Inputs must always be list of strings")

        text = [x.replace(" [SEP]", "") for x in text]
        inputs = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        return inputs

    return preprocess_train if training else preprocess_inf


def prepare_tokenizer(model_path: str = "gpt2") -> GPT2TokenizerFast:
    tokenizer = GPT2TokenizerFast.from_pretrained(model_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.truncation_side = "left"
    return tokenizer


def train():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    train_data = load_from_disk("_data/therapy_train")
    val_data = load_from_disk("_data/therapy_val")

    tokenizer = prepare_tokenizer()
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    pp_func = create_preprocessor(tokenizer, training=True)
    train_data = train_data.map(pp_func, batched=True, remove_columns=["input_text", "target_text"])
    val_data = val_data.map(pp_func, batched=True, remove_columns=["input_text", "target_text"])

    train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # Training Arguments
    batch_size = 8
    training_args = TrainingArguments(
        output_dir="_artifacts/gpt2",
        overwrite_output_dir=True,
        eval_strategy="epoch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=10,
        save_total_limit=1,
        logging_dir="_artifacts/logs",
        warmup_steps=100,
        weight_decay=0.01,
        save_strategy="best",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=True if torch.cuda.is_available() else False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
    )
    trainer.train()

    model.save_pretrained("_artifacts/gpt2")
    tokenizer.save_pretrained("_artifacts/gpt2")


def remove_input_text(output_text, input_text):
    input_text = input_text.replace(" [SEP]", "")
    if output_text[:len(input_text)] == input_text:
        output_text = output_text[len(input_text):].strip()
    return output_text


def eval_model():
    from evaluation import evaluate

    tokenizer = prepare_tokenizer()
    # Pre-trained model as baseline
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    pp = create_preprocessor(tokenizer)

    bleu_score, (bert_p, bert_r, bert_f1) = evaluate(
        model, tokenizer, "_data/therapy_test", pp,
        remove_input_text, dict(
            max_length = 1024,
            pad_token_id = tokenizer.eos_token_id,
            # do_sample=True,
            # num_beams=5,
            # no_repeat_ngram_size=2,
            # early_stopping=True,
        )
    )
    print(f"\nBLEU Score: {bleu_score}")
    print(f"BERT Precision: {bert_p}")
    print(f"BERT Recall: {bert_r}")
    print(f"BERT F1-Score: {bert_f1}")


def inference():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    tokenizer = prepare_tokenizer()
    # Pre-trained model as baseline
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    test_data = load_from_disk("_data/therapy_test")
    idx = int(sys.argv[1]) if sys.argv[1].isnumeric() else 100
    text = test_data[idx]["input_text"]
    target = test_data[idx]["target_text"]

    pp_func = create_preprocessor(tokenizer)
    inp = pp_func([text])

    out = model.generate(
        **inp,
        pad_token_id = tokenizer.eos_token_id,
        max_length=1024,
        no_repeat_ngram_size=2,
        # do_sample=True,
        # num_beams=5,
        # early_stopping=True,
    )
    out_text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
    out_text = remove_input_text(out_text, text)

    print("Sample index:", idx, "\n")
    print("Input:\n", text, "\n")
    print("Output:\n", out_text, "\n")
    print("Target:\n", target)


def main():
    if len(sys.argv) == 1:
        train()
    elif sys.argv[1] == "eval":
        eval_model()
    else:
        inference()


if __name__ == "__main__":
    main()
