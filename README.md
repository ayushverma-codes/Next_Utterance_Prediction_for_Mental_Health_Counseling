# Next utterance prediction for mental health counseling

Predict the next thing that will be said in the conversation.

## How to run

Install the dependencies using `pip install -r requirements.txt`

Our main model can be evaluated, inferenced or trained through `model.py` as follows:
```sh
python model.py eval

python model.py <index>

python model.py
```

Evaluation and inference will run on the test data, which should be located at `_data/therapy_test`.

## Baselines

This work leverages two established pre-trained language models as baselines: **BART** and **GPT2**.

These baselines can be evaluated using `bart.py` and `gpt2.py`, using similar commands as `model.py`.

## Dataset

[Dataset Link](https://drive.google.com/drive/folders/1BxVeyggu9nl1YXjFPQLNBdCnoPkbcqdp?usp=sharing)

Download the dataset and place the contents in a directory `_data` located at root.
```
_data/
├── therapy_train
├── therapy_val
└── therapy_test
```
