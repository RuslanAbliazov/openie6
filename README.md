# OpenIE6 System 

This repository contains the code for the paper:\
OpenIE6: Iterative Grid Labeling and Coordination Analysis for Open Information Extraction\
Keshav Kolluru*, Vaibhav Adlakha*, Samarth Aggarwal, Mausam and Soumen Chakrabarti\
EMNLP 2020

\* denotes equal contribution

## Installation
```
conda create -n openie6 python=3.6
conda activate openie6
pip install -r requirements.txt
python -m nltk.downloader stopwords
python -m nltk.downloader punkt 
```

All results have been obtained on V100 GPU with CUDA 10.0
NOTE: HuggingFace transformers==2.6.0 is necessary. The latest version has a breaking change in the way tokenizer is used in the code. It will not raise an error but will give wrong results!

## Installation on current library versions (CUDA, Apple Silicon, CPU)

`requirements.txt` above pins Python 3.6 with torch 1.2, pytorch-lightning 0.7.6 and
torchtext 0.5. None of those have wheels for current platforms and torchtext is no
longer released at all, so the code was moved to a current stack; see
`requirements-modern.txt`.

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-modern.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

The device is chosen automatically — CUDA, then Apple Silicon (MPS), then CPU.
`--gpus` is still accepted and `OPENIE6_DEVICE=cuda|mps|cpu` overrides the choice.

What is different from the original setup:

* **torchtext is gone.** `data.Field`, `NestedField`, `Example` and `Dataset` were used
  only to pad batches and to map sentences to ids; `fields.py` now provides those three
  behaviours, keeping torchtext's reserved ids (0 `<unk>`, 1 `<pad>`).
* **pytorch-lightning 2.** `pytorch_lightning.logging` is now `loggers`;
  `validation_epoch_end` / `test_epoch_end` became `on_*_epoch_end` with the step
  outputs collected by the module; `get_progress_bar_dict` is gone; `ModelCheckpoint`
  takes `dirpath` + `filename` instead of `filepath`, and `every_n_epochs` instead of
  `period`; `Trainer.add_argparse_args` was removed, so the flags the code reads
  (`--gpus`, `--num_sanity_val_steps`, `--accumulate_grad_batches`,
  `--gradient_clip_val`, `--train_percent_check`, `--val_check_interval`) are declared
  in `params.add_trainer_args`. `--track_grad_norm` and `--num_tpu_cores` are accepted
  and ignored.
* **Several optimizers.** `--multi_opt` gave Lightning one optimizer per constraint and
  relied on `optimizer_idx`, which Lightning 2 dropped. That path now switches the
  module to manual optimization and does the optimizer loop, the gradient accumulation
  and the clipping itself, so `--accumulate_grad_batches` and `--gradient_clip_val`
  keep working there.
* **Checkpoints.** Lightning 2 removed `Trainer(resume_from_checkpoint=...)` and cannot
  read the 0.7.6 layout, so the state dict is applied to the model directly. The
  hyperparameters are read from `hparams` (0.7.6) or `hyper_parameters` (Lightning 2),
  so released and freshly trained checkpoints both load. `torch.load` is called with
  `weights_only=False`, which those files need.
* **transformers 4/5.** `batch_encode_plus` was removed — the tokenizer is called
  directly, with `add_special_tokens=False` at the call instead of at construction,
  where it now clashes with the method of that name. The encoder returns a
  `ModelOutput`, so `hidden_states, _ = model(...)` would unpack its *keys*;
  `last_hidden_state` is read instead. A `BertLayer` returned a tuple up to
  transformers 4 and returns a tensor in 5, so both are handled. `AdamW` comes from
  `torch.optim` when transformers no longer provides it.
* **spaCy 3.** `Doc.merge`, used by `remerge_sent`, was removed; `retokenize()`
  replaces it.
* `sklearn.preprocessing.data.binarize` -> `sklearn.preprocessing.binarize`
  (the private path went away in scikit-learn 0.22), and the unused
  `from overrides import overrides` is dropped.
* The rescoring import (`imojie.aggregate.score`) happens inside the `--rescoring`
  branch now, so the bundled imojie/allennlp stack is only needed when that flag is used.

Checked on 2026-12-29 (MacBook Pro M4 Pro, 48 GB; Python 3.12.13, torch 2.16.0,
transformers 5.27.1, pytorch-lightning 2.6.6, spaCy 3.8.21):

| check | result |
|---|---|
| `--mode train_test --task conj` on 2 % of the training batches | runs end to end on MPS, writes a checkpoint, evaluates on the PTB test split |
| `--mode train --task oie` on 0.2 % of the batches | 22 steps, train loss 2.279, validates on CaRB dev, checkpoint written |
| `--mode predict --task conj` | runs, writes `<out>.conj` |
| `--mode splitpredict` with both checkpoints | runs both stages, writes `<out>.conj` and `<out>.oie` |
| released `oie_model` on CaRB test, `--mode test` | F1 0.5395, AUC 0.3572 — the F1 54.0 / AUC 35.7 reported below |
| released `warmup_oie_model` on CaRB test | F1 0.5241, AUC 0.3370 — the F1 52.4 / AUC 33.8 reported below |

The first four runs use smoke-sized checkpoints, so their numbers say nothing about
quality — they check that the pipeline works. The last two use the released
checkpoints from Zenodo 4055395 and reproduce the published scores. Note that the
7 GB archive downloaded short once with curl reporting success; check it against
the record's md5 (`85529bf80f5afae6fac533f38192c271`) before unpacking.

## Download Resources
Download Data (50 MB)
```
zenodo_get 4054476
tar -xvf openie6_data.tar.gz
```

Download Models (6.6 GB)
```
zenodo_get 4055395
tar -xvf openie6_models.tar.gz
```
<!-- wget www.cse.iitd.ac.in/~kskeshav/oie6_models.tar.gz
tar -xvf oie6_models.tar.gz
wget www.cse.iitd.ac.in/~kskeshav/oie6_data.tar.gz
tar -xvf oie6_data.tar.gz
wget www.cse.iitd.ac.in/~kskeshav/rescore_model.tar.gz
tar -xvf rescore_model.tar.gz
mv rescore_model models/ -->

## Running Model

New command:
```
python run.py --mode splitpredict --inp sentences.txt --out predictions.txt --rescoring --task oie --gpus 1 --oie_model models/oie_model/epoch=14_eval_acc=0.551_v0.ckpt --conj_model models/conj_model/epoch=28_eval_acc=0.854.ckpt --rescore_model models/rescore_model --num_extractions 5 
```

Expected models: \
models/conj_model: Performs coordination analysis \
models/oie_model: Performs OpenIE extraction \
models/rescore_model: Performs the final rescoring 

--inp sentences.txt - File with one sentence in each line 
--out predictions.txt - File containing the generated extractions

gpus - 0 for no GPU, 1 for single GPU

Additional flags -
```
--type labels // outputs word-level aligned labels to the file path `out`+'.labels'
--type sentences // outputs decomposed sentences to the file path `out`+'.sentences'
```

Additional Notes:

1. The model is trained with tokenized sentences and hence requires tokenized sentences during prediction as well. The code currently uses nltk tokenization for this purpose. This will lead to the final sentences being different from the input sentences, as they will be the tokenized version. If this is not desirable you can comment the nltk tokenization in data.py and make sure that your sentences are tokenized beforehand.
2. Due to an artifact of training data in conjunction model, it requires the sentence to end with full stop to function correctly.   


## Training Model

### Warmup Model
Training:
```
python run.py --save models/warmup_oie_model --mode train_test --model_str bert-base-cased --task oie --epochs 30 --gpus 1 --batch_size 24 --optimizer adamW --lr 2e-05 --iterative_layers 2
```

Testing:
```
python run.py --save models/warmup_oie_model --mode test --batch_size 24 --model_str bert-base-cased --task oie --gpus 1
```
Carb F1: 52.4, Carb AUC: 33.8


Predicting
```
python run.py --save models/warmup_oie_model --mode predict --model_str bert-base-cased --task oie --gpus 1 --inp sentences.txt --out predictions.txt
```

Time (Approx): 142 extractions/second

### Constrained Model
Training
```
python run.py --save models/oie_model --mode resume --model_str bert-base-cased --task oie --epochs 16 --gpus 1 --batch_size 16 --optimizer adam --lr 5e-06 --iterative_layers 2 --checkpoint models/warmup_oie_model/epoch=13_eval_acc=0.544.ckpt --constraints posm_hvc_hvr_hve --save_k 3 --accumulate_grad_batches 2 --gradient_clip_val 1 --multi_opt --lr 2e-5 --wreg 1 --cweights 3_3_3_3 --val_check_interval 0.1
```

Testing
```
python run.py --save models/oie_model --mode test --batch_size 16 --model_str bert-base-cased --task oie --gpus 1 
```
Carb F1: 54.0, Carb AUC: 35.7

Predicting
```
python run.py --save models/oie_model --mode predict --model_str bert-base-cased --task oie --gpus 1 --inp sentences.txt --out predictions.txt
```

Time (Approx): 142 extractions/second

NOTE: Due to a bug in the code, [link](https://github.com/dair-iitd/openie6/issues/10), we end up using a loss function based only on the constrained loss term and not the original Cross Entropy (CE) loss. It still seems to work well as the warmup model is already trained with the CE loss and the constrained training is initialized from the warmup model.

### Running Coordination Analysis
```
python run.py --save models/conj_model --mode train_test --model_str bert-large-cased --task conj --epochs 40 --gpus 1 --batch_size 32 --optimizer adamW --lr 2e-05 --iterative_layers 2
```

F1: 87.8

### Final Model

Running
```
python run.py --mode splitpredict --inp carb/data/carb_sentences.txt --out models/results/final --rescoring --task oie --gpus 1 --oie_model models/oie_model/epoch=14_eval_acc=0.551_v0.ckpt --conj_model models/conj_model/epoch=28_eval_acc=0.854.ckpt --rescore_model models/rescore_model --num_extractions 5 
python utils/oie_to_allennlp.py --inp models/results/final --out models/results/final.carb
python carb/carb.py --allennlp models/results/final.carb --gold carb/data/gold/test.tsv --out /dev/null
```
Carb F1: 52.7, Carb AUC: 33.7
Time (Approx): 31 extractions/second

Evaluate using other metrics (Carb(s,s), Wire57 and OIE-16)
```
bash carb/evaluate_all.sh models/results/final.carb carb/data/gold/test.tsv
```

Carb(s,s): F1: 46.4, AUC: 26.8
Carb(s,m) ==> Carb: F1: 52.7, AUC: 33.7
OIE16: F1: 65.6, AUC: 48.4
Wire57: F1: 40.0

## CITE
If you use this code in your research, please cite:

```
@inproceedings{kolluru&al20,
    title = "{O}pen{IE}6: {I}terative {G}rid {L}abeling and {C}oordination {A}nalysis for {O}pen {I}nformation {E}xtraction",\
    author = "Kolluru, Keshav  and
      Adlakha, Vaibhav and
      Aggarwal, Samarth and
      Mausam, and
      Chakrabarti, Soumen",
    booktitle = "The 58th Annual Meeting of the Association for Computational Linguistics (ACL)",
    month = July,
    year = "2020",
    address = {Seattle, U.S.A}
}
```


## LICENSE

Note that the license is the full GPL, which allows many free uses, but not its use in proprietary software which is distributed to others. For distributors of proprietary software, you can contact us for commercial licensing.

## CONTACT

In case of any issues, please send a mail to ```keshav.kolluru (at) gmail (dot) com```

