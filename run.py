import sys
sys.path.insert(0, 'imojie')

import numpy as np
import random
import regex as re
import time
import glob
import ipdb
import argparse
import shutil
import sys
import os
import params
import data
import math
from model import Model, set_seed
from torch.utils.data import DataLoader
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
import warnings
from oie_readers.extraction import Extraction
# necessary to ignore lots of numpy+tensorflow warnings
warnings.filterwarnings('ignore')

has_cuda = torch.cuda.is_available()
has_mps = torch.backends.mps.is_available()


def pick_accelerator(gpus):
    """Translate the old --gpus flag into Lightning 2's accelerator/devices pair.

    CUDA first, then Apple Silicon, then CPU.  OPENIE6_DEVICE overrides the choice.
    """
    forced = os.environ.get('OPENIE6_DEVICE')
    if forced:
        if forced.startswith('cuda'):
            return 'gpu', 1
        if forced.startswith('mps'):
            return 'mps', 1
        return 'cpu', 1
    if not gpus:
        return ('mps', 1) if has_mps else ('cpu', 1)
    if has_cuda:
        return 'gpu', int(gpus)
    if has_mps:
        return 'mps', 1
    return 'cpu', 1


def load_checkpoint_dict(path):
    """Read a checkpoint saved by pytorch-lightning 0.7.6.

    torch.load defaults to weights_only=True since torch 2.6, which rejects the
    pickled argparse.Namespace those files carry under the 'hparams' key.
    """
    return torch.load(path, map_location=torch.device('cpu'), weights_only=False)


def checkpoint_hparams(checkpoint):
    """Hyperparameters of a checkpoint, whichever Lightning version wrote it.

    0.7.6 stored them under 'hparams', Lightning 2 stores them under
    'hyper_parameters', so both the released models and freshly trained ones load.
    """
    for key in ('hparams', 'hyper_parameters'):
        if key in checkpoint:
            return dict(checkpoint[key])
    raise KeyError('no hyperparameters in checkpoint')


def load_weights(model, checkpoint_path):
    """Put a checkpoint's weights into `model`.

    Lightning 2 removed Trainer(resume_from_checkpoint=...) and cannot read the
    0.7.6 checkpoint layout, so the state dict is applied directly.
    """
    state_dict = load_checkpoint_dict(checkpoint_path)['state_dict']
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'[checkpoint] missing keys: {len(missing)} (first: {missing[:3]})')
    if unexpected:
        print(f'[checkpoint] unexpected keys: {len(unexpected)} (first: {unexpected[:3]})')
    return model

def get_logger(mode, hparams):
    log_dir = hparams.save+'/logs/'
    if os.path.exists(log_dir+f'{mode}'):
        mode_logs = list(glob.glob(log_dir+f'/{mode}_*'))
        new_mode_index = len(mode_logs)+1
        print('Moving old log to...')
        print(shutil.move(hparams.save +
                          f'/logs/{mode}', hparams.save+f'/logs/{mode}_{new_mode_index}'))
    logger = TensorBoardLogger(
        save_dir=hparams.save,
        name='logs',
        version=mode+'.part')
    return logger

def get_checkpoint_path(hparams):
    if hparams.checkpoint:
        return [hparams.checkpoint]
    else:
        all_ckpt_paths = glob.glob(hparams.save+'/*.ckpt')
        return all_ckpt_paths


def train(hparams, checkpoint_callback, meta_data_vocab, train_dataloader, val_dataloader, test_dataloader, all_sentences):
    model = Model(hparams, meta_data_vocab)
    logger = get_logger('train', hparams)
    accelerator, devices = pick_accelerator(hparams.gpus)
    trainer_kwargs = dict(
        enable_progress_bar=True, num_sanity_val_steps=hparams.num_sanity_val_steps,
        accelerator=accelerator, devices=devices, logger=logger,
        callbacks=[checkpoint_callback] if checkpoint_callback else None,
        min_epochs=hparams.epochs, max_epochs=hparams.epochs,
        limit_train_batches=hparams.train_percent_check)
    if model.automatic_optimization:
        # with manual optimization Lightning 2 refuses these two and the model does them itself
        trainer_kwargs['accumulate_grad_batches'] = int(hparams.accumulate_grad_batches)
        trainer_kwargs['gradient_clip_val'] = hparams.gradient_clip_val
    trainer = Trainer(**trainer_kwargs)
    trainer.fit(model, train_dataloaders=train_dataloader,
                val_dataloaders=val_dataloader)
    if os.path.exists(hparams.save + f'/logs/train.part'):
        shutil.move(hparams.save+f'/logs/train.part', hparams.save+f'/logs/train')


def resume(hparams, checkpoint_callback, meta_data_vocab, train_dataloader, val_dataloader, test_dataloader, all_sentences):
    checkpoint_paths = get_checkpoint_path(hparams)
    assert len(checkpoint_paths) == 1
    checkpoint_path = checkpoint_paths[0]
    loaded_hparams_dict = checkpoint_hparams(load_checkpoint_dict(checkpoint_path))
    current_hparams_dict = vars(hparams)
    loaded_hparams_dict = data.override_args(
        loaded_hparams_dict, current_hparams_dict, sys.argv[1:])
    loaded_hparams = data.convert_to_namespace(loaded_hparams_dict)

    model = Model(loaded_hparams, meta_data_vocab)

    load_weights(model, checkpoint_path)

    logger = get_logger('resume', hparams)
    accelerator, devices = pick_accelerator(hparams.gpus)
    trainer_kwargs = dict(
        enable_progress_bar=True, num_sanity_val_steps=5, accelerator=accelerator,
        devices=devices, logger=logger,
        callbacks=[checkpoint_callback] if checkpoint_callback else None,
        min_epochs=hparams.epochs, max_epochs=hparams.epochs,
        limit_train_batches=hparams.train_percent_check,
        val_check_interval=hparams.val_check_interval)
    if model.automatic_optimization:
        trainer_kwargs['accumulate_grad_batches'] = int(hparams.accumulate_grad_batches)
        trainer_kwargs['gradient_clip_val'] = hparams.gradient_clip_val
    trainer = Trainer(**trainer_kwargs)
    trainer.fit(model, train_dataloaders=train_dataloader,
                val_dataloaders=val_dataloader)
    shutil.move(hparams.save+f'/logs/resume.part',
                hparams.save+f'/logs/resume')

# We can probably merge predict and test. and removing caching when only testing - VA
def test(hparams, checkpoint_callback, meta_data_vocab, train_dataloader, val_dataloader, test_dataloader, all_sentences, mapping=None, conj_word_mapping=None):
    checkpoint_paths = get_checkpoint_path(hparams)
    if not 'train' in hparams.mode:
        loaded_hparams_dict = checkpoint_hparams(load_checkpoint_dict(checkpoint_paths[0]))
        current_hparams_dict = vars(hparams)
        loaded_hparams_dict = data.override_args(loaded_hparams_dict, current_hparams_dict, sys.argv[1:])
        loaded_hparams = data.convert_to_namespace(loaded_hparams_dict)
    else:
        loaded_hparams = hparams

    model = Model(loaded_hparams, meta_data_vocab)
    if mapping != None:
        model._metric.mapping = mapping
    if conj_word_mapping != None:
        model._metric.conj_word_mapping = conj_word_mapping

    logger = get_logger('test', hparams)
    # Lightning 2 creates the log directory lazily, on the first write
    os.makedirs(hparams.save + '/logs', exist_ok=True)
    test_f = open(hparams.save+'/logs/test.txt', 'w')

    accelerator, devices = pick_accelerator(hparams.gpus)
    for checkpoint_path in checkpoint_paths:
        load_weights(model, checkpoint_path)
        trainer = Trainer(logger=logger, accelerator=accelerator, devices=devices)
        trainer.test(model, dataloaders=test_dataloader)
        result = model.results
        test_f.write(f'{checkpoint_path}\t{result}\n')
        test_f.flush()
    test_f.close()
    if os.path.exists(hparams.save + f'/logs/test.part'):
        shutil.move(hparams.save+f'/logs/test.part', hparams.save+f'/logs/test')

def predict(hparams, checkpoint_callback, meta_data_vocab, train_dataloader, val_dataloader, test_dataloader, all_sentences, mapping=None, conj_word_mapping=None):
    if hparams.task == 'conj':
        hparams.checkpoint = hparams.conj_model
    if hparams.task == 'oie':
        hparams.checkpoint = hparams.oie_model
        
    checkpoint_paths = get_checkpoint_path(hparams)
    assert len(checkpoint_paths) == 1
    checkpoint_path = checkpoint_paths[0]
    loaded_hparams_dict = checkpoint_hparams(load_checkpoint_dict(checkpoint_path))
    current_hparams_dict = vars(hparams)
    loaded_hparams_dict = data.override_args(loaded_hparams_dict, current_hparams_dict, sys.argv[1:])
    loaded_hparams = data.convert_to_namespace(loaded_hparams_dict)
    model = Model(loaded_hparams, meta_data_vocab)
    load_weights(model, checkpoint_path)

    if mapping != None:
        model._metric.mapping = mapping
    if conj_word_mapping != None:
        model._metric.conj_word_mapping = conj_word_mapping

    logger = None
    accelerator, devices = pick_accelerator(hparams.gpus)
    trainer = Trainer(accelerator=accelerator, devices=devices, logger=logger)
    start_time = time.time()
    model.all_sentences = all_sentences
    trainer.test(model, dataloaders=test_dataloader)
    end_time = time.time()
    print(f'Total Time taken = {end_time-start_time} s')

    return model

def splitpredict(hparams, checkpoint_callback, meta_data_vocab, train_dataloader, val_dataloader, test_dataloader, all_sentences):
    mapping, conj_word_mapping = {}, {}
    hparams.write_allennlp = True
    if hparams.split_fp == '':
        hparams.task = 'conj'
        hparams.checkpoint = hparams.conj_model
        hparams.model_str = 'bert-base-cased'
        hparams.mode = 'predict'
        model = predict(hparams, None, meta_data_vocab, None, None, test_dataloader, all_sentences)
        conj_predictions = model.all_predictions_conj 
        sentences_indices = model.all_sentence_indices_conj
        # conj_predictions = model.predictions
        # sentences_indices = model.all_sentence_indices
        assert len(conj_predictions) == len(sentences_indices)
        all_conj_words = model.all_conjunct_words_conj

        sentences, orig_sentences = [], []
        for i, sentences_str in enumerate(conj_predictions):
            list_sentences = sentences_str.strip('\n').split('\n')
            conj_words = all_conj_words[i]
            if len(list_sentences) == 1:
                orig_sentences.append(list_sentences[0]+' [unused1] [unused2] [unused3]')
                mapping[list_sentences[0]] = list_sentences[0]
                conj_word_mapping[list_sentences[0]] = conj_words
                sentences.append(list_sentences[0]+' [unused1] [unused2] [unused3]')
            elif len(list_sentences) > 1:
                orig_sentences.append(
                    list_sentences[0]+' [unused1] [unused2] [unused3]')
                conj_word_mapping[list_sentences[0]] = conj_words
                for sent in list_sentences[1:]:
                    mapping[sent] = list_sentences[0]
                    sentences.append(sent+' [unused1] [unused2] [unused3]')
            else:
                assert False
        sentences.append('\n')
        
        count = 0
        for sentence_indices in sentences_indices:
            if len(sentence_indices) == 0:
                count += 1
            else:
                count += len(sentence_indices)
        assert count == len(sentences) - 1

    else:
        with open(hparams.predict_fp, 'r') as f:
            lines = f.read()
            lines = lines.replace("\\", "")

        sentences = []
        orig_sentences = []
        extra_str = " [unused1] [unused2] [unused3]"
        for line in lines.split('\n\n'):
            if len(line) > 0:
                list_sentences = line.strip().split('\n')
                if len(list_sentences) == 1:
                    mapping[list_sentences[0]] = list_sentences[0]
                    sentences.append(list_sentences[0] + extra_str)
                    orig_sentences.append(list_sentences[0] + extra_str)
                elif len(list_sentences) > 1:
                    orig_sentences.append(list_sentences[0] + extra_str)
                    for sent in list_sentences[1:]:
                        mapping[sent] = list_sentences[0]
                        sentences.append(sent + extra_str)
                else:
                    assert False

    hparams.task = 'oie'
    hparams.checkpoint = hparams.oie_model
    hparams.model_str = 'bert-base-cased'
    _, _, split_test_dataset, meta_data_vocab, _ = data.process_data(hparams, sentences)
    split_test_dataloader = DataLoader(split_test_dataset, batch_size=hparams.batch_size, collate_fn=data.pad_data, num_workers=1)
    
    model = predict(hparams, None, meta_data_vocab, None, None, split_test_dataloader,
             mapping=mapping, conj_word_mapping=conj_word_mapping, all_sentences=all_sentences)

    if 'labels' in hparams.type:
        label_lines = get_labels(hparams, model, sentences, orig_sentences, sentences_indices)
        f = open(hparams.out+'.labels','w')
        f.write('\n'.join(label_lines))
        f.close()

    if hparams.rescoring:
        # pulls in the bundled imojie package and its allennlp stack
        from imojie.aggregate.score import rescore
        print()
        print("Starting re-scoring ...")
        print()

        sentence_line_nums, prev_line_num, no_extractions = set(), 0, dict()
        curr_line_num = 0
        for sentence_str in model.all_predictions_oie:
            sentence_str = sentence_str.strip('\n')
            num_extrs = len(sentence_str.split('\n'))-1 
            if num_extrs == 0:
                if curr_line_num not in no_extractions:
                    no_extractions[curr_line_num] = []
                no_extractions[curr_line_num].append(sentence_str)
                continue
            curr_line_num = prev_line_num+num_extrs
            sentence_line_nums.add(curr_line_num) # check extra empty lines, example with no extractions
            prev_line_num = curr_line_num

        # testing rescoring 
        inp_fp = model.predictions_f_allennlp
        rescored = rescore(inp_fp, model_dir=hparams.rescore_model, batch_size=256)

        all_predictions, sentence_str = [], ''
        for line_i, line in enumerate(rescored):
            fields = line.split('\t')
            sentence = fields[0]
            confidence = float(fields[2])

            if line_i == 0:
                sentence_str = f'{sentence}\n'
                exts = []
            if line_i in sentence_line_nums:
                exts = sorted(exts, reverse=True, key= lambda x: float(x.split()[0][:-1]))
                exts = exts[:hparams.num_extractions]
                all_predictions.append(sentence_str+''.join(exts))
                sentence_str = f'{sentence}\n'
                exts = []
            if line_i in no_extractions:
                for no_extraction_sentence in no_extractions[line_i]: 
                    all_predictions.append(f'{no_extraction_sentence}\n')

            arg1 = re.findall("<arg1>.*</arg1>", fields[1])[0].strip('<arg1>').strip('</arg1>').strip()
            rel = re.findall("<rel>.*</rel>", fields[1])[0].strip('<rel>').strip('</rel>').strip()
            arg2 = re.findall("<arg2>.*</arg2>", fields[1])[0].strip('<arg2>').strip('</arg2>').strip()            
            extraction = Extraction(pred=rel, head_pred_index=None, sent=sentence, confidence=math.exp(confidence), index=0)
            extraction.addArg(arg1)
            extraction.addArg(arg2)
            if hparams.type == 'sentences':
                ext_str = data.ext_to_sentence(extraction) + '\n'
            else:
                ext_str = data.ext_to_string(extraction) + '\n'
            exts.append(ext_str)

        exts = sorted(exts, reverse=True, key= lambda x: float(x.split()[0][:-1]))
        exts = exts[:hparams.num_extractions]
        all_predictions.append(sentence_str+''.join(exts))

        if line_i+1 in no_extractions:
            for no_extraction_sentence in no_extractions[line_i+1]: 
                all_predictions.append(f'{no_extraction_sentence}\n')

        if hparams.out != None:
            print('Predictions written to ', hparams.out)
            predictions_f = open(hparams.out,'w')
        predictions_f.write('\n'.join(all_predictions)+'\n')
        predictions_f.close()
        return


def get_labels(hparams, model, sentences, orig_sentences, sentences_indices):
    label_dict = {0 : 'NONE', 1 : 'ARG1', 2 : 'REL', 3 : 'ARG2', 4 : 'ARG2', 5 : 'NONE'}
    lines = []
    outputs = model.outputs
    idx1, idx2, idx3 = 0, 0, 0
    count = 0
    prev_original_sentence = ''

    for i in range(0, len(sentences_indices)):
        if len(sentences_indices[i]) == 0:
            sentence = orig_sentences[i].split('[unused1]')[0].strip().split()
            sentences_indices[i].append(list(range(len(sentence))))

        lines.append('\n'+orig_sentences[i].split('[unused1]')[0].strip())
        for j in range(0, len(sentences_indices[i])):
            assert len(sentences_indices[i][j]) == len(outputs[idx1]['meta_data'][idx2].strip().split()), ipdb.set_trace()
            sentence = outputs[idx1]['meta_data'][idx2].strip() + ' [unused1] [unused2] [unused3]'
            assert sentence == sentences[idx3]
            original_sentence = orig_sentences[i]
            predictions = outputs[idx1]['predictions'][idx2]
            
            all_extractions, all_str_labels, len_exts = [], [], []
            for prediction in predictions:
                if prediction.sum().item() == 0:
                    break

                labels = [0] * len(original_sentence.strip().split())
                prediction = prediction[:len(sentence.split())].tolist()
                for idx, value in enumerate(sorted(sentences_indices[i][j])):
                    labels[value] = prediction[idx]

                labels = labels[:-3]
                if 1 not in prediction and 2 not in prediction:
                    continue
                
                str_labels = ' '.join([label_dict[x] for x in labels])
                lines.append(str_labels)

            idx3 += 1
            idx2 += 1
            if idx2 == len(outputs[idx1]['meta_data']):
                idx2 = 0
                idx1 += 1

    lines.append('\n')
    return lines

def prepare_test_dataset(hparams, model, sentences, orig_sentences, sentences_indices):

    label_dict = {0 : 'NONE', 1 : 'ARG1', 2 : 'REL', 3 : 'ARG2',
                  4 : 'LOC', 5 : 'TYPE'}

    lines = []

    outputs = model.outputs

    idx1, idx2, idx3 = 0, 0, 0
    count = 0
    for i in range(0, len(sentences_indices)):
        if len(sentences_indices[i]) == 0:
            sentence = orig_sentences[i].split('[unused1]')[0].strip().split()
            sentences_indices[i].append(list(range(len(sentence))))

        for j in range(0, len(sentences_indices[i])):
            try:
                assert len(sentences_indices[i][j]) == len(outputs[idx1]['meta_data'][idx2].strip().split()), ipdb.set_trace()
            except:
                ipdb.set_trace()
            sentence = outputs[idx1]['meta_data'][idx2].strip() + ' [unused1] [unused2] [unused3]'
            assert sentence == sentences[idx3]
            original_sentence = orig_sentences[i]
            predictions = outputs[idx1]['predictions'][idx2]
            
            all_extractions, all_str_labels, len_exts = [], [], []
            for prediction in predictions:
                if prediction.sum().item() == 0:
                    break

                if hparams.rescoring != 'others':
                    lines.append(original_sentence)

                labels = [0] * len(original_sentence.strip().split())
                prediction = prediction[:len(sentence.split())].tolist()
                for idx, value in enumerate(sorted(sentences_indices[i][j])):
                    labels[value] = prediction[idx]
                labels[-3:] = prediction[-3:]
                str_labels = ' '.join([label_dict[x] for x in labels])
                if hparams.rescoring == 'first':
                    lines.append(str_labels)
                elif hparams.rescoring == 'max':
                    for _ in range(0, 5):
                        lines.append(str_labels)
                elif hparams.rescoring == 'others':
                    all_str_labels.append(str_labels)
                    labels_3 = np.array(labels[:-3])
                    extraction = ' '.join(np.array(original_sentence.split())[np.where(labels_3!=0)])
                    all_extractions.append(extraction)
                    len_exts.append(len(extraction.split()))
                else:
                    assert False
            
            if hparams.rescoring == 'others':
                for ext_i, extraction in enumerate(all_extractions):
                    other_extractions = ' '.join(all_extractions[:ext_i]+all_extractions[ext_i+1:])
                    other_len_exts = sum(len_exts[:ext_i])+sum(len_exts[ext_i+1:])
                    input = original_sentence + ' ' + other_extractions
                    lines.append(input)
                    output = all_str_labels[ext_i] + ' ' + ' '.join(['NONE'] * other_len_exts)
                    lines.append(output)

            idx3 += 1
            idx2 += 1
            if idx2 == len(outputs[idx1]['meta_data']):
                idx2 = 0
                idx1 += 1

    lines.append('\n')
    return lines


def main(hparams):
    """
    Main training routine specific for this project
    :param hparams:
    """

    if hparams.save != None:
        # Lightning 2 split filepath into dirpath + filename and renamed period
        checkpoint_callback = ModelCheckpoint(
            dirpath=hparams.save, filename='{epoch:02d}_{eval_acc:.3f}', verbose=True,
            monitor='eval_acc', mode='max',
            save_top_k=hparams.save_k if not hparams.debug else 0, every_n_epochs=1)
    else:
        checkpoint_callback = None

    if hparams.task == 'conj':
        hparams.train_fp = 'data/ptb-train.labels' if hparams.train_fp == None else hparams.train_fp
        hparams.dev_fp = 'data/ptb-dev.labels' if hparams.dev_fp == None else hparams.dev_fp
        hparams.test_fp = 'data/ptb-test.labels' if hparams.test_fp == None else hparams.test_fp
        if hparams.debug:
            hparams.train_fp = hparams.dev_fp = hparams.test_fp = 'data/debug_conj.labels'
    elif hparams.task == 'oie':
        hparams.train_fp = 'data/openie4_labels' if hparams.train_fp == None else hparams.train_fp
        hparams.dev_fp = 'carb/data/dev.txt' if hparams.dev_fp == None else hparams.dev_fp
        hparams.test_fp = 'carb/data/test.txt' if hparams.test_fp == None else hparams.test_fp
        if hparams.debug:
            hparams.train_fp = hparams.dev_fp = hparams.test_fp = 'data/debug_oie.labels'

    hparams.gradient_clip_val = 5 if hparams.gradient_clip_val == None else float(hparams.gradient_clip_val)

    train_dataset, val_dataset, test_dataset, meta_data_vocab, all_sentences = data.process_data(hparams)
    train_dataloader = DataLoader(train_dataset, batch_size=hparams.batch_size,
                                  collate_fn=data.pad_data, shuffle=True, num_workers=1)
    val_dataloader = DataLoader(val_dataset, batch_size=hparams.batch_size, collate_fn=data.pad_data, num_workers=1)
    test_dataloader = DataLoader(test_dataset, batch_size=hparams.batch_size, collate_fn=data.pad_data, num_workers=1)

    for process in hparams.mode.split('_'):
        globals()[process](hparams, checkpoint_callback, meta_data_vocab, 
                           train_dataloader, val_dataloader, test_dataloader, all_sentences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = params.add_trainer_args(parser)  # Trainer.add_argparse_args was removed in Lightning 2
    parser = params.add_args(parser)
    hyperparams = parser.parse_args()
    set_seed(hyperparams.seed)

    main(hyperparams)
