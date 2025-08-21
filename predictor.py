import os
import json
import torch
import numpy as np

from seqeval.metrics.sequence_labeling import get_entities
from transformers import BertTokenizer

from collections import namedtuple

import torch
import torch.nn as nn

from torchcrf import CRF
from transformers import BertModel, BertConfig

class ModelOutput:
  def __init__(self, logits, labels, loss=None):
    self.logits = logits
    self.labels = labels
    self.loss = loss

class BertNer(nn.Module):
  def __init__(self, args):
    super(BertNer, self).__init__()
    self.bert = BertModel.from_pretrained(args.bert_dir)
    self.bert_config = BertConfig.from_pretrained(args.bert_dir)
    hidden_size = self.bert_config.hidden_size
    self.lstm_hiden = 128
    self.max_seq_len = args.max_seq_len
    self.bilstm = nn.LSTM(hidden_size, self.lstm_hiden, 1, bidirectional=True, batch_first=True,
               dropout=0.1)
    self.linear = nn.Linear(self.lstm_hiden * 2, args.num_labels)
    self.crf = CRF(args.num_labels, batch_first=True)

  def forward(self, input_ids, attention_mask, labels=None):
    bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
    seq_out = bert_output[0]  # [batchsize, max_len, 768]
    batch_size = seq_out.size(0)
    seq_out, _ = self.bilstm(seq_out)
    seq_out = seq_out.contiguous().view(-1, self.lstm_hiden * 2)
    seq_out = seq_out.contiguous().view(batch_size, self.max_seq_len, -1)
    seq_out = self.linear(seq_out)
    logits = self.crf.decode(seq_out, mask=attention_mask.bool())
    # print(seq_out.shape)
    # print(labels.shape)
    loss = None
    if labels is not None:
      loss = -self.crf(seq_out, labels, mask=attention_mask.bool(), reduction='mean')
    model_output = ModelOutput(logits, labels, loss)
    return model_output

###################################################################
####      根据args文件得到模型的一些参数文件的配置地址       #########
def get_args(args_path, args_name=None):
    with open(args_path, "r", encoding='utf-8') as fp:
        args_dict = json.load(fp)
    # 注意args不可被修改了
    args = namedtuple(args_name, args_dict.keys())(*args_dict.values())
    return args

####      构建一个ner的预测器                             #########
class Predictor:
    def __init__(self):
        # self.ner_args = get_args("./checkpoint/zb_ocr_2/ner_args.json", "ner_args")
        self.ner_args = get_args("./checkpoint/zb11/ner_args.json", "ner_args")
        # self.ner_args = get_args("../model/zb_ocr_ner/checkpoint/ner_args.json", "ner_args")
        self.ner_id2label = {int(k): v for k, v in self.ner_args.id2label.items()}
        self.tokenizer = BertTokenizer.from_pretrained(self.ner_args.bert_dir)
        self.max_seq_len = self.ner_args.max_seq_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.device = torch.device("cpu")
        self.ner_model = BertNer(self.ner_args)
        if self.device.type == 'cpu':
            self.ner_model.load_state_dict(torch.load(os.path.join(self.ner_args.output_dir, "pytorch_model_ner.bin"), map_location='cpu'),strict=False)
        else:
            self.ner_model.load_state_dict(torch.load(os.path.join(self.ner_args.output_dir, "pytorch_model_ner.bin")))
        self.ner_model.to(self.device)


    def ner_tokenizer(self, text):
        # print("文本长度需要小于：{}".format(self.max_seq_len))
        text = text[:self.max_seq_len - 2]
        text = ["[CLS]"] + [i for i in text] + ["[SEP]"]
        tmp_input_ids = self.tokenizer.convert_tokens_to_ids(text)
        input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
        attention_mask = [1] * len(tmp_input_ids) + [0] * (self.max_seq_len - len(tmp_input_ids))
        input_ids = torch.tensor(np.array([input_ids]), dtype=torch.long)
        attention_mask = torch.tensor(np.array([attention_mask]))
        return input_ids, attention_mask


    def ner_predict(self, text):
        input_ids, attention_mask = self.ner_tokenizer(text)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
#         print(input_ids)
        output = self.ner_model(input_ids, attention_mask)
        attention_mask = attention_mask.detach().cpu().numpy()
        length = sum(attention_mask[0])
        logits = output.logits
        logits = logits[0][1:length - 1]
        logits = [self.ner_id2label[i] for i in logits]
        entities = get_entities(logits)
        result = {}
        for ent in entities:
            ent_name = ent[0]
            ent_start = ent[1]
            ent_end = ent[2]
            if ent_name not in result:
                result[ent_name] = [("".join(text[ent_start:ent_end + 1]), ent_start, ent_end)]
            else:
                result[ent_name].append(("".join(text[ent_start:ent_end + 1]), ent_start, ent_end))
        return result

    def ner_ocr_predict(self, text):
        ll = text.split('\t')
        result_all = {}
        curr_l = 0
        rl = []
        for i, el in enumerate(ll):
            tmp = el
            if len(tmp) > 512:
                tmp = tmp[:512]
            # 调用ner_predict得到当前文本段的结果dict
            result_1 = self.ner_predict(tmp)
            # 解析模型的识别结果，对每个结果的位置加上偏移量
            for k, v in result_1.items():
                tmp_r = []
                for ee in v:
                    tmp_r.append([ee[1]+curr_l, ee[2]+curr_l + 1])

                if k not in result_all:
                    result_all[k] = tmp_r
                else:
                    result_all[k] += tmp_r
            curr_l += len(el)+1
        return result_all  

if __name__ == '__main__':
  bert_ner = Predictor()
  print(1111)