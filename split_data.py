import os, shutil
import json
import re
from sklearn.model_selection import train_test_split
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--file', default='data/new_1/all.txt ', help='data path')
parser.add_argument('--save_path', default='./data/train/ner_data', help='save data path')
parser.add_argument('--radio', default=0.15, type=float, help='test radio')
args = parser.parse_args()

# 读取文件
conten = []
with open(args.file, "r", encoding='utf-8') as fp:
    for row in fp.readlines():
        tmp = json.loads(row)
        conten.append(tmp)
# 数据切分
t, e = train_test_split(conten, test_size=args.radio)

# 保存0.2
with open(os.path.join(args.save_path,"train.txt") , "w", encoding='utf-8') as fp:
    fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in t]))

with open(os.path.join(args.save_path,"dev.txt"), "w", encoding='utf-8') as fp:
    fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in e]))


shutil.move('./data/new_1/labels.txt', os.path.join(args.save_path, 'labels.txt'))