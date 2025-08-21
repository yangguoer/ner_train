import os, shutil
import json
import re
from sklearn.model_selection import train_test_split
import argparse
import jsonlines

parser = argparse.ArgumentParser()
parser.add_argument('--file', default='data/new', help='data path')
# parser.add_argument('--file', default='data/new_2/all.txt ', help='data path')
parser.add_argument('--save_path', default='./data/new_2', help='save data path')
parser.add_argument('--radio', default=0.15, type=float, help='test radio')
args = parser.parse_args()

# 读取文件
base_p = args.file
content = []
for el in os.listdir(base_p):
    p = os.path.join(base_p, el)
    with open(p, "r", encoding="utf8") as f:
        for item in jsonlines.Reader(f):
            content.append(item)

# 数据切分
# t, e = train_test_split(content, test_size=args.radio)
#
# # 保存
# with open(os.path.join(args.save_path,"train.txt") , "w", encoding='utf-8') as fp:
#     fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in t]))
#
# with open(os.path.join(args.save_path,"dev.txt"), "w", encoding='utf-8') as fp:
#     fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in e]))

with open(os.path.join(args.save_path,"all.txt"), "w", encoding='utf-8') as fp:
    fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in content]))