import os
import jsonlines
import math
import json

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--file', default='data/new', help='data path')
parser.add_argument('--save_path', default='./data/new_1', help='save data path')
parser.add_argument('--per_n', default=384, type=int, help='text len')
args = parser.parse_args()

# 读取文件
base_p = args.file
content = []
for el in os.listdir(base_p):
    p = os.path.join(base_p, el)
    with open(p, "r", encoding="utf8") as f:
        for item in jsonlines.Reader(f):
            content.append(item)

all_cont = []
lb_l =[]
for el_content in content:
    # 划分数据文本段
    print('======' * 10)
    per_n = args.per_n
    lb_content = []
    all_n = math.ceil(len(el_content['text']) / per_n)
    print(all_n)

    # 将标签按照花粉文本段段长度进行划分
    curr_i = 0
    for i in range(all_n):
        end_t = per_n * (i + 1)
        tmp = []
        # print(curr_i)
        # print(len(content[12]['label']))
        while curr_i < len(el_content['label']) and el_content['label'][curr_i][0] < end_t:
            tmp.append(el_content['label'][curr_i])
            curr_i += 1
        lb_content.append(tmp)
    
    # 检验划分的文本段 标签
    len_all = 0
    for i, el in enumerate(lb_content):
        if len(el) == 0:
            continue
        len_tmp = len(el)
        # print(len_tmp)
        len_all += len_tmp
        print('---' * 10)
        curr_s = per_n * i
        len_c = el[-1][1] - curr_s
        print(curr_s, ' ', el[-1][1], ' ', len_c)
    
    # 根据划分的标签来划分文本，同时构建文本的实体识别label
    cont = []
    for i, item in enumerate(lb_content):
        if len(item) == 0:
            continue
        print(item)
        tmp = {}
        start = per_n * i
        # 取item里面的最长
        item_max = 0
        for item_ee in item:
            item_max = max(item_max, item_ee[1])
        # 和边界比较，取最长的文本
        end = max(per_n * (i + 1), item_max)
        txt_t = el_content['text'][start: end]
        txt_l = []
        for word in txt_t:
            txt_l.append(word)
        tmp['text'] = txt_l
        lb = ['O'] * len(tmp['text'])
        # print(tmp['text'])
        print(start, end)
        for el in item:
            print(el, len(lb), el[2])
            lb_l.append(el[2]) #添加label
            lb[el[0] - start] = 'B-' + el[2]
            # print(el[0]-start+1, el[1]-start)
            # print(len(lb), end)
            for i in range(el[0]-start+1, el[1]-start):
                lb[i] = 'I-' + el[2]
        tmp['labels'] = lb
        cont.append(tmp)
    
    # 把当前文章的数据添加进总的列表里
    all_cont.append(cont)

all_l = []
for ele in all_cont:
    all_l = all_l + ele
with open(os.path.join(args.save_path, "all.txt"), "w", encoding='utf-8') as fp:
    fp.write("\n".join([json.dumps(d, ensure_ascii=False) for d in all_l]))

lb = list(set(lb_l))
with open(os.path.join(args.save_path, "labels.txt"), "w", encoding='utf-8') as fp:
    fp.write("\n".join(lb))

lb.sort()
lb_d = {}
for el in lb:
    lb_d[el] = 0
for el in lb_l:
    lb_d[el] += 1
print('===='*10)
for k, v in lb_d.items():
    print(k, ': ', v)