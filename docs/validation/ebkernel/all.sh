#!/bin/bash
# all.sh N_LLAMA N_QWEN7B
cd /data/yifan/ebkernel
for m in "Meta-Llama-3-8B-Instruct l3 $1" "Qwen2.5-7B-Instruct q7 $2"; do
  for c in "stock - mb_stock1" "split 0.25 eb25_split" "split - mb_split1" "split 0.1 eb10_split" \
           "stock 0.25 eb25_stock" "split 0.5 eb50_split" "stock - mb_stock2" "split - mb_split2"; do
    set -- $c; t=$2; [ $t = - ] && t=
    bash cell.sh $m $1 "$t" $3 60 40
  done
done
echo "$(date '+%F %T') EBK-DONE" >> run.log
