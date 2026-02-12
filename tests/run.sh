#!/bin/bash


export HIDDEN_DIM=128
export NUM_TOKENS_PER_RANK=8
export NUM_LOCAL_EXPERTS=2
export TOPK=2
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=4

EXE=test_ep.py

python ${EXE} --num-processes 4
