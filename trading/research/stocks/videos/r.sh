#!/bin/bash
# r.sh LIST script args...   LIST: full (379 stocks), tune (229), wide (339)
L=$1; shift; B=/tmp/claude-0/s/472803025735/scratchpad/bt/stk
case $L in full) export STOCK_BARS=$B/full/raw.pkl;; tune) export STOCK_BARS=$B/raw.pkl;; wide) export STOCK_BARS=$B/wide/raw.pkl;; esac
export PYTHONDONTWRITEBYTECODE=1; cd /tmp/claude-0/s/472803025735/scratchpad/yt; timeout 170 python3 "$@" 2>&1 | grep -v 'bad one\|Warn\|pdi)\|nanmean\|RuntimeW\|invalid value\|divide by'
