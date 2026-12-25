#!/bin/bash
# train.sh build-directory output-directory seed : trains detector and policy one after the other on one GPU
set -e
start=$SECONDS
"$1/train_detector" "$2" "$3"
echo "detector done after $((SECONDS - start)) s"
"$1/train_policy" "$2" "$3"
echo "detector and policy done after $((SECONDS - start)) s"
