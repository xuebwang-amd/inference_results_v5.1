#!/bin/bash

# set -x
set -e

PYTHON3_BIN_PATH=/opt/conda/envs/py_3.10/bin
PYTHON3_PATH=${PYTHON3_BIN_PATH}/python
# ACTIVATE_PATH=${PYTHON3_BIN_PATH}/activate
DATASET_FILE_PATH=/home/xuebwang/dataset/mlperf/mlperf_mixtral8x7b_dataset_15k.pkl
MODEL_PATH=/home/xuebwang/models/amd/Mixtral-8x7B-Instruct-v0.1-WMXFP4FP8-AMXFP4FP8-AMP-KVFP8
EVAL_SCRIPT_PATH=/home/xuebwang/github/mlcommons/inference/language/mixtral-8x7b/evaluate-accuracy.py

if [ ! -f ${PYTHON3_PATH} ]; then
    echo "venv not found, run bash ./scripts/setup_mixtral_accuracy_env.sh"
    exit 1
fi

if [ ! -f ${DATASET_FILE_PATH} ]; then
    echo "dataset not found, check the README.md how to download it"
    exit 1
fi

if [ ! -f ${EVAL_SCRIPT_PATH} ]; then
    echo "tools/evaluate-accuracy.py not found"
    exit 1
fi

# source ${ACTIVATE_PATH}

if [ ${PYTHON3_PATH} != `which python` ]; then
    echo "incorrect python3 is used"
    exit 1
fi

ACCURACY_JSON=/home/xuebwang/github/mlcommons/inference_results_v5.1/closed/AMD/code/mixtral-8x7b/results/mixtral-8x7b/Offline/accuracy/mlperf_log_accuracy.json

if [ -z ${ACCURACY_JSON} ]; then
    echo "incorrect accuracy path, set it with ${0} <path>"
    # deactivate
    exit 1
fi

if [ ! -f ${ACCURACY_JSON} ]; then
    echo "incorrect accuracy path, set it with ${0} <path>"
    # deactivate
    exit 1
fi

# Pre-download datasets to avoid multithreading issues
python -c 'import evaluate; evaluate.load("rouge"); import nltk; nltk.download("punkt"); nltk.download("punkt_tab")'

OUTPUT_DIR=$(dirname ${ACCURACY_JSON})
RESULT_TXT=${OUTPUT_DIR}/accuracy.txt

python -u ${EVAL_SCRIPT_PATH} --checkpoint-path ${MODEL_PATH} \
                              --mlperf-accuracy-file ${ACCURACY_JSON} \
                              --dataset-file ${DATASET_FILE_PATH} \
                              --dtype int32 \
                              --n_workers 8 > ${RESULT_TXT}
mv evaluated_test.json ${OUTPUT_DIR}

# deactivate

echo "Check $RESULT_TXT for the accuracy scores"
