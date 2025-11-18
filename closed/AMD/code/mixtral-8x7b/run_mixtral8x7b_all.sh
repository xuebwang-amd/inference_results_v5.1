export PYTHONPATH=$PYTHONPATH:/home/xuebwang/github/forked_vllm/vllm

echo "----------------------------------------------------------------------------------------------------"
python -c "import mlperf_loadgen"
echo "----------------------------------------------------------------------------------------------------"
python -c "import vllm; print('vllm:'); print(vllm.__version__); print(vllm.__path__); from vllm import LLM"
echo "----------------------------------------------------------------------------------------------------"

export HF_TOKEN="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" # HUGGINGFACE_HUB_TOKEN
export HF_DATASETS_CACHE="/home/xuebwang/cache/hf_cache"
export HIP_VISIBLE_DEVICES="0,1,2,3"

export VLLM_QUARK_EMU_MEM_OPT=1
export VLLM_USE_V1=1

python main.py \
    --config-path ./harness_llm/models/mixtral-8x7b \
    --config-name offline_mi325x \
    test_mode=accuracy \
    harness_config.device_count=4 \
    harness_config.user_conf_path=/home/xuebwang/github/mlcommons/inference_results_v5.1/closed/AMD/code/mixtral-8x7b/user_mi355x.conf \
    harness_config.output_log_dir=./results/mixtral-8x7b/Offline/accuracy