
module purge                     # clear environment modules inherited from submission
export alg_name=SEAL

export model_name=NousResearch/Llama-2-7b-hf
# export model_name=Qwen/Qwen2.5-7B
# export model_name=meta-llama/Llama-3.1-8B
# export model_name=mistralai/Mistral-7B-Instruct-v0.3
# export model_name=deepseek-ai/deepseek-llm-7b-chat
# export model_name=Qwen/Qwen2.5-14B

export hparams_fname=LLAMA2-7B_eval_wm_black.json
# export hparams_fname=LLAMA2-7B_eval_wm_white.json
# export hparams_fname=Qwen-7B_eval_wm_black.json
# export hparams_fname=Qwen-7B_eval_wm_white.json
# export hparams_fname=LLAMA3-8B_eval_wm_black.json
# export hparams_fname=LLAMA3-8B_eval_wm_white.json
# export hparams_fname=Mistral-7B_eval_wm_black.json
# export hparams_fname=Mistral-7B_eval_wm_white.json
# export hparams_fname=Deepseek-7B_eval_wm_black.json
# export hparams_fname=Deepseek-7B_eval_wm_white.json
# export hparams_fname=Qwen-14B_eval_wm_black.json
# export hparams_fname=Qwen-14B_eval_wm_white.json

export ds_name=counterfact
export dir_name=counterfact

export out_name="llama2-wm" 
# export out_name="qwen-7b-wm" 
# export out_name="llama3-wm" 
# export out_name="mistral-wm" 
# export out_name="deepseek-wm" 
# export out_name="qwen-14b-wm" 

export cache_id="0"
export num_bits="64"

export v_lr="0.5"
export dataset_size_limit="10000"

echo "-----------------------------------------"
echo "Running evals for $dataset_size_limit ..."
echo " "

python3 -m experiments.evaluate \
    --alg_name $alg_name \
    --model_name $model_name \
    --hparams_fname $hparams_fname \
    --ds_name $ds_name \
    --dir_name $dir_name \
    --out_name $out_name \
    --dataset_size_limit $dataset_size_limit \
    --cache_id $cache_id \
    --num_bits $num_bits \
    --v_lr $v_lr \
    # --model_path $model_path \

echo " "
echo "Finishing evals for $dataset_size_limit ..."
echo "-----------------------------------------"
