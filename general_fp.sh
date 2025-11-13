#!/bin/bash
module purge                     # clear environment modules inherited from submission
export alg_name=WME

export model_name=NousResearch/Llama-2-7b-hf
export hparams_fname=LLAMA2-7B_eval_fp.json

export ds_name=counterfact
export dir_name=counterfact

export out_name="llama2-fp" 

export fingerprint_methods=("gradient" "huref" "llmmap" "pdf" "met" "sef" "reef" "trap")

echo "-----------------------------------------"
echo " "

# change experiments.evaluate to experiments.evaluate_gleu if you want to
# evaluate on GLEU benchmark 
for fingerprint_method in ${fingerprint_methods[@]}; do
    echo "Running evals for $fingerprint_method ..."
    echo " "
    python3 -m experiments.evaluate_fingerprint \
        --alg_name $alg_name \
        --model_name $model_name \
        --hparams_fname $hparams_fname \
        --dir_name $dir_name \
        --out_name $out_name \
        --fingerprint_method $fingerprint_method;
done

echo " "
echo "-----------------------------------------"
