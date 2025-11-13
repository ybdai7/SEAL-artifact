module purge                     # clear environment modules inherited from submission
export alg_name=IF
# export alg_name=SFP

export model_name=NousResearch/Llama-2-7b-hf

export hparams_fname=eval_iwm_sft.json

export ds_name=counterfact_if
export dir_name=counterfact_if
# export ds_name=counterfact_sfp
# export dir_name=counterfact_sfp

export out_name="llama2-iwm-sft" 
# export out_name="llama2-iwm-emb" 

echo "-----------------------------------------"
echo "Running evals ..."
echo " "

# change experiments.evaluate to experiments.evaluate_gleu if you want to
# evaluate on GLEU benchmark 
python3 -m experiments.evaluate_iwm \
    --alg_name $alg_name \
    --model_name $model_name \
    --hparams_fname $hparams_fname \
    --ds_name $ds_name \
    --dir_name $dir_name \
    --out_name $out_name \
    # --model_path $model_path \

echo " "
echo "Finishing evals ..."
echo "-----------------------------------------"
