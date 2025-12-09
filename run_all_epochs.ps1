# run_all_epochs.ps1
$epochs     = 1..5
$ckpt_dir   = "vit_bert_coco_sigmoid_bs32_ep5"
$emb_dir    = "embeddings"
$eval_split = 'validation[:5000]'
$batch_size = 64

if (!(Test-Path $emb_dir)) {
    New-Item -ItemType Directory -Path $emb_dir | Out-Null
}

foreach ($e in $epochs) {
    $ckpt = "$ckpt_dir/epoch_${e}.pt"
    $emb  = "$emb_dir/vit_bert_coco_ep${e}_embeds.npz"

    Write-Host ""
    Write-Host "==============================="
    Write-Host ("Epoch {0} - computing embeddings" -f $e)
    Write-Host "==============================="

    python evaluation/compute_embeddings.py `
        --checkpoint $ckpt `
        --output_path $emb `
        --eval_split $eval_split `
        --batch_size $batch_size

    Write-Host ""
    Write-Host "==============================="
    Write-Host ("Epoch {0} - evaluating retrieval" -f $e)
    Write-Host "==============================="

    python evaluation/eval_retrieval.py `
        --embeddings_path $emb
}
