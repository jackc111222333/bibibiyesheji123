$env:TORCH_HOME='E:\毕业设计\.torch-cache'
Set-Location 'E:\毕业设计'
& 'E:\毕业设计\.conda_env\python.exe' 'backend\training\whitebox_oil_adversarial_finetune.py' --photo-train 'dataset\photo_content_hayao\train' --photo-val 'dataset\photo_content_hayao\val' --oil-train 'dataset\oil_painting_style\train' --output-dir 'backend\training_runs\whitebox_oil_adv_run1' --image-size 256 --batch-size 4 --epochs 20 --generator-lr 1e-4 --discriminator-lr 4e-4 --adv-weight 1.0 --content-weight 1.2 --style-weight 5.0 --tv-weight 1e-4 --log-interval 50 --skip-image-validation
