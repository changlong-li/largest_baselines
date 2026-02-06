# python experiments/dstagnn/main.py --device cuda:0 --dataset SD --years 2019 --model_name dstagnn --seed 1 --resume --bs 16 --input_dim 1
# python experiments/dstagnn/main.py --device cuda:0 --dataset SD --years 2019 --model_name dstagnn --seed 42 --resume --bs 16 --input_dim 1
# python experiments/dstagnn/main.py --device cuda:0 --dataset SD --years 2019 --model_name dstagnn --seed 4096 --resume --bs 16 --input_dim 1

python experiments/dstagnn/main.py --device cuda:0 --dataset GBA --years 2019 --model_name dstagnn --seed 1 --resume --bs 4 --input_dim 1
python experiments/dstagnn/main.py --device cuda:0 --dataset GBA --years 2019 --model_name dstagnn --seed 42 --resume --bs 4 --input_dim 1
python experiments/dstagnn/main.py --device cuda:0 --dataset GBA --years 2019 --model_name dstagnn --seed 4096 --resume --bs 4 --input_dim 1

python experiments/dstagnn/main.py --device cuda:0 --dataset GLA --years 2019 --model_name dstagnn --seed 1 --resume --bs 4 --input_dim 1
python experiments/dstagnn/main.py --device cuda:0 --dataset GLA --years 2019 --model_name dstagnn --seed 42 --resume --bs 4 --input_dim 1
python experiments/dstagnn/main.py --device cuda:0 --dataset GLA --years 2019 --model_name dstagnn --seed 4096 --resume --bs 4 --input_dim 1

python experiments/dstagnn/main.py --device cuda:0 --dataset CA --years 2019 --model_name dstagnn --seed 1 --resume --bs 4 --input_dim 1
python experiments/dstagnn/main.py --device cuda:0 --dataset CA --years 2019 --model_name dstagnn --seed 42 --resume --bs 4 --input_dim 1
python experiments/dstagnn/main.py --device cuda:0 --dataset CA --years 2019 --model_name dstagnn --seed 4096 --resume --bs 4 --input_dim 1
