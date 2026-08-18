# mkdir -p ./log
# sims
# for i in $(seq 1111 1 1113)
# do
#   CUDA_VISIBLE_DEVICES=0 python -u train.py --config_file configs/train_sims.yaml --seed $i >"./log/sims_seed-${i}.txt" 2>&1 &
#   wait
# done

# mosi
for i in $(seq 1115 1 1115)
do
 CUDA_VISIBLE_DEVICES=0 python -u train.py --config_file configs/train_mosi.yaml --seed $i >"./log/mosi_seed-${i}.txt" 2>&1 &
 wait
done

# mosei
# for i in $(seq 1110 1 1110)
# do
#   CUDA_VISIBLE_DEVICES=1 python -u train.py --config_file configs/train_mosei.yaml --seed $i >"./log/mosei_seed-${i}.txt" 2>&1 &
#   wait
# done